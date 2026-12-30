"""Freeze the corpus: a pg_dump to restore it, and a small manifest to verify it.

Run from backend/:  .venv/bin/python -m scripts.evaluation.freeze_snapshot
The manifest is committed; the dump is gitignored. Restore with:
  docker compose exec -T postgres pg_restore -U postgres -d knowledge_engine --clean < <dump>
"""

import hashlib
import json
import subprocess
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.core.settings import settings
from app.db.models import Document
from app.db.session import SessionLocal

SNAPSHOT_DIR = Path(__file__).resolve().parents[2] / "data" / "snapshots"
REPO_ROOT = Path(__file__).resolve().parents[3]


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def document_record(document: Document) -> dict:
    chunks = sorted(document.chunks, key=lambda chunk: chunk.chunk_index)
    return {
        "document_id": str(document.id),
        "source_name": document.source_name,
        "title": document.title,
        "url": document.url,
        "published_at": document.published_at.date().isoformat() if document.published_at else None,
        "relevance_tier": document.relevance_tier,
        "content_hash": document.content_hash,
        "chunk_count": len(chunks),
        "chunks_hash": sha256("".join(chunk.content_hash for chunk in chunks)),
    }


def corpus_hash(records: list[dict]) -> str:
    """One hash over what retrieval depends on: which articles, their text, and their chunks."""
    identity = [
        [record["document_id"], record["content_hash"], record["chunks_hash"], record["published_at"]]
        for record in records
    ]
    return sha256(json.dumps(identity, separators=(",", ":")))


def main() -> None:
    with SessionLocal() as db:
        documents = db.scalars(
            select(Document).options(selectinload(Document.chunks)).order_by(Document.id)
        ).all()
        records = [document_record(document) for document in documents]

    name = f"corpus_{date.today().isoformat()}"
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    dump = SNAPSHOT_DIR / f"{name}.dump"
    with dump.open("wb") as output:
        subprocess.run(
            ["docker", "compose", "exec", "-T", "postgres",
             "pg_dump", "-U", "postgres", "-d", "knowledge_engine", "--format=custom"],
            cwd=REPO_ROOT, stdout=output, check=True,
        )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dump_file": dump.name,
        "dump_sha256": hashlib.sha256(dump.read_bytes()).hexdigest(),
        "corpus_hash": corpus_hash(records),
        "document_count": len(records),
        "chunk_count": sum(record["chunk_count"] for record in records),
        "embedding_model": settings.embedding_model,
        "source_counts": dict(sorted(Counter(r["source_name"] for r in records).items())),
        "tier_counts": dict(sorted(Counter(str(r["relevance_tier"]) for r in records).items())),
        "documents": records,
    }
    manifest_path = SNAPSHOT_DIR / f"{name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"{manifest['document_count']} articles, {manifest['chunk_count']} chunks")
    print(f"corpus_hash {manifest['corpus_hash']}")
    print(f"{manifest_path}\n{dump} ({dump.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()

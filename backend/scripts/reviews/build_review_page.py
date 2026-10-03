"""Build a self-contained HTML page for reviewing a source-balanced sample of stored articles.

Run from backend/:  .venv/bin/python -m scripts.reviews.build_review_page --per-source 5
Open the printed file in a browser. Verdicts stay in the browser; "Export CSV" downloads them.
"""

import argparse
import json
import random
from collections import defaultdict
from datetime import date
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.db.models import Document
from app.db.session import SessionLocal
from app.domain import EVENT_TYPES, PRIMARY_TOPICS, RELEVANCE_TIERS

TEMPLATE = Path(__file__).with_name("review_page.html")
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "eval" / "reviews"


def sample_documents(per_source: int, seed: int) -> list[Document]:
    with SessionLocal() as db:
        documents = db.scalars(select(Document).options(selectinload(Document.chunks))).all()
    by_source = defaultdict(list)
    for document in sorted(documents, key=lambda d: str(d.id)):
        by_source[document.source_name].append(document)
    rng = random.Random(seed)
    return [
        document
        for source in sorted(by_source)
        for document in rng.sample(by_source[source], min(per_source, len(by_source[source])))
    ]


def to_item(document: Document) -> dict:
    return {
        "id": str(document.id),
        "source": document.source_name,
        "title": document.title,
        "url": document.url,
        "published_at": document.published_at.date().isoformat() if document.published_at else None,
        "extraction_status": document.extraction_status,
        "raw_text": document.raw_text,
        "chunks": [
            {"index": c.chunk_index, "tokens": c.token_count, "content": c.content}
            for c in sorted(document.chunks, key=lambda c: c.chunk_index)
        ],
        "model": {
            "tier": document.relevance_tier,
            "reason": document.relevance_reason,
            "topic": document.primary_topic,
            "events": list(document.event_types),
            "headline": document.display_headline,
            "summary": document.summary,
            "why_it_matters": document.why_it_matters,
            "key_points": list(document.key_points),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-source", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--name", help="Reuse an earlier page's name to keep its saved verdicts")
    parser.add_argument("--claude-review", type=Path, help="JSON of Claude's verdicts keyed by document id")
    args = parser.parse_args()

    documents = sample_documents(args.per_source, args.seed)
    name = args.name or f"review_{date.today().isoformat()}_seed{args.seed}"
    claude = json.loads(args.claude_review.read_text()) if args.claude_review else {}
    data = {
        "name": name,
        "tiers": list(RELEVANCE_TIERS),
        "topics": list(PRIMARY_TOPICS),
        "events": list(EVENT_TYPES),
        "items": [{**to_item(d), "claude": claude.get(str(d.id))} for d in documents],
    }
    # "</" would end the inline <script> early if an article contains "</script>".
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"{name}.html"
    output.write_text(TEMPLATE.read_text().replace("__REVIEW_DATA__", payload))
    print(f"{len(documents)} articles -> {output}")


if __name__ == "__main__":
    main()

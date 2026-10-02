"""Decide what one feed entry becomes and store it.

`ArticleIngestor.ingest` routes an entry:

- too little text: skip it; nothing is stored
- same content, already processed under the current relevance policy: refresh its dates
- judged irrelevant: store a card from the source excerpt; nothing is summarized or embedded
- otherwise: summarize, chunk, embed, and store

Model calls run before anything is written. If one fails, the entry is skipped and the next
run retries it, so a stored article is never replaced by a failed attempt.
"""

import logging
from datetime import datetime, timezone

from openai import OpenAIError
from sqlalchemy.orm import Session

from app.core.structured_logging import get_logger, log_event, safe_url
from app.db.models import Document
from app.ingestion.candidate import ArticleCandidate, prepare_candidate
from app.ingestion.relevance import RELEVANCE_POLICY_VERSION
from app.ingestion.store import add_chunks, find_existing_article, save_article
from app.sources import SourceConfig


logger = get_logger("collector")


class ArticleIngestor:
    def __init__(self, db: Session, *, relevance, summarizer, chunker, embedder, run_id: str | None = None) -> None:
        self.db = db
        self.relevance = relevance
        self.summarizer = summarizer
        self.chunker = chunker
        self.embedder = embedder
        self.run_id = run_id

    def ingest(self, source_slug: str, config: SourceConfig, entry) -> tuple[str, int]:
        """Store one entry and return its status and the number of chunks written."""
        candidate = prepare_candidate(source_slug, entry, now=utc_now())
        if candidate.content_detail == "sparse":
            return self._skip(candidate, "insufficient_source_detail")

        existing = find_existing_article(self.db, candidate)
        if existing and _is_current(existing, candidate):
            existing.fetched_at = candidate.fetched_at
            existing.published_at = candidate.published_at
            return "unchanged", 0

        try:
            fields, chunks, embeddings = self._process(candidate, config)
        except (OpenAIError, ValueError) as error:
            return self._skip(candidate, "model_call_failed", exception_type=type(error).__name__)

        document = save_article(self.db, existing, candidate, fields)
        status = "changed" if existing else "created"
        return status, add_chunks(self.db, document, chunks, embeddings)

    def _process(self, candidate: ArticleCandidate, config: SourceConfig):
        """Every model call for one article: the fields to store, its chunks and embeddings."""
        relevance = self.relevance.classify(title=candidate.title, raw_text=candidate.raw_text)
        fields = {"extraction_status": candidate.extraction_status, **relevance.fields()}
        if relevance.tier == "excluded":
            # A card from the source excerpt; excluded articles are never shown or searched.
            fields |= {
                "display_headline": candidate.title[:90],
                "summary": candidate.excerpt,
                "summary_generated_by": "relevance-excluded",
            }
            return fields, [], []

        article = self.summarizer.summarize(
            title=candidate.title,
            raw_text=candidate.raw_text,
            organization=config.organization,
            tool=config.tool,
            source_type=config.source_type,
        )
        chunks = self.chunker.chunk_text(candidate.raw_text, max_tokens=650, overlap_tokens=80)
        embeddings = self.embedder.embed_texts([chunk.content for chunk in chunks])
        return fields | article.fields(), chunks, embeddings

    def _skip(self, candidate: ArticleCandidate, reason: str, **fields) -> tuple[str, int]:
        log_event(
            logger,
            "article_skipped",
            level=logging.WARNING,
            run_id=self.run_id,
            source_slug=candidate.source_slug,
            url=safe_url(candidate.url),
            reason=reason,
            **fields,
        )
        return "skipped", 0


def _is_current(document: Document, candidate: ArticleCandidate) -> bool:
    """Stored with the same content and classified under the current relevance policy."""
    return (
        document.content_hash == candidate.content_hash
        and document.relevance_policy_version == RELEVANCE_POLICY_VERSION
        and document.relevance_tier is not None
    )


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

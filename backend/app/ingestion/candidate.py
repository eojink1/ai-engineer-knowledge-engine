"""Prepare a feed entry for ingestion: text, fingerprint, and dates."""

import hashlib
from dataclasses import dataclass
from datetime import datetime

from app.domain import compact_excerpt
from app.ingestion.content_detail import classify_content_detail
from app.ingestion.parsing import clean_html, entry_datetime, entry_html
from app.ingestion.urls import normalize_url


@dataclass(frozen=True)
class ArticleCandidate:
    source_slug: str
    raw_url: str
    url: str
    title: str
    raw_text: str
    content_hash: str
    published_at: datetime | None
    fetched_at: datetime
    extraction_status: str
    content_detail: str
    excerpt: str


def prepare_candidate(source_slug: str, entry, *, now: datetime) -> ArticleCandidate:
    raw_url = str(entry.get("link") or entry.get("id") or "").strip()
    url = normalize_url(raw_url)
    if not url:
        raise ValueError(f"Feed entry from {source_slug} has no URL")
    title = str(entry.get("title") or "Untitled update").strip()

    body_text = clean_html(entry_html(entry))
    raw_text = f"{title}\n\n{body_text}".strip()
    extraction_status = str(entry.get("_extraction_status") or "source_entry")

    return ArticleCandidate(
        source_slug=source_slug,
        raw_url=raw_url,
        url=url,
        title=title,
        raw_text=raw_text,
        content_hash=hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
        published_at=entry_datetime(entry),
        fetched_at=now,
        extraction_status=extraction_status,
        content_detail=classify_content_detail(title, raw_text),
        excerpt=compact_excerpt(body_text or title),
    )

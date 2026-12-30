"""Every route an article can take through `ArticleIngestor.ingest`."""

import hashlib
import uuid
from types import SimpleNamespace

import pytest
from openai import OpenAIError

from app.db.models import Chunk, Document
from app.ingestion.ingest import ArticleIngestor
from app.ingestion.relevance import RELEVANCE_POLICY_VERSION, RelevanceDecision
from app.ingestion.summary import ArticleSummary
from tests.factories import make_source
from tests.fakes import FakeDatabase, MustNotRun, make_ingestor

SOURCE = make_source(source_type="official-engineering-blog")
TITLE = "Build reliable agents"
DETAILED_BODY = " ".join(
    [
        "This guide explains how to build reliable agents with tools and clear boundaries.",
        "It shows how to test tool calls against realistic user tasks and failures.",
        "The workflow records traces so engineers can diagnose broken agent decisions.",
        "A deployment section covers retries, permissions, and monitoring in production.",
        "The examples compare expected results with observed agent behavior.",
    ]
)
AGENT_ENTRY = {"title": TITLE, "link": "https://example.com/agents", "summary": DETAILED_BODY}
SPARSE_ENTRY = {"title": TITLE, "link": "https://example.com/agents", "summary": "Short note."}


def classifies(tier: str, reason: str = "A reason."):
    return SimpleNamespace(
        classify=lambda **_kwargs: RelevanceDecision(tier=tier, reason=reason, generated_by="gpt-test")
    )


def summarizes():
    return SimpleNamespace(
        summarize=lambda **_kwargs: ArticleSummary(
            display_headline="Reliable agents",
            summary="How to build reliable agents.",
            why_it_matters="Agents fail in production without tests.",
            key_points=["Test tool calls.", "Record traces."],
            primary_topic="agentic-generative-ai",
            event_types=["guide"],
            generated_by="gpt-test:official-engineering-blog",
        )
    )


def chunks_in_two():
    return SimpleNamespace(
        chunk_text=lambda text, **_kwargs: [
            SimpleNamespace(index=0, content=text[:40], token_count=10),
            SimpleNamespace(index=1, content=text[40:80], token_count=10),
        ]
    )


def embeds():
    return SimpleNamespace(embed_texts=lambda texts: [[0.1] * 3 for _ in texts])


def fails(method: str, error: Exception):
    def raise_error(*_args, **_kwargs):
        raise error

    return SimpleNamespace(**{method: raise_error})


def stored_article(*, raw_text: str, **overrides) -> Document:
    columns = {
        "id": uuid.uuid4(),
        "source_name": "example-source",
        "title": TITLE,
        "url": "https://example.com/agents",
        "raw_text": raw_text,
        "content_hash": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
        "extraction_status": "source_entry",
        "relevance_tier": "core",
        "relevance_reason": "Previously classified.",
        "relevance_policy_version": RELEVANCE_POLICY_VERSION,
        "primary_topic": "agentic-generative-ai",
        "event_types": ["guide"],
        "display_headline": "Existing headline",
        "summary": "Existing summary.",
        "why_it_matters": "Existing reason.",
        "key_points": ["Existing point."],
        "summary_generated_by": "gpt-test:official-engineering-blog",
    }
    return Document(**{**columns, **overrides})


def full_pipeline(db: FakeDatabase) -> ArticleIngestor:
    return make_ingestor(
        db,
        relevance=classifies("core", "Direct agent engineering guide."),
        summarizer=summarizes(),
        chunker=chunks_in_two(),
        embedder=embeds(),
    )


def skipped_reasons(caplog) -> list[str]:
    return [
        record.structured_fields["reason"]
        for record in caplog.records
        if getattr(record, "event", None) == "article_skipped"
    ]


# New and changed content -----------------------------------------------------


def test_new_detailed_article_is_summarized_chunked_and_embedded() -> None:
    db = FakeDatabase()
    entry = {**AGENT_ENTRY, "link": "https://example.com/agents/?utm_source=x"}

    status, chunks = full_pipeline(db).ingest("example-source", SOURCE, entry)

    assert (status, chunks) == ("created", 2)
    document, *chunk_rows = db.added
    assert document.url == "https://example.com/agents"
    assert document.relevance_tier == "core"
    assert document.relevance_policy_version == RELEVANCE_POLICY_VERSION
    assert document.summary == "How to build reliable agents."
    assert document.event_types == ["guide"]
    assert [chunk.chunk_index for chunk in chunk_rows] == [0, 1]
    assert all(isinstance(chunk, Chunk) and chunk.document_id == document.id for chunk in chunk_rows)
    assert chunk_rows[0].content_hash == hashlib.sha256(chunk_rows[0].content.encode()).hexdigest()


def test_changed_content_replaces_card_and_chunks() -> None:
    existing = stored_article(raw_text=f"{TITLE}\n\nAn older, different body.")
    db = FakeDatabase(existing)

    status, chunks = full_pipeline(db).ingest("example-source", SOURCE, AGENT_ENTRY)

    assert (status, chunks) == ("changed", 2)
    assert db.deletes == 1
    assert existing.raw_text == f"{TITLE}\n\n{DETAILED_BODY}"
    assert existing.summary == "How to build reliable agents."
    assert len(db.added) == 2


def test_unchanged_content_refreshes_dates_without_model_calls() -> None:
    existing = stored_article(raw_text=f"{TITLE}\n\n{DETAILED_BODY}")
    db = FakeDatabase(existing)

    status, chunks = make_ingestor(db).ingest("example-source", SOURCE, AGENT_ENTRY)

    assert (status, chunks) == ("unchanged", 0)
    assert db.deletes == 0
    assert db.added == []
    assert existing.fetched_at is not None
    assert existing.summary == "Existing summary."


@pytest.mark.parametrize(
    "overrides",
    [{"relevance_tier": None}, {"relevance_policy_version": "an-older-policy"}],
)
def test_unclassified_or_outdated_article_is_processed_again(overrides) -> None:
    existing = stored_article(raw_text=f"{TITLE}\n\n{DETAILED_BODY}", **overrides)

    status, chunks = full_pipeline(FakeDatabase(existing)).ingest("example-source", SOURCE, AGENT_ENTRY)

    assert (status, chunks) == ("changed", 2)
    assert existing.relevance_tier == "core"
    assert existing.relevance_policy_version == RELEVANCE_POLICY_VERSION


# Excluded cards --------------------------------------------------------------


def test_relevance_excluded_article_gets_an_excerpt_card_without_summary_or_embeddings() -> None:
    db = FakeDatabase()
    ingestor = make_ingestor(
        db, relevance=classifies("excluded", "The article is a general cloud dashboard tutorial.")
    )

    status, chunks = ingestor.ingest("example-source", SOURCE, AGENT_ENTRY)

    assert (status, chunks) == ("created", 0)
    assert len(db.added) == 1
    document = db.document
    assert document.relevance_tier == "excluded"
    assert document.relevance_reason == "The article is a general cloud dashboard tutorial."
    assert document.summary.startswith("This guide explains")
    assert document.summary_generated_by == "relevance-excluded"
    assert document.primary_topic is None
    assert document.event_types == []


# Skipped: nothing is stored, and the next run tries again ---------------------


def test_short_article_is_skipped_without_storing_anything(caplog) -> None:
    db = FakeDatabase()

    status, chunks = make_ingestor(db).ingest("example-source", SOURCE, SPARSE_ENTRY)

    assert (status, chunks) == ("skipped", 0)
    assert db.added == []
    assert skipped_reasons(caplog) == ["insufficient_source_detail"]


def test_short_refresh_leaves_the_stored_article_untouched() -> None:
    existing = stored_article(raw_text=f"{TITLE}\n\n{DETAILED_BODY}")
    db = FakeDatabase(existing)

    status, chunks = make_ingestor(db).ingest("example-source", SOURCE, SPARSE_ENTRY)

    assert (status, chunks) == ("skipped", 0)
    assert existing.raw_text == f"{TITLE}\n\n{DETAILED_BODY}"
    assert db.deletes == 0


@pytest.mark.parametrize(
    "failing",
    [
        {"relevance": fails("classify", OpenAIError("provider unavailable"))},
        {"summarizer": fails("summarize", ValueError("incomplete card"))},
        {"embedder": fails("embed_texts", OpenAIError("rate limited"))},
    ],
)
def test_failed_model_call_skips_the_article_and_keeps_the_stored_one(failing, caplog) -> None:
    existing = stored_article(raw_text=f"{TITLE}\n\nAn older, different body.")
    db = FakeDatabase(existing)
    collaborators = {
        "relevance": classifies("core"),
        "summarizer": summarizes(),
        "chunker": chunks_in_two(),
        "embedder": embeds(),
        **failing,
    }

    status, chunks = make_ingestor(db, **collaborators).ingest("example-source", SOURCE, AGENT_ENTRY)

    assert (status, chunks) == ("skipped", 0)
    assert existing.raw_text == f"{TITLE}\n\nAn older, different body."
    assert existing.summary == "Existing summary."
    assert db.added == [] and db.deletes == 0
    assert skipped_reasons(caplog) == ["model_call_failed"]


def test_must_not_run_fails_when_used() -> None:
    """Guards the fakes themselves: MustNotRun really fails when it is used."""
    with pytest.raises(AssertionError, match="summarizer.summarize should not run"):
        MustNotRun("summarizer").summarize()

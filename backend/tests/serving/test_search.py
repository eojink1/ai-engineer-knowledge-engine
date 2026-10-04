from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from app.db.models import Chunk, Document
from app.schemas.search import SearchRequest
from app.serving.search import Candidate, SearchService


def candidate(
    document_id: str,
    *,
    title: str = "",
    content: str = "",
) -> Candidate:
    return Candidate(
        chunk=SimpleNamespace(content=content),
        document=SimpleNamespace(id=document_id, title=title),
    )


def test_retrieval_limits_chunks_per_document():
    service = SearchService.__new__(SearchService)
    candidates = [candidate("a"), candidate("a"), candidate("a"), candidate("b"), candidate("c")]

    selected = service._diversify_documents(candidates, limit=4, max_per_document=2)

    assert [item.document.id for item in selected] == ["a", "a", "b", "c"]


def test_retrieval_skips_title_only_chunks_when_document_has_substantive_candidates():
    service = SearchService.__new__(SearchService)
    candidates = [
        candidate("a", title="Release A", content="Release A"),
        candidate("a", title="Release A", content="Release A\n\nDetailed change."),
        candidate("b", title="Release B", content="Release B"),
    ]

    selected = service._diversify_documents(candidates, limit=3, max_per_document=2)

    assert [item.document.id for item in selected] == ["a", "b"]
    assert selected[0].chunk.content.endswith("Detailed change.")


def test_hybrid_ranks_by_reciprocal_rank_fusion() -> None:
    service = SearchService.__new__(SearchService)
    vector_top = candidate("vector-top")
    vector_top.vector_similarity = 0.9
    both = candidate("both")
    both.vector_similarity, both.keyword_score = 0.5, 0.2
    keyword_top = candidate("keyword-top")
    keyword_top.keyword_score = 5.0

    ranked = service._rank_candidates([vector_top, both, keyword_top], "hybrid")

    # Second in both rankings (1.5/62 + 1/62) beats first in only one; the keyword score's
    # size (5.0 vs 0.2) does not matter, only its rank.
    assert [item.document.id for item in ranked] == ["both", "vector-top", "keyword-top"]
    assert ranked[0].combined_score == pytest.approx(2.5 / 62)
    assert ranked[1].combined_score == pytest.approx(1.5 / 61)


def test_keyword_search_uses_postgres_full_text_search_with_any_word_matching() -> None:
    db = MagicMock()
    db.execute.return_value.all.return_value = []
    service = SearchService.__new__(SearchService)
    service.db = db

    service._keyword_candidates(SearchRequest(query="How can agents use databases?"), limit=10)

    sql = str(db.execute.call_args.args[0].compile(dialect=postgresql.dialect()))
    assert "chunks.search_vector @@" in sql
    assert "replace(CAST(plainto_tsquery('english'" in sql
    assert "ts_rank_cd(" in sql


def test_update_retrieval_only_queries_visible_documents() -> None:
    service = SearchService.__new__(SearchService)
    statement = service._apply_filters(
        select(Chunk, Document).join(Document, Chunk.document_id == Document.id),
        SearchRequest(query="agents", search_mode="keyword"),
    )

    sql = str(
        statement.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )

    assert "documents.source_type" not in sql
    assert "anthropic-engineering" in sql
    assert "relevance_tier" in sql
    assert "core" in sql
    assert "documents.relevance_tier IS NULL" not in sql


def test_contextual_retrieval_requires_explicit_inclusion() -> None:
    service = SearchService.__new__(SearchService)
    base = select(Chunk, Document).join(Document, Chunk.document_id == Document.id)
    default_statement = service._apply_filters(
        base,
        SearchRequest(query="agents", search_mode="keyword"),
    )
    contextual_statement = service._apply_filters(
        base,
        SearchRequest(
            query="agents",
            search_mode="keyword",
            include_contextual=True,
        ),
    )
    default_sql = str(
        default_statement.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )
    contextual_sql = str(
        contextual_statement.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )

    assert "contextual" not in default_sql
    assert "contextual" in contextual_sql
    assert "excluded" not in contextual_sql


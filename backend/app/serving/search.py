import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import Text, cast, func, literal_column, select
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.schemas.search import RetrievedChunk, RetrievalMetrics, SearchRequest, SearchResponse
from app.core.embedding import EmbeddingService
from app.core.structured_logging import get_logger, log_event
from app.serving.rerank import grade_results
from app.serving.visibility import visible_article_clause
from app.sources import (
    get_source,
    source_slugs_with,
)

ENGLISH = literal_column("'english'")
# Articles the reranker grades; ~19 distinct articles reach the candidate pool on average.
RERANK_POOL = 30

logger = get_logger("search")


@dataclass
class Candidate:
    chunk: Chunk
    document: Document
    vector_similarity: float | None = None
    keyword_score: float | None = None
    keyword_normalized: float | None = None
    combined_score: float = 0


class SearchService:
    def __init__(self, db: Session, rerank: bool = True) -> None:
        self.db = db
        self.embedding_service = EmbeddingService()
        # The evaluation turns it off to measure the retrievers alone.
        self.rerank = rerank

    def search(self, request: SearchRequest) -> SearchResponse:
        started = time.perf_counter()
        embedding_started = time.perf_counter()
        query_embedding = None
        if request.search_mode in {"vector", "hybrid"}:
            query_embedding = self.embedding_service.embed_texts([request.query])[0]
        embedding_ms = self._elapsed_ms(embedding_started)

        retrieval_started = time.perf_counter()
        candidates = self._candidates(request, query_embedding)
        retrieval_ms = self._elapsed_ms(retrieval_started)

        ranked_candidates = self._rank_candidates(candidates, request.search_mode)
        rerank_started = time.perf_counter()
        if self.rerank:
            pool = self._best_chunk_per_article(ranked_candidates, RERANK_POOL)
            selected_candidates = self._reranked(request.query, pool)[: request.top_k]
        else:
            selected_candidates = self._best_chunk_per_article(ranked_candidates, request.top_k)
        rerank_ms = self._elapsed_ms(rerank_started)
        results = [
            self._to_retrieved_chunk(candidate)
            for candidate in selected_candidates
        ]

        return SearchResponse(
            query=request.query,
            results=results,
            metrics=RetrievalMetrics(
                embedding_ms=embedding_ms,
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                total_ms=self._elapsed_ms(started),
            ),
        )

    def _candidates(
        self,
        request: SearchRequest,
        query_embedding: list[float] | None,
    ) -> list[Candidate]:
        candidates: dict[str, Candidate] = {}
        candidate_limit = max(request.top_k * 5, 30)

        if request.search_mode in {"vector", "hybrid"} and query_embedding is not None:
            for candidate in self._vector_candidates(request, query_embedding, candidate_limit):
                candidates[str(candidate.chunk.id)] = candidate

        if request.search_mode in {"keyword", "hybrid"}:
            for candidate in self._keyword_candidates(request, candidate_limit):
                existing = candidates.get(str(candidate.chunk.id))
                if existing:
                    existing.keyword_score = candidate.keyword_score
                else:
                    candidates[str(candidate.chunk.id)] = candidate

        return list(candidates.values())

    def _vector_candidates(
        self,
        request: SearchRequest,
        query_embedding: list[float],
        limit: int,
    ) -> list[Candidate]:
        distance = Chunk.embedding.cosine_distance(query_embedding)
        stmt = self._apply_filters(
            (
            select(Chunk, Document, distance.label("distance"))
            .join(Document, Chunk.document_id == Document.id)
            .order_by(distance)
            .limit(limit)
            ),
            request,
        )

        rows = self.db.execute(stmt).all()
        return [
            Candidate(
                chunk=chunk,
                document=document,
                vector_similarity=round(1 - float(row_distance), 4),
            )
            for chunk, document, row_distance in rows
        ]

    def _keyword_candidates(self, request: SearchRequest, limit: int) -> list[Candidate]:
        """Postgres full-text search: stemmed words, English stop words dropped, ranked by
        how often and how close together the question's words appear (ts_rank_cd)."""
        # plainto_tsquery requires every word ("&"); natural questions rarely match all of them,
        # so any word may match ("|") and the ranking sorts out the rest.
        any_word = func.replace(cast(func.plainto_tsquery(ENGLISH, request.query), Text), "&", "|")
        query = cast(any_word, TSQUERY)
        rank = func.ts_rank_cd(Chunk.search_vector, query)
        stmt = self._apply_filters(
            select(Chunk, Document, rank.label("rank"))
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.search_vector.op("@@")(query))
            .order_by(rank.desc())
            .limit(limit),
            request,
        )
        return [
            Candidate(chunk=chunk, document=document, keyword_score=round(float(score), 4))
            for chunk, document, score in self.db.execute(stmt).all()
        ]

    def _rank_candidates(self, candidates: list[Candidate], search_mode: str) -> list[Candidate]:
        max_keyword = max((candidate.keyword_score or 0 for candidate in candidates), default=0)
        for candidate in candidates:
            if max_keyword > 0 and candidate.keyword_score is not None:
                candidate.keyword_normalized = round(candidate.keyword_score / max_keyword, 4)

        if search_mode == "vector":
            for candidate in candidates:
                candidate.combined_score = candidate.vector_similarity or 0
        elif search_mode == "keyword":
            for candidate in candidates:
                candidate.combined_score = candidate.keyword_normalized or 0
        else:
            self._reciprocal_rank_fusion(candidates)
        return sorted(candidates, key=lambda candidate: candidate.combined_score, reverse=True)

    def _reciprocal_rank_fusion(self, candidates: list[Candidate], k: int = 60) -> None:
        """Score each chunk by its positions in the vector and keyword rankings: the sum of
        weight / (k + rank) over the rankings it appears in. Ranks, unlike raw scores, are on the
        same scale in both lists, so neither side outweighs the other by having a wider spread.
        Vector rank counts 1.5x: it is the stronger retriever, and 1.5 scored best of 1, 1.5,
        2 and 3 (docs/EVALUATION.md)."""
        for candidate in candidates:
            candidate.combined_score = 0
        for weight, score_of in (
            (1.5, lambda candidate: candidate.vector_similarity),
            (1.0, lambda candidate: candidate.keyword_score),
        ):
            found = [candidate for candidate in candidates if score_of(candidate) is not None]
            for rank, candidate in enumerate(sorted(found, key=score_of, reverse=True), start=1):
                candidate.combined_score += weight / (k + rank)

    def _reranked(self, query: str, pool: list[Candidate]) -> list[Candidate]:
        """The pool sorted by the model's grade, fused rank breaking ties. If the model call
        fails, the fused order stands: a slower, worse answer beats no answer."""
        if len(pool) < 2:
            return pool
        try:
            grades = grade_results(
                query, [(candidate.document.title or "", candidate.chunk.content) for candidate in pool]
            )
        except Exception as error:
            log_event(logger, "rerank_failed", level=logging.WARNING, error=str(error))
            return pool
        order = sorted(range(len(pool)), key=lambda index: -grades[index])
        return [pool[index] for index in order]

    def _to_retrieved_chunk(self, candidate: Candidate) -> RetrievedChunk:
        # The fused score is a rank-based number around 0.03, so the shown similarity (and the
        # Ask threshold on it) stays the vector similarity when there is one.
        display_score = (
            candidate.vector_similarity
            if candidate.vector_similarity is not None
            else candidate.keyword_normalized or 0
        )

        return RetrievedChunk(
            chunk_id=str(candidate.chunk.id),
            document_id=str(candidate.document.id),
            document_title=candidate.document.title,
            source_name=candidate.document.source_name,
            url=candidate.document.url,
            content=candidate.chunk.content,
            similarity=round(display_score, 4),
            chunk_index=candidate.chunk.chunk_index,
            vector_similarity=candidate.vector_similarity,
            keyword_score=candidate.keyword_score,
            combined_score=round(candidate.combined_score, 6),
            published_at=candidate.document.published_at,
            tool=get_source(candidate.document.source_name).tool,
            event_types=list(candidate.document.event_types or []),
            relevance_tier=candidate.document.relevance_tier,
        )

    def _apply_filters(self, stmt, request: SearchRequest):
        if request.source_names:
            stmt = stmt.where(Document.source_name.in_(request.source_names))
        stmt = stmt.where(
            visible_article_clause(
                include_contextual=request.include_contextual,
            )
        )
        if request.tools:
            stmt = stmt.where(Document.source_name.in_(source_slugs_with("tool", request.tools)))
        if request.categories:
            stmt = stmt.where(Document.primary_topic.in_(request.categories))
        if request.event_types:
            stmt = stmt.where(Document.event_types.overlap(request.event_types))
        if request.source_types:
            stmt = stmt.where(
                Document.source_name.in_(
                    source_slugs_with("source_type", request.source_types)
                )
            )
        if request.published_after:
            stmt = stmt.where(Document.published_at >= self._naive_utc(request.published_after))
        if request.published_before:
            stmt = stmt.where(Document.published_at <= self._naive_utc(request.published_before))
        return stmt

    def _naive_utc(self, value: datetime) -> datetime:
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value

    def _best_chunk_per_article(self, candidates: list[Candidate], limit: int) -> list[Candidate]:
        """The highest-ranked chunk of each article, so `limit` results are `limit` articles.
        Two chunks per article showed only ~4.2 articles in 6 results (docs/EVALUATION.md)."""
        selected: list[Candidate] = []
        seen: set[str] = set()
        documents_with_substantive_chunks = {
            str(candidate.document.id)
            for candidate in candidates
            if not self._is_title_only_candidate(candidate)
        }
        for candidate in candidates:
            document_id = str(candidate.document.id)
            if document_id in seen or (
                document_id in documents_with_substantive_chunks
                and self._is_title_only_candidate(candidate)
            ):
                continue
            selected.append(candidate)
            seen.add(document_id)
            if len(selected) == limit:
                break
        return selected

    def _is_title_only_candidate(self, candidate: Candidate) -> bool:
        title = " ".join((candidate.document.title or "").lower().split())
        content = " ".join((candidate.chunk.content or "").lower().split())
        return bool(title and content == title)

    def _elapsed_ms(self, started: float) -> int:
        return int((time.perf_counter() - started) * 1000)


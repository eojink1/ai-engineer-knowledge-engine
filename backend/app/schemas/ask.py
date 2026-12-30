from pydantic import BaseModel, Field

from app.schemas.search import RetrievedChunk, SearchFilters


class AskRequest(SearchFilters):
    question: str
    min_similarity: float = Field(default=0.35, ge=0, le=1)
    max_completion_tokens: int = Field(default=300, ge=50, le=1200)
    max_context_tokens: int = Field(default=3500, ge=500, le=12000)


class Citation(BaseModel):
    id: int
    title: str
    url: str
    chunk_id: str


class AnswerMetrics(BaseModel):
    embedding_ms: int = 0
    retrieval_ms: int = 0
    llm_ms: int = 0
    total_ms: int = 0
    context_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    context_chunks: list[RetrievedChunk] = Field(default_factory=list)
    metrics: AnswerMetrics
    retrieval_warning: str | None = None
    citation_warnings: list[str] = Field(default_factory=list)
    generation_warnings: list[str] = Field(default_factory=list)

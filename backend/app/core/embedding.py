from app.core.llm import openai_client
from app.core.model_usage import ModelUsage
from app.core.settings import settings


class EmbeddingService:
    def __init__(self, usage: ModelUsage | None = None) -> None:
        self.client = openai_client()
        self.usage = usage

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.embeddings.create(
            model=settings.embedding_model,
            input=texts,
        )
        if self.usage and response.usage:
            self.usage.record_embedding(response.usage)
        return [item.embedding for item in response.data]

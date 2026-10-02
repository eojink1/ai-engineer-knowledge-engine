from functools import lru_cache

from openai import OpenAI

from app.core.settings import settings


@lru_cache(maxsize=1)
def openai_client() -> OpenAI:
    """The one model client. OPENAI_BASE_URL points it at an OpenAI-compatible provider."""
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required for model calls.")
    return OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url or None)

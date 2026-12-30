"""Vocabulary and rules shared by ingestion, serving, and the database.

Pure definitions only: no database, model, or network imports, so any layer can use
them without depending on another layer.
"""

import textwrap
from typing import Literal, get_args

# Relevance routing; the feed and search show core articles unless asked for more
RelevanceTier = Literal["core", "contextual", "excluded"]
RELEVANCE_TIERS = get_args(RelevanceTier)

# Controlled taxonomy
PrimaryTopic = Literal[
    "agentic-generative-ai",
    "machine-learning-classical-ai",
    "vision-speech-robotics",
    "data-search-retrieval",
    "ai-products-engineering-infrastructure",
    "safety-evaluation-governance",
]
PRIMARY_TOPICS = get_args(PrimaryTopic)

EventType = Literal["release-update", "research", "guide", "analysis", "alert"]
EVENT_TYPES = get_args(EventType)


def visible_relevance_tiers(*, include_contextual: bool = False) -> tuple[str, ...]:
    return ("core", "contextual") if include_contextual else ("core",)


def shorten(text: object, limit: int) -> str:
    """Collapse whitespace and cut at a word boundary, ending in "..." when cut."""
    return textwrap.shorten(str(text or ""), width=limit, placeholder="...")


def article_excerpt(title: str, raw_text: str) -> str:
    """Card excerpt derived from stored text: the body after the title."""
    body = raw_text.removeprefix(title).strip() if title else raw_text
    return shorten(body or title, 420)

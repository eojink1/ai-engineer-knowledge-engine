"""Configured sources are authoritative for collection and visibility."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict


class SourceConfig(BaseModel):
    """One entry of `data/update_sources.yml`, with every option the pipeline reads.

    Unknown keys are rejected, so a typo in the YAML fails at load instead of being ignored.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Identity and display
    slug: str
    name: str
    organization: str
    tool: str
    homepage_url: str
    feed_url: str
    # What the source is and how much to trust it
    source_kind: Literal["rss", "atom", "html_listing"]
    source_type: str = "official-release"  # official-engineering-blog, official-changelog, ...
    # Taxonomy defaults, used only when classification has no better evidence
    default_primary_topic: str
    default_event_types: list[str] = ["analysis"]
    # Which entries to keep
    include_terms: list[str] = []
    exclude_title_prefixes: list[str] = []
    exclude_tags: list[str] = []
    require_published_date: bool = False
    # html_listing sources: which links on the listing page are articles
    link_pattern: str | None = None
    # Full-article fetching and extraction
    fetch_full_article: bool = False
    content_selector: str = "main"
    date_selector: str | None = None
    minimum_full_article_characters: int = 500


@lru_cache(maxsize=1)
def configured_sources() -> tuple[SourceConfig, ...]:
    source_file = Path(__file__).resolve().parents[1] / "data" / "update_sources.yml"
    with source_file.open("r", encoding="utf-8") as file:
        sources = [SourceConfig(**source) for source in yaml.safe_load(file)["sources"]]
    for field in ("slug", "feed_url"):
        values = [getattr(source, field) for source in sources]
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate {field} in update_sources.yml")
    return tuple(sources)


def configured_active_source_slugs() -> tuple[str, ...]:
    return tuple(source.slug for source in configured_sources())


@lru_cache(maxsize=1)
def _sources_by_slug() -> dict[str, SourceConfig]:
    return {source.slug: source for source in configured_sources()}


def get_source(slug: str) -> SourceConfig:
    """A configured source. Only configured sources are visible, so a miss is a bug."""
    return _sources_by_slug()[slug]


def source_slugs_with(key: str, values: list[str]) -> list[str]:
    return [source.slug for source in configured_sources() if getattr(source, key) in values]

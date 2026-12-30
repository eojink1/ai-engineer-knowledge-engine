import pytest

from app.ingestion.prompts import SummaryOutput
from app.ingestion.summary import ArticleSummaryService

VALID = {
    "display_headline": "Agent tool-use research",
    "summary": "A research paper studies tool use by agents.",
    "why_it_matters": "Tool use is how agents act.",
    "key_points": ["Agents call tools.", "The paper measures failures."],
    "main_theme": "Measuring how agents use tools.",
    "primary_topic": "agentic-generative-ai",
    "event_type": "research",
}


def card(**changes) -> SummaryOutput:
    return SummaryOutput(**{**VALID, **changes})


def service() -> ArticleSummaryService:
    summarizer = ArticleSummaryService.__new__(ArticleSummaryService)
    summarizer.model = "gpt-test"
    return summarizer


def test_validated_card_has_one_category_and_one_event() -> None:
    article = service()._validated(card(), "research-paper")

    assert article.primary_topic == "agentic-generative-ai"
    assert article.event_types == ["research"]
    assert article.generated_by == "gpt-test:research-paper"


def test_generated_headline_is_capped_at_90_characters() -> None:
    long_title = (
        "PyTorch 2.13 adds FlexAttention on Apple Silicon and introduces a new "
        "distributed communications backend"
    )
    article = service()._validated(card(display_headline=long_title), "official-release")

    assert len(article.display_headline) <= 90
    assert article.display_headline.endswith("...")


@pytest.mark.parametrize("change", [{"display_headline": " "}, {"summary": ""}])
def test_blank_card_raises_so_the_article_is_retried(change) -> None:
    with pytest.raises(ValueError, match="incomplete article summary"):
        service()._validated(card(**change), "official-release")


@pytest.mark.parametrize("change", [{"primary_topic": "unknown-topic"}, {"event_type": "launch"}])
def test_labels_outside_the_taxonomy_are_rejected(change) -> None:
    with pytest.raises(ValueError):
        card(**change)

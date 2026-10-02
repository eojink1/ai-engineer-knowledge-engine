from types import SimpleNamespace
from unittest.mock import Mock

from app.core.embedding import EmbeddingService
from app.core.model_usage import ModelUsage, reported_cost
from app.ingestion.prompts import SummaryOutput
from app.ingestion.summary import ArticleSummaryService


def test_run_cost_is_the_sum_of_reported_call_costs() -> None:
    usage = ModelUsage()

    usage.record_chat(SimpleNamespace(prompt_tokens=132, completion_tokens=48, cost=0.0001296))
    usage.record_embedding(SimpleNamespace(prompt_tokens=6, cost=1.2e-07))

    assert (usage.chat_input_tokens, usage.chat_output_tokens, usage.embedding_tokens) == (132, 48, 6)
    assert usage.cost_usd == round(0.0001296 + 1.2e-07, 8)


def test_cost_is_unknown_once_a_call_does_not_report_it() -> None:
    usage = ModelUsage()

    usage.record_chat(SimpleNamespace(prompt_tokens=10, completion_tokens=5, cost=0.001))
    usage.record_chat(SimpleNamespace(prompt_tokens=10, completion_tokens=5))  # e.g. the OpenAI API

    assert usage.cost_usd is None
    assert reported_cost(SimpleNamespace(prompt_tokens=1)) is None


def test_summary_service_records_api_usage_without_recording_prompt_text() -> None:
    usage = ModelUsage()
    service = ArticleSummaryService.__new__(ArticleSummaryService)
    service.model = "gpt-test"
    service.usage = usage
    service.client = Mock()
    service.client.chat.completions.parse.return_value = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30, cost=0.000096),
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    parsed=SummaryOutput(
                        display_headline="Release 1.0 adds an option",
                        summary="Release 1.0 adds a documented option.",
                        why_it_matters="Users of Example SDK get a new option.",
                        key_points=["Adds a documented option."],
                        main_theme="A release adds an option.",
                        primary_topic="ai-products-engineering-infrastructure",
                        event_type="release-update",
                    )
                )
            )
        ],
    )

    service.summarize(
        title="Release 1.0",
        raw_text="Release 1.0 adds a documented option.",
        organization="Example",
        tool="Example SDK",
        source_type="official-release",
    )

    assert usage.chat_input_tokens == 120
    assert usage.chat_output_tokens == 30
    assert usage.cost_usd == 0.000096
    assert service.client.chat.completions.parse.call_args.kwargs["response_format"] is SummaryOutput


def test_embedding_service_records_api_usage() -> None:
    usage = ModelUsage()
    service = EmbeddingService.__new__(EmbeddingService)
    service.usage = usage
    service.client = Mock()
    service.client.embeddings.create.return_value = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=18, total_tokens=18, cost=3.6e-07),
        data=[SimpleNamespace(embedding=[0.1, 0.2])],
    )

    assert service.embed_texts(["safe input"]) == [[0.1, 0.2]]
    assert usage.embedding_tokens == 18
    assert usage.cost_usd == 3.6e-07

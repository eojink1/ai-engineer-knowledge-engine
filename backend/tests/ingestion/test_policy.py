from app.domain import PUBLISHED, QUARANTINED
from app.ingestion.policy import evaluate_ingestion_candidate


def test_detailed_source_is_publishable() -> None:
    decision = evaluate_ingestion_candidate(
        content_detail="detailed",
        event_types=["engineering-analysis"],
    )

    assert decision.status == PUBLISHED
    assert decision.failure_codes == ()


def test_sparse_source_is_quarantined() -> None:
    decision = evaluate_ingestion_candidate(
        content_detail="sparse",
        event_types=["product-release"],
    )

    assert decision.status == QUARANTINED
    assert decision.failure_codes == ("insufficient_source_detail",)


def test_important_sparse_event_can_publish() -> None:
    decision = evaluate_ingestion_candidate(
        content_detail="sparse",
        event_types=["security-issue"],
    )

    assert decision.status == PUBLISHED

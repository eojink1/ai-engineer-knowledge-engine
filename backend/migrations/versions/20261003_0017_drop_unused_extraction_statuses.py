"""Drop the extraction statuses that failed fetches used to store.

A failed article fetch now skips the entry, so nothing writes `feed_excerpt_only` or
`title_only`, and the re-collection of 2026-10-02 left no row using them.

Revision ID: 20261003_0017
Revises: 20261001_0016
Create Date: 2026-10-03
"""

from collections.abc import Sequence

from alembic import op


revision: str = "20261003_0017"
down_revision: str | None = "20261001_0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("ck_documents_extraction_status", "documents", type_="check")
    op.create_check_constraint(
        "ck_documents_extraction_status",
        "documents",
        "extraction_status IN ('full_article', 'source_entry')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_documents_extraction_status", "documents", type_="check")
    op.create_check_constraint(
        "ck_documents_extraction_status",
        "documents",
        "extraction_status IN ('full_article', 'source_entry', 'feed_excerpt_only', 'title_only')",
    )

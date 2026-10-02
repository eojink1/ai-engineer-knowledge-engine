"""Skip unpublishable articles instead of storing them as quarantined.

Ingestion no longer stores articles that are too short or whose model calls failed; it
skips them and the next run retries. Every stored article is therefore published, so the
publication status column goes, and the run counter is renamed to what it now counts.

Revision ID: 20261001_0016
Revises: 20260926_0015
Create Date: 2026-10-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "20261001_0016"
down_revision: str | None = "20260926_0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Quarantined rows were never visible or searchable.
    op.execute("DELETE FROM documents WHERE ingestion_status = 'quarantined'")
    op.drop_index("documents_feed_scope_idx", table_name="documents")
    op.drop_constraint("ck_documents_ingestion_status", "documents", type_="check")
    op.drop_column("documents", "ingestion_status")
    op.create_index(
        "documents_feed_scope_idx",
        "documents",
        ["relevance_tier", "source_name", sa.text("published_at DESC")],
    )
    op.alter_column(
        "collection_source_runs", "updates_quarantined", new_column_name="updates_skipped"
    )


def downgrade() -> None:
    op.alter_column(
        "collection_source_runs", "updates_skipped", new_column_name="updates_quarantined"
    )
    op.drop_index("documents_feed_scope_idx", table_name="documents")
    op.add_column(
        "documents",
        sa.Column("ingestion_status", sa.String(32), nullable=False, server_default="published"),
    )
    op.create_check_constraint(
        "ck_documents_ingestion_status",
        "documents",
        "ingestion_status IN ('published', 'quarantined')",
    )
    op.create_index(
        "documents_feed_scope_idx",
        "documents",
        ["ingestion_status", "relevance_tier", "source_name", sa.text("published_at DESC")],
    )

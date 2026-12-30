"""Store each chunk's full-text search vector, with title words weighted above body words.

Keyword search ranks chunks by `ts_rank_cd`, which needs the vector of every matching
chunk; computing it per query took ~550 ms, reading the stored column ~9 ms. Ingestion
fills it with `chunk_search_vector`; this backfills existing chunks the same way.

Revision ID: 20261003_0018
Revises: 20261003_0017
Create Date: 2026-10-03
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import TSVECTOR


revision: str = "20261003_0018"
down_revision: str | None = "20261003_0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("chunks", sa.Column("search_vector", TSVECTOR))
    op.execute(
        "UPDATE chunks SET search_vector = "
        "setweight(to_tsvector('english', documents.title), 'A') || "
        "setweight(to_tsvector('english', chunks.content), 'D') "
        "FROM documents WHERE documents.id = chunks.document_id"
    )
    op.alter_column("chunks", "search_vector", nullable=False)
    op.create_index("chunks_search_vector_idx", "chunks", ["search_vector"], postgresql_using="gin")
    op.drop_index("chunks_content_fts_idx", table_name="chunks")


def downgrade() -> None:
    op.execute(
        "CREATE INDEX chunks_content_fts_idx ON chunks USING gin (to_tsvector('english', content))"
    )
    op.drop_index("chunks_search_vector_idx", table_name="chunks")
    op.drop_column("chunks", "search_vector")

"""Make document titles searchable by keyword.

A generated column can only read its own row, so each chunk stores a copy
of its document's title and ``tsv`` covers both. Title and content words
count the same: on SciFact's training questions every heavier title weight
ranked worse.

Titles are copied from the stored documents. No document, chunk text or
embedding changes, so nothing has to be ingested again for keyword search.
Embeddings written before this revision do not include the title; they stay
comparable with newer ones, but semantic search uses the title only for
documents ingested afterwards. The cache epoch is bumped because the same
query can now return different results.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-28

"""

import sqlalchemy as sa

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def replace_tsv(expression: str) -> None:
    op.drop_column("chunks", "tsv")
    op.execute(
        f"ALTER TABLE chunks ADD COLUMN tsv tsvector GENERATED ALWAYS AS ({expression}) STORED"
    )
    op.create_index("ix_chunks_tsv", "chunks", ["tsv"], postgresql_using="gin")
    op.execute("UPDATE cache_epoch SET epoch = epoch + 1")


def upgrade() -> None:
    op.add_column("chunks", sa.Column("title", sa.Text(), nullable=True))
    op.execute(
        "UPDATE chunks SET title = documents.title "
        "FROM documents WHERE documents.id = chunks.document_id"
    )
    op.alter_column("chunks", "title", nullable=False)
    replace_tsv("to_tsvector('english', title || ' ' || content)")


def downgrade() -> None:
    replace_tsv("to_tsvector('english', content)")
    op.drop_column("chunks", "title")

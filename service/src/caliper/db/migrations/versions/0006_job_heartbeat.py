"""job heartbeat

Revision ID: 0006
Revises: 0005
Create Date: 2026-10-17 09:00:00

A worker running a job touches `heartbeat_at` every few seconds; a `running` job whose
heartbeat has gone quiet is taken to be orphaned by a dead worker and may be claimed
again (D165). Before this, a fixed lease from `started_at` let a long job run twice.
"""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "jobs", sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True), schema="app"
    )


def downgrade() -> None:
    op.drop_column("jobs", "heartbeat_at", schema="app")

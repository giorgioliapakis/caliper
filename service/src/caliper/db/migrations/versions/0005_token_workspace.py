"""api token workspace scope

Revision ID: 0005
Revises: 0004
Create Date: 2026-10-16 20:00:00

A token works in the one workspace it was issued for (D100). Existing tokens keep
a null workspace: people's still work wherever they have a role, agents' read
nothing until an admin issues a scoped one.
"""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("api_tokens", sa.Column("workspace_id", sa.String(), nullable=True), schema="app")
    op.create_index(
        op.f("ix_app_api_tokens_workspace_id"),
        "api_tokens",
        ["workspace_id"],
        unique=False,
        schema="app",
    )
    op.create_foreign_key(
        "api_tokens_workspace_id_fkey",
        "api_tokens",
        "workspaces",
        ["workspace_id"],
        ["id"],
        source_schema="app",
        referent_schema="app",
    )


def downgrade() -> None:
    op.drop_constraint(
        "api_tokens_workspace_id_fkey", "api_tokens", schema="app", type_="foreignkey"
    )
    op.drop_index(op.f("ix_app_api_tokens_workspace_id"), table_name="api_tokens", schema="app")
    op.drop_column("api_tokens", "workspace_id", schema="app")

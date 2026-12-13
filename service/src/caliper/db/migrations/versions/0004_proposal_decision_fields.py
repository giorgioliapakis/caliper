"""proposal decided_by and decision_note

Revision ID: 0004
Revises: 0003
Create Date: 2026-10-16 18:00:00

Proposals carry who decided them and the note given, instead of leaving the
note only in the audit log. Existing decisions are backfilled from approved_by
and the audit log (D60).
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


# approved_by held a bare user id, or "system:auto-approve". Any status counts: an
# approved proposal can later expire and keeps who approved it.
BACKFILL_DECIDED_BY = """
    update app.proposals
       set decided_by = case when approved_by like 'system:%' then approved_by
                             else 'user:' || approved_by end
     where approved_by is not null and decided_by is null
"""
# The latest approve or reject entry in the audit log holds the note.
BACKFILL_NOTE = """
    update app.proposals p
       set decision_note = a.reason
      from (
        select distinct on (target) target, reason
          from app.audit_log
         where action in ('proposal.approve', 'proposal.reject')
         order by target, ts desc, id desc
      ) a
     where a.target = p.id and p.decided_by is not null and p.decision_note is null
"""


def upgrade() -> None:
    op.add_column("proposals", sa.Column("decided_by", sa.String(), nullable=True), schema="app")
    op.add_column("proposals", sa.Column("decision_note", sa.Text(), nullable=True), schema="app")
    op.execute(BACKFILL_DECIDED_BY)
    op.execute(BACKFILL_NOTE)


def downgrade() -> None:
    op.drop_column("proposals", "decision_note", schema="app")
    op.drop_column("proposals", "decided_by", schema="app")

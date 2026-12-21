"""hypotheses: the hypothesis log of the research inbox (Phase 10)

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-21
"""

import sqlalchemy as sa
from alembic import op

from trading_system.persistence.types import UtcDateTime

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

TABLE = "hypotheses"
MESSAGE = "ledger is append-only"


def upgrade() -> None:
    op.create_table(
        TABLE,
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("commit", sa.Text(), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("reasons", sa.JSON(), nullable=False),
        sa.Column("spec_hash", sa.Text(), nullable=True),
        sa.Column("key", sa.Text(), nullable=True),
        sa.Column("family", sa.Text(), nullable=True),
        sa.Column("evidence_label", sa.Text(), nullable=True),
        sa.Column("mechanism", sa.Text(), nullable=True),
        sa.Column("market_state", sa.JSON(), nullable=True),
        sa.Column("sources", sa.JSON(), nullable=False),
        sa.Column("content_hash", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "status IN ('accepted', 'rejected', 'duplicate')", name="ck_hypotheses_status"
        ),
    )
    op.create_index("ix_hypotheses_commit", TABLE, ["commit"])
    op.create_index("ix_hypotheses_spec_hash", TABLE, ["spec_hash"])
    if op.get_bind().dialect.name == "postgresql":
        # ledger_append_only() was created by 0002
        op.execute(
            f"CREATE TRIGGER {TABLE}_append_only BEFORE UPDATE OR DELETE ON {TABLE} "
            "FOR EACH ROW EXECUTE FUNCTION ledger_append_only()"
        )
        op.execute(
            f"CREATE TRIGGER {TABLE}_no_truncate BEFORE TRUNCATE ON {TABLE} "
            "FOR EACH STATEMENT EXECUTE FUNCTION ledger_append_only()"
        )
        return
    for action in ("UPDATE", "DELETE"):
        op.execute(
            f"CREATE TRIGGER {TABLE}_no_{action.lower()} BEFORE {action} ON {TABLE} "
            f"BEGIN SELECT RAISE(ABORT, '{MESSAGE}'); END"
        )


def downgrade() -> None:
    op.drop_index("ix_hypotheses_spec_hash", table_name=TABLE)
    op.drop_index("ix_hypotheses_commit", table_name=TABLE)
    op.drop_table(TABLE)  # drops its triggers with it

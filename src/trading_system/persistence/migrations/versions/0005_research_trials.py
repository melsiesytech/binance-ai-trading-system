"""research_trials, holdout_accesses: trial registry and holdout access log (Phase 8)

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-12
"""

import sqlalchemy as sa
from alembic import op

from trading_system.persistence.types import UtcDateTime

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

TABLES = ("research_trials", "holdout_accesses")
MESSAGE = "ledger is append-only"


def upgrade() -> None:
    op.create_table(
        "research_trials",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("spec_hash", sa.Text(), nullable=False),
        sa.Column("strategy_key", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("config_hash", sa.Text(), nullable=False),
        sa.Column("family", sa.Text(), nullable=False),
        sa.Column("data_from", UtcDateTime(), nullable=False),
        sa.Column("data_to", UtcDateTime(), nullable=False),
        sa.Column("engine", sa.String(length=32), nullable=False),
        sa.Column("selecting", sa.Boolean(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("daily_r_path", sa.Text(), nullable=True),
        sa.Column("daily_r_sha256", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "engine IN ('freqtrade', 'screener', 'imported')", name="ck_research_trials_engine"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_research_trials_spec_hash", "research_trials", ["spec_hash"])
    op.create_index("ix_research_trials_family", "research_trials", ["family"])
    op.create_table(
        "holdout_accesses",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("spec_hash", sa.Text(), nullable=False),
        sa.Column("window_start", UtcDateTime(), nullable=False),
        sa.Column("window_end", UtcDateTime(), nullable=False),
        sa.Column("granted", sa.Boolean(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_holdout_accesses_spec_hash", "holdout_accesses", ["spec_hash"])
    op.create_index("ix_holdout_accesses_window_start", "holdout_accesses", ["window_start"])
    for table in TABLES:
        _append_only(table)


def _append_only(table: str) -> None:
    if op.get_bind().dialect.name == "postgresql":
        # ledger_append_only() was created by 0002
        op.execute(
            f"CREATE TRIGGER {table}_append_only BEFORE UPDATE OR DELETE ON {table} "
            "FOR EACH ROW EXECUTE FUNCTION ledger_append_only()"
        )
        op.execute(
            f"CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON {table} "
            "FOR EACH STATEMENT EXECUTE FUNCTION ledger_append_only()"
        )
        return
    for action in ("UPDATE", "DELETE"):
        op.execute(
            f"CREATE TRIGGER {table}_no_{action.lower()} BEFORE {action} ON {table} "
            f"BEGIN SELECT RAISE(ABORT, '{MESSAGE}'); END"
        )


def downgrade() -> None:
    op.drop_index("ix_holdout_accesses_window_start", table_name="holdout_accesses")
    op.drop_index("ix_holdout_accesses_spec_hash", table_name="holdout_accesses")
    op.drop_table("holdout_accesses")  # drops its triggers with it
    op.drop_index("ix_research_trials_family", table_name="research_trials")
    op.drop_index("ix_research_trials_spec_hash", table_name="research_trials")
    op.drop_table("research_trials")

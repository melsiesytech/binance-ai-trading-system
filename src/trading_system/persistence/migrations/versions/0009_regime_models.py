"""regime volatility; model_artefacts, model_adoptions and model_transitions (Phase 12)

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-22

The volatility column is added with plain ``ALTER TABLE`` and its check inline, which both
databases support: SQLite needs no table rebuild, so the append-only triggers stay.
"""

import sqlalchemy as sa
from alembic import op

from trading_system.persistence.types import UtcDateTime

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None

MESSAGE = "ledger is append-only"
REGIMES = "regime_classifications"
TABLES = ("model_artefacts", "model_adoptions", "model_transitions")
REGIME_LABELS = (
    "TREND_UP",
    "TREND_DOWN",
    "RANGE",
    "HIGH_VOLATILITY",
    "LOW_VOLATILITY",
    "BREAKOUT",
    "STRESS",
    "LOW_LIQUIDITY",
    "UNCERTAIN",
)
MODEL_STATUSES = ("RESEARCH", "CANDIDATE", "VALIDATED", "ACTIVE", "RETIRED")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(f'{v!r}' for v in values)})"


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


def upgrade() -> None:
    op.execute(
        f"ALTER TABLE {REGIMES} ADD COLUMN volatility VARCHAR(32) "
        f"CONSTRAINT ck_{REGIMES}_volatility CHECK ({_in('volatility', REGIME_LABELS)})"
    )
    op.create_table(
        "model_artefacts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("model_version_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("use", sa.String(32), nullable=False),
        sa.Column("rung", sa.String(32), nullable=False),
        sa.Column("strategy_key", sa.Text(), nullable=False),
        sa.Column("spec_hash", sa.Text(), nullable=False),
        sa.Column("features", sa.JSON(), nullable=False),
        sa.Column("artefact_name", sa.Text(), nullable=False),
        sa.Column("artefact_sha256", sa.Text(), nullable=False),
        sa.Column("data_from", UtcDateTime(), nullable=False),
        sa.Column("data_to", UtcDateTime(), nullable=False),
        sa.Column("embargo_hours", sa.Integer(), nullable=False),
        sa.Column("hyperparameters", sa.JSON(), nullable=False),
        sa.Column("engine_version", sa.Text(), nullable=False),
        sa.Column("sample", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_model_artefacts_model_version_id",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(_in("use", ("trade_filter",)), name="ck_model_artefacts_use"),
        sa.CheckConstraint(_in("rung", ("linear", "gbt")), name="ck_model_artefacts_rung"),
    )
    op.create_index("ix_model_artefacts_spec_hash_use", "model_artefacts", ["spec_hash", "use"])
    op.create_table(
        "model_adoptions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("ladder_id", sa.Uuid(), nullable=False),
        sa.Column("strategy_key", sa.Text(), nullable=False),
        sa.Column("spec_hash", sa.Text(), nullable=False),
        sa.Column("use", sa.String(32), nullable=False),
        sa.Column("data_from", UtcDateTime(), nullable=False),
        sa.Column("data_to", UtcDateTime(), nullable=False),
        sa.Column("embargo_hours", sa.Integer(), nullable=False),
        sa.Column("folds", sa.JSON(), nullable=False),
        sa.Column("trades_sha256", sa.Text(), nullable=False),
        sa.Column("model_version_ids", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(_in("use", ("trade_filter",)), name="ck_model_adoptions_use"),
    )
    op.create_index(
        "ix_model_adoptions_spec_hash_use_data_to",
        "model_adoptions",
        ["spec_hash", "use", "data_to"],
    )
    op.create_table(
        "model_transitions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("model_version_id", sa.Uuid(), nullable=False),
        sa.Column("strategy_key", sa.Text(), nullable=False),
        sa.Column("spec_hash", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("from_status", sa.String(32), nullable=False),
        sa.Column("to_status", sa.String(32), nullable=False),
        sa.Column("trigger", sa.String(32), nullable=False),
        sa.Column("rule", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("rules_sha256", sa.Text(), nullable=True),
        sa.Column("rules_signed", sa.Boolean(), nullable=False),
        sa.Column("evidence", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_model_transitions_model_version_id",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            _in("from_status", MODEL_STATUSES), name="ck_model_transitions_from_status"
        ),
        sa.CheckConstraint(_in("to_status", MODEL_STATUSES), name="ck_model_transitions_to_status"),
        sa.CheckConstraint(_in("trigger", ("rules", "owner")), name="ck_model_transitions_trigger"),
    )
    op.create_index(
        "ix_model_transitions_strategy_key_recorded_at",
        "model_transitions",
        ["strategy_key", "recorded_at"],
    )
    op.create_index(
        "ix_model_transitions_model_version_id_recorded_at",
        "model_transitions",
        ["model_version_id", "recorded_at"],
    )
    for table in TABLES:
        _append_only(table)


def downgrade() -> None:
    held = [
        table
        for table in TABLES
        if op.get_bind().execute(sa.text(f"SELECT 1 FROM {table} LIMIT 1")).first()  # noqa: S608
    ]
    if held:
        raise RuntimeError(
            f"cannot downgrade below 0009: {', '.join(held)} would be dropped with rows in it, "
            "and ledger rows are never changed or removed"
        )
    labelled = f"SELECT 1 FROM {REGIMES} WHERE volatility IS NOT NULL LIMIT 1"  # noqa: S608
    if op.get_bind().execute(sa.text(labelled)).first():
        raise RuntimeError(
            f"cannot downgrade below 0009: {REGIMES} holds rows with a volatility, "
            "and ledger rows are never changed or removed"
        )
    for table in reversed(TABLES):
        op.drop_table(table)  # drops its indexes and triggers with it
    op.execute(f"ALTER TABLE {REGIMES} DROP COLUMN volatility")  # its check goes with it

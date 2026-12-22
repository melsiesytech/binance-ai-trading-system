"""governance: new strategy statuses, strategy_transitions and governance_evidence (Phase 11)

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-22

The status check of strategy_definitions is replaced. SQLite cannot alter a constraint, so
the table is rebuilt there, with its rows and its append-only triggers.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import sqlalchemy as sa
from alembic import op

from trading_system.persistence.types import UtcDateTime

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None

MESSAGE = "ledger is append-only"
DEFINITIONS = "strategy_definitions"
STATUS_CHECK = "ck_strategy_definitions_status"
OLD_STATUSES = ("DRAFT", "BACKTESTED", "VALIDATED", "SUSPENDED", "RETIRED")
NEW_STATUSES = ("SCREENED", "CONFIRMED", "PAPER")
ALL_STATUSES = ("DRAFT", "BACKTESTED", "VALIDATED", *NEW_STATUSES, "SUSPENDED", "RETIRED")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(f'{v!r}' for v in values)})"


def _definitions(statuses: tuple[str, ...]) -> sa.Table:
    """strategy_definitions as 0002 made it, with the given statuses."""
    metadata = sa.MetaData()
    sa.Table("config_versions", metadata, sa.Column("id", sa.Uuid(), primary_key=True))
    return sa.Table(
        DEFINITIONS,
        metadata,
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("strategy_key", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("category", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("supported_regimes", sa.JSON(), nullable=False),
        sa.Column("timeframes", sa.JSON(), nullable=False),
        sa.Column("parameters", sa.JSON(), nullable=False),
        sa.Column("code_hash", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("config_version_id", sa.Uuid(), nullable=False),
        sa.CheckConstraint(_in("status", statuses), name=STATUS_CHECK),
        sa.ForeignKeyConstraint(
            ["config_version_id"],
            ["config_versions.id"],
            name="fk_strategy_definitions_config_version_id",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.Index("ix_strategy_definitions_strategy_key_recorded_at", "strategy_key", "recorded_at"),
    )


@contextmanager
def _sqlite_foreign_keys_off() -> Iterator[None]:
    """Other tables reference strategy_definitions, so SQLite refuses to drop it while
    foreign keys are enforced. The pragma is ignored inside a transaction, hence the
    autocommit blocks. The references are checked again afterwards."""
    with op.get_context().autocommit_block():
        op.execute("PRAGMA foreign_keys=OFF")
    try:
        yield
        broken = op.get_bind().execute(sa.text("PRAGMA foreign_key_check")).first()
        if broken is not None:
            raise RuntimeError(f"rebuilding {DEFINITIONS} broke a reference: {tuple(broken)}")
    finally:
        with op.get_context().autocommit_block():
            op.execute("PRAGMA foreign_keys=ON")


def _set_statuses(old: tuple[str, ...], new: tuple[str, ...]) -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.drop_constraint(STATUS_CHECK, DEFINITIONS, type_="check")
        op.create_check_constraint(STATUS_CHECK, DEFINITIONS, _in("status", new))
        return
    with _sqlite_foreign_keys_off():
        # copy_from: the new shape is spelled out instead of reflected
        with op.batch_alter_table(DEFINITIONS, recreate="always", copy_from=_definitions(new)):
            pass
        for action in ("UPDATE", "DELETE"):  # dropped with the old table; as 0002
            op.execute(
                f"CREATE TRIGGER {DEFINITIONS}_no_{action.lower()} BEFORE {action} "
                f"ON {DEFINITIONS} BEGIN SELECT RAISE(ABORT, '{MESSAGE}'); END"
            )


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
    _set_statuses(OLD_STATUSES, ALL_STATUSES)
    op.create_table(
        "strategy_transitions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("strategy_key", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("spec_hash", sa.Text(), nullable=False),
        sa.Column("definition_id", sa.Uuid(), nullable=False),
        sa.Column("previous_definition_id", sa.Uuid(), nullable=False),
        sa.Column("from_status", sa.String(32), nullable=False),
        sa.Column("to_status", sa.String(32), nullable=False),
        sa.Column("trigger", sa.String(32), nullable=False),
        sa.Column("rule", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("rules_sha256", sa.Text(), nullable=True),
        sa.Column("rules_signed", sa.Boolean(), nullable=False),
        sa.Column("gate_thresholds_sha256", sa.Text(), nullable=True),
        sa.Column("evidence", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["definition_id"],
            ["strategy_definitions.id"],
            name="fk_strategy_transitions_definition_id",
        ),
        sa.ForeignKeyConstraint(
            ["previous_definition_id"],
            ["strategy_definitions.id"],
            name="fk_strategy_transitions_previous_definition_id",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            _in("from_status", ALL_STATUSES), name="ck_strategy_transitions_from_status"
        ),
        sa.CheckConstraint(
            _in("to_status", ALL_STATUSES), name="ck_strategy_transitions_to_status"
        ),
        sa.CheckConstraint(
            _in("trigger", ("rules", "owner")), name="ck_strategy_transitions_trigger"
        ),
    )
    op.create_index(
        "ix_strategy_transitions_strategy_key_recorded_at",
        "strategy_transitions",
        ["strategy_key", "recorded_at"],
    )
    op.create_index("ix_strategy_transitions_spec_hash", "strategy_transitions", ["spec_hash"])
    op.create_table(
        "governance_evidence",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("spec_hash", sa.Text(), nullable=False),
        sa.Column("strategy_key", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("data_from", UtcDateTime(), nullable=False),
        sa.Column("data_to", UtcDateTime(), nullable=False),
        sa.Column("costs", sa.JSON(), nullable=False),
        sa.Column("pairs", sa.JSON(), nullable=False),
        sa.Column("trades", sa.JSON(), nullable=False),
        sa.Column("trades_sha256", sa.Text(), nullable=False),
        sa.Column("engine_version", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            _in("kind", ("one_slot_reference", "forward_test")),
            name="ck_governance_evidence_kind",
        ),
    )
    op.create_index(
        "ix_governance_evidence_spec_hash_kind_recorded_at",
        "governance_evidence",
        ["spec_hash", "kind", "recorded_at"],
    )
    _append_only("strategy_transitions")
    _append_only("governance_evidence")


def downgrade() -> None:
    held = [
        table
        for table in ("strategy_transitions", "governance_evidence")
        if op.get_bind().execute(sa.text(f"SELECT 1 FROM {table} LIMIT 1")).first()  # noqa: S608
    ]
    if held:
        raise RuntimeError(
            f"cannot downgrade below 0008: {', '.join(held)} would be dropped with rows in it, "
            "and ledger rows are never changed or removed"
        )
    used = [
        row[0]
        for row in op.get_bind().execute(
            sa.text(
                f"SELECT DISTINCT status FROM {DEFINITIONS} "  # noqa: S608 - constants
                f"WHERE {_in('status', NEW_STATUSES)} ORDER BY status"
            )
        )
    ]
    if used:
        raise RuntimeError(
            f"cannot downgrade below 0008: {DEFINITIONS} holds rows with status "
            f"{', '.join(used)}, and ledger rows are never changed or removed"
        )
    op.drop_table("governance_evidence")  # drops its indexes and triggers with it
    op.drop_table("strategy_transitions")
    _set_statuses(ALL_STATUSES, OLD_STATUSES)

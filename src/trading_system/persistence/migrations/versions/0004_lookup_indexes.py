"""lookup indexes: every per-candle and per-decision ledger lookup uses an index

Without them a research backtest re-scanned growing tables on every candle (latest
portfolio snapshot, risk decisions by proposal, orders by proposal, positions by entry
order, system events by kind), so its run time grew with the square of its length.
Indexes only: no table, column, trigger or row changes.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-12
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

INDEXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("orders", ("proposal_id", "recorded_at")),
    ("positions", ("entry_order_id", "recorded_at")),
    ("positions", ("recorded_at", "id")),
    ("portfolio_snapshots", ("recorded_at", "id")),
    ("risk_decisions", ("proposal_id", "recorded_at")),
    ("risk_decisions", ("recorded_at", "id")),
    ("system_events", ("kind", "occurred_at")),
)


def _name(table: str, cols: tuple[str, ...]) -> str:
    return f"ix_{table}_{'_'.join(cols)}"


def upgrade() -> None:
    for table, cols in INDEXES:
        op.create_index(_name(table, cols), table, list(cols), unique=False)


def downgrade() -> None:
    for table, cols in reversed(INDEXES):
        op.drop_index(_name(table, cols), table_name=table)

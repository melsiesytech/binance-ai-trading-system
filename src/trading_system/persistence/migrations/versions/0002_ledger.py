"""ledger: append-only records for the decision chain (docs/ARCHITECTURE.md)

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11

Every ledger table, including system_events, refuses UPDATE and DELETE (and TRUNCATE on
PostgreSQL) through database triggers. A change of state is a new row.
"""

import sqlalchemy as sa
from alembic import op

from trading_system.persistence.types import ExactDecimal, UtcDateTime

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "config_versions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("config_hash", sa.Text(), nullable=False),
        sa.Column("content", sa.JSON(), nullable=False),
        sa.CheckConstraint(
            "kind IN ('risk', 'strategy', 'freqtrade')", name="ck_config_versions_kind"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("kind", "config_hash", name="uq_config_versions_kind_config_hash"),
    )
    op.create_table(
        "market_observations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("pair", sa.Text(), nullable=False),
        sa.Column("timeframe", sa.Text(), nullable=False),
        sa.Column("candle_open_time", UtcDateTime(), nullable=False),
        sa.Column("quality", sa.String(length=32), nullable=False),
        sa.Column("detail", sa.Text(), nullable=False),
        sa.Column("last_price", ExactDecimal(), nullable=True),
        sa.Column("spread_bps", ExactDecimal(), nullable=True),
        sa.Column("quote_volume_24h", ExactDecimal(), nullable=True),
        sa.CheckConstraint(
            "quality IN ('OK', 'STALE', 'MISSING', 'INACTIVE', 'UNAVAILABLE')",
            name="ck_market_observations_quality",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_market_observations_pair_timeframe_candle_open_time",
        "market_observations",
        ["pair", "timeframe", "candle_open_time"],
        unique=False,
    )
    op.create_table(
        "model_versions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("code_hash", sa.Text(), nullable=False),
        sa.Column("trained_until", UtcDateTime(), nullable=True),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.CheckConstraint("kind IN ('ruleset', 'ml')", name="ck_model_versions_kind"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name", "version", name="uq_model_versions_name_version"),
    )
    op.create_table(
        "portfolio_snapshots",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("as_of", UtcDateTime(), nullable=False),
        sa.Column("cash", ExactDecimal(), nullable=False),
        sa.Column("positions_value", ExactDecimal(), nullable=False),
        sa.Column("equity", ExactDecimal(), nullable=False),
        sa.Column("available_cash", ExactDecimal(), nullable=False),
        sa.Column("realised_pnl", ExactDecimal(), nullable=False),
        sa.Column("unrealised_pnl", ExactDecimal(), nullable=False),
        sa.Column("fees_paid", ExactDecimal(), nullable=False),
        sa.Column("peak_equity", ExactDecimal(), nullable=False),
        sa.Column("day_start_equity", ExactDecimal(), nullable=False),
        sa.Column("week_start_equity", ExactDecimal(), nullable=False),
        sa.Column("open_positions", sa.Integer(), nullable=False),
        sa.Column("state_consistent", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_portfolio_snapshots_as_of", "portfolio_snapshots", ["as_of"], unique=False)
    op.create_table(
        "feature_snapshots",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("observation_id", sa.Uuid(), nullable=False),
        sa.Column("pair", sa.Text(), nullable=False),
        sa.Column("timeframe", sa.Text(), nullable=False),
        sa.Column("as_of", UtcDateTime(), nullable=False),
        sa.Column("features", sa.JSON(), nullable=False),
        sa.Column("feature_set_version", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["observation_id"],
            ["market_observations.id"],
            name="fk_feature_snapshots_observation_id",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "strategy_definitions",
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
        sa.CheckConstraint(
            "status IN ('DRAFT', 'BACKTESTED', 'VALIDATED', 'SUSPENDED', 'RETIRED')",
            name="ck_strategy_definitions_status",
        ),
        sa.ForeignKeyConstraint(
            ["config_version_id"],
            ["config_versions.id"],
            name="fk_strategy_definitions_config_version_id",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_strategy_definitions_strategy_key_recorded_at",
        "strategy_definitions",
        ["strategy_key", "recorded_at"],
        unique=False,
    )
    op.create_table(
        "performance_records",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("strategy_definition_id", sa.Uuid(), nullable=False),
        sa.Column("period_start", UtcDateTime(), nullable=False),
        sa.Column("period_end", UtcDateTime(), nullable=False),
        sa.Column("trades", sa.Integer(), nullable=False),
        sa.Column("net_pnl", ExactDecimal(), nullable=False),
        sa.Column("fees", ExactDecimal(), nullable=False),
        sa.Column("max_drawdown", ExactDecimal(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["strategy_definition_id"],
            ["strategy_definitions.id"],
            name="fk_performance_records_strategy_definition_id",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "regime_classifications",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("feature_snapshot_id", sa.Uuid(), nullable=False),
        sa.Column("model_version_id", sa.Uuid(), nullable=False),
        sa.Column("label", sa.String(length=32), nullable=False),
        sa.Column("confidence", ExactDecimal(), nullable=False),
        sa.Column("supporting", sa.JSON(), nullable=False),
        sa.Column("valid_until", UtcDateTime(), nullable=False),
        sa.CheckConstraint(
            "label IN ('TREND_UP', 'TREND_DOWN', 'RANGE', 'HIGH_VOLATILITY', 'LOW_VOLATILITY', 'BREAKOUT', 'STRESS', 'LOW_LIQUIDITY', 'UNCERTAIN')",  # noqa: E501
            name="ck_regime_classifications_label",
        ),
        sa.ForeignKeyConstraint(
            ["feature_snapshot_id"],
            ["feature_snapshots.id"],
            name="fk_regime_classifications_feature_snapshot_id",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_regime_classifications_model_version_id",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "strategy_evaluations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("strategy_definition_id", sa.Uuid(), nullable=False),
        sa.Column("regime_id", sa.Uuid(), nullable=False),
        sa.Column("pair", sa.Text(), nullable=False),
        sa.Column("eligible", sa.Boolean(), nullable=False),
        sa.Column("score", ExactDecimal(), nullable=False),
        sa.Column("reasons", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["regime_id"], ["regime_classifications.id"], name="fk_strategy_evaluations_regime_id"
        ),
        sa.ForeignKeyConstraint(
            ["strategy_definition_id"],
            ["strategy_definitions.id"],
            name="fk_strategy_evaluations_strategy_definition_id",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "opportunities",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("evaluation_id", sa.Uuid(), nullable=False),
        sa.Column("pair", sa.Text(), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("expected_edge_bps", ExactDecimal(), nullable=False),
        sa.Column("reasons", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["evaluation_id"], ["strategy_evaluations.id"], name="fk_opportunities_evaluation_id"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "trade_proposals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("opportunity_id", sa.Uuid(), nullable=False),
        sa.Column("strategy_definition_id", sa.Uuid(), nullable=False),
        sa.Column("pair", sa.Text(), nullable=False),
        sa.Column("timeframe", sa.Text(), nullable=False),
        sa.Column("side", sa.String(length=32), nullable=False),
        sa.Column("candle_open_time", UtcDateTime(), nullable=False),
        sa.Column("entry_price", ExactDecimal(), nullable=False),
        sa.Column("stop_price", ExactDecimal(), nullable=False),
        sa.Column("proposed_notional", ExactDecimal(), nullable=False),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.CheckConstraint("side IN ('BUY')", name="ck_trade_proposals_side"),
        sa.ForeignKeyConstraint(
            ["opportunity_id"], ["opportunities.id"], name="fk_trade_proposals_opportunity_id"
        ),
        sa.ForeignKeyConstraint(
            ["strategy_definition_id"],
            ["strategy_definitions.id"],
            name="fk_trade_proposals_strategy_definition_id",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("idempotency_key", name="uq_trade_proposals_idempotency_key"),
    )
    op.create_table(
        "orders",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("proposal_id", sa.Uuid(), nullable=True),
        sa.Column("freqtrade_trade_id", sa.Integer(), nullable=False),
        sa.Column("freqtrade_order_id", sa.Text(), nullable=False),
        sa.Column("pair", sa.Text(), nullable=False),
        sa.Column("side", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("price", ExactDecimal(), nullable=False),
        sa.Column("amount", ExactDecimal(), nullable=False),
        sa.Column("filled", ExactDecimal(), nullable=False),
        sa.CheckConstraint("side IN ('BUY', 'SELL')", name="ck_orders_side"),
        sa.CheckConstraint(
            "status IN ('OPEN', 'PARTIALLY_FILLED', 'FILLED', 'CANCELLED', 'REJECTED')",
            name="ck_orders_status",
        ),
        sa.ForeignKeyConstraint(
            ["proposal_id"], ["trade_proposals.id"], name="fk_orders_proposal_id"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_orders_freqtrade_order_id_recorded_at",
        "orders",
        ["freqtrade_order_id", "recorded_at"],
        unique=False,
    )
    op.create_table(
        "risk_decisions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("proposal_id", sa.Uuid(), nullable=False),
        sa.Column("config_version_id", sa.Uuid(), nullable=False),
        sa.Column("engine_version", sa.Text(), nullable=False),
        sa.Column("outcome", sa.String(length=32), nullable=False),
        sa.Column("checks", sa.JSON(), nullable=False),
        sa.Column("approved_notional", ExactDecimal(), nullable=True),
        sa.Column("inputs", sa.JSON(), nullable=False),
        sa.CheckConstraint(
            "outcome IN ('APPROVED', 'REJECTED', 'DEFERRED', 'REQUIRES_REVIEW')",
            name="ck_risk_decisions_outcome",
        ),
        sa.ForeignKeyConstraint(
            ["config_version_id"],
            ["config_versions.id"],
            name="fk_risk_decisions_config_version_id",
        ),
        sa.ForeignKeyConstraint(
            ["proposal_id"], ["trade_proposals.id"], name="fk_risk_decisions_proposal_id"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "fills",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("order_id", sa.Uuid(), nullable=False),
        sa.Column("price", ExactDecimal(), nullable=False),
        sa.Column("amount", ExactDecimal(), nullable=False),
        sa.Column("fee", ExactDecimal(), nullable=False),
        sa.Column("fee_currency", sa.Text(), nullable=False),
        sa.Column("filled_at", UtcDateTime(), nullable=False),
        sa.ForeignKeyConstraint(["order_id"], ["orders.id"], name="fk_fills_order_id"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "positions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
        sa.Column("freqtrade_trade_id", sa.Integer(), nullable=False),
        sa.Column("pair", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("entry_order_id", sa.Uuid(), nullable=False),
        sa.Column("amount", ExactDecimal(), nullable=False),
        sa.Column("avg_entry_price", ExactDecimal(), nullable=False),
        sa.Column("stop_price", ExactDecimal(), nullable=False),
        sa.Column("exit_price", ExactDecimal(), nullable=True),
        sa.Column("realised_pnl", ExactDecimal(), nullable=True),
        sa.CheckConstraint("status IN ('OPEN', 'CLOSED')", name="ck_positions_status"),
        sa.ForeignKeyConstraint(
            ["entry_order_id"], ["orders.id"], name="fk_positions_entry_order_id"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_positions_freqtrade_trade_id_recorded_at",
        "positions",
        ["freqtrade_trade_id", "recorded_at"],
        unique=False,
    )
    _append_only_triggers()


LEDGER_TABLES = (
    "config_versions",
    "model_versions",
    "market_observations",
    "feature_snapshots",
    "regime_classifications",
    "strategy_definitions",
    "strategy_evaluations",
    "opportunities",
    "trade_proposals",
    "risk_decisions",
    "portfolio_snapshots",
    "orders",
    "fills",
    "positions",
    "performance_records",
    "system_events",
)
MESSAGE = "ledger is append-only"


def _append_only_triggers() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            "CREATE FUNCTION ledger_append_only() RETURNS trigger LANGUAGE plpgsql AS "
            f"$$ BEGIN RAISE EXCEPTION '{MESSAGE}: % on %', TG_OP, TG_TABLE_NAME; END $$"
        )
        for t in LEDGER_TABLES:
            op.execute(
                f"CREATE TRIGGER {t}_append_only BEFORE UPDATE OR DELETE ON {t} "
                "FOR EACH ROW EXECUTE FUNCTION ledger_append_only()"
            )
            op.execute(
                f"CREATE TRIGGER {t}_no_truncate BEFORE TRUNCATE ON {t} "
                "FOR EACH STATEMENT EXECUTE FUNCTION ledger_append_only()"
            )
        return
    for t in LEDGER_TABLES:
        for action in ("UPDATE", "DELETE"):
            op.execute(
                f"CREATE TRIGGER {t}_no_{action.lower()} BEFORE {action} ON {t} "
                f"BEGIN SELECT RAISE(ABORT, '{MESSAGE}'); END"
            )


def _drop_system_events_triggers() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP TRIGGER system_events_append_only ON system_events")
        op.execute("DROP TRIGGER system_events_no_truncate ON system_events")
        return
    op.execute("DROP TRIGGER system_events_no_update")
    op.execute("DROP TRIGGER system_events_no_delete")


def downgrade() -> None:
    _drop_system_events_triggers()
    op.drop_index("ix_positions_freqtrade_trade_id_recorded_at", table_name="positions")
    op.drop_table("positions")
    op.drop_table("fills")
    op.drop_table("risk_decisions")
    op.drop_index("ix_orders_freqtrade_order_id_recorded_at", table_name="orders")
    op.drop_table("orders")
    op.drop_table("trade_proposals")
    op.drop_table("opportunities")
    op.drop_table("strategy_evaluations")
    op.drop_table("regime_classifications")
    op.drop_table("performance_records")
    op.drop_index(
        "ix_strategy_definitions_strategy_key_recorded_at", table_name="strategy_definitions"
    )
    op.drop_table("strategy_definitions")
    op.drop_table("feature_snapshots")
    op.drop_index("ix_portfolio_snapshots_as_of", table_name="portfolio_snapshots")
    op.drop_table("portfolio_snapshots")
    op.drop_table("model_versions")
    op.drop_index(
        "ix_market_observations_pair_timeframe_candle_open_time", table_name="market_observations"
    )
    op.drop_table("market_observations")
    op.drop_table("config_versions")
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP FUNCTION ledger_append_only()")

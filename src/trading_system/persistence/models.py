"""ORM metadata for the ledger. Tables are derived from the domain records, so a field
added to a record without a migration makes the schema test fail.

``system_events`` predates the ledger (migration 0001) and keeps its own definition.
"""

from __future__ import annotations

import types
import typing
import uuid
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    ForeignKey,
    Index,
    Integer,
    String,
    Table,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from trading_system.domain.decisions import Opportunity, RiskDecision, TradeProposal
from trading_system.domain.events import SystemEvent as SystemEventRecord
from trading_system.domain.execution import Fill, Order, Position
from trading_system.domain.fundamentals import FundamentalAssessment
from trading_system.domain.governance import GovernanceEvidence, StrategyTransition
from trading_system.domain.intelligence import (
    FeatureSnapshot,
    RegimeClassification,
    StrategyDefinition,
    StrategyEvaluation,
)
from trading_system.domain.market import MarketObservation
from trading_system.domain.models import ModelAdoption, ModelArtefact, ModelTransition
from trading_system.domain.portfolio import PerformanceRecord, PortfolioSnapshot
from trading_system.domain.research import (
    HoldoutAccess,
    HypothesisRecord,
    ParityCheck,
    ResearchTrial,
)
from trading_system.domain.types import Record
from trading_system.domain.versions import ConfigVersion, ModelVersion
from trading_system.persistence.types import ExactDecimal, UtcDateTime


class Base(DeclarativeBase):
    pass


class SystemEvent(Base):
    __tablename__ = "system_events"
    __table_args__ = (Index("ix_system_events_kind_occurred_at", "kind", "occurred_at"),)  # 0004

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    occurred_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False)
    kind: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)


# table name -> (record type, {foreign-key field: target table})
LEDGER_RECORDS: dict[str, tuple[type[Record], dict[str, str]]] = {
    "config_versions": (ConfigVersion, {}),
    "model_versions": (ModelVersion, {}),
    "market_observations": (MarketObservation, {}),
    "feature_snapshots": (FeatureSnapshot, {"observation_id": "market_observations"}),
    "regime_classifications": (
        RegimeClassification,
        {"feature_snapshot_id": "feature_snapshots", "model_version_id": "model_versions"},
    ),
    "strategy_definitions": (StrategyDefinition, {"config_version_id": "config_versions"}),
    "strategy_evaluations": (
        StrategyEvaluation,
        {"strategy_definition_id": "strategy_definitions", "regime_id": "regime_classifications"},
    ),
    "opportunities": (Opportunity, {"evaluation_id": "strategy_evaluations"}),
    "trade_proposals": (
        TradeProposal,
        {"opportunity_id": "opportunities", "strategy_definition_id": "strategy_definitions"},
    ),
    "risk_decisions": (
        RiskDecision,
        {"proposal_id": "trade_proposals", "config_version_id": "config_versions"},
    ),
    "portfolio_snapshots": (PortfolioSnapshot, {}),
    "orders": (Order, {"proposal_id": "trade_proposals"}),
    "fills": (Fill, {"order_id": "orders"}),
    "positions": (Position, {"entry_order_id": "orders"}),
    "performance_records": (PerformanceRecord, {"strategy_definition_id": "strategy_definitions"}),
    "fundamental_assessments": (FundamentalAssessment, {}),
    "research_trials": (ResearchTrial, {}),
    "holdout_accesses": (HoldoutAccess, {}),
    "parity_checks": (ParityCheck, {}),
    "hypotheses": (HypothesisRecord, {}),
    "strategy_transitions": (
        StrategyTransition,
        {
            "definition_id": "strategy_definitions",
            "previous_definition_id": "strategy_definitions",
        },
    ),
    "governance_evidence": (GovernanceEvidence, {}),
    "model_artefacts": (ModelArtefact, {"model_version_id": "model_versions"}),
    "model_adoptions": (ModelAdoption, {}),
    "model_transitions": (ModelTransition, {"model_version_id": "model_versions"}),
}
LEDGER_TABLES: tuple[str, ...] = (*LEDGER_RECORDS, "system_events")
TABLE_FOR: dict[type[Record], str] = {rec: name for name, (rec, _) in LEDGER_RECORDS.items()}
TABLE_FOR[SystemEventRecord] = "system_events"

UNIQUE: dict[str, list[tuple[str, ...]]] = {
    "trade_proposals": [("idempotency_key",)],
    "config_versions": [("kind", "config_hash")],
    "model_versions": [("name", "version")],
}
INDEXES: dict[str, list[tuple[str, ...]]] = {
    "market_observations": [("pair", "timeframe", "candle_open_time")],
    "strategy_definitions": [("strategy_key", "recorded_at")],
    # 0004: every per-candle or per-decision lookup (Ledger.latest / recorded_since /
    # latest_event) has an index, so a backtest's cost no longer grows with ledger size.
    "orders": [("freqtrade_order_id", "recorded_at"), ("proposal_id", "recorded_at")],
    "positions": [
        ("freqtrade_trade_id", "recorded_at"),
        ("entry_order_id", "recorded_at"),
        ("recorded_at", "id"),
    ],
    "portfolio_snapshots": [("as_of",), ("recorded_at", "id")],
    "fundamental_assessments": [("pair", "as_of")],
    "risk_decisions": [("proposal_id", "recorded_at"), ("recorded_at", "id")],
    "research_trials": [("spec_hash",), ("family",)],
    "holdout_accesses": [("spec_hash",), ("window_start",)],
    "parity_checks": [("spec_hash",)],
    "hypotheses": [("commit",), ("spec_hash",)],
    "strategy_transitions": [("strategy_key", "recorded_at"), ("spec_hash",)],
    "governance_evidence": [("spec_hash", "kind", "recorded_at")],
    "model_artefacts": [("spec_hash", "use")],
    "model_adoptions": [("spec_hash", "use", "data_to")],
    "model_transitions": [("strategy_key", "recorded_at"), ("model_version_id", "recorded_at")],
}


def _unwrap(tp: Any) -> tuple[Any, bool]:
    """(base type, nullable) for a pydantic field annotation."""
    nullable = False
    while True:
        origin = typing.get_origin(tp)
        if origin is Annotated:
            tp = typing.get_args(tp)[0]
        elif origin in (Union, types.UnionType):
            args = [a for a in typing.get_args(tp) if a is not type(None)]
            nullable = nullable or len(args) < len(typing.get_args(tp))
            if len(args) != 1:
                raise TypeError(f"unsupported union {tp}")
            tp = args[0]
        else:
            return tp, nullable


def _column(table: str, name: str, tp: Any, nullable: bool, fk: str | None) -> list[Any]:
    origin = typing.get_origin(tp)
    extra: list[Any] = []
    col_type: Any
    if fk is not None or tp is uuid.UUID:
        col_type = Uuid
    elif tp is datetime:
        col_type = UtcDateTime
    elif tp is Decimal:
        col_type = ExactDecimal
    elif tp is bool:
        col_type = Boolean
    elif tp is int:
        col_type = Integer
    elif tp is str:
        col_type = Text
    elif isinstance(tp, type) and issubclass(tp, Enum):
        col_type = String(32)
        allowed = [e.value for e in tp]
        extra.append(_in_check(table, name, allowed))
    elif origin is Literal:
        col_type = String(32)
        allowed = [a.value if isinstance(a, Enum) else a for a in typing.get_args(tp)]
        extra.append(_in_check(table, name, allowed))
    elif origin in (list, dict):
        col_type = JSON
    else:
        raise TypeError(f"{table}.{name}: no column mapping for {tp!r}")
    args: list[Any] = [col_type]
    if fk is not None:
        args.append(ForeignKey(f"{fk}.id", name=f"fk_{table}_{name}"))
    return [Column(name, *args, nullable=nullable, primary_key=(name == "id")), *extra]


def _in_check(table: str, name: str, allowed: list[str]) -> CheckConstraint:
    values = ", ".join(f"'{v}'" for v in allowed)
    return CheckConstraint(f"{name} IN ({values})", name=f"ck_{table}_{name}")


def _table(name: str, record: type[BaseModel], fks: dict[str, str]) -> Table:
    items: list[Any] = []
    for field, info in record.model_fields.items():
        tp, nullable = _unwrap(info.annotation)
        items += _column(name, field, tp, nullable, fks.get(field))
    for cols in UNIQUE.get(name, []):
        items.append(UniqueConstraint(*cols, name=f"uq_{name}_{'_'.join(cols)}"))
    for cols in INDEXES.get(name, []):
        items.append(Index(f"ix_{name}_{'_'.join(cols)}", *cols))
    return Table(name, Base.metadata, *items)


for _name, (_record, _fks) in LEDGER_RECORDS.items():
    _table(_name, _record, _fks)

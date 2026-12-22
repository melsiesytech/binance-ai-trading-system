"""Ledger API: insert and read only. There is no update or delete, and the database
refuses both (migration 0002).

* ``record`` writes one record in its own transaction. A trade proposal whose
  idempotency key is already stored is not written again; the stored one is returned.
  A feature snapshot must be dated exactly at its observation's candle close.
* ``record_all`` writes several records in one transaction, optionally only if a given
  row is still the newest one (compare-and-append), and, for a strategy entering PAPER,
  only if no other strategy is live and the kill switch is off (``LiveGuard``).
* ``lineage`` rebuilds how a risk decision was reached and refuses partial answers.
"""

from __future__ import annotations

import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeVar

from sqlalchemy import JSON, Connection, Engine, Table, and_, insert, or_, select, text
from sqlalchemy.exc import IntegrityError

from trading_system.data.quality import timeframe_delta
from trading_system.domain.decisions import Opportunity, RiskDecision, TradeProposal
from trading_system.domain.enums import PositionStatus, StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.execution import Position
from trading_system.domain.governance import StrategyTransition
from trading_system.domain.intelligence import (
    LIVE_STATUSES,
    FeatureSnapshot,
    RegimeClassification,
    StrategyDefinition,
    StrategyEvaluation,
)
from trading_system.domain.market import MarketObservation
from trading_system.domain.types import Record
from trading_system.domain.versions import ConfigVersion, ModelVersion
from trading_system.persistence.models import TABLE_FOR, Base

R = TypeVar("R", bound=Record)
_RENAME: dict[type[Record], dict[str, str]] = {SystemEvent: {"recorded_at": "occurred_at"}}


class LookAheadError(ValueError):
    """A record would use information from after its decision time."""


class StaleState(ValueError):
    """The row a change was based on is no longer the newest one."""


@dataclass(frozen=True)
class OwnerHold:
    """The SUSPENDED row ``row_id`` that a change leaves must not be held by the owner: it is
    held when an owner transition into it, or a ``force_kind`` event naming it
    (``payload.definition_id``), is not followed by a ``release_kind`` event naming it."""

    row_id: uuid.UUID
    force_kind: str
    release_kind: str


@dataclass(frozen=True)
class LiveGuard:
    """Checked inside the write of a strategy row entering PAPER: no other strategy's newest
    row is live (PAPER or legacy VALIDATED: one live strategy at a time), the newest
    event of ``stop_kinds`` (set, cleared) is not the set one (the kill switch is off), and,
    with ``hold``, the row it leaves is not held by the owner."""

    stop_kinds: tuple[str, str]
    hold: OwnerHold | None = None


LIVE_TAKEN = "another strategy is PAPER or VALIDATED (one live strategy at a time)"
KILL_SWITCH_ON = "kill switch is on"
OWNER_HELD = "the suspension is held by the owner (governance release first)"
_LIVE_LOCK = "strategy.live"


class LineageBroken(LookupError):
    def __init__(self, missing: str, record_id: uuid.UUID) -> None:
        super().__init__(f"lineage broken: {missing} {record_id} not found")
        self.missing = missing
        self.record_id = record_id


@dataclass(frozen=True)
class Lineage:
    decision: RiskDecision
    proposal: TradeProposal
    opportunity: Opportunity
    evaluation: StrategyEvaluation
    strategy: StrategyDefinition
    regime: RegimeClassification
    model_version: ModelVersion
    features: FeatureSnapshot
    observation: MarketObservation
    config: ConfigVersion


def _table(model: type[Record]) -> Table:
    try:
        return Base.metadata.tables[TABLE_FOR[model]]
    except KeyError:
        raise TypeError(f"{model.__name__} is not a ledger record") from None


def _aware(at: datetime) -> datetime:
    """A stored time as UTC (SQLite returns it without a zone)."""
    return at.replace(tzinfo=UTC) if at.tzinfo is None else at


def to_row(item: Record) -> dict[str, Any]:
    table = _table(type(item))
    py = item.model_dump(mode="python")
    js = item.model_dump(mode="json")
    rename = _RENAME.get(type(item), {})
    row: dict[str, Any] = {}
    for field, value in py.items():
        column = rename.get(field, field)
        row[column] = js[field] if isinstance(table.c[column].type, JSON) else value
    return row


def from_row[R: Record](model: type[R], row: Any) -> R:
    data = dict(row._mapping)
    for field, column in _RENAME.get(model, {}).items():
        data[field] = data.pop(column)
    return model.model_validate(data)


class Ledger:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def record(self, item: R) -> R:
        table = _table(type(item))
        # model_copy(update=...) and model_construct skip validation: re-validate here so
        # an invalid record can never become a permanent ledger row.
        item = type(item).model_validate(item.model_dump())
        if isinstance(item, FeatureSnapshot):
            self._check_no_look_ahead(item)
        if isinstance(item, TradeProposal):
            self._check_proposal_key(item)
            existing = self._by_key(item.idempotency_key)
            if existing is not None:
                return existing  # type: ignore[return-value]
        try:
            with self._engine.begin() as conn:
                conn.execute(insert(table).values(**to_row(item)))
        except IntegrityError:
            if isinstance(item, TradeProposal):  # lost a race with an identical retry
                existing = self._by_key(item.idempotency_key)
                if existing is not None:
                    return existing  # type: ignore[return-value]
            raise
        return item

    def record_all(
        self,
        items: Sequence[Record],
        *,
        newest_check: tuple[type[Record], dict[str, Any], uuid.UUID | None] | None = None,
        live_guard: LiveGuard | None = None,
    ) -> list[Record]:
        """Write every item in one transaction, or none.

        ``newest_check`` is (model, filters, id): refuse with ``StaleState`` unless the
        newest row of ``model`` matching ``filters`` was ``id`` before this write; ``id``
        None means no row may match. The filters must name a ``strategy_key``
        (``ValueError`` otherwise), which is the PostgreSQL advisory lock that serialises
        concurrent writers. ``live_guard``: refuse with ``StaleState`` if, inside this
        transaction, another strategy is live or the kill switch is on; on PostgreSQL a
        second advisory lock, taken first, serialises every write that uses it. Proposals
        and feature snapshots have checks of their own and go through ``record``."""
        for item in items:
            if isinstance(item, TradeProposal | FeatureSnapshot):
                raise TypeError(f"{type(item).__name__} must be written with record()")
        if newest_check is not None and "strategy_key" not in newest_check[1]:
            raise ValueError("newest_check filters must name a strategy_key")
        checked = [type(i).model_validate(i.model_dump()) for i in items]
        rows = [(_table(type(i)), to_row(i)) for i in checked]
        with self._engine.begin() as conn:
            if self._engine.dialect.name == "postgresql":
                # always the live lock before a strategy lock: no lock-order deadlock
                if live_guard is not None:
                    conn.execute(
                        text("SELECT pg_advisory_xact_lock(hashtext(:key))"),
                        {"key": _LIVE_LOCK},
                    )
                if newest_check is not None:
                    conn.execute(
                        text("SELECT pg_advisory_xact_lock(hashtext(:key))"),
                        {"key": newest_check[1]["strategy_key"]},
                    )
            for table, row in rows:
                conn.execute(insert(table).values(**row))
            if live_guard is not None:
                # after the inserts (SQLite: we hold the write lock now), leaving them out
                self._check_live_guard(conn, live_guard, [i.id for i in checked])
            if newest_check is not None:
                # Checked after the inserts, leaving them out: on SQLite the first insert
                # takes the database write lock, so no other writer can commit between
                # this read and our commit. Raising rolls the inserts back.
                model, filters, expected = newest_check
                table = _table(model)
                query = select(table.c.id).where(table.c.id.not_in([i.id for i in checked]))
                for name, value in filters.items():
                    query = query.where(table.c[name] == value)
                at = table.c[_RENAME.get(model, {}).get("recorded_at", "recorded_at")]
                query = query.order_by(at.desc(), table.c.id.desc()).limit(1)
                if conn.execute(query).scalar() != expected:
                    raise StaleState("status changed meanwhile")
        return checked

    @staticmethod
    def _check_live_guard(conn: Connection, guard: LiveGuard, written: list[uuid.UUID]) -> None:
        strategies = _table(StrategyDefinition)
        query = (
            select(strategies.c.strategy_key, strategies.c.status)
            .where(strategies.c.id.not_in(written))
            .order_by(strategies.c.recorded_at.desc(), strategies.c.id.desc())
        )
        newest: dict[str, str] = {}
        for key, status in conn.execute(query):
            newest.setdefault(key, status)
        live = {s.value for s in LIVE_STATUSES}
        if any(str(getattr(status, "value", status)) in live for status in newest.values()):
            raise StaleState(LIVE_TAKEN)
        events = _table(SystemEvent)
        kind = conn.execute(
            select(events.c.kind)
            .where(events.c.kind.in_(list(guard.stop_kinds)))
            .order_by(events.c.occurred_at.desc(), events.c.id.desc())
            .limit(1)
        ).scalar()
        if kind == guard.stop_kinds[0]:
            raise StaleState(KILL_SWITCH_ON)
        if guard.hold is not None and Ledger._held(conn, guard.hold):
            raise StaleState(OWNER_HELD)

    @staticmethod
    def _held(conn: Connection, hold: OwnerHold) -> bool:
        """Whether ``hold.row_id`` is held by the owner, read inside the write."""
        named = str(hold.row_id)
        events = _table(SystemEvent)
        marks: dict[str, list[datetime]] = {hold.force_kind: [], hold.release_kind: []}
        rows = conn.execute(
            select(events.c.kind, events.c.occurred_at, events.c.payload).where(
                events.c.kind.in_([hold.force_kind, hold.release_kind])
            )
        )
        for kind, at, payload in rows:
            if isinstance(payload, dict) and payload.get("definition_id") == named:
                marks[kind].append(_aware(at))
        changes = _table(StrategyTransition)
        owner_into = conn.execute(
            select(changes.c.recorded_at, changes.c.to_status).where(
                changes.c.definition_id == hold.row_id, changes.c.trigger == "owner"
            )
        )
        forced = marks[hold.force_kind] + [
            _aware(at)
            for at, status in owner_into
            if str(getattr(status, "value", status)) == StrategyStatus.SUSPENDED.value
        ]
        if not forced:
            return False
        newest = max(forced)
        return not any(at > newest for at in marks[hold.release_kind])

    def get(self, model: type[R], record_id: uuid.UUID) -> R | None:
        table = _table(model)
        with self._engine.connect() as conn:
            row = conn.execute(select(table).where(table.c.id == record_id)).first()
        return None if row is None else from_row(model, row)

    def latest(self, model: type[R], **filters: Any) -> R | None:
        """Newest row (by recorded_at, then id) matching the filters: the current state of
        a versioned record such as an order or a strategy's status."""
        return self._one(model, newest=True, **filters)

    def recorded_since(self, model: type[R], since: datetime, **filters: Any) -> list[R]:
        """Rows recorded at or after ``since`` matching the filters, newest first."""
        table = _table(model)
        at = table.c[_RENAME.get(model, {}).get("recorded_at", "recorded_at")]
        query = select(table).where(at >= since)
        for name, value in filters.items():
            query = query.where(table.c[name] == value)
        query = query.order_by(at.desc(), table.c.id.desc())
        with self._engine.connect() as conn:
            return [from_row(model, row) for row in conn.execute(query)]

    def _one(self, model: type[R], *, newest: bool, **filters: Any) -> R | None:
        table = _table(model)
        query = select(table)
        for name, value in filters.items():
            query = query.where(table.c[name] == value)
        order = [table.c.recorded_at, table.c.id]
        query = query.order_by(*(c.desc() if newest else c.asc() for c in order)).limit(1)
        with self._engine.connect() as conn:
            row = conn.execute(query).first()
        return None if row is None else from_row(model, row)

    def latest_event(self, kinds: Collection[str]) -> SystemEvent | None:
        """Newest system event (by time, then id) whose kind is one of ``kinds``."""
        table = _table(SystemEvent)
        query = (
            select(table)
            .where(table.c.kind.in_(list(kinds)))
            .order_by(table.c.occurred_at.desc(), table.c.id.desc())
            .limit(1)
        )
        with self._engine.connect() as conn:
            row = conn.execute(query).first()
        return None if row is None else from_row(SystemEvent, row)

    def open_trade_ids(self) -> set[int]:
        """Freqtrade trade ids whose newest position row is OPEN. Same answer as filtering
        ``current_positions()``, without building every closed position: the portfolio
        snapshot asks this every candle."""
        table = _table(Position)
        newer = table.alias("newer")
        superseded = (
            select(newer.c.id)
            .where(newer.c.freqtrade_trade_id == table.c.freqtrade_trade_id)
            .where(
                or_(
                    newer.c.recorded_at > table.c.recorded_at,
                    and_(newer.c.recorded_at == table.c.recorded_at, newer.c.id > table.c.id),
                )
            )
            .exists()
        )
        query = (
            select(table.c.freqtrade_trade_id)
            .where(~superseded)
            .where(table.c.status == PositionStatus.OPEN.value)
        )
        with self._engine.connect() as conn:
            return {int(r[0]) for r in conn.execute(query)}

    def current_positions(self) -> list[Position]:
        """The newest row of every position (one per Freqtrade trade id), newest first."""
        # The database keeps only each trade's newest row (no newer row for the same trade
        # id, by recorded_at then id), so the cost does not grow with the trade's history:
        # this runs every candle in a backtest (0004 indexes).
        table = _table(Position)
        newer = table.alias("newer")
        superseded = (
            select(newer.c.id)
            .where(newer.c.freqtrade_trade_id == table.c.freqtrade_trade_id)
            .where(
                or_(
                    newer.c.recorded_at > table.c.recorded_at,
                    and_(newer.c.recorded_at == table.c.recorded_at, newer.c.id > table.c.id),
                )
            )
            .exists()
        )
        query = (
            select(table).where(~superseded).order_by(table.c.recorded_at.desc(), table.c.id.desc())
        )
        with self._engine.connect() as conn:
            return [from_row(Position, row) for row in conn.execute(query)]

    def lineage(self, decision_id: uuid.UUID) -> Lineage:
        decision = self._need(RiskDecision, decision_id)
        proposal = self._need(TradeProposal, decision.proposal_id)
        opportunity = self._need(Opportunity, proposal.opportunity_id)
        evaluation = self._need(StrategyEvaluation, opportunity.evaluation_id)
        strategy = self._need(StrategyDefinition, proposal.strategy_definition_id)
        regime = self._need(RegimeClassification, evaluation.regime_id)
        model_version = self._need(ModelVersion, regime.model_version_id)
        features = self._need(FeatureSnapshot, regime.feature_snapshot_id)
        observation = self._need(MarketObservation, features.observation_id)
        config = self._need(ConfigVersion, decision.config_version_id)
        return Lineage(
            decision,
            proposal,
            opportunity,
            evaluation,
            strategy,
            regime,
            model_version,
            features,
            observation,
            config,
        )

    def _need(self, model: type[R], record_id: uuid.UUID) -> R:
        found = self.get(model, record_id)
        if found is None:
            raise LineageBroken(TABLE_FOR[model], record_id)
        return found

    def _by_key(self, key: str) -> TradeProposal | None:
        table = _table(TradeProposal)
        with self._engine.connect() as conn:
            row = conn.execute(select(table).where(table.c.idempotency_key == key)).first()
        return None if row is None else from_row(TradeProposal, row)

    def _check_proposal_key(self, proposal: TradeProposal) -> None:
        strategy = self.get(StrategyDefinition, proposal.strategy_definition_id)
        if strategy is None:
            raise LineageBroken(TABLE_FOR[StrategyDefinition], proposal.strategy_definition_id)
        expected = TradeProposal.key_for(
            strategy.strategy_key,
            strategy.version,
            proposal.pair,
            proposal.timeframe,
            proposal.candle_open_time,
            proposal.side,
        )
        if proposal.idempotency_key != expected:
            raise ValueError("idempotency_key does not match the proposal's strategy and candle")

    def _check_no_look_ahead(self, snap: FeatureSnapshot) -> None:
        obs = self.get(MarketObservation, snap.observation_id)
        if obs is None:
            raise LineageBroken(TABLE_FOR[MarketObservation], snap.observation_id)
        close = obs.candle_open_time + timeframe_delta(obs.timeframe).to_pytimedelta()
        if (snap.pair, snap.timeframe) != (obs.pair, obs.timeframe) or snap.as_of != close:
            raise LookAheadError(
                f"feature snapshot must be dated at its candle close {close.isoformat()} "
                f"for {obs.pair} {obs.timeframe}"
            )

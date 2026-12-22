"""One-slot reference and forward test as ``GovernanceEvidence`` (Phase 11, Task 4)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from features.statekit import synthetic_1h

from research import screenkit as sk
from trading_system.domain.enums import StrategyStatus
from trading_system.domain.governance import GovernanceEvidence, trades_digest
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.domain.research import HoldoutAccess, ResearchTrial
from trading_system.evidence.holdout import anchor_end
from trading_system.governance.states import RuleStamp, apply_transition, identity
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.intelligence.settings import ResearchSettings
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.research.governance import (
    REFERENCE_ENGINE,
    EvidenceRefused,
    check_btc_coverage,
    check_screenable,
    forward_test,
    one_slot_reference,
    suspension_time,
)
from trading_system.research.screener.costs import research_costs
from trading_system.research.screener.data import PairBase, bases_from_frames
from trading_system.research.screener.engine import standalone
from trading_system.research.screener.oneslot import one_slot
from trading_system.research.screener.trials import SCREENER_VERSION
from trading_system.strategies.grammar.compile import compile_spec
from trading_system.strategies.grammar.model import library
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[3]
REGIME = load_regime_config(ROOT / "config" / "intelligence" / "regime.yaml").model_copy(
    update={"min_quote_volume_24h": 0.0}
)
SETTINGS = ResearchSettings(half_spread=0.0002, est_slippage=0.0005)
COSTS = research_costs(SETTINGS)
STRESSED = COSTS.stressed(2.0, 3.0)
S = sk.START
H = sk.H
TIME_ONLY = [{"block": "time_stop", "args": {"hours": "$max_hours"}}]
STOP = (98.0, None)
SPEC = "d" * 64
NOW = datetime(2025, 9, 1, 12, tzinfo=UTC)  # anchor: holdout window starts 2025-03-03
LIMIT = datetime(2025, 3, 3, tzinfo=UTC)
N = 120


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    book = Ledger(engine)
    anchor_end(book, NOW)
    yield book
    engine.dispose()


def _bases() -> dict[str, PairBase]:
    return {s: sk.base(sk.flat(N), symbol=s) for s in ("BTC/USDT", "ETH/USDT")}


def _strategy(every: int = 4) -> Any:
    entries = {k: STOP for k in range(2, N - 4, every)}
    return sk.strategy(entries, path="vector", exits=TIME_ONLY, max_hours=2)


def _reference(ledger: Ledger, bases: Mapping[str, PairBase], **kw: Any) -> GovernanceEvidence:
    strategy = kw.pop("strategy", None) or _strategy()
    args: dict[str, Any] = {
        "start": S,
        "end": S + N * H,
        "costs": COSTS,
        "half_spread": SETTINGS.half_spread,
        "min_quote_volume_24h": 1e6,
        "fundamentals": None,
        "now": NOW,
        "min_trades": 30,
    }
    return one_slot_reference(
        ledger,
        bases,
        "vol-breakout",
        "1.0.0",
        SPEC,
        strategy,
        sk.params(strategy.doc),
        **(args | kw),
    )


def _forward(ledger: Ledger, bases: Mapping[str, PairBase], **kw: Any) -> GovernanceEvidence:
    strategy = kw.pop("strategy", None) or _strategy()
    args: dict[str, Any] = {
        "suspended_at": S + 40 * H,
        "end": S + N * H,
        "costs": STRESSED,
        "half_spread": SETTINGS.half_spread,
        "fundamentals": None,
        "now": NOW,
        "multipliers": {},
    }
    return forward_test(
        ledger,
        bases,
        "vol-breakout",
        "1.0.0",
        SPEC,
        strategy,
        sk.params(strategy.doc),
        **(args | kw),
    )


def _rows(trades: list[Any]) -> list[dict[str, Any]]:
    return [{"pair": t.pair, "closed": t.exit_at.isoformat(), "r": t.r} for t in trades]


class _Unread(Mapping[str, PairBase]):
    """Bases that record every read."""

    def __init__(self) -> None:
        self.reads = 0

    def __getitem__(self, key: str) -> PairBase:
        self.reads += 1
        raise AssertionError("data was read")

    def __iter__(self) -> Iterator[str]:
        self.reads += 1
        return iter(())

    def __len__(self) -> int:
        self.reads += 1
        return 0


def test_reference_is_one_slot_base_costs(ledger: Ledger) -> None:
    doc = library()["trend-pullback"]
    state = [c for c in compile_spec(doc).features if c.startswith("st_")]
    frames = {
        pair: synthetic_1h(6000, seed, taker=False)
        for pair, seed in (("BTC/USDT", 30), ("ETH/USDT", 31))
    }
    bases = bases_from_frames(frames, REGIME, state, reference="BTC/USDT")
    strategy = compile_spec(doc)
    params = {k: float(p.default) for k, p in doc.params.items()}
    start, end = datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 9, 1, tzinfo=UTC)
    got = one_slot_reference(
        ledger,
        bases,
        doc.key,
        doc.version,
        SPEC,
        strategy,
        params,
        start=start,
        end=end,
        costs=COSTS,
        half_spread=SETTINGS.half_spread,
        min_quote_volume_24h=1.0,
        fundamentals=None,
        now=NOW,
        min_trades=30,
    )
    expected = one_slot(bases, strategy, params, COSTS, start, end, SETTINGS.half_spread, 1.0)
    closed = [x for x in expected if x.exit_reason != "end_of_range"]
    assert len(closed) >= 20
    assert got.trades == _rows(closed)
    assert got.kind == "one_slot_reference" and got.spec_hash == SPEC
    assert got.pairs == ["BTC/USDT", "ETH/USDT"]
    assert got.costs == asdict(COSTS) | {"open_at_end_dropped": len(expected) - len(closed)}
    assert got.trades_sha256 == trades_digest(got.trades)
    assert (got.data_from, got.data_to) == (start, end)
    assert got.engine_version == REFERENCE_ENGINE
    assert REFERENCE_ENGINE.endswith("/governance 11.0")
    assert ledger.get(GovernanceEvidence, got.id) == got


@pytest.mark.parametrize("end", [LIMIT + H, NOW])
def test_reference_refuses_range_into_holdout(ledger: Ledger, end: datetime) -> None:
    spy = _Unread()
    with pytest.raises(EvidenceRefused, match="holdout"):
        _reference(ledger, spy, end=end)
    assert spy.reads == 0
    assert ledger.latest(GovernanceEvidence) is None


def test_reference_refuses_without_anchor(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'empty.db'}"
    run_migrations(url)
    engine = make_engine(url)
    spy = _Unread()
    with pytest.raises(EvidenceRefused, match="no holdout anchor"):
        _reference(Ledger(engine), spy)
    engine.dispose()
    assert spy.reads == 0


def test_reference_refuses_under_min_trades(ledger: Ledger) -> None:
    """The minimum is the rules' suspension.min_reference_trades (D-76), passed in."""
    with pytest.raises(EvidenceRefused, match=r"^reference has 4 trades; at least 30 needed$"):
        _reference(ledger, _bases(), strategy=_strategy(every=30))
    assert ledger.latest(GovernanceEvidence) is None
    with pytest.raises(EvidenceRefused, match=r"^reference has 4 trades; at least 5 needed$"):
        _reference(ledger, _bases(), strategy=_strategy(every=30), min_trades=5)
    assert _reference(ledger, _bases(), strategy=_strategy(every=30), min_trades=4).trades


def test_forward_uses_only_post_suspension_signals(ledger: Ledger) -> None:
    # signal candles 39 (before the suspension) and 40 (after it); fill next candle,
    # time stop two hours later
    strategy = sk.strategy({39: STOP, 40: STOP}, path="vector", exits=TIME_ONLY, max_hours=2)
    bases = {"ETH/USDT": sk.base(sk.flat(N), symbol="ETH/USDT")}
    suspended = S + 39 * H + timedelta(minutes=30)
    got = _forward(ledger, bases, strategy=strategy, suspended_at=suspended)
    assert [t["closed"] for t in got.trades] == [(S + 43 * H).isoformat()]  # candle 40's trade
    assert got.data_from == suspended
    # the boundary candle counts: a signal candle opening exactly at the suspension
    at = _forward(ledger, bases, strategy=strategy, suspended_at=S + 40 * H)
    assert at.trades == got.trades
    # had candle 39 counted, its trade would have been the one taken
    earlier = _forward(ledger, bases, strategy=strategy, suspended_at=S + 39 * H)
    assert [t["closed"] for t in earlier.trades] == [(S + 42 * H).isoformat()]


def _open_at_end(close: float) -> dict[str, PairBase]:
    """Flat candles whose last one closes at ``close`` (the stop at 98 is not touched)."""
    rows = [*sk.flat(N - 1), (100.0, max(close, 100.0) + 0.5, min(close, 100.0) - 0.5, close)]
    return {s: sk.base(rows, symbol=s) for s in ("BTC/USDT", "ETH/USDT")}


def _with_open_trade() -> Any:
    """Closed trades every four candles and one signal that is still open at the end."""
    entries = {k: STOP for k in (*range(2, N - 20, 4), N - 2)}
    return sk.strategy(entries, path="vector", exits=TIME_ONLY, max_hours=2)


@pytest.mark.parametrize(("close", "kept"), [(101.0, False), (99.0, True)])
def test_forward_drops_an_open_winner_and_keeps_an_open_loser(
    ledger: Ledger, close: float, kept: bool
) -> None:
    bases, strategy = _open_at_end(close), _with_open_trade()
    simulated = standalone(
        bases,
        strategy,
        sk.params(strategy.doc),
        STRESSED,
        S + 40 * H,
        S + N * H,
        SETTINGS.half_spread,
    )
    open_ = [t for t in simulated if t.exit_reason == "end_of_range"]
    assert len(open_) == 2 and all((t.r <= 0) is kept for t in open_)
    got = _forward(ledger, bases, strategy=strategy)
    closed = [t for t in simulated if t.exit_reason != "end_of_range"]
    assert got.trades == _rows(simulated if kept else closed)
    assert got.costs["open_at_end_dropped"] == (0 if kept else 2)


@pytest.mark.parametrize("close", [101.0, 99.0])
def test_reference_drops_every_trade_open_at_the_end(ledger: Ledger, close: float) -> None:
    bases, strategy = _open_at_end(close), _with_open_trade()
    simulated = one_slot(
        bases,
        strategy,
        sk.params(strategy.doc),
        COSTS,
        S,
        S + N * H,
        SETTINGS.half_spread,
        1e6,
    )
    assert simulated[-1].exit_reason == "end_of_range"
    assert (simulated[-1].r > 0) is (close > 100)
    got = _reference(ledger, bases, strategy=strategy, min_trades=len(simulated) - 1)
    assert got.trades == _rows(simulated[:-1])
    assert got.costs["open_at_end_dropped"] == 1


def _all_standalone(start: datetime) -> list[Any]:
    strategy = _strategy()
    return standalone(
        _bases(),
        strategy,
        sk.params(strategy.doc),
        STRESSED,
        start,
        S + N * H,
        SETTINGS.half_spread,
    )


def test_forward_is_standalone_at_stressed_costs(ledger: Ledger) -> None:
    got = _forward(ledger, _bases(), multipliers={"stress_fee_multiplier": 2.0})
    expected = _all_standalone(S + 40 * H)
    assert got.trades == _rows(expected)
    assert len({t.pair for t in expected}) == 2  # unlimited across pairs, unlike one slot
    assert got.kind == "forward_test"
    extra = {"stress_fee_multiplier": 2.0, "open_at_end_dropped": 0}
    assert got.costs == asdict(STRESSED) | extra
    assert got.costs["fee_per_side"] == 0.002
    assert got.engine_version == REFERENCE_ENGINE
    assert ledger.get(GovernanceEvidence, got.id) == got


def test_forward_may_read_the_holdout_window(ledger: Ledger) -> None:
    start = datetime(2025, 4, 7, tzinfo=UTC)  # inside the window 2025-03-03 .. 09-01
    bases = {"ETH/USDT": sk.base(sk.flat(N), symbol="ETH/USDT", start=start)}
    got = _forward(ledger, bases, suspended_at=start, end=start + N * H)
    assert got.trades and got.data_from == start
    assert ledger.latest(HoldoutAccess) is None and ledger.latest(ResearchTrial) is None


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"end": NOW + H}, "future"),
        ({"end": S + 40 * H}, "no data after the suspension"),
        ({"suspended_at": datetime(2025, 1, 6)}, "timezone"),
    ],
)
def test_forward_refuses_bad_ranges(ledger: Ledger, kw: dict[str, Any], reason: str) -> None:
    spy = _Unread()
    with pytest.raises(EvidenceRefused, match=reason):
        _forward(ledger, spy, **kw)
    assert spy.reads == 0


def test_no_pairs_is_refused(ledger: Ledger) -> None:
    with pytest.raises(EvidenceRefused, match="no pair"):
        _forward(ledger, {})


def test_calendar_specs_are_refused() -> None:
    class Calendar:
        features = frozenset({"st_macro_window"})

    with pytest.raises(EvidenceRefused, match="events feed"):
        check_screenable(Calendar())  # type: ignore[arg-type]


def _row(ledger: Ledger) -> StrategyDefinition:
    item = load_registry(ROOT / "config" / "strategies", NOW)["trend-pullback"]
    ledger.record(item.config_version)
    return ledger.record(item.definition)


def _move(ledger: Ledger, row: StrategyDefinition, to: StrategyStatus, at: datetime) -> Any:
    return apply_transition(
        ledger,
        row,
        to,
        trigger="owner",
        rule="test.rule",
        reason="test",
        evidence={},
        stamp=RuleStamp(None, False, None),
        event_kind="strategy.changed",
        now=at,
    )[0]


def _suspended(ledger: Ledger) -> tuple[StrategyDefinition, datetime]:
    row = _row(ledger)
    at = row.recorded_at
    for i, to in enumerate(
        (StrategyStatus.SCREENED, StrategyStatus.CONFIRMED, StrategyStatus.PAPER), 1
    ):
        row = _move(ledger, row, to, at + timedelta(seconds=i))
    when = at + timedelta(hours=1, microseconds=7)
    return _move(ledger, row, StrategyStatus.SUSPENDED, when), when


def test_forward_refuses_when_not_suspended(ledger: Ledger) -> None:
    with pytest.raises(EvidenceRefused, match="not SUSPENDED"):
        suspension_time(ledger, "trend-pullback")  # no row at all
    _row(ledger)
    with pytest.raises(EvidenceRefused, match="not SUSPENDED"):
        suspension_time(ledger, "trend-pullback")


def test_suspension_time_is_the_transition_of_the_current_row(ledger: Ledger) -> None:
    row, when = _suspended(ledger)
    assert suspension_time(ledger, "trend-pullback") == (row, when)
    # a newer SUSPENDED row nobody explained: refused, not guessed
    ledger.record(
        StrategyDefinition(
            **(row.model_dump(exclude={"id", "recorded_at"})),
            recorded_at=when + timedelta(hours=1),
        )
    )
    with pytest.raises(EvidenceRefused, match="no transition"):
        suspension_time(ledger, "trend-pullback")


def test_spec_hash_is_registry_identity(ledger: Ledger) -> None:
    from trading_system.__main__ import _registry_target

    row = _row(ledger)
    target = _registry_target(ROOT / "config", "trend-pullback")
    assert target.spec_hash == identity(ledger, row)
    assert target.version == row.version


@pytest.mark.parametrize(
    ("missing", "refused"),
    [
        (range(50, 73), False),  # opens a day apart
        (range(50, 74), True),
        (range(0, 30), True),  # a gap that straddles the start
        (range(0, 20), False),  # mostly before the start
    ],
)
def test_btc_gap_longer_than_a_day_is_refused(missing: range, refused: bool) -> None:
    before = [S - 48 * H]  # warm-up history
    opens = before + [S + i * H for i in range(N) if i not in missing]
    start = S + 5 * H
    if not refused:
        check_btc_coverage(opens, start, S + N * H)
        return
    with pytest.raises(EvidenceRefused, match="gap of more than a day"):
        check_btc_coverage(opens, start, S + N * H)


def test_reference_engine_names_the_current_screener() -> None:
    """The trading path checks this constant (final review F3): it must follow the screener."""
    assert f"screener {SCREENER_VERSION}/governance 11.0" == REFERENCE_ENGINE

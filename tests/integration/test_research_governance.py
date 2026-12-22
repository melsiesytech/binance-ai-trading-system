"""``research governance reference | forward`` against a SQLite ledger and a small store."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from research import screenkit as sk
from research.helpers import put_hourly  # pythonpath = tests/unit (pyproject)
from research.screenkit import save_week

import trading_system.__main__ as cli
from trading_system.domain.enums import RegimeLabel, StrategyStatus
from trading_system.domain.governance import GovernanceEvidence
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.domain.research import ParityCheck
from trading_system.evidence.holdout import anchor_end
from trading_system.governance.states import RuleStamp, apply_transition, identity
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.research.data.store import ResearchStore
from trading_system.research.screener import data as data_module
from trading_system.research.universe import select as select_module
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[2]
START = datetime(2025, 1, 6, tzinfo=UTC)
NOW = datetime(2025, 9, 1, 12, tzinfo=UTC)  # holdout window starts 2025-03-03
END = datetime(2025, 3, 3, tzinfo=UTC)  # where the stored candles end (8 weeks)
PAIRS = sorted(json.loads((ROOT / "config" / "freqtrade" / "pairs.json").read_text())["allowlist"])
SYMBOLS = [p.replace("/", "") for p in PAIRS]
KEY = "trend-pullback"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Ledger, Path]]:
    root = tmp_path / "md"
    store = ResearchStore(root)
    for symbol in SYMBOLS:
        put_hourly(store, symbol, START, END, quote_volume=1e7)
    for week in range(8):
        save_week(store, (START + timedelta(days=7 * week)).date(), ["ETHUSDT"])
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    ledger = Ledger(engine)
    anchor_end(ledger, NOW)
    # save_week stores selections without metric rows; the member listing is tested elsewhere
    monkeypatch.setattr(select_module, "universe_members", lambda _store: ["ETHUSDT"])
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.chdir(tmp_path)
    yield ledger, root
    engine.dispose()


def _run(capsys: Any, root: Path, *argv: str) -> tuple[int, dict[str, Any]]:
    code = cli.main(["research", "governance", *argv, "--root", str(root)])
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _suspend(ledger: Ledger, at: datetime) -> StrategyDefinition:
    item = load_registry(ROOT / "config" / "strategies", START)[KEY]
    ledger.record(item.config_version)
    row = ledger.record(item.definition)
    steps = (
        (StrategyStatus.SCREENED, START + timedelta(hours=1)),
        (StrategyStatus.CONFIRMED, START + timedelta(hours=2)),
        (StrategyStatus.PAPER, START + timedelta(hours=3)),
        (StrategyStatus.SUSPENDED, at),
    )
    for to, when in steps:
        row = apply_transition(
            ledger,
            row,
            to,
            trigger="owner",
            rule="test.rule",
            reason="test",
            evidence={},
            stamp=RuleStamp(None, False, None),
            event_kind="strategy.changed",
            now=when,
        )[0]
    return row


def test_research_governance_cli_records_evidence(
    env: tuple[Ledger, Path], capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trading_system.research import governance as gov

    ledger, root = env
    suspended_at = START + timedelta(days=20)
    row = _suspend(ledger, suspended_at)
    code, out = _run(capsys, root, "forward", "--strategy", KEY, "--now", END.isoformat())
    assert code == 0, out
    record = ledger.latest(GovernanceEvidence, kind="forward_test")
    assert record is not None
    assert out == {
        "kind": "forward_test",
        "spec_hash": identity(ledger, row),
        "trades": len(record.trades),
        "evidence_id": str(record.id),
    }
    assert record.data_from == suspended_at and record.data_to == END
    assert record.pairs == ["ETH/USDT"]  # universe members, not the allowlist
    assert record.costs["stress_fee_multiplier"] == 2.0
    assert record.costs["stress_slippage_multiplier"] == 3.0
    assert record.costs["fee_per_side"] == pytest.approx(0.002)
    assert record.costs["slippage_per_side"] == pytest.approx(0.0015)

    # the reference needs 30 trades (governance.yaml suspension.min_reference_trades); this
    # flat store has none: refused, nothing recorded
    reference = ("reference", "--strategy", KEY, "--from", "20250106", "--now", NOW.isoformat())
    code, out = _run(capsys, root, *reference)
    assert code == 1 and out == {"refused": "reference has 0 trades; at least 30 needed"}
    assert ledger.latest(GovernanceEvidence, kind="one_slot_reference") is None

    # ... and with enough trades it is recorded on the allowlisted pairs over the in-sample range
    from trading_system.research.screener.engine import SimTrade

    seen: dict[str, Any] = {}

    def fake_one_slot(bases: Any, strategy: Any, params: Any, costs: Any, start: datetime,
                      end: datetime, *rest: Any) -> list[SimTrade]:  # fmt: skip
        seen.update(pairs=sorted(bases), start=start, end=end, costs=costs)
        t = START + timedelta(days=1)
        return [
            SimTrade(
                "ETH/USDT", KEY, "TREND_UP", "UNCERTAIN", t, t, t, 1.0, 1.0, 0.9, 0.1, 0.5, "stop"
            )
        ] * 30

    monkeypatch.setattr(gov, "one_slot", fake_one_slot)
    code, out = _run(capsys, root, *reference)
    assert code == 0, out
    record = ledger.latest(GovernanceEvidence, kind="one_slot_reference")
    assert record is not None and out["trades"] == 30 and out["evidence_id"] == str(record.id)
    assert record.spec_hash == identity(ledger, row)
    assert seen["pairs"] == PAIRS == record.pairs  # the whole allowlist
    assert seen["start"] == START and seen["end"] == datetime(2025, 3, 3, tzinfo=UTC)
    assert seen["costs"].fee_per_side == 0.001


def test_reference_from_in_the_holdout_reads_nothing(
    env: tuple[Ledger, Path], capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, root = env
    read: list[str] = []
    monkeypatch.setattr(data_module, "load_frames", lambda *a, **k: read.append("frames"))
    code, out = _run(
        capsys, root, "reference", "--strategy", KEY, "--from", "20250401", "--now", NOW.isoformat()
    )
    assert code == 1 and read == []
    assert out["refused"] == "start 2025-04-01 is not before the end 2025-03-03"
    assert ledger.latest(GovernanceEvidence) is None


def test_forward_refuses_when_not_suspended_and_reads_nothing(
    env: tuple[Ledger, Path], capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, root = env
    read: list[str] = []
    monkeypatch.setattr(data_module, "load_bases", lambda *a, **k: read.append("bases"))
    code, out = _run(capsys, root, "forward", "--strategy", KEY, "--now", NOW.isoformat())
    assert code == 1 and "not SUSPENDED" in out["refused"] and read == []


def test_forward_refuses_when_the_registry_no_longer_matches_the_row(
    env: tuple[Ledger, Path], capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, root = env
    _suspend(ledger, START + timedelta(days=20))
    real = cli._registry_target

    def changed(config_dir: Path, key: str) -> Any:
        target = real(config_dir, key)
        target.spec_hash = "e" * 64
        return target

    monkeypatch.setattr(cli, "_registry_target", changed)
    code, out = _run(capsys, root, "forward", "--strategy", KEY, "--now", NOW.isoformat())
    assert code == 1 and "no longer the suspended spec" in out["refused"]
    assert ledger.latest(GovernanceEvidence) is None


@pytest.mark.parametrize("command", ["reference", "forward"])
def test_unknown_strategy_is_refused(command: str, env: tuple[Ledger, Path], capsys: Any) -> None:
    _ledger, root = env
    code, out = _run(capsys, root, command, "--strategy", "nope", "--now", NOW.isoformat())
    assert code == 1 and "unknown strategy 'nope'" in out["refused"]


def _refused(capsys: Any, ledger: Ledger, root: Path, command: str, now: datetime = END) -> str:
    argv = [command, "--strategy", KEY]
    if command == "reference":
        argv += ["--from", "20250106", "--now", NOW.isoformat()]
    else:
        argv += ["--now", now.isoformat()]
    code, out = _run(capsys, root, *argv)
    assert code == 1 and list(out) == ["refused"], out
    assert ledger.latest(GovernanceEvidence) is None
    return str(out["refused"])


def _restore(root: Path, symbol: str, start: datetime, end: datetime) -> None:
    """Replace the stored candles of ``symbol`` with ``[start, end)``."""
    shutil.rmtree(root / "klines" / "interval=1h" / f"symbol={symbol}")
    if start < end:
        put_hourly(ResearchStore(root), symbol, start, end, quote_volume=1e7)


@pytest.mark.parametrize("command", ["reference", "forward"])
@pytest.mark.parametrize(
    ("start", "end"),
    [
        (START, START),  # not stored
        (START + timedelta(days=30), END),  # begins inside the range
        (START, END - timedelta(days=2)),  # ends early
    ],
)
def test_btc_must_cover_the_range(
    command: str,
    start: datetime,
    end: datetime,
    env: tuple[Ledger, Path],
    capsys: Any,
) -> None:
    ledger, root = env
    _suspend(ledger, START + timedelta(days=20))
    _restore(root, "BTCUSDT", start, end)
    assert "BTC/USDT has no candles covering" in _refused(capsys, ledger, root, command)


def test_reference_refuses_an_allowlisted_pair_not_stored(
    env: tuple[Ledger, Path], capsys: Any
) -> None:
    ledger, root = env
    _restore(root, "SOLUSDT", START, START)
    assert _refused(capsys, ledger, root, "reference") == (
        "allowlisted pairs not in the store: SOL/USDT"
    )


@pytest.mark.parametrize(
    ("command", "start", "end"),
    [
        ("reference", START, END - timedelta(days=1, hours=1)),
        # stopped before the warm-up window: left out of the frames, still stale
        ("reference", START - timedelta(days=90), START - timedelta(days=60)),
        ("forward", START, END - timedelta(days=1, hours=1)),
        # a current member with nothing left in the loaded window
        ("forward", START - timedelta(days=90), START - timedelta(days=60)),
    ],
)
def test_stale_candles_are_refused(
    command: str,
    start: datetime,
    end: datetime,
    env: tuple[Ledger, Path],
    capsys: Any,
) -> None:
    ledger, root = env
    _suspend(ledger, START + timedelta(days=20))
    _restore(root, "ETHUSDT", start, end)
    reason = _refused(capsys, ledger, root, command)
    assert reason.startswith("candles of ETH") and "end more than a day before" in reason


def test_a_later_listing_and_a_last_day_gap_are_accepted(
    env: tuple[Ledger, Path], capsys: Any
) -> None:
    ledger, root = env
    _restore(root, "SOLUSDT", START + timedelta(days=30), END)
    _restore(root, "ADAUSDT", END, END + timedelta(days=5))  # listed after the range
    _restore(root, "ETHUSDT", START, END - timedelta(days=1) + timedelta(hours=1))
    argv = ("reference", "--strategy", KEY, "--from", "20250106", "--now", NOW.isoformat())
    code, out = _run(capsys, root, *argv)
    # past every coverage check: only the flat prices give no trades
    assert code == 1 and out == {"refused": "reference has 0 trades; at least 30 needed"}


@pytest.mark.parametrize("command", ["reference", "forward"])
def test_a_gap_in_btc_inside_the_range_is_refused(
    command: str, env: tuple[Ledger, Path], capsys: Any
) -> None:
    ledger, root = env
    _suspend(ledger, START + timedelta(days=20))
    _restore(root, "BTCUSDT", START, START + timedelta(days=30))
    put_hourly(ResearchStore(root), "BTCUSDT", START + timedelta(days=32), END, quote_volume=1e7)
    assert "BTC/USDT has a gap of more than a day" in _refused(capsys, ledger, root, command)


def test_forward_accepts_a_former_member_that_stopped_and_keeps_its_open_loser(
    env: tuple[Ledger, Path], capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, root = env
    store = ResearchStore(root)
    _suspend(ledger, START + timedelta(days=20))
    # SOL was a member until the week before the last one; its candles stop on day 40
    for week in range(8):
        monday = (START + timedelta(days=7 * week)).date()
        select_module._path(store, monday).unlink()
        save_week(store, monday, ["ETHUSDT", "SOLUSDT"] if week < 7 else ["ETHUSDT"])
    stopped = START + timedelta(days=40)
    _restore(root, "SOLUSDT", START, stopped)
    monkeypatch.setattr(select_module, "universe_members", lambda _store: ["ETHUSDT", "SOLUSDT"])
    real = cli._registry_target
    # one signal, ten candles before SOL's last one (rows count from START), held for 24 h
    scripted = sk.strategy(
        {950: (98.0, None)},
        path="vector",
        exits=[{"block": "time_stop", "args": {"hours": "$max_hours"}}],
        max_hours=24,
    )
    scripted.regimes = frozenset(RegimeLabel)  # flat prices: whatever the regime

    def target_with_script(config_dir: Path, key: str) -> Any:
        target = real(config_dir, key)
        target.strategy = scripted
        target.params = sk.params(scripted.doc)
        return target

    monkeypatch.setattr(cli, "_registry_target", target_with_script)
    code, out = _run(capsys, root, "forward", "--strategy", KEY, "--now", END.isoformat())
    assert code == 0, out
    record = ledger.latest(GovernanceEvidence, kind="forward_test")
    assert record is not None and record.costs["open_at_end_dropped"] == 0
    sol = [t for t in record.trades if t["pair"] == "SOL/USDT"]
    assert len(sol) == 1 and sol[0]["r"] < 0  # flat prices: the costs make it a loser
    assert datetime.fromisoformat(sol[0]["closed"]) == stopped - timedelta(hours=1)


# --- the research service's daily job ----------------------------------------------------


def _job(ledger: Ledger, root: Path) -> Any:
    return cli._governance_evidence_job(ROOT / "config", ledger, ResearchStore(root))


def _advance(ledger: Ledger, to: StrategyStatus) -> StrategyDefinition:
    item = load_registry(ROOT / "config" / "strategies", START)[KEY]
    ledger.record(item.config_version)
    row = ledger.record(item.definition)
    path = (StrategyStatus.SCREENED, StrategyStatus.CONFIRMED, StrategyStatus.PAPER)
    for hours, status in enumerate(path[: path.index(to) + 1], 1):
        row = apply_transition(
            ledger,
            row,
            status,
            trigger="owner",
            rule="test.rule",
            reason="test",
            evidence={},
            stamp=RuleStamp(None, False, None),
            event_kind="strategy.changed",
            now=START + timedelta(hours=hours),
        )[0]
    return row


def test_the_service_job_records_the_forward_test(env: tuple[Ledger, Path]) -> None:
    ledger, root = env
    _suspend(ledger, START + timedelta(days=20))
    result = _job(ledger, root)(END)
    assert result.ok, result.summary
    record = ledger.latest(GovernanceEvidence, kind="forward_test")
    assert record is not None and record.recorded_at == END and record.pairs == ["ETH/USDT"]
    assert f"{KEY} forward test" in result.summary


def test_the_service_job_notes_coverage_refusals(env: tuple[Ledger, Path]) -> None:
    ledger, root = env
    _advance(ledger, StrategyStatus.CONFIRMED)
    _restore(root, "SOLUSDT", START, START)
    result = _job(ledger, root)(NOW)
    assert result.ok and not result.alerts, result.summary
    assert "allowlisted pairs not in the store: SOL/USDT" in result.summary
    assert ledger.latest(GovernanceEvidence) is None


def test_the_service_job_refuses_a_registry_module_that_is_not_the_rows_spec(
    env: tuple[Ledger, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, root = env
    _advance(ledger, StrategyStatus.CONFIRMED)
    real = cli._registry_target

    def changed(config_dir: Path, key: str) -> Any:
        target = real(config_dir, key)
        target.spec_hash = "e" * 64
        return target

    monkeypatch.setattr(cli, "_registry_target", changed)
    result = _job(ledger, root)(NOW)
    assert result.ok and "no longer the ledger's spec" in result.summary
    assert ledger.latest(GovernanceEvidence) is None


def test_the_service_job_runs_parity_over_the_in_sample_history(
    env: tuple[Ledger, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger, root = env
    row = _advance(ledger, StrategyStatus.PAPER)
    seen: dict[str, Any] = {}

    def fake_parity_run(
        args: Any, store: Any, config_dir: Path, ledger: Ledger, target: Any,
        span: tuple[datetime, datetime], now: datetime, gate: Any,
    ) -> int:  # fmt: skip
        seen.update(args=args, target=target, span=span, gate=gate)
        ledger.record(
            ParityCheck(
                recorded_at=now,
                spec_hash=target.spec_hash,
                strategy_key=target.key,
                version=target.version,
                data_from=span[0],
                data_to=span[1],
                passed=False,
                metrics={},
                report_path="r.json",
                report_sha256="0" * 64,
            )
        )
        return 1  # a failed check is still a recorded one

    monkeypatch.setattr(cli, "_parity_run", fake_parity_run)
    job = _job(ledger, root)
    result = job(NOW)
    assert result.ok, result.summary
    assert f"{KEY} parity (failed)" in result.summary
    assert seen["target"].spec_hash == identity(ledger, row) and seen["target"].confirmable
    assert seen["span"] == (datetime(2023, 1, 2, tzinfo=UTC), END)  # history_from, in-sample end
    args = seen["args"]
    assert args.pairs is None and args.out == Path("reports")
    assert args.config == ROOT / "config" / "freqtrade" / "config.json"
    seen.clear()
    assert job(NOW + timedelta(days=1)).ok and not seen  # once for this in-sample end


def test_reference_refused_without_usable_governance_rules(
    env: tuple[Ledger, Path], capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reference length comes from the rules (D-76); without usable rules: refused."""
    from trading_system.governance import decisions

    ledger, root = env
    monkeypatch.setattr(decisions, "risk_rule_sets", lambda state: [])
    argv = ("reference", "--strategy", KEY, "--from", "20250106", "--now", NOW.isoformat())
    code, out = _run(capsys, root, *argv)
    assert code == 1 and out == {
        "refused": "governance rules unusable: the one-slot reference length cannot be checked"
    }
    assert ledger.latest(GovernanceEvidence, kind="one_slot_reference") is None

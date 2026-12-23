"""The autonomous governance job (ops, replaces the D-39 drift pause): promotion is frozen
unless every signature holds; suspension and retirement always run; the job never writes
config, orders or decisions; two promotions can never both reach PAPER."""

from __future__ import annotations

import json
import shutil
import statistics
import uuid
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from sqlalchemy import insert
from test_promotion_flow import CELLS, ITEM, SPEC, STAMP, T0, seed, write_report
from unsigned import strip_signatures

from trading_system.config.risk import load_risk_config
from trading_system.domain.decisions import RiskDecision, TradeProposal
from trading_system.domain.enums import StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.execution import Order
from trading_system.domain.governance import (
    REFERENCE_ENGINE,
    GovernanceEvidence,
    StrategyTransition,
    trades_digest,
)
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.domain.research import ParityCheck, ResearchTrial
from trading_system.evidence import calibration as cal
from trading_system.evidence.calibration import set_hash_line
from trading_system.evidence.gate import load_gate
from trading_system.evidence.trials import spec_hash
from trading_system.governance import owner, signing
from trading_system.governance import rulebook as rb
from trading_system.governance import rules as gr
from trading_system.governance.adoption import AdoptionCalibration
from trading_system.governance.replay import REPLAY_RUNS, AveragedReplay
from trading_system.governance.states import TransitionRefused, apply_transition
from trading_system.integrations.freqtrade.guard import load_allowlist
from trading_system.intelligence.evaluation.trades import TradeOutcome
from trading_system.ops import governance as gov
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger, _table, to_row
from trading_system.risk import controls
from trading_system.strategies import promotion as pr
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[2]
KEY = "trend-pullback"
OTHER = "range-reversion"
ALLOW = load_allowlist(ROOT / "config/freqtrade/pairs.json")
PAPER_AT = T0 + timedelta(seconds=2)
H = timedelta(hours=1)
CELL_ROWS = [
    {
        "trend": "TREND_UP",
        "volatility": "LOW_VOLATILITY",
        "mean_r": 0.2,
        "trades": 30,
        "lower_bound_r": 0.1,
    }
]
# what research records on a forward test: gate.yaml's in-sample stress multipliers
STRESS = {"stress_fee_multiplier": 2.0, "stress_slippage_multiplier": 3.0}


# --- fixtures and builders --------------------------------------------------------------


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    yield Ledger(engine)
    engine.dispose()


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    cfg = tmp_path / "config"
    shutil.copytree(ROOT / "config", cfg)
    strip_signatures(cfg)
    return cfg


@pytest.fixture
def paths(config_dir: Path, tmp_path: Path) -> gov.GovernancePaths:
    return gov.GovernancePaths(config_dir, tmp_path / "reports")


def _risk(config_dir: Path) -> tuple[Any, Any]:
    risk = load_risk_config(config_dir / "risk/provisional.yaml")
    return risk.max_drawdown, risk.risk_per_trade


def sign_gate(config_dir: Path) -> None:
    path = config_dir / "intelligence/gate.yaml"
    gate = load_gate(path)
    set_hash_line(path, "calibration_sha256", gate.calibration_key(*_risk(config_dir)))
    set_hash_line(path, "approved_sha256", gate.thresholds_sha256())


def sign_rules(config_dir: Path, ledger: Ledger, at: datetime = T0 - H) -> None:
    """The owner's signature on the tmp rules: the hash line and the ledger event."""
    path = config_dir / "intelligence/governance.yaml"
    rules = gr.load_rules(path)
    set_hash_line(path, "approved_sha256", rules.rules_sha256(), fields=("approved_sha256",))
    gate = load_gate(config_dir / "intelligence/gate.yaml")
    payload = gr.signed_payload(rules) | {"gate_thresholds_sha256": gate.thresholds_sha256()}
    ledger.record(SystemEvent(recorded_at=at, kind=gr.SIGNED, payload=payload))


def open_all(config_dir: Path, ledger: Ledger) -> None:
    sign_gate(config_dir)
    sign_rules(config_dir, ledger)


def trade_rows(n: int, start: datetime, pair: str = "BTC/USDT") -> list[dict[str, Any]]:
    """+2, +2, -1 repeating (mean 1 R), spread evenly over four weeks."""
    step = timedelta(days=28) / n
    return [
        {
            "pair": pair,
            "closed": (start + (i + 1) * step).isoformat(),
            "r": -1.0 if i % 3 == 2 else 2.0,
        }
        for i in range(n)
    ]


def evidence_row(
    kind: str,
    start: datetime,
    *,
    n: int,
    spec: str = SPEC,
    key: str = KEY,
    version: str = ITEM.definition.version,
    recorded_at: datetime | None = None,
    engine: str = REFERENCE_ENGINE,
    pairs: list[str] | None = None,
    costs: dict[str, Any] | None = None,
) -> GovernanceEvidence:
    """Evidence as research records it: the current engine over the full allowlist, a forward
    test with gate.yaml's stress multipliers."""
    trades = trade_rows(n, start)
    if costs is None:
        costs = dict(STRESS) if kind == "forward_test" else {}
    return GovernanceEvidence(
        recorded_at=recorded_at or start + timedelta(days=30),
        kind=kind,  # type: ignore[arg-type]
        spec_hash=spec,
        strategy_key=key,
        version=version,
        data_from=start,
        data_to=start + timedelta(days=29),
        costs=costs,
        pairs=list(ALLOW if pairs is None else pairs),
        trades=trades,
        trades_sha256=trades_digest(trades),
        engine_version=engine,
    )


def reference(ledger: Ledger) -> GovernanceEvidence:
    start = T0 - timedelta(days=200)
    return ledger.record(evidence_row("one_slot_reference", start, n=90, recorded_at=T0))


def parity(
    ledger: Ledger, at: datetime, *, share: float = 1.0, pairs: list[str] | None = None
) -> ParityCheck:
    return ledger.record(
        ParityCheck(
            recorded_at=at,
            spec_hash=SPEC,
            strategy_key=KEY,
            version=ITEM.definition.version,
            data_from=T0 - timedelta(days=90),
            data_to=T0,
            passed=share == 1.0,
            metrics={
                "screener_trades": 60,
                "freqtrade_trades": 60,
                "matched": round(60 * share),
                "match_share": share,
                "expectancy_screener_r": 0.2,
                "expectancy_freqtrade_r": 0.2,
                "expectancy_diff_r": 0.0,
                "pairs": list(ALLOW if pairs is None else pairs),
            },
            report_path="/nowhere/parity.json",
            report_sha256="e" * 64,
        )
    )


def trial(ledger: Ledger, *, trades: int = 40, expectancy: float = 0.3) -> ResearchTrial:
    return ledger.record(
        ResearchTrial(
            recorded_at=T0,
            spec_hash=SPEC,
            strategy_key=KEY,
            version=ITEM.definition.version,
            config_hash=ITEM.config_version.config_hash,
            family=KEY,
            data_from=T0 - timedelta(days=900),
            data_to=T0 - timedelta(days=200),
            engine="freqtrade",
            selecting=True,
            metrics={"trades": trades, "expectancy_r": expectancy},
            daily_r_sha256="f" * 64,  # the report's own run: not an extra trial for the gate
        )
    )


def paper(ledger: Ledger, *, with_reference: bool = True) -> StrategyDefinition:
    """trend-pullback promoted to PAPER at ``PAPER_AT``."""
    row = seed(ledger, reference=False)
    if with_reference:
        reference(ledger)
    new, _ = apply_transition(
        ledger,
        row,
        StrategyStatus.PAPER,
        trigger="owner",
        rule="owner.promote",
        reason="test",
        evidence={},
        stamp=STAMP,
        event_kind=pr.PROMOTED,
        event_payload={"cells": CELL_ROWS},
        now=PAPER_AT,
    )
    return new


def outcomes(
    row: StrategyDefinition, n: int, start: datetime, r: float = -2.0
) -> list[TradeOutcome]:
    """``n`` closed trades of ``r`` each. 20 of the default -2 R give a shortfall tally of
    40 R, above the threshold for the test reference (15.5 x its SD 1.42 R = 22.04 R)."""
    return [
        TradeOutcome(
            score=1.0,
            r_multiple=r,
            strategy_key=row.strategy_key,
            regime="TREND_UP",
            version=row.version,
            closed_at=start + timedelta(minutes=i + 1),
            definition_id=row.id,
        )
        for i in range(n)
    ]


def feed(monkeypatch: pytest.MonkeyPatch, trades: list[TradeOutcome]) -> None:
    monkeypatch.setattr(gov, "trade_outcomes", lambda _ledger: trades)


def run(
    ledger: Ledger, paths: gov.GovernancePaths, at: datetime, keys: list[str] | None = None
) -> gov.GovernanceRun:
    return gov.run_once(ledger, keys or [KEY], paths, at)


def current(ledger: Ledger, key: str = KEY) -> StrategyDefinition:
    row = ledger.latest(StrategyDefinition, strategy_key=key)
    assert row is not None
    return row


def suspended_at(ledger: Ledger, key: str = KEY) -> datetime:
    row = current(ledger, key)
    assert row.status is StrategyStatus.SUSPENDED
    return row.recorded_at


def suspend_by_rules(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch, at: datetime
) -> StrategyDefinition:
    """The PAPER row loses 20 trades of -2 R in a row and the job suspends it at ``at``."""
    row = current(ledger)
    feed(monkeypatch, outcomes(row, 20, at - 10 * H))
    result = run(ledger, paths, at)
    assert [t.rule for t in result.transitions] == ["suspend.expectancy"]
    return current(ledger)


# --- promotion is frozen unless every signature holds -----------------------------------


def test_unsigned_no_forward_transition(ledger: Ledger, paths: gov.GovernancePaths) -> None:
    seed(ledger, confirmed=False)
    trial(ledger)
    result = run(ledger, paths, T0 + H)
    assert current(ledger).status is StrategyStatus.DRAFT
    assert result.transitions == []
    assert any("governance rules not signed" in r for r in result.frozen)
    assert pr.UNSIGNED in result.frozen
    assert result.alerts == []  # freeze reasons are a note, never an alert
    job = gov.governance_job(ledger, lambda: [KEY], paths)(T0 + 2 * H)
    assert job.ok and job.summary.count("promotion frozen") == 1
    assert "governance rules not signed" in job.summary


def _passing_replay(rules: gr.GovernanceRules) -> AveragedReplay:
    return AveragedReplay(
        rules_sha256=rules.rules_sha256(),
        replays=REPLAY_RUNS,
        first_seed=rules.replay.seed,
        runs=rules.replay.runs,
        trades_per_run=312,
        mean_detections=float(rules.replay.runs),
        mean_false_suspensions=0.0,
        mean_early_suspensions=0.0,
        seeds_passing=REPLAY_RUNS,
        retirement_checks={"suspended_twice": True, "suspended_days": True},
        per_seed=[],
        passed=True,
        failed=[],
    )


def _passing_adoption(rules: gr.GovernanceRules) -> AdoptionCalibration:
    return AdoptionCalibration(rules.rules_sha256(), 100, 0, 0, 100, True, [])


def test_signed_but_gate_unsigned_still_frozen(
    ledger: Ledger,
    paths: gov.GovernancePaths,
    config_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rb, "averaged_replay", _passing_replay)
    monkeypatch.setattr(rb, "calibrate_adoption", _passing_adoption)
    gate_path = config_dir / "intelligence/gate.yaml"
    gate = load_gate(gate_path)
    max_dd, per_trade = _risk(config_dir)
    result = cal.CalibrationResult(
        null_single_pass=0,
        null_best_of_50_pass=0,
        null_clustered_pass=0,
        power_pass=900,
        runs=1000,
        thresholds_sha256=gate.thresholds_sha256(),
        risk_max_drawdown=str(max_dd),
        risk_per_trade=str(per_trade),
        calibration_sha256=gate.calibration_key(max_dd, per_trade),
        passed=True,
    )
    cal.record_calibration(gate_path, result)
    report = cal.write_reports(load_gate(gate_path), result, 0, tmp_path / "cal", T0)[0]
    book = tmp_path / "RULEBOOK.md"
    book.write_bytes(rb.generate(config_dir, report)[0].encode())
    signing.sign_rules(config_dir, book, report, ledger, T0 - H)
    seed(ledger, confirmed=False)
    trial(ledger)
    out = run(ledger, paths, T0 + H)
    assert out.frozen == [pr.UNSIGNED]  # the rules are signed, the gate is not
    assert current(ledger).status is StrategyStatus.DRAFT and out.transitions == []


def test_end_to_end_frozen_today(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed(ledger)  # CONFIRMED with a reference, a parity check and a holdout access
    validation = paths.reports_dir / "validation"
    validation.mkdir(parents=True)
    write_report(validation)
    feed(monkeypatch, [])
    for hours in (1, 2, 3):
        out = run(ledger, paths, T0 + hours * H)
        assert out.transitions == [] and out.frozen
    assert current(ledger).status is StrategyStatus.CONFIRMED


def test_signed_open_advances_one_step_per_run(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    seed(ledger, confirmed=False)  # DRAFT, with a reference and a holdout access
    screen = trial(ledger)
    check = parity(ledger, T0 + timedelta(seconds=1))
    validation = paths.reports_dir / "validation"
    validation.mkdir(parents=True)
    report = write_report(validation)
    feed(monkeypatch, [])

    steps = []
    for hours in (1, 2, 3):
        out = run(ledger, paths, T0 + hours * H)
        assert out.frozen == []
        assert len(out.transitions) == 1
        steps.append(out.transitions[0])
    assert [(t.from_status, t.to_status) for t in steps] == [
        (StrategyStatus.DRAFT, StrategyStatus.SCREENED),
        (StrategyStatus.SCREENED, StrategyStatus.CONFIRMED),
        (StrategyStatus.CONFIRMED, StrategyStatus.PAPER),
    ]
    assert [t.rule for t in steps] == ["screen.trial", "confirm.parity", "promote.gate"]
    assert all(t.rules_signed is True and t.trigger == "rules" for t in steps)
    assert steps[0].evidence["trial_id"] == str(screen.id)
    assert steps[1].evidence["parity_check_id"] == str(check.id)
    import hashlib

    assert steps[2].evidence["report_sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert current(ledger).status is StrategyStatus.PAPER
    event = ledger.latest_event([pr.PROMOTED])
    assert event is not None and event.payload["report"] == report.name
    # dry-run ranking now uses the stored regime cells
    assert {e.strategy_key for e in pr.evidence_for(ledger, [current(ledger)]).entries} == {KEY}
    out = run(ledger, paths, T0 + 4 * H)
    assert out.transitions == []  # nothing further: one step per run, and PAPER is the end


def test_narrowed_parity_does_not_confirm(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path
) -> None:
    open_all(config_dir, ledger)
    row = seed(ledger, confirmed=False, parity=False)
    ledger.record(
        StrategyDefinition.model_validate(
            row.model_dump()
            | {"id": uuid.uuid4(), "recorded_at": T0 + H, "status": StrategyStatus.SCREENED}
        )
    )
    parity(ledger, T0 + timedelta(seconds=1), pairs=["BTC/USDT"])
    out = run(ledger, paths, T0 + 2 * H)
    assert current(ledger).status is StrategyStatus.SCREENED and out.transitions == []
    assert any("no parity check" in n for n in out.notes)


def test_kill_switch_freezes_promotion_not_suspension(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    row = paper(ledger)
    controls.set_emergency_stop(ledger, True, "test", T0 + H)
    feed(monkeypatch, outcomes(row, 20, T0 + H))
    out = run(ledger, paths, T0 + 2 * H)
    assert "kill switch is on" in out.frozen
    assert [t.rule for t in out.transitions] == ["suspend.expectancy"]


# --- suspension ---------------------------------------------------------------------------


def test_suspends_above_shortfall_threshold_unsigned(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = paper(ledger)
    ref = ledger.latest(GovernanceEvidence, kind="one_slot_reference")
    assert ref is not None
    feed(monkeypatch, outcomes(row, 19, T0 + H))
    assert run(ledger, paths, T0 + 2 * H).transitions == []  # 19 < 20 trades
    feed(monkeypatch, outcomes(row, 20, T0 + H))
    out = run(ledger, paths, T0 + 3 * H)
    assert [t.rule for t in out.transitions] == ["suspend.expectancy"]
    t = out.transitions[0]
    assert (t.from_status, t.to_status, t.trigger) == (
        StrategyStatus.PAPER,
        StrategyStatus.SUSPENDED,
        "rules",
    )
    assert t.rules_signed is False
    assert t.evidence["n"] == 20 and t.evidence["mean_r"] == -2.0
    assert "p5_r" not in t.evidence
    sigma = statistics.stdev(r.r for r in ref.trade_rs())
    assert t.evidence["sigma_ref"] == pytest.approx(sigma)
    assert t.evidence["cusum_r"] == 40.0
    assert t.evidence["threshold_r"] == pytest.approx(15.5 * sigma)
    assert 22.0 < t.evidence["threshold_r"] < 22.1
    assert t.evidence["reference_id"] == str(ref.id) and t.evidence["reference_trades"] == 90
    assert t.evidence["parity_check_id"] is None
    assert [c["rule"] for c in t.evidence["checks"]] == ["suspend.expectancy"]
    assert current(ledger).status is StrategyStatus.SUSPENDED
    event = ledger.latest_event(["strategy.suspended"])
    assert event is not None and event.payload["transition_id"] == str(t.id)
    [alert] = out.alerts
    assert alert.level == "critical" and alert.key == f"governance.{KEY}"
    assert alert.text.startswith(f"{KEY} {row.version} SUSPENDED (suspend.expectancy): ")
    assert alert.text.endswith(". It opens no new trades.")
    # a SUSPENDED strategy has no evidence: it scores <= 0 and is never selected
    assert pr.evidence_for(ledger, [current(ledger)]).entries == ()


def test_missing_reference_suspends(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger, with_reference=False)
    feed(monkeypatch, [])
    out = run(ledger, paths, T0 + H)
    assert [t.rule for t in out.transitions] == ["suspend.no_reference"]
    assert out.transitions[0].evidence["reference_id"] is None


def test_corrupt_reference_counts_as_missing(
    ledger: Ledger, ledger_url: str, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger, with_reference=False)
    row = to_row(evidence_row("one_slot_reference", T0 - timedelta(days=200), n=30))
    row["trades_sha256"] = "0" * 64  # stored trades no longer match their hash
    engine = make_engine(ledger_url)
    with engine.begin() as conn:
        conn.execute(insert(_table(GovernanceEvidence)).values(**row))
    engine.dispose()
    feed(monkeypatch, [])
    out = run(ledger, paths, T0 + 40 * 24 * H)
    assert [t.rule for t in out.transitions] == ["suspend.no_reference"]
    assert current(ledger).status is StrategyStatus.SUSPENDED


def test_parity_failure_after_entry_suspends(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger)
    check = parity(ledger, PAPER_AT + H, share=0.5)
    feed(monkeypatch, [])
    out = run(ledger, paths, PAPER_AT + 2 * H)
    assert [t.rule for t in out.transitions] == ["suspend.parity"]
    assert out.transitions[0].evidence["parity_check_id"] == str(check.id)


def test_parity_before_entry_ignored(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger)
    parity(ledger, PAPER_AT - timedelta(seconds=1), share=0.5)
    feed(monkeypatch, [])
    assert run(ledger, paths, PAPER_AT + H).transitions == []
    assert current(ledger).status is StrategyStatus.PAPER


def test_narrowed_parity_failure_after_entry_suspends(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger)
    check = parity(ledger, PAPER_AT + H, share=0.5, pairs=["BTC/USDT", "ETH/USDT"])
    feed(monkeypatch, [])
    out = run(ledger, paths, PAPER_AT + 2 * H)
    assert [t.rule for t in out.transitions] == ["suspend.parity"]
    assert out.transitions[0].evidence["parity_check_id"] == str(check.id)
    assert out.transitions[0].evidence["full_parity_check_id"] is None


def test_narrowed_pass_newer_than_failing_full_check_still_suspends(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger)
    full = parity(ledger, PAPER_AT + H, share=0.5)
    narrowed = parity(ledger, PAPER_AT + 2 * H, pairs=["BTC/USDT", "ETH/USDT"])  # passes
    feed(monkeypatch, [])
    out = run(ledger, paths, PAPER_AT + 3 * H)
    assert [t.rule for t in out.transitions] == ["suspend.parity"]
    evidence = out.transitions[0].evidence
    assert evidence["parity_check_id"] == str(narrowed.id)
    assert evidence["full_parity_check_id"] == str(full.id)


def _loosen(config_dir: Path) -> None:
    path = config_dir / "intelligence/governance.yaml"
    text = path.read_text()
    assert "min_dry_run_trades: 20" in text and 'threshold_sd: "15.5"' in text
    text = text.replace("min_dry_run_trades: 20", "min_dry_run_trades: 500")
    path.write_text(text.replace('threshold_sd: "15.5"', 'threshold_sd: "1000"'))


def test_edited_rules_still_suspend_with_signed_snapshot(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sign_rules(config_dir, ledger)
    _loosen(config_dir)  # an unsigned edit: the file alone would never suspend
    row = paper(ledger)
    feed(monkeypatch, outcomes(row, 20, T0 + H))
    out = run(ledger, paths, T0 + 2 * H)
    assert [t.rule for t in out.transitions] == ["suspend.expectancy"]
    assert out.transitions[0].rules_signed is False
    assert any("not signed" in r for r in out.frozen)


def test_unusable_rules_still_suspend(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sign_rules(config_dir, ledger)
    (config_dir / "intelligence/governance.yaml").unlink()
    row = paper(ledger)
    feed(monkeypatch, outcomes(row, 20, T0 + H))
    out = run(ledger, paths, T0 + 2 * H)
    assert [t.rule for t in out.transitions] == ["suspend.expectancy"]
    assert out.frozen[0].startswith("governance rules unusable: ")
    assert out.conditions["governance.rules"].level == "critical"


def test_unusable_rules_without_snapshot_suspend_paper(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (config_dir / "intelligence/governance.yaml").write_text("screen: [not, a, rule]\n")
    paper(ledger)
    feed(monkeypatch, [])
    out = run(ledger, paths, T0 + H)
    assert [t.rule for t in out.transitions] == ["suspend.rules_unusable"]
    assert current(ledger).status is StrategyStatus.SUSPENDED
    assert out.conditions["governance.rules"].level == "critical"
    # no usable retirement values: it stays SUSPENDED (no trades), never retired or reinstated
    since = suspended_at(ledger)
    ledger.record(evidence_row("forward_test", since, n=60))
    out = run(ledger, paths, since + timedelta(days=400))
    assert out.transitions == [] and current(ledger).status is StrategyStatus.SUSPENDED


def test_unusable_snapshot_suspends_paper(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger.record(SystemEvent(recorded_at=T0 - H, kind=gr.SIGNED, payload={"rules": {}}))
    paper(ledger)
    feed(monkeypatch, [])
    out = run(ledger, paths, T0 + H)
    assert [t.rule for t in out.transitions] == ["suspend.rules_unusable"]


def test_snapshot_signed_with_the_percentile_rule_suspends_paper(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rules signed under 12.0 (percentile suspension, D-82 replaced it) cannot be evaluated:
    no strategy keeps trading on them."""
    old = yaml.safe_load((config_dir / "intelligence/governance.yaml").read_text())
    del old["approved_sha256"]
    old["suspension"] = {
        "min_dry_run_trades": 20,
        "percentile": "0.05",
        "bootstrap_samples": 10000,
        "seed": 0,
    }
    payload = {
        "rules": old,
        "governance_code_version": "12.0",
        "rules_sha256": gr.snapshot_sha256(old, "12.0"),
    }
    ledger.record(SystemEvent(recorded_at=T0 - H, kind=gr.SIGNED, payload=payload))
    row = paper(ledger)
    feed(monkeypatch, outcomes(row, 5, T0 + H, r=2.0))  # winning: the file alone would not fire
    out = run(ledger, paths, T0 + 2 * H)
    assert [t.rule for t in out.transitions] == ["suspend.rules_unusable"]
    assert gr.UNUSABLE_SNAPSHOT in out.transitions[0].reason


def test_shortfall_evidence_without_expectancy_firing(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = paper(ledger)
    parity(ledger, PAPER_AT + H, share=0.5)
    feed(monkeypatch, outcomes(row, 3, PAPER_AT + H))
    out = run(ledger, paths, PAPER_AT + 2 * H)
    assert [t.rule for t in out.transitions] == ["suspend.parity"]
    evidence = out.transitions[0].evidence
    assert (evidence["n"], evidence["cusum_r"]) == (3, 6.0)
    assert 22.0 < evidence["threshold_r"] < 22.1 and evidence["sigma_ref"] > 1.4


def test_error_while_evaluating_live_suspends(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger)

    def broken(_ledger: Ledger) -> list[TradeOutcome]:
        raise RuntimeError("boom")

    monkeypatch.setattr(gov, "trade_outcomes", broken)
    out = run(ledger, paths, T0 + H)
    assert [t.rule for t in out.transitions] == ["suspend.error"]
    assert out.transitions[0].reason == "RuntimeError: boom"


# --- retirement ---------------------------------------------------------------------------


def test_second_suspension_retires(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger)
    first = suspend_by_rules(ledger, paths, monkeypatch, T0 + 20 * H)
    back, _ = apply_transition(
        ledger,
        first,
        StrategyStatus.PAPER,
        trigger="rules",
        rule="reinstate.forward",
        reason="test",
        evidence={},
        stamp=STAMP,
        event_kind="strategy.reinstated",
        now=T0 + 30 * H,
    )
    feed(monkeypatch, outcomes(back, 20, T0 + 31 * H))
    out = run(ledger, paths, T0 + 40 * H)
    assert [t.rule for t in out.transitions] == ["suspend.expectancy", "retire.suspended_twice"]
    assert current(ledger).status is StrategyStatus.RETIRED
    assert ledger.latest_event(["strategy.retired"]) is not None
    assert [a.text.split(" (")[0] for a in out.alerts] == [
        f"{KEY} {back.version} SUSPENDED",
        f"{KEY} {back.version} RETIRED",
    ]


def test_ninety_days_suspended_retires(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger)
    suspend_by_rules(ledger, paths, monkeypatch, T0 + 20 * H)
    since = suspended_at(ledger)
    assert run(ledger, paths, since + timedelta(days=89)).transitions == []
    out = run(ledger, paths, since + timedelta(days=90))
    assert [t.rule for t in out.transitions] == ["retire.suspended_days"]
    assert current(ledger).status is StrategyStatus.RETIRED


# --- reinstatement ------------------------------------------------------------------------


def test_reinstates_on_forward_evidence_when_open(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    paper(ledger)
    suspend_by_rules(ledger, paths, monkeypatch, T0 + 20 * H)
    since = suspended_at(ledger)
    ledger.record(evidence_row("forward_test", since - H, n=60))  # not after the suspension
    assert run(ledger, paths, since + timedelta(days=31)).transitions == []
    fwd = ledger.record(evidence_row("forward_test", since, n=60))
    out = run(ledger, paths, since + timedelta(days=32))
    assert [t.rule for t in out.transitions] == ["reinstate.forward"]
    t = out.transitions[0]
    assert (t.from_status, t.to_status) == (StrategyStatus.SUSPENDED, StrategyStatus.PAPER)
    assert t.evidence["forward_test_id"] == str(fwd.id) and t.rules_signed is True
    assert [a.level for a in out.alerts] == ["info"]
    assert current(ledger).status is StrategyStatus.PAPER
    # the original promotion's evidence carries on
    assert [e.strategy_key for e in pr.evidence_for(ledger, [current(ledger)]).entries] == [KEY]


def test_no_reinstatement_without_usable_reference(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    paper(ledger, with_reference=False)
    feed(monkeypatch, [])
    out = run(ledger, paths, T0 + H)
    assert [t.rule for t in out.transitions] == ["suspend.no_reference"]
    since = suspended_at(ledger)
    ledger.record(evidence_row("forward_test", since, n=60))  # would pass on its own
    out = run(ledger, paths, since + timedelta(days=31))
    assert out.transitions == [] and current(ledger).status is StrategyStatus.SUSPENDED
    assert any("no usable one-slot reference" in n for n in out.notes)
    reference(ledger)
    out = run(ledger, paths, since + timedelta(days=32))
    assert [t.rule for t in out.transitions] == ["reinstate.forward"]


def _reinstatable(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> datetime:
    """Promotion open, the strategy suspended by the rules, and a passing forward test."""
    open_all(config_dir, ledger)
    paper(ledger)
    suspend_by_rules(ledger, paths, monkeypatch, T0 + 20 * H)
    since = suspended_at(ledger)
    ledger.record(evidence_row("forward_test", since, n=60))
    return since


def test_failed_retirement_check_blocks_reinstatement(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    since = _reinstatable(ledger, paths, config_dir, monkeypatch)

    def broken(*_a: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(gov, "retirement_check", broken)
    out = run(ledger, paths, since + timedelta(days=31))
    assert out.frozen == [] and out.transitions == [] and out.failed
    assert current(ledger).status is StrategyStatus.SUSPENDED
    condition = out.conditions[f"governance.check.{KEY}"]
    assert condition.level == "critical" and "retirement check failed" in condition.detail
    monkeypatch.undo()  # the check works again: the same evidence reinstates, condition ok
    out = run(ledger, paths, since + timedelta(days=32))
    assert [t.rule for t in out.transitions] == ["reinstate.forward"]
    assert out.conditions[f"governance.check.{KEY}"].level == "ok"


def test_refused_retirement_write_blocks_reinstatement(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    since = _reinstatable(ledger, paths, config_dir, monkeypatch)
    real = gov.apply_transition

    def refuse_retired(ledger: Ledger, d: StrategyDefinition, to: Any, **kw: Any) -> Any:
        if to is StrategyStatus.RETIRED:
            raise TransitionRefused("refused for the test")
        return real(ledger, d, to, **kw)

    monkeypatch.setattr(gov, "apply_transition", refuse_retired)
    out = run(ledger, paths, since + timedelta(days=90))  # retirement fires; write refused
    assert out.transitions == [] and out.failed
    assert current(ledger).status is StrategyStatus.SUSPENDED  # not reinstated
    assert out.conditions[f"governance.check.{KEY}"].level == "critical"
    assert all(a.level != "info" for a in out.alerts)


def test_refused_suspension_when_already_suspended_meanwhile_is_quiet(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = paper(ledger)
    real = gov.apply_transition

    def owner_first(ledger: Ledger, d: StrategyDefinition, to: Any, **kw: Any) -> Any:
        if to is StrategyStatus.SUSPENDED:
            at = kw["now"] - timedelta(microseconds=1)
            owner.demote(ledger, KEY, "SUSPENDED", "owner says stop", at, STAMP)
            raise TransitionRefused("status changed meanwhile")
        return real(ledger, d, to, **kw)

    monkeypatch.setattr(gov, "apply_transition", owner_first)
    feed(monkeypatch, outcomes(row, 20, T0 + H))
    out = run(ledger, paths, T0 + 2 * H)
    assert out.transitions == [] and not out.failed and out.alerts == []
    assert out.conditions[f"governance.check.{KEY}"].level == "ok"
    assert any("already SUSPENDED (changed meanwhile)" in n for n in out.notes)
    assert current(ledger).status is StrategyStatus.SUSPENDED


def _rising(n: int, start: datetime) -> Any:
    """Hourly candles rising 0.5 % an hour from ``start``: a long trade made at any candle wins."""
    from research import screenkit as sk

    p = [100.0 * 1.005**k for k in range(n + 1)]
    rows = [(p[k], p[k + 1] * 1.001, p[k] * 0.999, p[k + 1]) for k in range(n)]
    return sk.base(rows, symbol="BTC/USDT", start=start), p


def test_real_forward_test_after_real_suspension_reinstates(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The research producer and the ops job agree on the suspension time exactly: the job's
    own suspension (at a time with microseconds), read back by ``suspension_time`` and stored
    by the real ``forward_test`` as ``data_from``, is matched by the job's reinstatement."""
    from research import screenkit as sk

    from trading_system.intelligence.settings import ResearchSettings
    from trading_system.research import governance as research_gov
    from trading_system.research.screener.costs import research_costs

    open_all(config_dir, ledger)
    paper(ledger)
    at = T0 + 20 * H + timedelta(microseconds=123457)
    suspend_by_rules(ledger, paths, monkeypatch, at)
    row, since = research_gov.suspension_time(ledger, KEY)
    assert since == at and row.status is StrategyStatus.SUSPENDED

    start = at.replace(minute=0, second=0, microsecond=0) - 12 * H
    n = 24 * 35
    base, p = _rising(n, start)
    entries = {k: (p[k] * 0.98, None) for k in range(13, n - 10, 20)}
    strategy = sk.strategy(
        entries,
        path="vector",
        exits=[{"block": "time_stop", "args": {"hours": "$max_hours"}}],
        max_hours=4,
    )
    end = start + n * H
    settings = ResearchSettings(half_spread=0.0002, est_slippage=0.0005)
    forward = research_gov.forward_test(
        ledger,
        {"BTC/USDT": base},
        KEY,
        row.version,
        SPEC,
        strategy,
        sk.params(strategy.doc),
        suspended_at=since,
        end=end,
        costs=research_costs(settings).stressed(2.0, 3.0),
        half_spread=settings.half_spread,
        fundamentals=None,
        now=end + H,
        multipliers=STRESS,
    )
    stored = ledger.latest(GovernanceEvidence, kind="forward_test", spec_hash=SPEC)
    assert stored is not None and stored.id == forward.id
    assert stored.data_from == since and len(stored.trades) >= 30
    feed(monkeypatch, [])
    out = run(ledger, paths, end + 2 * H)
    assert [t.rule for t in out.transitions] == ["reinstate.forward"]
    assert out.transitions[0].evidence["forward_test_id"] == str(forward.id)
    assert out.transitions[0].evidence["suspended_at"] == since.isoformat()
    assert current(ledger).status is StrategyStatus.PAPER


def test_too_few_forward_trades_no_reinstatement(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    paper(ledger)
    suspend_by_rules(ledger, paths, monkeypatch, T0 + 20 * H)
    since = suspended_at(ledger)
    ledger.record(evidence_row("forward_test", since, n=29))
    out = run(ledger, paths, since + timedelta(days=31))
    assert out.transitions == [] and any("29 forward trades" in n for n in out.notes)


def test_no_reinstatement_when_frozen(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger)
    suspend_by_rules(ledger, paths, monkeypatch, T0 + 20 * H)
    since = suspended_at(ledger)
    ledger.record(evidence_row("forward_test", since, n=60))
    out = run(ledger, paths, since + timedelta(days=31))
    assert out.transitions == [] and out.frozen
    assert current(ledger).status is StrategyStatus.SUSPENDED


def test_owner_forced_suspension_never_reinstated(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    paper(ledger)
    owner.demote(ledger, KEY, "SUSPENDED", "owner says stop", T0 + 20 * H, STAMP)
    since = suspended_at(ledger)
    ledger.record(evidence_row("forward_test", since, n=60))
    feed(monkeypatch, [])
    out = run(ledger, paths, since + timedelta(days=31))
    assert out.transitions == [] and any("owner" in n for n in out.notes)


def test_force_during_the_reinstatement_check_names_the_owner(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final review F10/F5: the owner forces the rule suspension while the job evaluates it:
    no reinstatement, and the note says the owner holds it (not the check's own reason)."""
    since = _reinstatable(ledger, paths, config_dir, monkeypatch)
    real = gov.reinstatement_check

    def owner_meanwhile(*args: Any) -> Any:
        owner.demote(ledger, KEY, "SUSPENDED", "owner says stop", since + H, STAMP)
        return real(*args)

    monkeypatch.setattr(gov, "reinstatement_check", owner_meanwhile)
    out = run(ledger, paths, since + timedelta(days=31))
    assert out.transitions == [] and current(ledger).status is StrategyStatus.SUSPENDED
    assert f"{KEY}: stays SUSPENDED (suspended by the owner)" in out.notes


def test_force_after_the_last_read_is_refused_by_the_write(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final review F5: a force recorded after the job's last read still wins: the write into
    PAPER re-checks the hold inside its transaction."""
    since = _reinstatable(ledger, paths, config_dir, monkeypatch)
    monkeypatch.setattr(gov.owner, "owner_forced", lambda *_a: False)  # every read: not held
    real = gov.apply_transition

    def owner_first(ledger: Ledger, d: StrategyDefinition, to: Any, **kw: Any) -> Any:
        if to is StrategyStatus.PAPER:
            owner.demote(ledger, KEY, "SUSPENDED", "owner says stop", since + H, STAMP)
        return real(ledger, d, to, **kw)

    monkeypatch.setattr(gov, "apply_transition", owner_first)
    out = run(ledger, paths, since + timedelta(days=31))
    assert out.transitions == [] and current(ledger).status is StrategyStatus.SUSPENDED
    assert any("held by the owner" in n for n in out.notes)


@pytest.mark.parametrize(
    ("costs", "why"),
    [
        ({"stress_fee_multiplier": 1.5, "stress_slippage_multiplier": 3.0}, "fee"),
        ({"stress_fee_multiplier": 2.0}, "slippage"),
    ],
)
def test_forward_test_at_other_stress_never_reinstates(
    ledger: Ledger,
    paths: gov.GovernancePaths,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    costs: dict[str, Any],
    why: str,
) -> None:
    """Final review F3: the forward test must be at gate.yaml's current stress multipliers."""
    open_all(config_dir, ledger)
    paper(ledger)
    suspend_by_rules(ledger, paths, monkeypatch, T0 + 20 * H)
    since = suspended_at(ledger)
    ledger.record(evidence_row("forward_test", since, n=60, costs=costs))
    out = run(ledger, paths, since + timedelta(days=31))
    assert out.transitions == [] and current(ledger).status is StrategyStatus.SUSPENDED
    assert any(f"stress_{why}_multiplier" in n and "forward test" in n for n in out.notes)


@pytest.mark.parametrize(
    "provenance",
    [{"engine": "screener 0.1/governance 11.0"}, {"pairs": ["BTC/USDT"]}],
)
def test_reference_of_another_provenance_never_reinstates_but_still_suspends(
    ledger: Ledger,
    paths: gov.GovernancePaths,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    provenance: dict[str, Any],
) -> None:
    """Final review F3: a reference of another engine or pair set counts as missing for
    reinstatement, but suspension keeps judging against the newest reference."""
    open_all(config_dir, ledger)
    paper(ledger, with_reference=False)
    start = T0 - timedelta(days=200)
    ledger.record(evidence_row("one_slot_reference", start, n=90, recorded_at=T0, **provenance))
    suspend_by_rules(ledger, paths, monkeypatch, T0 + 20 * H)  # the floor still applies
    since = suspended_at(ledger)
    ledger.record(evidence_row("forward_test", since, n=60))
    out = run(ledger, paths, since + timedelta(days=31))
    assert out.transitions == [] and current(ledger).status is StrategyStatus.SUSPENDED
    assert any("no usable one-slot reference" in n for n in out.notes)
    newer = T0 + timedelta(microseconds=1)  # current provenance
    ledger.record(evidence_row("one_slot_reference", start, n=90, recorded_at=newer))
    out = run(ledger, paths, since + timedelta(days=32))
    assert [t.rule for t in out.transitions] == ["reinstate.forward"]


# --- which strategies the job evaluates (final review F2) --------------------------------


def _paper_other(ledger: Ledger) -> StrategyDefinition:
    """``OTHER`` is PAPER in the ledger (only one live strategy: ``KEY`` is not)."""
    item = load_registry(ROOT / "config/strategies")[OTHER]
    cv = ledger.record(item.config_version.model_copy(update={"recorded_at": T0}))
    row = ledger.record(
        item.definition.model_copy(
            update={"recorded_at": T0, "config_version_id": cv.id, "status": StrategyStatus.PAPER}
        )
    )
    return row


def test_strategy_keys_adds_live_and_suspended_ledger_keys(ledger: Ledger) -> None:
    other = _paper_other(ledger)
    seed(ledger)  # KEY: CONFIRMED, not live
    assert gov.strategy_keys(ledger, lambda: [KEY]) == ([KEY, OTHER], None)
    keys, error = gov.strategy_keys(ledger, lambda: (_ for _ in ()).throw(OSError("gone")))
    assert keys == [OTHER] and error is not None and "OSError" in error
    assert other.status is StrategyStatus.PAPER


def test_paper_strategy_removed_from_the_registry_is_still_suspended(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A PAPER row whose key left the registry is evaluated: with no evidence path it is
    suspended (fail closed)."""
    _paper_other(ledger)
    feed(monkeypatch, [])
    job = gov.governance_job(ledger, lambda: [KEY], paths)
    result = job(T0 + H)
    assert current(ledger, OTHER).status is StrategyStatus.SUSPENDED
    assert [(a.level, a.key) for a in result.alerts] == [("critical", f"governance.{OTHER}")]
    change = ledger.latest(StrategyTransition, strategy_key=OTHER)
    assert change is not None and change.rule == "suspend.no_reference"


def test_unreadable_registry_still_suspends_a_failing_paper_strategy(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = paper(ledger)
    feed(monkeypatch, outcomes(row, 20, T0 + H))

    def broken() -> list[str]:
        raise ValueError("registry unreadable")

    seen: dict[str, Any] = {}
    job = gov.governance_job(
        ledger, broken, paths, observe=lambda key, state, _now: seen.update({key: state})
    )
    result = job(T0 + 2 * H)
    assert current(ledger).status is StrategyStatus.SUSPENDED
    assert seen[gov.REGISTRY_CONDITION].level == "critical"
    assert "registry unreadable" in seen[gov.REGISTRY_CONDITION].detail
    assert not result.ok


def test_ledger_only_keys_get_no_forward_step(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SUSPENDED strategy no longer in the registry is never reinstated: the bot would not
    load it."""
    since = _reinstatable(ledger, paths, config_dir, monkeypatch)
    out = gov.run_once(ledger, [OTHER], paths, since + timedelta(days=31))
    assert out.transitions == [] and current(ledger).status is StrategyStatus.SUSPENDED
    assert any(f"{KEY}: not in the registry" in n for n in out.notes)


def test_reinstated_strategy_counts_trades_since_reinstatement(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    first = paper(ledger)
    old = outcomes(first, 20, T0 + H)
    suspend_by_rules(ledger, paths, monkeypatch, T0 + 30 * H)
    since = suspended_at(ledger)
    ledger.record(evidence_row("forward_test", since, n=60))
    feed(monkeypatch, old)
    out = run(ledger, paths, since + timedelta(days=31))
    assert [t.rule for t in out.transitions] == ["reinstate.forward"]
    back = current(ledger)
    later = back.recorded_at + H
    feed(monkeypatch, old + outcomes(back, 19, later))
    assert run(ledger, paths, later + 2 * H).transitions == []  # 19 since reinstatement
    feed(monkeypatch, old + outcomes(back, 20, later))
    out = run(ledger, paths, later + 3 * H)
    assert out.transitions[0].rule == "suspend.expectancy"
    assert out.transitions[0].evidence["n"] == 20


def test_trades_of_other_spec_hash_ignored(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = paper(ledger)
    older = ledger.record(
        row.model_copy(update={"id": uuid.uuid4(), "recorded_at": T0 - 48 * H, "version": "0.9.0"})
    )
    other_spec = [replace(o, definition_id=older.id) for o in outcomes(row, 20, T0 + H)]
    unknown = [replace(o, definition_id=uuid.uuid4()) for o in outcomes(row, 20, T0 + H)]
    none = [replace(o, definition_id=None) for o in outcomes(row, 20, T0 + H)]
    feed(monkeypatch, other_spec + unknown + none + outcomes(row, 5, T0 + H))
    assert run(ledger, paths, T0 + 2 * H).transitions == []
    assert current(ledger).status is StrategyStatus.PAPER


# --- what the job never does ---------------------------------------------------------------


def _tree(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_job_never_writes_config(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    before = _tree(config_dir)
    paper(ledger)
    suspend_by_rules(ledger, paths, monkeypatch, T0 + 20 * H)
    run(ledger, paths, T0 + timedelta(days=100))
    assert current(ledger).status is StrategyStatus.RETIRED
    assert _tree(config_dir) == before


def test_job_never_records_orders_or_decisions(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper(ledger)
    suspend_by_rules(ledger, paths, monkeypatch, T0 + 20 * H)
    run(ledger, paths, T0 + timedelta(days=100))
    for model in (TradeProposal, RiskDecision, Order):
        assert ledger.latest(model) is None


# --- two promotions can never both reach PAPER ---------------------------------------------


def _other_suspended(ledger: Ledger) -> tuple[StrategyDefinition, str]:
    """range-reversion, SUSPENDED by the rules, with a one-slot reference and a passing
    forward test."""
    item = load_registry(ROOT / "config/strategies")[OTHER]
    cv = ledger.record(item.config_version.model_copy(update={"recorded_at": T0}))
    row = ledger.record(
        item.definition.model_copy(update={"recorded_at": T0, "config_version_id": cv.id})
    )
    spec = spec_hash(OTHER, row.version, cv.config_hash, row.code_hash)
    steps = (
        StrategyStatus.SCREENED,
        StrategyStatus.CONFIRMED,
        StrategyStatus.PAPER,
        StrategyStatus.SUSPENDED,
    )
    for i, status in enumerate(steps, start=1):
        row, _ = apply_transition(
            ledger,
            row,
            status,
            trigger="rules" if status is StrategyStatus.SUSPENDED else "owner",
            rule="suspend.expectancy" if status is StrategyStatus.SUSPENDED else "owner.promote",
            reason="test",
            evidence={},
            stamp=STAMP,
            event_kind="strategy.test",
            now=T0 + i * timedelta(milliseconds=1),
        )
    ledger.record(
        evidence_row(
            "one_slot_reference",
            T0 - timedelta(days=200),
            n=90,
            spec=spec,
            key=OTHER,
            version=row.version,
            recorded_at=T0,
        )
    )
    ledger.record(
        evidence_row(
            "forward_test", row.recorded_at, n=60, spec=spec, key=OTHER, version=row.version
        )
    )
    return row, spec


def _confirmed_ready(ledger: Ledger, paths: gov.GovernancePaths) -> Path:
    seed(ledger)
    parity(ledger, T0 + timedelta(seconds=1))
    validation = paths.reports_dir / "validation"
    validation.mkdir(parents=True)
    return write_report(validation)


def test_two_candidates_in_one_run_only_one_reaches_paper(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    _confirmed_ready(ledger, paths)
    _other_suspended(ledger)
    feed(monkeypatch, [])
    out = run(ledger, paths, T0 + timedelta(days=40), keys=[OTHER, KEY])
    live = [k for k in (OTHER, KEY) if current(ledger, k).status is StrategyStatus.PAPER]
    assert len(live) == 1 and len(out.transitions) == 1


def _between_check_and_write(
    monkeypatch: pytest.MonkeyPatch, target: Any, act: Callable[[], None]
) -> None:
    real = pr.check_promotion

    def checked(*args: Any, **kw: Any) -> list[str]:
        reasons = real(*args, **kw)
        act()
        return reasons

    monkeypatch.setattr(target, "check_promotion", checked)


def _paper_row_for_other(ledger: Ledger) -> Callable[[], None]:
    def act() -> None:
        item = load_registry(ROOT / "config/strategies")[OTHER]
        cv = ledger.record(item.config_version.model_copy(update={"recorded_at": T0}))
        ledger.record(
            item.definition.model_copy(
                update={
                    "recorded_at": T0 + timedelta(days=1),
                    "config_version_id": cv.id,
                    "status": StrategyStatus.PAPER,
                }
            )
        )

    return act


def test_job_promotion_refused_when_paper_appears_before_write(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    _confirmed_ready(ledger, paths)
    feed(monkeypatch, [])
    _between_check_and_write(monkeypatch, gov, _paper_row_for_other(ledger))
    out = run(ledger, paths, T0 + timedelta(days=2))
    assert out.transitions == [] and current(ledger).status is StrategyStatus.CONFIRMED
    assert any("PAPER or VALIDATED" in n for n in out.notes), out.notes


def test_job_promotion_refused_when_kill_switch_set_before_write(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    _confirmed_ready(ledger, paths)
    feed(monkeypatch, [])
    _between_check_and_write(
        monkeypatch,
        gov,
        lambda: controls.set_emergency_stop(ledger, True, "test", T0 + timedelta(days=1)),
    )
    out = run(ledger, paths, T0 + timedelta(days=2))
    assert out.transitions == [] and current(ledger).status is StrategyStatus.CONFIRMED
    assert any("kill switch is on" in n for n in out.notes)


def test_owner_promotion_refused_when_paper_appears_before_write(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = _confirmed_ready(ledger, paths)
    open_all(config_dir, ledger)
    gate = load_gate(config_dir / "intelligence/gate.yaml")
    _between_check_and_write(monkeypatch, pr, _paper_row_for_other(ledger))
    with pytest.raises(pr.PromotionRefused, match="PAPER or VALIDATED"):
        pr.promote(
            ledger,
            KEY,
            report,
            "ok",
            gate,
            *_risk(config_dir),
            T0 + timedelta(days=2),
            stamp=STAMP,
            allowlist=ALLOW,
            cell_params=CELLS,
            min_reference_trades=30,
        )
    assert current(ledger).status is StrategyStatus.CONFIRMED


def test_reinstatement_refused_while_another_strategy_is_paper(
    ledger: Ledger, paths: gov.GovernancePaths, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_all(config_dir, ledger)
    _other_suspended(ledger)
    paper(ledger)  # trend-pullback PAPER
    feed(monkeypatch, [])
    out = run(ledger, paths, T0 + timedelta(days=40), keys=[OTHER])
    assert out.transitions == [] and current(ledger, OTHER).status is StrategyStatus.SUSPENDED
    assert any("PAPER or VALIDATED" in n for n in out.notes), out.notes


# --- reports, outcomes and the CLI ----------------------------------------------------------


def test_trade_outcomes_carry_the_definition_id(ledger: Ledger) -> None:
    from test_daily_report import seed as seed_day
    from test_ledger import build_chain

    from trading_system.intelligence.evaluation.ledger_view import trade_outcomes

    seed_day(ledger)
    [outcome] = trade_outcomes(ledger)
    assert outcome.definition_id is not None
    row = ledger.get(StrategyDefinition, outcome.definition_id)
    assert row is not None and row.strategy_key == build_chain().strategy.strategy_key


def test_cli_governance_run_once(
    ledger_url: str, config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from trading_system.__main__ import main
    from trading_system.integrations.freqtrade import launch

    engine = make_engine(ledger_url)
    paper(Ledger(engine), with_reference=False)
    engine.dispose()
    monkeypatch.setattr(launch, "CONFIG_DIR", config_dir)
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    assert main(["governance", "run-once"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [t["rule"] for t in out["transitions"]] == ["suspend.no_reference"]
    assert out["frozen"] and out["alerts"][0]["level"] == "critical"
    with pytest.raises(SystemExit):
        main(["strategy", "clear-pause", KEY, "--reason", "x"])  # the drift pause is gone


def test_simultaneous_entries_into_paper_leave_one_live(ledger: Ledger) -> None:
    """Two strategies written into PAPER at the same moment (owner and job, or two
    candidates): one wins, the other is refused inside its write."""
    import threading

    from trading_system.governance.states import TransitionRefused

    rows = []
    for key in (KEY, OTHER):
        item = load_registry(ROOT / "config/strategies")[key]
        cv = ledger.record(item.config_version.model_copy(update={"recorded_at": T0}))
        rows.append(
            ledger.record(
                item.definition.model_copy(
                    update={
                        "recorded_at": T0,
                        "config_version_id": cv.id,
                        "status": StrategyStatus.CONFIRMED,
                    }
                )
            )
        )
    barrier = threading.Barrier(2)
    outcomes: list[str] = []

    def enter(row: StrategyDefinition) -> None:
        barrier.wait()
        try:
            apply_transition(
                ledger,
                row,
                StrategyStatus.PAPER,
                trigger="rules",
                rule="promote.gate",
                reason="test",
                evidence={},
                stamp=STAMP,
                event_kind=pr.PROMOTED,
                now=T0 + H,
            )
        except TransitionRefused as exc:
            outcomes.append(exc.reasons[0])
        else:
            outcomes.append("won")

    threads = [threading.Thread(target=enter, args=(row,)) for row in rows]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert sorted(outcomes) == [
        "another strategy is PAPER or VALIDATED (one live strategy at a time)",
        "won",
    ]
    live = [k for k in (KEY, OTHER) if current(ledger, k).status is StrategyStatus.PAPER]
    assert len(live) == 1


def test_owner_promote_cli_needs_the_governance_signature(
    ledger_url: str,
    ledger: Ledger,
    config_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Final review F1: `strategy promote` needs the signed gate AND the signed governance
    rules (tmp copies signed here; the real files stay unsigned)."""
    from trading_system.__main__ import main
    from trading_system.integrations.freqtrade import launch

    seed(ledger)
    monkeypatch.setattr(launch, "CONFIG_DIR", config_dir)
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    args = ["strategy", "promote", KEY, "--report", str(write_report(tmp_path)), "--reason", "ok"]
    sign_gate(config_dir)
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["refused"] == [pr.GOVERNANCE_UNSIGNED]
    sign_rules(config_dir, ledger)
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PAPER"
    change = ledger.latest(StrategyTransition, strategy_key=KEY)
    assert change is not None and change.rule == "owner.promote" and change.rules_signed


def test_failed_model_retirement_alerted_once_per_repeat_window(
    ledger: Ledger, paths: gov.GovernancePaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retirement of an ACTIVE model that keeps failing is a persisting condition
    (``governance.model.<key>``) that the ops Alerter de-duplicates, not a new critical alert
    every hour; it resolves once the retirement is written."""
    from trading_system.governance import models as gm
    from trading_system.ops.alerts import Alert, Alerter

    key = gm.model_condition(KEY)
    detail: list[str | None] = ["ACTIVE model m 1.0.0 should be RETIRED (x) but ..."]

    def models(*_a: Any, **_k: Any) -> gm.ModelRun:
        failing = detail[0] is not None
        return gm.ModelRun([], [], [], failing, {key: detail[0]})

    monkeypatch.setattr(gov, "run_models", models)
    sent: list[Alert] = []

    class Sink:
        def send(self, alert: Alert) -> bool:
            sent.append(alert)
            return True

    alerter = Alerter(Sink(), repeat_after=timedelta(hours=6))
    job = gov.governance_job(ledger, lambda: [KEY], paths, observe=alerter.observe)
    for hour in range(1, 4):  # three hourly runs: one critical alert
        result = job(T0 + hour * H)
        assert not result.ok and result.alerts == []
    assert [(a.level, a.key) for a in sent if a.key == key] == [("critical", key)]
    detail[0] = None  # written now
    assert job(T0 + 4 * H).ok
    assert [a.level for a in sent if a.key == key] == ["critical", "info"]  # resolved

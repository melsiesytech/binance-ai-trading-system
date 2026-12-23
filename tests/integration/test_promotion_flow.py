"""Owner promotion flow on a real ledger: refused until everything matches (signed and
calibrated evidence gate, granted holdout access, the gate recomputed from the report's raw
trades), then dry-run ranking uses exactly the holdout evidence stored with the promotion."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from unsigned import strip_signatures, unsigned_intelligence

from trading_system.domain.enums import RegimeLabel, StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.governance import (
    REFERENCE_ENGINE,
    GovernanceEvidence,
    StrategyTransition,
    trades_digest,
)
from trading_system.domain.intelligence import (
    InvalidTransition,
    StrategyDefinition,
    revise,
    transition,
)
from trading_system.domain.research import HoldoutAccess, ParityCheck
from trading_system.domain.versions import ConfigVersion
from trading_system.evidence.gate import load_gate
from trading_system.evidence.inputs import perturbations
from trading_system.evidence.regime_cells import CellParams
from trading_system.evidence.trials import spec_hash
from trading_system.governance import owner
from trading_system.governance.states import RuleStamp, TransitionRefused, apply_transition
from trading_system.integrations.freqtrade.guard import load_allowlist
from trading_system.intelligence.selection import CELLS_BASIS
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger
from trading_system.risk import controls
from trading_system.strategies import promotion as pr
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[2]
ITEM = load_registry(ROOT / "config/strategies")["trend-pullback"]
CFG = load_gate(unsigned_intelligence() / "gate.yaml")
RISK = (Decimal("0.05"), Decimal("0.0025"))  # config/risk/provisional.yaml
ALLOW = load_allowlist(ROOT / "config/freqtrade/pairs.json")
APPROVED = CFG.model_copy(
    update={
        "approved_sha256": CFG.thresholds_sha256(),
        "calibration_sha256": CFG.calibration_key(*RISK),
    }
)
CELLS = CellParams(Decimal("0.95"), 30)
T0 = datetime(2026, 12, 11, 12, tzinfo=UTC)
S = timedelta(seconds=1)
US = timedelta(microseconds=1)
# the governance rules signed (owner promotion needs it, final review F1)
STAMP = RuleStamp(rules_sha256="b" * 64, rules_signed=True, gate_thresholds_sha256=None)
UNSIGNED_RULES = RuleStamp(rules_sha256="b" * 64, rules_signed=False, gate_thresholds_sha256=None)
SPEC = spec_hash(
    "trend-pullback",
    ITEM.definition.version,
    ITEM.config_version.config_hash,
    ITEM.definition.code_hash,
)


HOLD_START = datetime(2025, 10, 1, tzinfo=UTC)  # granted window: 20251001-20260401
PERTURBATIONS = [
    {"params": p, "bound": 0.3}
    for p in perturbations(ITEM.params, float(CFG.robustness.perturbation))
]


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    yield Ledger(engine)
    engine.dispose()


def record_parity(
    ledger: Ledger,
    *,
    spec: str = SPEC,
    share: float = 1.0,
    pairs: list[str] | None = None,
    at: datetime = T0,
) -> ParityCheck:
    """A parity check over the full pair allowlist unless ``pairs`` narrows it."""
    return ledger.record(
        ParityCheck(
            recorded_at=at,
            spec_hash=spec,
            strategy_key="trend-pullback",
            version=ITEM.definition.version,
            data_from=T0 - timedelta(days=300),
            data_to=T0 - timedelta(days=100),
            passed=True,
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


def record_reference(
    ledger: Ledger,
    *,
    engine: str = REFERENCE_ENGINE,
    pairs: list[str] | None = None,
    at: datetime = T0,
) -> GovernanceEvidence:
    """A one-slot reference of the current engine over the full allowlist unless overridden:
    30 trades of +2, +2, -1 R (enough for the suspension rule's ``min_reference_trades``)."""
    trades = [
        {"pair": "BTC/USDT", "closed": T0.isoformat(), "r": -1.0 if i % 3 == 2 else 2.0}
        for i in range(30)
    ]
    return ledger.record(
        GovernanceEvidence(
            recorded_at=at,
            kind="one_slot_reference",
            spec_hash=SPEC,
            strategy_key="trend-pullback",
            version=ITEM.definition.version,
            data_from=T0 - timedelta(days=300),
            data_to=T0,
            costs={},
            pairs=list(ALLOW if pairs is None else pairs),
            trades=trades,
            trades_sha256=trades_digest(trades),
            engine_version=engine,
        )
    )


def seed(
    ledger: Ledger, *, parity: bool = True, confirmed: bool = True, reference: bool = True
) -> StrategyDefinition:
    """The newest trend-pullback row: CONFIRMED (at ``T0 + 2 us``), else DRAFT."""
    if reference:
        record_reference(ledger)
    if parity:
        record_parity(ledger)
    ledger.record(
        HoldoutAccess(
            recorded_at=T0,
            spec_hash=SPEC,
            window_start=HOLD_START,
            window_end=HOLD_START + timedelta(days=182),
            granted=True,
            reason="granted: first access for this spec",
        )
    )
    cv = ledger.record(ITEM.config_version.model_copy(update={"recorded_at": T0}))
    row = ledger.record(
        ITEM.definition.model_copy(update={"recorded_at": T0, "config_version_id": cv.id})
    )
    if confirmed:
        row = ledger.record(transition(row, StrategyStatus.SCREENED, T0 + US))
        row = ledger.record(transition(row, StrategyStatus.CONFIRMED, T0 + 2 * US))
    return row


def _rows(n: int, start: datetime, step_hours: float) -> list[dict[str, Any]]:
    """+2, +2, -1 repeating (mean 1 R) over 8 pairs and many weeks."""
    return [
        {
            "pair": f"P{i % 8}/USDT",
            "closed": (start + timedelta(hours=step_hours * i)).isoformat(),
            "r": -1.0 if i % 3 == 2 else 2.0,
            "regime": "TREND_UP",
            "volatility": "LOW_VOLATILITY" if i % 2 else "HIGH_VOLATILITY",
        }
        for i in range(n)
    ]


def write_report(tmp_path: Path, **over: Any) -> Path:
    """A schema-3 report whose raw trades pass the evidence gate."""
    base = _rows(600, datetime(2023, 1, 2, 9, tzinfo=UTC), 40.0)
    r: dict[str, Any] = {
        "schema": 3,
        "strategy": "trend-pullback",
        "version": ITEM.definition.version,
        "config_hash": ITEM.config_version.config_hash,
        "code_hash": ITEM.definition.code_hash,
        "in_sample": "20230102-20251001",
        "trades_r": {
            "base": base,
            "stressed": base,
            "holdout_stressed": _rows(80, datetime(2025, 10, 6, tzinfo=UTC), 48.0),
        },
        "missing_r_share": 0.0,
        "daily_r_path": str(tmp_path / "daily.csv"),
        "daily_r_sha256": "f" * 64,
        "perturbations": PERTURBATIONS,
        "one_slot": {"max_drawdown": 0.02, "typical_year_drawdown": 0.02, "trades": 600},
        "gate_v2": {"verdict": "PASS", "checks": []},
        "holdout": {
            "label": "holdout (first use)",
            "range": "20251001-20260401",
            "metrics": {"expectancy_r": 0.15},
            "evidence": [
                {
                    "strategy_key": "trend-pullback",
                    "regime": "TREND_UP",
                    "expectancy_r": 0.15,
                    "trades": 20,
                }
            ],
        },
    } | over
    path = tmp_path / "trend-pullback-1.0.0-20261211.json"
    path.write_text(json.dumps(r))
    return path


def demote(ledger: Ledger, to: Any, reason: str, at: datetime) -> StrategyDefinition:
    """The owner's forced demotion (``governance.owner.demote``); the row afterwards."""
    owner.demote(ledger, "trend-pullback", to, reason, at, STAMP)
    row = ledger.latest(StrategyDefinition, strategy_key="trend-pullback")
    assert row is not None
    return row


def promote(
    ledger: Ledger, report: Path, reason: str, cfg: Any, at: datetime, stamp: RuleStamp = STAMP
) -> Any:
    return pr.promote(
        ledger,
        "trend-pullback",
        report,
        reason,
        cfg,
        *RISK,
        at,
        stamp=stamp,
        allowlist=ALLOW,
        cell_params=CELLS,
        min_reference_trades=30,
    )


def test_owner_promotion_needs_signed_governance_rules(ledger: Ledger, tmp_path: Path) -> None:
    """Final review F1: the owner's promotion needs the governance signature too."""
    seed(ledger)
    report = write_report(tmp_path)
    with pytest.raises(pr.PromotionRefused) as info:
        promote(ledger, report, "ok", APPROVED, T0 + S, stamp=UNSIGNED_RULES)
    assert info.value.reasons == [pr.GOVERNANCE_UNSIGNED]
    assert pr.GOVERNANCE_UNSIGNED == "governance rules are not signed (governance sign)"
    assert promote(ledger, report, "ok", APPROVED, T0 + 2 * S).status is StrategyStatus.PAPER


@pytest.mark.parametrize(
    "reference",
    [
        {"engine": "screener 0.1/governance 11.0"},  # computed by another engine
        {"pairs": ["BTC/USDT"]},  # over a narrowed pair set
    ],
)
def test_reference_of_another_provenance_cannot_promote(
    ledger: Ledger, tmp_path: Path, reference: dict[str, Any]
) -> None:
    """Final review F3: a reference counts only if computed by the current engine over the
    current allowlist; a newer mismatching one hides an older matching one."""
    seed(ledger, reference=False)
    record_reference(ledger, **reference)
    report = write_report(tmp_path)
    with pytest.raises(pr.PromotionRefused) as info:
        promote(ledger, report, "ok", APPROVED, T0 + S)
    assert len(info.value.reasons) == 1
    assert info.value.reasons[0].startswith(pr.NO_REFERENCE)
    record_reference(ledger, at=T0 + US)
    assert promote(ledger, report, "ok", APPROVED, T0 + S).status is StrategyStatus.PAPER


def test_gate_judges_the_full_allowlist_parity(ledger: Ledger, tmp_path: Path) -> None:
    """Final review F4: a newer passing check over a narrowed pair set cannot hide a failing
    full-allowlist check from the gate."""
    seed(ledger, parity=False)
    record_parity(ledger, share=0.5)  # full allowlist: fails
    record_parity(ledger, pairs=ALLOW[:1], at=T0 + US)  # narrowed, newer: passes
    with pytest.raises(pr.PromotionRefused, match=r"failing checks: parity"):
        promote(ledger, write_report(tmp_path), "ok", APPROVED, T0 + S)


def test_full_flow(ledger: Ledger, tmp_path: Path) -> None:
    seed(ledger)
    report = write_report(tmp_path)
    with pytest.raises(pr.PromotionRefused, match="gate not signed"):
        promote(ledger, report, "looks good", CFG, T0 + 2 * S)
    with pytest.raises(pr.PromotionRefused, match="reason"):
        promote(ledger, report, "  ", APPROVED, T0 + 2 * S)
    with pytest.raises(pr.PromotionRefused, match="500 characters"):
        promote(ledger, report, "x" * 501, APPROVED, T0 + 2 * S)
    legacy = write_report(tmp_path, schema=None)
    with pytest.raises(pr.PromotionRefused, match=r"predates the current gate \(schema 3\)"):
        promote(ledger, legacy, "old report", APPROVED, T0 + 2 * S)
    report = write_report(tmp_path)
    row = promote(ledger, report, "holdout passed", APPROVED, T0 + 2 * S)
    assert row.status is StrategyStatus.PAPER
    event = ledger.latest_event([pr.PROMOTED])
    assert event is not None and event.payload["definition_id"] == str(row.id)
    assert event.payload["reason"] == "holdout passed" and len(event.payload["report_sha256"]) == 64
    assert event.payload["gate_thresholds_sha256"] == CFG.thresholds_sha256()

    ev = pr.evidence_for(ledger, [row])
    assert ev.basis == CELLS_BASIS
    low = ev.lookup("trend-pullback", RegimeLabel.TREND_UP, RegimeLabel.LOW_VOLATILITY)
    assert low is not None and low.trades == 300  # in-sample stressed cells, not the holdout
    assert low.lower_bound_r == event.payload["cells"][0]["lower_bound_r"]

    suspended = demote(ledger, "SUSPENDED", "drift", T0 + 3 * S)
    assert pr.evidence_for(ledger, [suspended]).entries == ()  # not eligible: no evidence
    change = ledger.latest(StrategyTransition, strategy_key="trend-pullback")
    assert change is not None and (change.trigger, change.rule) == ("owner", "owner.suspended")

    back = ledger.record(transition(suspended, StrategyStatus.PAPER, T0 + 4 * S))
    edited = ledger.record(revise(back, T0 + 5 * S, parameters={"changed": True}))
    assert edited.status is StrategyStatus.DRAFT
    assert pr.evidence_for(ledger, [edited]).entries == ()
    assert [e.kind for e in ledger.recorded_since(SystemEvent, T0)] == [
        "strategy.suspended",
        "strategy.promoted",
    ]


def test_promote_writes_transition_record(ledger: Ledger, tmp_path: Path) -> None:
    confirmed = seed(ledger)
    row = promote(ledger, write_report(tmp_path), "holdout passed", APPROVED, T0 + S)
    assert row.status is StrategyStatus.PAPER
    change = ledger.latest(StrategyTransition, strategy_key="trend-pullback")
    assert change is not None
    assert (change.trigger, change.rule) == ("owner", "owner.promote")
    assert (change.definition_id, change.previous_definition_id) == (row.id, confirmed.id)
    assert (change.from_status, change.to_status) == (
        StrategyStatus.CONFIRMED,
        StrategyStatus.PAPER,
    )
    reference = ledger.latest(GovernanceEvidence, spec_hash=SPEC)
    check = ledger.latest(ParityCheck, spec_hash=SPEC)
    assert reference is not None and check is not None
    assert len(change.evidence["report_sha256"]) == 64
    assert change.evidence["reference_id"] == str(reference.id)
    assert change.evidence["parity_id"] == str(check.id)
    event = ledger.latest_event([pr.PROMOTED])
    assert event is not None and event.payload["transition_id"] == str(change.id)
    assert event.payload["reference_id"] == str(reference.id)


def test_promotion_record_names_the_full_allowlist_parity(ledger: Ledger, tmp_path: Path) -> None:
    seed(ledger)
    full = ledger.latest(ParityCheck, spec_hash=SPEC)
    narrowed = record_parity(ledger, pairs=ALLOW[:1], at=T0 + US)  # newer, over one pair
    assert full is not None and ledger.latest(ParityCheck, spec_hash=SPEC) == narrowed
    promote(ledger, write_report(tmp_path), "holdout passed", APPROVED, T0 + S)
    change = ledger.latest(StrategyTransition, strategy_key="trend-pullback")
    assert change is not None and change.evidence["parity_id"] == str(full.id)


def test_paper_strategy_is_eligible_and_ranked(ledger: Ledger, tmp_path: Path) -> None:
    seed(ledger)
    row = promote(ledger, write_report(tmp_path), "ok", APPROVED, T0 + S)
    assert row.eligible
    entries = pr.evidence_for(ledger, [row]).entries
    assert {e.strategy_key for e in entries} == {"trend-pullback"}
    assert [(e.volatility, e.trades) for e in entries] == [
        (RegimeLabel.HIGH_VOLATILITY, 300),
        (RegimeLabel.LOW_VOLATILITY, 300),
    ]
    assert pr.promoted_at(ledger, row) == T0 + S


def test_reinstated_strategy_keeps_promotion_evidence(ledger: Ledger, tmp_path: Path) -> None:
    seed(ledger)
    row = promote(ledger, write_report(tmp_path), "ok", APPROVED, T0 + S)
    before = pr.evidence_for(ledger, [row])
    suspended = demote(ledger, "SUSPENDED", "drift", T0 + 2 * S)
    back = ledger.record(transition(suspended, StrategyStatus.PAPER, T0 + 3 * S))
    assert pr.evidence_for(ledger, [back]).entries == before.entries != ()
    assert pr.promoted_at(ledger, back) == T0 + S


def test_kill_switch_refuses_promotion_but_not_demotion(ledger: Ledger, tmp_path: Path) -> None:
    seed(ledger)
    report = write_report(tmp_path)
    controls.set_emergency_stop(ledger, True, "stop", T0)
    with pytest.raises(pr.PromotionRefused) as info:
        promote(ledger, report, "ok", APPROVED, T0 + S)
    assert info.value.reasons == [pr.KILL_SWITCH]
    controls.set_emergency_stop(ledger, False, "clear", T0 + S)
    promote(ledger, report, "ok", APPROVED, T0 + 2 * S)
    controls.set_emergency_stop(ledger, True, "stop again", T0 + 3 * S)
    row = demote(ledger, "SUSPENDED", "demote", T0 + 4 * S)
    assert row.status is StrategyStatus.SUSPENDED
    assert demote(ledger, "RETIRED", "gone", T0 + 5 * S).status is StrategyStatus.RETIRED


@pytest.mark.parametrize(
    ("frm", "to"),
    [
        (StrategyStatus.DRAFT, StrategyStatus.BACKTESTED),
        (StrategyStatus.BACKTESTED, StrategyStatus.VALIDATED),
        (StrategyStatus.SUSPENDED, StrategyStatus.VALIDATED),
    ],
)
def test_legacy_transitions_refused(frm: StrategyStatus, to: StrategyStatus) -> None:
    row = ITEM.definition.model_copy(update={"recorded_at": T0, "status": frm})
    with pytest.raises(InvalidTransition):
        transition(row, to, T0 + S)


def test_promotion_refused_without_parity(ledger: Ledger, tmp_path: Path) -> None:
    seed(ledger, parity=False)
    report = write_report(tmp_path)
    with pytest.raises(pr.PromotionRefused, match=r"failing checks: parity"):
        promote(ledger, report, "holdout passed", APPROVED, T0 + 2 * S)
    # a check for another spec hash does not count
    record_parity(ledger, spec="a" * 64)
    with pytest.raises(pr.PromotionRefused, match=r"failing checks: parity"):
        promote(ledger, report, "holdout passed", APPROVED, T0 + 2 * S)
    # a weak match fails the item too
    record_parity(ledger, share=0.9)
    with pytest.raises(pr.PromotionRefused, match=r"failing checks: parity"):
        promote(ledger, report, "holdout passed", APPROVED, T0 + 2 * S)


def test_promotion_still_refused_when_unsigned_with_parity(ledger: Ledger, tmp_path: Path) -> None:
    seed(ledger)  # a passing parity check is on record
    report = write_report(tmp_path)
    with pytest.raises(pr.PromotionRefused) as info:
        promote(ledger, report, "holdout passed", CFG, T0 + 2 * S)
    # the gate itself passes (no failing check); only the signature is missing
    assert info.value.reasons == [pr.UNSIGNED]
    assert CFG.approved_sha256 is None and CFG.calibration_sha256 is None


def test_report_for_another_config_cannot_promote(ledger: Ledger, tmp_path: Path) -> None:
    seed(ledger)
    stale = write_report(tmp_path, config_hash="0" * 64)
    with pytest.raises(pr.PromotionRefused, match="config hash"):
        promote(ledger, stale, "x", APPROVED, T0 + 2 * S)


def test_unknown_strategy_and_bad_report(ledger: Ledger, tmp_path: Path) -> None:
    bad = tmp_path / "r.json"
    bad.write_text("[1, 2]")
    with pytest.raises(TransitionRefused, match="unknown strategy"):
        demote(ledger, "SUSPENDED", "x", T0)
    seed(ledger, confirmed=False)
    with pytest.raises(pr.PromotionRefused, match="JSON object"):
        promote(ledger, bad, "x", APPROVED, T0 + S)
    bad.write_text("{nope")
    with pytest.raises(pr.PromotionRefused, match="not valid JSON"):
        promote(ledger, bad, "x", APPROVED, T0 + S)
    with pytest.raises(TransitionRefused, match="only PAPER or VALIDATED"):
        demote(ledger, "SUSPENDED", "x", T0 + S)  # DRAFT cannot be suspended
    assert demote(ledger, "RETIRED", "x", T0 + S).status is StrategyStatus.RETIRED
    change = ledger.latest(StrategyTransition, strategy_key="trend-pullback")
    assert change is not None and (change.trigger, change.rule) == ("owner", "owner.retired")


def test_missing_config_version_refuses(ledger: Ledger, tmp_path: Path) -> None:
    cv = ConfigVersion(
        recorded_at=T0, kind="strategy", config_hash="9" * 64, content={"other": True}
    )
    ledger.record(cv)
    ledger.record(
        ITEM.definition.model_copy(update={"recorded_at": T0, "config_version_id": cv.id})
    )
    report = write_report(tmp_path)
    with pytest.raises(pr.PromotionRefused, match="config hash"):
        promote(ledger, report, "x", APPROVED, T0 + S)


def test_cli_strategy_commands(
    ledger_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from trading_system.__main__ import main
    from trading_system.integrations.freqtrade import launch

    config = tmp_path / "config"
    shutil.copytree(ROOT / "config", config)
    strip_signatures(config)
    monkeypatch.setattr(launch, "CONFIG_DIR", config)
    engine = make_engine(ledger_url)
    seed(Ledger(engine))
    engine.dispose()
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    report = write_report(tmp_path)
    assert main(["strategy", "status"]) == 0
    assert json.loads(capsys.readouterr().out)["trend-pullback"]["status"] == "CONFIRMED"
    args = ["--report", str(report), "--reason", "ok"]
    assert main(["strategy", "promote", "trend-pullback", *args]) == 1  # gate unsigned
    refused = json.loads(capsys.readouterr().out)["refused"]
    assert refused == [
        "gate not signed or not calibrated for the current risk settings",
        "governance rules are not signed (governance sign)",
    ]
    with pytest.raises(SystemExit):  # removed with promotion.yaml
        main(["strategy", "thresholds-hash"])
    capsys.readouterr()
    assert main(["strategy", "suspend", "trend-pullback", "--reason", "x"]) == 1
    assert main(["strategy", "retire", "trend-pullback", "--reason", "done"]) == 0
    engine = make_engine(ledger_url)
    change = Ledger(engine).latest(StrategyTransition, strategy_key="trend-pullback")
    engine.dispose()
    assert change is not None and change.gate_thresholds_sha256 == CFG.thresholds_sha256()
    assert change.rules_sha256 is not None and not change.rules_signed


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("gate.yaml", None),
        ("gate.yaml", "{nope"),
        ("gate.yaml", "- 1"),
        ("governance.yaml", "{nope"),
        ("governance.yaml", "- 1"),
    ],
)
def test_suspend_and_retire_work_with_unusable_files(
    ledger_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    name: str,
    content: str | None,
) -> None:
    """Risk-reducing commands always work; only the unusable file's hash stays empty."""
    from trading_system.__main__ import main
    from trading_system.integrations.freqtrade import launch

    config = tmp_path / "config"
    shutil.copytree(ROOT / "config", config)
    strip_signatures(config)
    path = config / "intelligence" / name
    if content is None:
        path.unlink()
    else:
        path.write_text(content)
    monkeypatch.setattr(launch, "CONFIG_DIR", config)
    engine = make_engine(ledger_url)
    ledger = Ledger(engine)
    ledger.record(transition(seed(ledger), StrategyStatus.PAPER, T0 + 3 * US))
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)

    for command, status in (("suspend", "SUSPENDED"), ("retire", "RETIRED")):
        assert main(["strategy", command, "trend-pullback", "--reason", "x"]) == 0
        assert json.loads(capsys.readouterr().out)["status"] == status
        change = ledger.latest(StrategyTransition, strategy_key="trend-pullback")
        assert change is not None and change.rule == f"owner.{status.lower()}"
        assert (change.gate_thresholds_sha256 is None) == (name == "gate.yaml")
        assert (change.rules_sha256 is None) == (name == "governance.yaml")
        assert not change.rules_signed
    engine.dispose()


def test_mark_backtested_command_gone(capsys: Any) -> None:
    from trading_system.__main__ import main

    with pytest.raises(SystemExit) as info:
        main(["strategy", "mark-backtested", "trend-pullback", "--reason", "x"])
    assert info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_evidence_for_ignores_events_without_cells(ledger: Ledger) -> None:
    """A promotion recorded before Phase 12 holds only holdout evidence: it no longer ranks."""
    row = seed(ledger)
    holdout = {
        "strategy_key": "trend-pullback",
        "regime": "TREND_UP",
        "expectancy_r": 1.0,
        "trades": 80,
    }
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
        event_payload={"evidence": [holdout]},
        now=T0 + S,
    )
    assert new.eligible
    ev = pr.evidence_for(ledger, [new])
    assert ev.entries == () and ev.basis == CELLS_BASIS
    assert pr.promoted_at(ledger, new) == T0 + S

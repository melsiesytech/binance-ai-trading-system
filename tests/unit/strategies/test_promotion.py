"""The promotion check against the Phase 8 evidence gate: every refusal reason, and the
happy path. The gate is recomputed from the report's raw per-trade R and the ledger."""

from __future__ import annotations

import copy
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from unsigned import unsigned_intelligence

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.governance import REFERENCE_ENGINE, GovernanceEvidence, trades_digest
from trading_system.domain.research import HoldoutAccess, ParityCheck
from trading_system.evidence.gate import GateConfig, load_gate
from trading_system.evidence.inputs import perturbations, trades_r
from trading_system.evidence.regime_cells import CellParams
from trading_system.evidence.stats import expectancy_lower_bound
from trading_system.evidence.trials import spec_hash
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.strategies.promotion import (
    NO_CELLS,
    UNSIGNED,
    PromotionRefused,
    cells_for,
    check_promotion,
    promotion_payload,
)
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[3]
ITEM = load_registry(ROOT / "config/strategies")["trend-pullback"]
T0 = datetime(2026, 12, 11, tzinfo=UTC)
RISK_DD = Decimal("0.05")
RISK_PER_TRADE = Decimal("0.0025")
ALLOW = ["BTC/USDT", "ETH/USDT"]  # the full pair allowlist promotion is given
SHIPPED = load_gate(unsigned_intelligence() / "gate.yaml")
SIGNED = SHIPPED.model_copy(
    update={
        "approved_sha256": SHIPPED.thresholds_sha256(),
        "calibration_sha256": SHIPPED.calibration_key(RISK_DD, RISK_PER_TRADE),
    }
)
SPEC = spec_hash(
    "trend-pullback",
    ITEM.definition.version,
    ITEM.config_version.config_hash,
    ITEM.definition.code_hash,
)
IN_SAMPLE_START = datetime(2023, 1, 2, 9, tzinfo=UTC)
HOLD_START = datetime(2025, 10, 1, tzinfo=UTC)  # the granted window (182 days)
HOLD_END = HOLD_START + timedelta(days=182)
SIZE = float(SIGNED.robustness.perturbation)
CELLS = CellParams(Decimal("0.95"), 30)


def _perturbations(bound: float | None = 0.3) -> list[dict[str, Any]]:
    return [{"params": p, "bound": bound} for p in perturbations(ITEM.params, SIZE)]


def _rows(n: int, start: datetime, step_hours: float = 40.0) -> list[dict[str, Any]]:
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


def report(**over: Any) -> dict[str, Any]:
    """A schema-3 report whose raw trades pass every gate check."""
    base = _rows(600, IN_SAMPLE_START)
    r: dict[str, Any] = {
        "schema": 3,
        "strategy": "trend-pullback",
        "version": ITEM.definition.version,
        "config_hash": ITEM.config_version.config_hash,
        "code_hash": ITEM.definition.code_hash,
        "spec_hash": SPEC,
        "in_sample": "20230102-20251001",
        "trades_r": {
            "base": base,
            "stressed": base,
            "holdout_stressed": _rows(80, datetime(2025, 10, 6, tzinfo=UTC), 48.0),
        },
        "missing_r_share": 0.0,
        "daily_r_path": "/nowhere/daily.csv",
        "daily_r_sha256": "f" * 64,
        "perturbations": _perturbations(),
        "one_slot": {"max_drawdown": 0.02, "typical_year_drawdown": 0.02, "trades": 600},
        "windows": [{"expectancy_r": -1.0}] * 11,  # old field: never read
        "gate_v2": {"verdict": "PASS", "checks": []},
        "holdout": {
            "label": "holdout (first use)",
            "range": "20251001-20260401",
            "metrics": {"trades": 80, "expectancy_r": 1.0},
            "evidence": [
                {
                    "strategy_key": "trend-pullback",
                    "regime": "TREND_UP",
                    "expectancy_r": 1.0,
                    "trades": 80,
                }
            ],
        },
    }
    for path, value in over.items():
        target = r
        *parents, leaf = path.split("__")
        for p in parents:
            target = target[p]
        target[leaf] = value
    return r


def _sqlite(tmp_path: Path) -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    return url


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    engine = make_engine(_sqlite(tmp_path))
    led = Ledger(engine)
    grant(led, SPEC)
    parity(led, SPEC)
    reference(led, SPEC)
    yield led
    engine.dispose()


def grant(ledger: Ledger, spec: str, granted: bool = True) -> None:
    ledger.record(
        HoldoutAccess(
            recorded_at=T0,
            spec_hash=spec,
            window_start=HOLD_START,
            window_end=HOLD_END,
            granted=granted,
            reason="granted: first access for this spec" if granted else "refused: test",
        )
    )


def parity(ledger: Ledger, spec: str) -> None:
    """A passing parity check (gate item 6) on record for ``spec``."""
    ledger.record(
        ParityCheck(
            recorded_at=T0,
            spec_hash=spec,
            strategy_key=ITEM.definition.strategy_key,
            version=ITEM.definition.version,
            data_from=T0 - timedelta(days=300),
            data_to=T0 - timedelta(days=100),
            passed=True,
            metrics={
                "screener_trades": 60,
                "freqtrade_trades": 60,
                "matched": 60,
                "match_share": 1.0,
                "expectancy_screener_r": 0.2,
                "expectancy_freqtrade_r": 0.2,
                "expectancy_diff_r": 0.0,
                "pairs": list(ALLOW),  # the full allowlist (final review F4)
            },
            report_path="/nowhere/parity.json",
            report_sha256="e" * 64,
        )
    )


def reference(ledger: Ledger, spec: str) -> GovernanceEvidence:
    """A one-slot reference on record for ``spec``: 30 trades, the rules' minimum."""
    trades = [{"pair": "BTC/USDT", "closed": T0.isoformat(), "r": 1.0}] * 30
    return ledger.record(
        GovernanceEvidence(
            recorded_at=T0,
            kind="one_slot_reference",
            spec_hash=spec,
            strategy_key=ITEM.definition.strategy_key,
            version=ITEM.definition.version,
            data_from=T0 - timedelta(days=300),
            data_to=T0,
            costs={},
            pairs=list(ALLOW),
            trades=trades,
            trades_sha256=trades_digest(trades),
            engine_version=REFERENCE_ENGINE,
        )
    )


def current(status: StrategyStatus = StrategyStatus.CONFIRMED) -> Any:
    return ITEM.definition.model_copy(update={"status": status, "recorded_at": T0})


def refusals(r: dict[str, Any], ledger: Ledger, cfg: GateConfig = SIGNED, **kw: Any) -> list[str]:
    return check_promotion(
        r,
        kw.get("cur", current()),
        kw.get("config_hash", ITEM.config_version.config_hash),
        cfg,
        ledger,
        kw.get("risk_dd", RISK_DD),
        kw.get("risk_per_trade", RISK_PER_TRADE),
        allowlist=kw.get("allowlist", ALLOW),
        cell_params=kw.get("cell_params", CELLS),
        min_reference_trades=kw.get("min_reference_trades", 30),
    )


def test_a_passing_report_may_be_promoted(ledger: Ledger) -> None:
    assert refusals(report(), ledger) == []


def test_legacy_report_refused_with_reason(ledger: Ledger) -> None:
    legacy = {
        "strategy": "trend-pullback",
        "version": ITEM.definition.version,
        "config_hash": ITEM.config_version.config_hash,
        "code_hash": ITEM.definition.code_hash,
        "base": {"trades": 80},
        "stressed": {"profit_factor": 1.3},
        "holdout": {"label": "holdout (first use)", "evidence": [{"x": 1}]},
    }
    assert refusals(legacy, ledger) == [
        "report predates the current gate (schema 3): run validate again"
    ]


def test_promotion_recomputes_gate_from_trades(ledger: Ledger) -> None:
    few = _rows(100, IN_SAMPLE_START)
    claimed_pass = report(trades_r__base=few, trades_r__stressed=few)
    assert claimed_pass["gate_v2"]["verdict"] == "PASS"
    reasons = refusals(claimed_pass, ledger)
    assert len(reasons) == 1
    assert "INSUFFICIENT" in reasons[0] and "in_sample_trades" in reasons[0]


def test_failing_checks_are_listed(ledger: Ledger) -> None:
    rows = _perturbations()
    rows[3] = {**rows[3], "bound": None}
    reasons = refusals(report(perturbations=rows), ledger)
    assert len(reasons) == 1
    assert "FAIL" in reasons[0] and "perturbations" in reasons[0]


def test_unsigned_gate_refuses(ledger: Ledger) -> None:
    reason = "gate not signed or not calibrated for the current risk settings"
    assert reason in refusals(report(), ledger, SHIPPED)
    unsigned = SIGNED.model_copy(update={"approved_sha256": None})
    assert reason in refusals(report(), ledger, unsigned)
    uncalibrated = SIGNED.model_copy(update={"calibration_sha256": None})
    assert reason in refusals(report(), ledger, uncalibrated)
    # calibrated for other risk values than the current ones
    assert reason in refusals(report(), ledger, risk_dd=Decimal("0.06"))
    assert reason in refusals(report(), ledger, risk_per_trade=Decimal("0.005"))
    # thresholds edited after signing
    looser = SIGNED.sample.model_copy(update={"min_in_sample_trades": 5})
    assert reason in refusals(report(), ledger, SIGNED.model_copy(update={"sample": looser}))


def test_no_granted_holdout_access_refuses(tmp_path: Path) -> None:
    engine = make_engine(_sqlite(tmp_path / "bare"))
    try:
        bare = Ledger(engine)
        grant(bare, SPEC, granted=False)
        grant(bare, "a" * 64)
        parity(bare, SPEC)
        reference(bare, SPEC)
        reasons = refusals(report(), bare)
    finally:
        engine.dispose()
    assert reasons == ["no granted holdout access for this spec in the ledger"]


@pytest.mark.parametrize("status", [StrategyStatus.PAPER, StrategyStatus.VALIDATED])
def test_has_live_blocks_second_promotion(ledger: Ledger, status: StrategyStatus) -> None:
    item = load_registry(ROOT / "config/strategies")["range-reversion"]
    cv = ledger.record(item.config_version.model_copy(update={"recorded_at": T0}))
    ledger.record(
        item.definition.model_copy(
            update={
                "recorded_at": T0,
                "config_version_id": cv.id,
                "status": status,
            }
        )
    )
    reasons = refusals(report(), ledger)
    assert reasons == ["system comparison with PAPER strategies is not built (D-44)"]


@pytest.mark.parametrize(
    ("override", "fragment"),
    [
        ({"config_hash": "0" * 64}, "config hash"),
        ({"code_hash": "1" * 64}, "code hash"),
        ({"version": "9.9.9"}, "version"),
        ({"strategy": "range-reversion"}, "strategy"),
        ({"holdout": None}, "holdout"),
        ({"holdout__evidence": []}, "evidence"),
        ({"trades_r__holdout_stressed": None}, "holdout_present"),
        ({"one_slot__typical_year_drawdown": 0.041}, "one_slot_drawdown"),
        ({"holdout__label": "holdout (second use)"}, "first use"),
        # every base trade in the first 3-month window: the others are empty
        (
            {"trades_r__base": _rows(600, IN_SAMPLE_START, 3.0)},
            "positive_windows",
        ),
        ({"perturbations": []}, "not exactly the single and pairwise"),
        ({"perturbations": _perturbations()[:-1]}, "not exactly the single and pairwise"),
        ({"holdout__range": "20250901-20260301"}, "granted window"),
        (
            {"trades_r__holdout_stressed": _rows(80, datetime(2026, 1, 6, tzinfo=UTC), 48.0)},
            "outside the granted holdout window",
        ),
        (
            {"trades_r__base": _rows(600, datetime(2023, 1, 1, tzinfo=UTC), 40.0)},
            "outside the in-sample range",
        ),
    ],
)
def test_each_refusal(ledger: Ledger, override: dict[str, Any], fragment: str) -> None:
    reasons = refusals(report(**override), ledger)
    assert any(fragment in r for r in reasons), reasons


def test_only_confirmed_can_be_promoted(ledger: Ledger) -> None:
    for status in StrategyStatus:
        if status is StrategyStatus.CONFIRMED:
            continue
        reasons = refusals(report(), ledger, cur=current(status))
        assert f"status is {status.value}; only CONFIRMED can be promoted" in reasons


def test_promotion_needs_reference(tmp_path: Path) -> None:
    engine = make_engine(_sqlite(tmp_path / "noref"))
    try:
        bare = Ledger(engine)
        grant(bare, SPEC)
        parity(bare, SPEC)
        reference(bare, "a" * 64)  # another spec's reference does not count
        reasons = refusals(report(), bare)
    finally:
        engine.dispose()
    assert reasons == ["no one-slot reference for this spec (research governance reference)"]


def test_unusable_reference_is_refused_not_crashed(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    latest = ledger.latest

    def corrupt(model: Any, **filters: Any) -> Any:
        if model is GovernanceEvidence:
            raise ValueError("trades_sha256 does not match the trades")
        return latest(model, **filters)

    monkeypatch.setattr(ledger, "latest", corrupt)
    assert refusals(report(), ledger) == [
        "one-slot reference unusable: ValueError: trades_sha256 does not match the trades"
    ]


def test_promotion_still_refused_today(ledger: Ledger) -> None:
    assert refusals(report(), ledger, SHIPPED) == [UNSIGNED]


def test_ledger_config_hash_must_match(ledger: Ledger) -> None:
    assert any("config hash" in r for r in refusals(report(), ledger, config_hash="2" * 64))


@pytest.mark.parametrize("drop", ["trades_r", "one_slot", "perturbations", "missing_r_share"])
def test_malformed_report_is_refused_not_crashed(ledger: Ledger, drop: str) -> None:
    broken = copy.deepcopy(report())
    del broken[drop]
    assert any("malformed" in r for r in refusals(broken, ledger))


def test_report_without_typical_year_drawdown_is_malformed(ledger: Ledger) -> None:
    broken = report(one_slot={"max_drawdown": 0.02, "trades": 600})
    assert any("malformed" in r for r in refusals(broken, ledger))


def test_negative_one_slot_drawdown_is_malformed(ledger: Ledger) -> None:
    reasons = refusals(report(one_slot__max_drawdown=-0.02), ledger)
    assert any("malformed" in r and "positive fraction" in r for r in reasons), reasons


def test_perturbations_of_other_parameter_values_are_refused(ledger: Ledger) -> None:
    """A report made before a parameter change does not cover the current parameters."""
    moved = current().model_copy(
        update={
            "parameters": ITEM.definition.parameters | {"values": {**ITEM.params, "atr_mult": 9.0}}
        }
    )
    reasons = refusals(report(), ledger, cur=moved)
    assert len(reasons) == 1 and "not exactly the single and pairwise" in reasons[0], reasons


def test_holdout_checks_name_the_granted_window(ledger: Ledger) -> None:
    reasons = refusals(report(holdout__range="20250901-20260301"), ledger)
    assert reasons[0] == (
        "report holdout range 20250901-20260301 is not the granted window 20251001-20260401"
    )


# --- regime cells (Phase 12) -------------------------------------------------------------


def _without(rows: list[dict[str, Any]], *keys: str) -> list[dict[str, Any]]:
    return [{k: v for k, v in row.items() if k not in keys} for row in rows]


def test_report_without_cells_refused(ledger: Ledger) -> None:
    old = _without(_rows(600, IN_SAMPLE_START), "regime", "volatility")
    unlabelled = [{**row, "regime": "UNKNOWN"} for row in _rows(600, IN_SAMPLE_START)]
    for stressed in (old, unlabelled, []):
        reasons = refusals(report(trades_r__stressed=stressed), ledger)
        (no_cells,) = [r for r in reasons if r.startswith(NO_CELLS)]
        # the underlying error is named, so the owner knows what to fix
        assert no_cells.startswith(f"{NO_CELLS}: ") and len(no_cells) > len(NO_CELLS) + 2
        assert len(no_cells) <= 500


def test_rules_without_regime_cells_refused(ledger: Ledger) -> None:
    assert refusals(report(), ledger, cell_params=None) == ["governance rules lack regime_cells"]


def test_cells_for_uses_the_gate_bootstrap() -> None:
    r = report()
    got = cells_for(r, SIGNED, CELLS)
    bound = expectancy_lower_bound(
        trades_r(r["trades_r"]["stressed"]),
        float(SIGNED.in_sample.lower_bound_confidence),
        n_boot=SIGNED.bootstrap.samples,
        seed=SIGNED.bootstrap.seed,
    )
    assert {c.group for c in got.cells} == {"pooled"}
    assert [c.lower_bound_r for c in got.cells] == [bound, bound]


def test_promotion_payload_has_pooled_cells() -> None:
    r = report()
    cells = cells_for(r, SIGNED, CELLS).to_json()
    payload = promotion_payload(
        r, "d" * 64, "r.json", "trend-pullback", SIGNED, uuid.uuid4(), cells=cells
    )
    assert payload["cells"] == cells and len({c["lower_bound_r"] for c in cells}) == 1
    with pytest.raises(PromotionRefused, match="no regime cells"):
        promotion_payload(r, "d" * 64, "r.json", "trend-pullback", SIGNED, uuid.uuid4(), cells=[])

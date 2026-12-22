from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from trading_system.domain.enums import RegimeLabel, StrategyStatus
from trading_system.intelligence.selection import (
    CELLS_BASIS,
    COST_PER_SIDE,
    SHRINK_K,
    Candidate,
    Evidence,
    EvidenceError,
    load_evidence,
    rank,
    select,
    top,
)
from trading_system.strategies.registry import RegistryItem, load_registry

STRATS = Path(__file__).resolve().parents[3] / "config" / "strategies"
SIG = {"entry": True, "stop": 98.0, "target": 104.0}
ROW = {
    "close": 100.0,
    "regime_label": "TREND_UP",
    "regime_confidence": 0.8,
    "quote_vol_24h": 20_000_000.0,
}


def reg(**status: StrategyStatus) -> dict[str, RegistryItem]:
    r = load_registry(STRATS)
    for key, st in status.items():
        k = key.replace("_", "-")
        r[k] = dataclasses.replace(
            r[k], definition=r[k].definition.model_copy(update={"status": st})
        )
    return r


def test_cost_constants() -> None:
    assert pytest.approx(0.0015) == COST_PER_SIDE and SHRINK_K == 30


def test_select_reasons_for_each_rule() -> None:
    r = reg(trend_pullback=StrategyStatus.VALIDATED)
    signals = {
        "trend-pullback": SIG,
        "vol-breakout": {"entry": False, "stop": float("nan"), "target": float("nan")},
        "range-reversion": SIG,
    }
    sel = select(ROW, signals, r, research=False)
    assert sel.strategy_key == "trend-pullback"
    assert sel.reasons["trend-pullback"] == "eligible"
    assert sel.reasons["vol-breakout"] == "status DRAFT not eligible"
    assert sel.reasons["range-reversion"] == "status DRAFT not eligible"
    sel = select(ROW, signals, r, research=True)
    assert sel.reasons["vol-breakout"] == "no entry signal"
    assert sel.reasons["range-reversion"] == "regime TREND_UP not supported"


def test_select_rejects_disabled_bad_stop_and_missing_signal() -> None:
    r = load_registry(STRATS)
    r["trend-pullback"] = dataclasses.replace(
        r["trend-pullback"],
        definition=r["trend-pullback"].definition.model_copy(update={"enabled": False}),
    )
    row = ROW | {"regime_label": "BREAKOUT"}
    sel = select(
        row, {"trend-pullback": SIG, "vol-breakout": SIG | {"stop": 90.0}}, r, research=True
    )
    assert sel.strategy_key is None
    assert sel.reasons["trend-pullback"] == "disabled"
    assert sel.reasons["vol-breakout"] == "stop outside the 4.5% limit"
    assert sel.reasons["range-reversion"] == "no signal row"


def test_select_uncertain_regime_is_no_trade() -> None:
    sel = select(ROW | {"regime_label": "UNCERTAIN"}, {"trend-pullback": SIG}, reg(), research=True)
    assert sel.strategy_key is None
    assert sel.reasons["trend-pullback"] == "regime UNCERTAIN not supported"


def test_select_two_eligible_picks_higher_edge_then_key() -> None:
    r = reg()
    signals = {"trend-pullback": SIG, "vol-breakout": SIG}
    assert select(ROW, signals, r, research=True).strategy_key == "trend-pullback"  # tie → key
    ev = Evidence.model_validate(
        {
            "entries": [
                {
                    "strategy_key": "vol-breakout",
                    "regime": "TREND_UP",
                    "expectancy_r": 0.3,
                    "trades": 60,
                }
            ]
        }
    )
    assert select(ROW, signals, r, research=True, evidence=ev).strategy_key == "vol-breakout"


def test_shrinkage_maths() -> None:
    ev = Evidence.model_validate(
        {
            "entries": [
                {
                    "strategy_key": "trend-pullback",
                    "regime": "TREND_UP",
                    "expectancy_r": 0.4,
                    "trades": 30,
                }
            ]
        }
    )
    assert ev.edge("trend-pullback", RegimeLabel.TREND_UP) == pytest.approx(0.2)
    assert ev.edge("trend-pullback", RegimeLabel.RANGE) == 0.0
    assert Evidence().edge("trend-pullback", RegimeLabel.TREND_UP) == 0.0


def cand(
    pair: str, key: str = "trend-pullback", conf: float = 0.8, qv: float = 20e6, stop: float = 98.0
) -> Candidate:
    return Candidate(
        pair=pair,
        strategy_key=key,
        regime=RegimeLabel.TREND_UP,
        regime_confidence=conf,
        quote_vol_24h=qv,
        entry_price=100.0,
        stop=stop,
        min_quote_volume_24h=5e6,
    )


def test_score_formula_with_evidence() -> None:
    ev = Evidence.model_validate(
        {
            "entries": [
                {
                    "strategy_key": "trend-pullback",
                    "regime": "TREND_UP",
                    "expectancy_r": 0.6,
                    "trades": 90,
                }
            ]
        }
    )
    (r,) = rank([cand("BTC/USDT", qv=5e6)], ev, research=False)
    edge = 0.6 * 90 / 120
    liq = 5e6 / 10e6
    cost = 2 * 0.0015 / 0.02  # round trip in R for a 2% stop
    assert r.components == pytest.approx(
        {
            "expected_edge": edge,
            "regime_confidence": 0.8,
            "liquidity_factor": liq,
            "cost_penalty": cost,
        }
    )
    assert r.score == pytest.approx(edge * 0.8 * liq - cost)
    assert r.basis == "evidence"


def test_no_evidence_outside_research_is_no_trade() -> None:
    ranked = rank([cand("BTC/USDT"), cand("ETH/USDT")], Evidence(), research=False)
    assert all(r.score < 0 for r in ranked)
    assert top(ranked, research=False) is None


def test_research_without_evidence_orders_by_confidence_and_liquidity() -> None:
    ranked = rank(
        [cand("BTC/USDT", conf=0.7), cand("ETH/USDT", conf=0.9)], Evidence(), research=True
    )
    assert [r.candidate.pair for r in ranked] == ["ETH/USDT", "BTC/USDT"]
    assert ranked[0].score == pytest.approx(0.9) and ranked[0].basis == "research-no-evidence"
    best = top(ranked, research=True)
    assert best is not None and best.candidate.pair == "ETH/USDT"


def test_ties_are_deterministic_in_research_and_no_trade_outside() -> None:
    a, b = cand("ETH/USDT"), cand("BTC/USDT")
    ranked = rank([a, b], Evidence(), research=True)
    assert [r.candidate.pair for r in ranked] == ["BTC/USDT", "ETH/USDT"]
    assert rank([b, a], Evidence(), research=True) == ranked
    ev = Evidence.model_validate(
        {
            "entries": [
                {
                    "strategy_key": "trend-pullback",
                    "regime": "TREND_UP",
                    "expectancy_r": 1.0,
                    "trades": 300,
                }
            ]
        }
    )
    tied = rank([a, b], ev, research=False)
    assert tied[0].score > 0 and top(tied, research=False) is None  # spec: ties → NO_TRADE


def test_missing_inputs_score_zero_liquidity() -> None:
    (r,) = rank([cand("BTC/USDT", qv=float("nan"))], Evidence(), research=True)
    assert r.components["liquidity_factor"] == 0.0 and top([r], research=True) is None


def test_load_evidence(tmp_path: Path) -> None:
    f = tmp_path / "e.json"
    f.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "strategy_key": "trend-pullback",
                        "regime": "TREND_UP",
                        "expectancy_r": 0.1,
                        "trades": 5,
                    }
                ]
            }
        )
    )
    assert load_evidence(f).edge("trend-pullback", RegimeLabel.TREND_UP) == pytest.approx(
        0.1 * 5 / 35
    )
    assert load_evidence(None) == Evidence()
    f.write_text("{bad")
    with pytest.raises(EvidenceError):
        load_evidence(f)
    f.write_text(
        json.dumps(
            {
                "entries": [
                    {"strategy_key": "x", "regime": "TREND_UP", "expectancy_r": 0.1, "trades": -1}
                ]
            }
        )
    )
    with pytest.raises(EvidenceError):
        load_evidence(f)
    with pytest.raises(EvidenceError):
        load_evidence(tmp_path / "missing.json")


def test_select_garbage_row_fails_closed() -> None:
    sel = select(
        {"regime_label": "MOON", "close": "n/a"}, {"trend-pullback": SIG}, reg(), research=True
    )
    assert sel.strategy_key is None
    assert sel.reasons["trend-pullback"] == "regime UNCERTAIN not supported"
    sel = select(ROW | {"close": None}, {"trend-pullback": SIG}, reg(), research=True)
    assert sel.reasons["trend-pullback"] == "stop outside the 4.5% limit"


# --- regime cells (Phase 12) -------------------------------------------------------------

LOW, HIGH = RegimeLabel.LOW_VOLATILITY, RegimeLabel.HIGH_VOLATILITY


def cell_evidence(*cells: tuple[str, float | None], key: str = "trend-pullback") -> Evidence:
    return Evidence.model_validate(
        {
            "basis": CELLS_BASIS,
            "entries": [
                {
                    "strategy_key": key,
                    "regime": "TREND_UP",
                    "volatility": volatility,
                    "expectancy_r": 1.5,
                    "trades": 100,
                    "lower_bound_r": bound,
                }
                for volatility, bound in cells
            ],
        }
    )


def vcand(volatility: RegimeLabel | None) -> Candidate:
    return dataclasses.replace(cand("BTC/USDT"), volatility=volatility)


def test_edge_is_cell_lower_bound() -> None:
    ev = cell_evidence(("LOW_VOLATILITY", 0.4), ("HIGH_VOLATILITY", 0.7))
    assert ev.edge("trend-pullback", RegimeLabel.TREND_UP, LOW) == 0.4
    assert ev.edge("trend-pullback", RegimeLabel.TREND_UP, HIGH) == 0.7
    (r,) = rank([vcand(HIGH)], ev, research=False)
    assert r.components["expected_edge"] == 0.7 and r.basis == "evidence"


def test_uncertain_volatility_uses_lowest_cell() -> None:
    ev = cell_evidence(("LOW_VOLATILITY", 0.4), ("HIGH_VOLATILITY", 0.7), ("UNCERTAIN", 0.9))
    for volatility in (None, RegimeLabel.UNCERTAIN):
        assert ev.edge("trend-pullback", RegimeLabel.TREND_UP, volatility) == 0.4
    # no exact cell: the lowest of that trend label's cells
    low_only = cell_evidence(("LOW_VOLATILITY", 0.4))
    assert low_only.edge("trend-pullback", RegimeLabel.TREND_UP, HIGH) == 0.4
    # a cell without a bound counts as 0, never as missing
    partial = cell_evidence(("LOW_VOLATILITY", 0.4), ("HIGH_VOLATILITY", None))
    assert partial.edge("trend-pullback", RegimeLabel.TREND_UP, None) == 0.0
    assert partial.edge("trend-pullback", RegimeLabel.TREND_UP, HIGH) == 0.0


def test_missing_cell_edge_zero_no_trade() -> None:
    ev = cell_evidence(("LOW_VOLATILITY", 0.4))
    assert ev.edge("trend-pullback", RegimeLabel.RANGE, LOW) == 0.0
    assert ev.edge("vol-breakout", RegimeLabel.TREND_UP, LOW) == 0.0
    ranked = rank(
        [dataclasses.replace(vcand(LOW), strategy_key="vol-breakout")], ev, research=False
    )
    assert ranked[0].components["expected_edge"] == 0.0
    assert top(ranked, research=False) is None


def test_select_uses_the_rows_volatility() -> None:
    r = reg(trend_pullback=StrategyStatus.VALIDATED, vol_breakout=StrategyStatus.VALIDATED)
    ev = Evidence(
        basis=CELLS_BASIS,
        entries=cell_evidence(("LOW_VOLATILITY", 0.1), ("HIGH_VOLATILITY", 0.9)).entries
        + cell_evidence(("LOW_VOLATILITY", 0.5), key="vol-breakout").entries,
    )
    signals = {"trend-pullback": SIG, "vol-breakout": SIG}
    high = ROW | {"vol_label": "HIGH_VOLATILITY"}
    assert select(high, signals, r, research=False, evidence=ev).strategy_key == "trend-pullback"
    low = ROW | {"vol_label": "LOW_VOLATILITY"}
    assert select(low, signals, r, research=False, evidence=ev).strategy_key == "vol-breakout"


def test_research_evidence_keeps_shrink() -> None:
    entry = {
        "strategy_key": "trend-pullback",
        "regime": "TREND_UP",
        "expectancy_r": 0.4,
        "trades": 30,
    }
    for basis in ("", "in-sample", "holdout"):
        ev = Evidence.model_validate({"basis": basis, "entries": [entry]})
        assert ev.edge("trend-pullback", RegimeLabel.TREND_UP, HIGH) == pytest.approx(0.2)


def test_score_formula_unchanged() -> None:
    ev = Evidence.model_validate(
        {
            "entries": [
                {
                    "strategy_key": "trend-pullback",
                    "regime": "TREND_UP",
                    "expectancy_r": 0.6,
                    "trades": 90,
                }
            ]
        }
    )
    (with_vol,) = rank([vcand(HIGH)], ev, research=False)
    (without,) = rank([vcand(None)], ev, research=False)
    assert with_vol.components == without.components and with_vol.score == without.score
    assert with_vol.score == pytest.approx(0.6 * 90 / 120 * 0.8 * 1.0 - 2 * 0.0015 / 0.02)

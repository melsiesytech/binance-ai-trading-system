from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import yaml

from research.screenkit import START
from trading_system.dashboard.runs import RunStore
from trading_system.research.screener import display
from trading_system.research.screener.engine import SimTrade

ROOT = Path(__file__).resolve().parents[3]


def sim(day: int, r: float, risk: float) -> SimTrade:
    at = START + timedelta(days=day)
    return SimTrade(
        pair="ETH/USDT",
        strategy_key="idea",
        regime="RANGE",
        volatility="LOW_VOLATILITY",
        signal_at=at,
        entry_at=at,
        exit_at=at + timedelta(hours=3),
        entry_price=100.0,
        exit_price=100.0 + r * risk,
        stop=100.0 - risk,
        risk_per_unit=risk,
        r=r,
        exit_reason="target",
    )


def test_limits_are_the_configured_ones() -> None:
    risk = yaml.safe_load((ROOT / "config/risk/provisional.yaml").read_text())
    assert float(risk["risk_per_trade"]) == display.RISK_PER_TRADE
    assert float(risk["max_allocation_per_asset"]) == display.MAX_ALLOCATION
    assert float(risk["paper_wallet_usdt"]) == display.WALLET


def test_sizes_by_hand() -> None:
    first, second, third = display.sized([sim(1, 2.0, 2.0), sim(2, -1.0, 2.0), sim(3, 1.0, 0.5)], 0)
    # risk 0.25 of 100 over a 2% stop: 12.5 in the coin; +2R is +0.50
    assert first["stake"] == pytest.approx(12.5) and first["profit"] == pytest.approx(0.5)
    assert second["profit"] == pytest.approx(-0.0025 * 100.5)
    # a 0.5% stop would need half the balance: capped at a quarter
    balance = 100.5 - 0.25125
    assert third["stake"] == pytest.approx(balance / 4)
    assert third["profit"] == pytest.approx(balance / 4 * 0.005)


def write(folder: Path) -> Path | None:
    return display.write_display_run(
        folder,
        key="idea",
        version="1.0.0",
        params={"lookback": 24.0},
        trades=[sim(1, -1.0, 2.0)],
        fee_per_side=0.001,
        start=START,
        end=START + timedelta(days=9),
        now=START + timedelta(days=10),
    )


def test_written_run_says_the_risk_engine_did_not_run(tmp_path: Path) -> None:
    assert write(tmp_path) is not None
    (head,), _ = RunStore(tmp_path).heads()
    assert head["kind"] == "screener" and head["params"] == {"lookback": 24.0}
    assert "did not run" in head["sizing"]


def test_a_write_failure_does_not_raise(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("")
    assert write(tmp_path / "file") is None

"""Evaluation reports: they measure, they never change anything."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_system.config.risk import load_risk_config
from trading_system.intelligence.evaluation import (
    RuleBaseline,
    TradeOutcome,
    fold_ranges,
    ranking_report,
    regime_report,
    separation,
    strategy_by_regime,
    walk_forward,
)
from trading_system.portfolio.capital import capital_report

ROOT = Path(__file__).resolve().parents[3]

LABELS = ["TREND_UP", "TREND_DOWN", "RANGE"]


def labelled(n: int = 3000, informative: bool = True, seed: int = 1) -> pd.DataFrame:
    """Labels hold for 48 h blocks; when informative, the label sets the drift."""
    rng = np.random.default_rng(seed)
    blocks = rng.choice(LABELS, size=n // 48 + 1)
    label = np.repeat(blocks, 48)[:n]
    drift = {"TREND_UP": 0.002, "TREND_DOWN": -0.002, "RANGE": 0.0}
    mu = np.array([drift[x] for x in label]) if informative else np.zeros(n)
    close = 100 * np.exp(np.cumsum(mu + rng.normal(0, 0.003, n)))
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC"),
            "close": close,
            "regime_label": label,
            "vol_label": "UNCERTAIN",
        }
    )


def test_regime_report_separates_informative_labels() -> None:
    good = regime_report({"A/USDT": labelled()}, horizon=24)
    assert good["by_label"]["TREND_UP"]["mean_forward_return"] > 0
    assert good["by_label"]["TREND_DOWN"]["mean_forward_return"] < 0
    assert good["separation"] > 0.3
    assert 0 < good["flip_rate"] < 0.05  # labels change about once per 48 h
    shuffled = labelled()
    shuffled["regime_label"] = np.random.default_rng(5).permutation(shuffled["regime_label"])
    noise = regime_report({"A/USDT": shuffled}, horizon=24)
    assert noise["separation"] < 0.02
    assert noise["flip_rate"] > 0.5
    assert "not evidence of future profit" in good["disclaimer"]


def test_regime_report_volatility_axis() -> None:
    f = labelled()
    rng = np.random.default_rng(7)
    f["vol_label"] = np.repeat(
        rng.choice(["LOW_VOLATILITY", "HIGH_VOLATILITY"], size=len(f) // 48 + 1), 48
    )[: len(f)]
    f.loc[:99, "vol_label"] = "UNCERTAIN"
    logc = np.log(f["close"].to_numpy())
    drift = np.where(f["vol_label"] == "HIGH_VOLATILITY", 0.004, -0.004)
    f["close"] = 100 * np.exp(np.cumsum(drift + np.diff(logc, prepend=logc[0]) * 0.1))
    r = regime_report({"A/USDT": f}, horizon=24)
    vol = r["volatility"]
    assert set(vol["by_label"]) == {"LOW_VOLATILITY", "HIGH_VOLATILITY", "UNCERTAIN"}
    assert vol["by_label"]["HIGH_VOLATILITY"]["mean_forward_return"] > 0
    assert vol["by_label"]["LOW_VOLATILITY"]["mean_forward_return"] < 0
    assert vol["separation"] > 0.3
    assert sum(v["count"] for v in vol["by_label"].values()) == r["candles"]


def test_forward_returns_never_cross_the_end() -> None:
    r = regime_report({"A/USDT": labelled(n=100)}, horizon=24)
    assert sum(v["count"] for v in r["by_label"].values()) == 100 - 24


def test_separation_handles_degenerate_groups() -> None:
    assert separation({"A": [0.1] * 40}) == 0.0
    assert separation({"A": [0.1] * 5, "B": [0.2] * 5}, min_group=30) == 0.0


def test_fold_ranges_never_overlap_and_train_precedes_test() -> None:
    start = datetime(2025, 1, 1, tzinfo=UTC)
    folds = fold_ranges(start, start + timedelta(days=100), folds=4)
    assert len(folds) == 4
    for (train_end, test_start, test_end), nxt in zip(folds, [*folds[1:], None], strict=True):
        assert train_end <= test_start < test_end
        if nxt is not None:
            assert test_end <= nxt[1]


def test_walk_forward_refits_each_fold_on_earlier_data_only() -> None:
    seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    class Spy(RuleBaseline):
        def fit(self, train: pd.DataFrame) -> None:
            self.train_end = train["date"].max()

        def predict(self, test: pd.DataFrame) -> pd.Series:
            seen.append((self.train_end, test["date"].min()))
            return super().predict(test)

    out = walk_forward(Spy(), {"A/USDT": labelled()}, folds=4, horizon=24)
    assert len(out["folds"]) == 4 and len(seen) == 4
    assert all(train_end < test_start for train_end, test_start in seen)
    assert [t for _, t in seen] == sorted(t for _, t in seen)
    assert out["mean_separation"] > 0.3


def outcome(
    score: float, r: float, key: str = "trend-pullback", regime: str = "TREND_UP"
) -> TradeOutcome:
    return TradeOutcome(score=score, r_multiple=r, strategy_key=key, regime=regime)


def test_ranking_report_measures_score_vs_result() -> None:
    rising = [outcome(s, s * 2 - 1) for s in np.linspace(0, 1, 50)]
    r = ranking_report(rising)
    assert r["trades"] == 50 and r["spearman"] == pytest.approx(1.0)
    assert [b["mean_r"] for b in r["quintiles"]] == sorted(b["mean_r"] for b in r["quintiles"])
    assert ranking_report([])["spearman"] is None
    assert ranking_report([outcome(0.5, 1.0)] * 3)["quintiles"] == []


def test_strategy_by_regime_shows_which_strategy_wins_where() -> None:
    trades = [
        *[outcome(0.5, 0.5, "trend-pullback", "TREND_UP")] * 10,
        *[outcome(0.5, -0.2, "trend-pullback", "RANGE")] * 10,
        *[outcome(0.5, 0.3, "range-reversion", "RANGE")] * 10,
    ]
    r = strategy_by_regime(trades)
    assert r["by_regime"]["RANGE"]["best"] == "range-reversion"
    assert r["by_regime"]["TREND_UP"]["best"] == "trend-pullback"
    assert r["best_differs_by_regime"] is True


def test_capital_report_recommends_only() -> None:
    from trading_system.domain.portfolio import PortfolioSnapshot

    cfg = load_risk_config(ROOT / "config/risk/provisional.yaml")
    t = datetime(2026, 1, 1, tzinfo=UTC)
    snaps = [
        PortfolioSnapshot(
            recorded_at=t + timedelta(hours=i),
            as_of=t + timedelta(hours=i),
            cash=Decimal(75 if i % 2 else 100),
            positions_value=Decimal(25 if i % 2 else 0),
            equity=Decimal(100),
            available_cash=Decimal(75 if i % 2 else 100),
            realised_pnl=Decimal(0),
            unrealised_pnl=Decimal(0),
            fees_paid=Decimal(0),
            peak_equity=Decimal(100),
            day_start_equity=Decimal(100),
            week_start_equity=Decimal(100),
            open_positions=i % 2,
            state_consistent=True,
        )
        for i in range(10)
    ]
    r = capital_report(snaps, rejected={"PER_ASSET_CAP": 3, "DAILY_LOSS": 1}, config=cfg)
    assert r["average_deployed_share"] == pytest.approx(0.125)
    assert r["average_idle_share"] == pytest.approx(0.875)
    assert r["max_deployable_share"] == pytest.approx(0.25)  # 1 position × 25% per asset
    assert r["sizing_rejections"] == {"PER_ASSET_CAP": 3}
    assert r["recommendations"] and all("owner" in x for x in r["recommendations"])
    assert capital_report([], rejected={}, config=cfg)["average_deployed_share"] is None

from __future__ import annotations

import dataclasses
import json
import shutil
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from trading_system.domain.enums import RegimeLabel
from trading_system.integrations.freqtrade import validation as v
from trading_system.intelligence.selection import Candidate, load_evidence, rank

T0 = datetime(2025, 1, 1, tzinfo=UTC)


def tr(
    day: int,
    profit: float,
    regime: str = "TREND_UP",
    risk: float = 0.25,
    hours: float = 10.0,
    stake: float = 20.0,
) -> v.TradeResult:
    opened = T0 + timedelta(days=day)
    return v.TradeResult(
        pair="BTC/USDT",
        strategy_key="trend-pullback",
        regime=regime,
        opened=opened,
        closed=opened + timedelta(hours=hours),
        profit_abs=profit,
        stake=stake,
        fees=0.04,
        risk_usdt=risk,
        exit_reason="target" if profit > 0 else "stop_loss",
    )


TRADES = [tr(1, 0.5), tr(5, -0.25), tr(40, 0.5, "BREAKOUT"), tr(45, -0.25), tr(70, 0.3)]
END = T0 + timedelta(days=90)


def test_metrics_has_every_required_field() -> None:
    m = v.compute_metrics(
        TRADES, 100.0, T0, END, btc=(60000.0, 66000.0), rejected=Counter({"SPREAD": 3})
    )
    for key in v.REQUIRED_METRICS:
        assert key in m, key
    assert m["trades"] == 5
    assert m["net_return"] == pytest.approx(0.008)
    assert m["profit_factor"] == pytest.approx(1.3 / 0.5)
    assert m["expectancy_usdt"] == pytest.approx(0.16)
    assert m["expectancy_r"] == pytest.approx((2 - 1 + 2 - 1 + 1.2) / 5)
    assert m["win_loss"]["wins"] == 3 and m["win_loss"]["losses"] == 2
    assert m["max_drawdown"] == pytest.approx(0.25 / 100.5)
    assert m["benchmarks"] == {"cash": 0.0, "buy_and_hold_btc": pytest.approx(0.1)}
    assert m["rejected_by_check"] == {"SPREAD": 3}
    assert m["per_regime"]["BREAKOUT"]["trades"] == 1
    assert m["max_trade_share"] == pytest.approx(0.5 / 0.8)  # of net profit
    assert m["share_positive_months"] == pytest.approx(1.0)
    mc = m["monte_carlo_drawdown"]
    assert mc["p50"] <= mc["p95"] <= mc["p99"]
    assert m["avg_duration_hours"] == pytest.approx(10.0)
    assert m["exposure"] == pytest.approx(50 / (90 * 24))


def test_metrics_without_trades() -> None:
    m = v.compute_metrics([], 100.0, T0, END, btc=None, rejected=Counter())
    assert m["trades"] == 0 and m["profit_factor"] is None and m["expectancy_r"] is None
    assert m["benchmarks"]["buy_and_hold_btc"] is None


def test_slippage_only_makes_things_worse() -> None:
    worse = v.apply_slippage(TRADES, 0.0015)
    assert all(w.profit_abs < t.profit_abs for w, t in zip(worse, TRADES, strict=True))
    assert worse[0].profit_abs == pytest.approx(0.5 - 2 * 0.0015 * 20.0)
    assert worse[0].slippage == pytest.approx(2 * 0.0015 * 20.0)
    assert v.compute_metrics(worse, 100.0, T0, END, None, Counter())["slippage"] > 0


def test_windows_split_by_calendar_quarter_length() -> None:
    w = v.windows(TRADES, T0, END, months=1)
    assert [x["trades"] for x in w] == [2, 2, 1]
    assert w[0]["start"] == T0.isoformat()


def test_gate_is_provisional_and_checks_each_threshold() -> None:
    base = v.compute_metrics(TRADES, 100.0, T0, END, btc=None, rejected=Counter())
    checks = v.gate(base, base, v.windows(TRADES, T0, END, months=1))
    names = {c["check"] for c in checks}
    assert names == {
        "profit_factor_stressed",
        "max_drawdown",
        "min_trades",
        "positive_periods",
        "max_trade_share",
    }
    assert all(c["status"] == "provisional, owner to approve" for c in checks)
    assert {c["check"]: c["passed"] for c in checks}["min_trades"] is False  # 5 < 50


def test_evidence_round_trips_into_rank(tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    v.write_evidence(path, TRADES, basis="in-sample")
    ev = load_evidence(path)
    assert ev.lookup("trend-pullback", RegimeLabel.TREND_UP) is not None
    c = Candidate(
        pair="BTC/USDT",
        strategy_key="trend-pullback",
        regime=RegimeLabel.TREND_UP,
        regime_confidence=1.0,
        quote_vol_24h=1e9,
        entry_price=100.0,
        stop=98.0,
        min_quote_volume_24h=5e6,
    )
    (r,) = rank([c], ev, research=False)
    assert r.basis == "evidence" and r.components["expected_edge"] > 0
    # merging keeps other strategies' entries and replaces this one's
    other = dataclasses.replace(tr(1, 1.0, regime="RANGE"), strategy_key="range-reversion")
    v.write_evidence(path, [other], basis="in-sample")
    data = json.loads(path.read_text())
    assert {e["strategy_key"] for e in data["entries"]} == {"trend-pullback", "range-reversion"}


def test_cli_fails_closed_without_a_ledger(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from trading_system.__main__ import main
    from trading_system.config import settings

    def broken(**_: object) -> None:
        raise settings.ConfigurationError("no database")

    monkeypatch.setattr(settings, "load_app_settings", broken)
    args = ["validate", "--strategy", "trend-pullback", "--datadir", "x", "--end", "20260101"]
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["error"] == "ledger unavailable: ConfigurationError"


def test_cli_reports_a_missing_or_invalid_gate_yaml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from trading_system.__main__ import main

    cfg = tmp_path / "config"
    shutil.copytree(v._config_dir() / "strategies", cfg / "strategies")
    monkeypatch.setattr(v, "_config_dir", lambda: cfg)
    args = ["validate", "--strategy", "trend-pullback", "--datadir", "x", "--end", "20260101"]
    assert main(args) == 1  # missing file
    assert "gate.yaml" in json.loads(capsys.readouterr().out)["error"]
    (cfg / "intelligence").mkdir()
    (cfg / "intelligence" / "gate.yaml").write_text("holdout: [not, a, mapping]\n")
    assert main(args) == 1  # invalid file
    assert "gate.yaml" in json.loads(capsys.readouterr().out)["error"]


def test_markdown_states_the_disclaimer() -> None:
    m = v.compute_metrics(TRADES, 100.0, T0, END, btc=None, rejected=Counter())
    md = v.render_markdown(
        {
            "strategy": "trend-pullback",
            "version": "1.0.0",
            "base": m,
            "stressed": m,
            "gate": v.gate(m, m, []),
            "windows": [],
            "sensitivity": [],
            "holdout": None,
            "generated_at": "x",
            "fundamentals": {"macro": "partly covered (2026-01-01 to 2027-12-31)"},
        }
    )
    assert "not evidence of future profit" in md
    assert "| macro | partly covered (2026-01-01 to 2027-12-31) |" in md
    assert "provisional, owner to approve" in md


def test_cli_refuses_an_unknown_strategy(capsys: pytest.CaptureFixture[str]) -> None:
    from trading_system.__main__ import main

    assert main(["validate", "--strategy", "grid-x", "--datadir", "x", "--end", "20260101"]) == 1
    assert "unknown strategy" in json.loads(capsys.readouterr().out)["error"]


def test_daily_ratios_work_when_data_starts_mid_day() -> None:
    start = T0 + timedelta(hours=14)
    m = v.compute_metrics(TRADES, 100.0, start, END + timedelta(hours=14), None, Counter())
    assert m["sharpe"] is not None and m["sortino"] is not None


def test_run_without_a_research_ledger_fails_loudly() -> None:
    with pytest.raises(RuntimeError):
        v.require_ledger(None)


def test_evidence_skips_trades_without_a_regime(tmp_path: Path) -> None:
    unknown = dataclasses.replace(tr(1, 0.5), regime="UNKNOWN")
    ev = v.write_evidence(tmp_path / "e.json", [unknown, tr(2, 0.5)], basis="in-sample")
    assert [e.regime.value for e in ev.entries] == ["TREND_UP"]

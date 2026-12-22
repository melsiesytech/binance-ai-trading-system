"""Screener trials in the ledger: the gate counts them, validate files its trials under the
library family, and ``research screen run`` registers one trial per variant."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from research.helpers import put_hourly
from research.screenkit import save_week

import trading_system.__main__ as cli
from trading_system.domain.research import ResearchTrial
from trading_system.evidence.gate import load_gate
from trading_system.evidence.holdout import anchor_end
from trading_system.evidence.inputs import gate_inputs_from, perturbations, read_daily
from trading_system.integrations.freqtrade import validation as v
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger
from trading_system.research.data.store import ResearchStore
from trading_system.strategies.grammar.model import family_key, library
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[2]
CFG = load_gate(ROOT / "config" / "intelligence" / "gate.yaml")
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
H = "c" * 64
PARAMS = {"a": 10.0, "b": 4.0}
NOW = datetime(2026, 12, 12, 15, 30, tzinfo=UTC)


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    yield Ledger(engine)
    engine.dispose()


def _report() -> dict[str, Any]:
    base = [
        {
            "pair": f"P{i % 4}/USDT",
            "closed": (
                datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=3 * i, hours=5)
            ).isoformat(),
            "r": -1.0 if i % 3 == 2 else 2.0,
        }
        for i in range(40)
    ]
    return {
        "schema": 3,
        "strategy": "trend-pullback",
        "version": "1.0.0",
        "config_hash": H,
        "code_hash": H,
        "in_sample": "20240101-20240601",
        "trades_r": {"base": base, "stressed": base, "holdout_stressed": None},
        "missing_r_share": 0.025,
        "daily_r_sha256": "d" * 64,
        "perturbations": [
            {"params": p, "bound": 0.2}
            for p in perturbations(PARAMS, float(CFG.robustness.perturbation))
        ],
        "one_slot": {"max_drawdown": 0.01, "typical_year_drawdown": 0.01, "trades": 40},
    }


def _screener_trial(ledger: Ledger, tmp: Path, name: str, family: str, seed: int) -> ResearchTrial:
    import hashlib

    from trading_system.evidence.inputs import daily_csv

    index = pd.date_range("2023-12-01", periods=150, freq="D", tz="UTC")
    series = pd.Series([float((i * seed) % 7 - 3) for i in range(150)], index=index)
    file = tmp / f"{name}.csv"
    file.write_bytes(daily_csv(series))
    return ledger.record(
        ResearchTrial(
            recorded_at=NOW,
            spec_hash=hashlib.sha256(name.encode()).hexdigest(),
            strategy_key="vol-breakout",
            version="1.0.0",
            config_hash=H,
            family=family,
            data_from=NOW - timedelta(days=300),
            data_to=NOW,
            engine="screener",
            selecting=True,
            metrics={},
            daily_r_path=str(file),
            daily_r_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        )
    )


def test_screener_trials_counted_in_gate_inputs(ledger: Ledger, tmp_path: Path) -> None:
    mine = family_key(library()["trend-pullback"])
    same = _screener_trial(ledger, tmp_path, "same", mine, 3)
    other = _screener_trial(ledger, tmp_path, "other", family_key(library()["vol-breakout"]), 5)
    inputs = gate_inputs_from(
        _report(), ledger, CFG, Decimal("0.05"), params=PARAMS, allowlist=None
    )
    assert {str(same.id), str(other.id)} <= set(inputs.all_selecting_daily.columns)
    assert str(same.id) in inputs.family_daily.columns
    assert str(other.id) not in inputs.family_daily.columns
    assert inputs.extra_independent_trials == 0
    assert read_daily(same.daily_r_path, same.daily_r_sha256) is not None


FIRST = datetime(2024, 1, 1, tzinfo=UTC)
DATA_END = datetime(2026, 12, 12, tzinfo=UTC)


def test_validate_family_uses_library_family_key(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake(
        _cfg: dict[str, Any],
        _key: str,
        timerange: str,
        *,
        params: dict[str, float] | None = None,
        fee: float = v.BASE_FEE,
    ) -> v.RunOutput:
        lo = datetime.strptime(timerange.split("-")[0], "%Y%m%d").replace(tzinfo=UTC)
        trades = [
            v.TradeResult(
                pair=f"P{i % 4}/USDT",
                strategy_key="trend-pullback",
                regime="TREND_UP",
                opened=lo + timedelta(days=7 * i + 1),
                closed=lo + timedelta(days=7 * i + 1, hours=10),
                profit_abs=0.5 if i % 3 else -0.25,
                stake=20.0,
                fees=0.04,
                risk_usdt=0.25,
                exit_reason="target",
            )
            for i in range(20)
        ]
        return v.RunOutput(trades=trades, rejected=Counter(), ledger_url=None)

    monkeypatch.setattr(v, "run_backtest", fake)
    monkeypatch.setattr(v, "_first_date", lambda *_: FIRST)
    cfg = {
        "datadir": str(tmp_path / "data"),
        "user_data_dir": str(tmp_path / "user_data"),
        "exchange": {"pair_whitelist": ["BTC/USDT"]},
    }
    v.run_validation(
        cfg,
        "trend-pullback",
        DATA_END,
        holdout=False,
        out_dir=tmp_path / "out",
        registry=load_registry(ROOT / "config" / "strategies"),
        ledger=ledger,
        gate=CFG,
        now=NOW,
    )
    trials = ledger.recorded_since(ResearchTrial, EPOCH)
    assert trials and all(t.engine == "freqtrade" for t in trials)
    expected = family_key(library()["trend-pullback"])
    assert expected != "trend-pullback"
    assert {t.family for t in trials} == {expected}


def _screen_world(tmp_path: Path, ledger_url: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "md"
    store = ResearchStore(root)
    start = datetime(2025, 1, 6, tzinfo=UTC)
    for symbol in ("BTCUSDT", "ETHUSDT"):
        put_hourly(store, symbol, start, start + timedelta(days=21), quote_volume=1e7)
    for week in range(3):
        save_week(store, (start + timedelta(days=7 * week)).date(), ["ETHUSDT"])
    engine = make_engine(ledger_url)
    anchor_end(Ledger(engine), datetime(2026, 3, 2, 12, tzinfo=UTC))  # holdout from 2025-03-03
    engine.dispose()
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "trading_system.research.universe.select.universe_members", lambda _s: ["ETHUSDT"]
    )  # save_week stores selections without metric rows
    return root


def test_screen_run_cli_registers_trials(
    ledger_url: str, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _screen_world(tmp_path, ledger_url, monkeypatch)
    spec = tmp_path / "spec.json"
    spec.write_text(library()["vol-breakout"].model_dump_json())
    argv = [
        "research", "screen", "run", "--spec", str(spec), "--from", "2025-01-06",
        "--root", str(root), "--now", "2026-03-02T12:00:00+00:00",
    ]  # fmt: skip
    code = cli.main(argv)
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0, out
    doc = library()["vol-breakout"]
    assert out["family"] == family_key(doc) and out["variants"] == len(out["trial_ids"]) == 81
    assert out["reused"] == 0 and out["range"][1].startswith("2025-03-03")
    engine = make_engine(ledger_url)
    try:
        rows = Ledger(engine).recorded_since(ResearchTrial, EPOCH, engine="screener")
    finally:
        engine.dispose()
    assert len(rows) == 81 and {r.family for r in rows} == {family_key(doc)}
    assert all(r.selecting and r.daily_r_path and Path(r.daily_r_path).is_file() for r in rows)
    assert {str(r.id) for r in rows} == set(out["trial_ids"])
    # a second run screens nothing new
    assert cli.main(argv) == 0
    again = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert again["reused"] == 81 and set(again["trial_ids"]) == set(out["trial_ids"])


def test_screen_run_cli_refuses_range_into_holdout(
    ledger_url: str, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _screen_world(tmp_path, ledger_url, monkeypatch)
    spec = tmp_path / "spec.json"
    spec.write_text(library()["vol-breakout"].model_dump_json())
    code = cli.main(
        ["research", "screen", "run", "--spec", str(spec), "--from", "2025-04-01",
         "--root", str(root), "--now", "2026-03-02T12:00:00+00:00"]
    )  # fmt: skip
    assert code == 1
    assert "not before the in-sample end" in json.loads(capsys.readouterr().out)["error"]


def test_screen_run_cli_refuses_calendar_features(
    ledger_url: str, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _screen_world(tmp_path, ledger_url, monkeypatch)
    data = library()["vol-breakout"].model_dump(mode="json")
    data["market_state"]["conditions"] = [{"feature": "st_event_window", "op": "==", "value": 0}]
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(data))
    code = cli.main(
        ["research", "screen", "run", "--spec", str(spec), "--from", "2025-01-06",
         "--root", str(root), "--now", "2026-03-02T12:00:00+00:00"]
    )  # fmt: skip
    assert code == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert "calendar features need an events feed (D-57): st_event_window" in error
    engine = make_engine(ledger_url)
    try:
        assert Ledger(engine).recorded_since(ResearchTrial, EPOCH, engine="screener") == []
    finally:
        engine.dispose()


def test_screen_run_cli_refuses_without_anchor(
    ledger_url: str, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(library()["vol-breakout"].model_dump_json())
    code = cli.main(["research", "screen", "run", "--spec", str(spec), "--root", str(tmp_path)])
    assert code == 1
    assert "no holdout anchor recorded yet" in json.loads(capsys.readouterr().out)["error"]


def test_parity_cli_refuses_without_anchor(
    ledger_url: str, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trading_system.domain.research import ParityCheck

    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(library()["vol-breakout"].model_dump_json())
    code = cli.main(
        ["research", "parity", "--spec", str(spec), "--from", "20250101", "--to", "20250301",
         "--root", str(tmp_path / "md"), "--out", str(tmp_path / "reports"),
         "--now", "2026-03-02T12:00:00+00:00"]
    )  # fmt: skip
    assert code == 1
    assert "no holdout anchor recorded yet" in json.loads(capsys.readouterr().out)["error"]
    engine = make_engine(ledger_url)
    try:
        assert Ledger(engine).recorded_since(ParityCheck, EPOCH) == []
    finally:
        engine.dispose()
    assert not (tmp_path / "reports").exists()


def test_evidence_trials_family_option_accepts_a_strategy_key(
    ledger_url: str, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    fam = family_key(library()["vol-breakout"])
    engine = make_engine(ledger_url)
    try:
        trial = _screener_trial(Ledger(engine), tmp_path, "t1", fam, 3)
    finally:
        engine.dispose()
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    for name in ("vol-breakout", fam):  # the strategy key maps to its family; a family to itself
        assert cli.main(["evidence", "trials", "--family", name]) == 0
        assert [r["id"] for r in json.loads(capsys.readouterr().out)] == [str(trial.id)]


def test_evidence_trials_family_option_without_library_exits_1(
    ledger_url: str, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import trading_system.strategies.grammar.model as model

    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(model, "LIBRARY_DIR", tmp_path / "missing")
    assert cli.main(["evidence", "trials", "--family", "vol-breakout"]) == 1
    assert "FileNotFoundError" in json.loads(capsys.readouterr().out)["error"]


def test_screen_run_cli_rejects_non_positive_points(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        cli.main(["research", "screen", "run", "--spec", str(tmp_path / "s.json"), "--points", "0"])


def test_screen_run_cli_reports_ledger_errors(
    ledger_url: str, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.exc import OperationalError

    def down(*_a: Any, **_k: Any) -> None:
        raise OperationalError("select", {}, Exception("ledger down"))

    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("trading_system.research.screener.trials.in_sample_end", down)
    spec = tmp_path / "spec.json"
    spec.write_text(library()["vol-breakout"].model_dump_json())
    code = cli.main(["research", "screen", "run", "--spec", str(spec), "--root", str(tmp_path)])
    assert code == 1
    assert "OperationalError" in json.loads(capsys.readouterr().out)["error"]

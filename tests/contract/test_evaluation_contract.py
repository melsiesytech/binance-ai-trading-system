"""Evaluation reports read a real research ledger written by the Freqtrade backtester."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("freqtrade")

from trading_system.__main__ import main  # noqa: E402
from trading_system.intelligence.evaluation import ranking_report, strategy_by_regime  # noqa: E402
from trading_system.intelligence.evaluation.ledger_view import (  # noqa: E402
    rejection_counts,
    snapshots,
    trade_outcomes,
)

from .test_pipeline_contract import _conductor, _run, research_config  # noqa: E402,F401

pytestmark = pytest.mark.contract


def test_reports_from_a_research_ledger(
    research_config: dict[str, Any],  # noqa: F811 - fixture imported above
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    trades, strat = _run(research_config, _conductor(research_config), monkeypatch)
    assert trades
    outcomes = trade_outcomes(strat.ledger)
    assert len(outcomes) == len(trades)
    assert {o.strategy_key for o in outcomes} == {t["enter_tag"] for t in trades}
    for o, t in zip(
        sorted(outcomes, key=lambda o: o.r_multiple),
        sorted(trades, key=lambda t: t["profit_abs"]),
        strict=True,
    ):
        assert (o.r_multiple > 0) == (t["profit_abs"] > 0)
    assert ranking_report(outcomes)["trades"] == len(trades)
    assert strategy_by_regime(outcomes)["by_regime"]
    assert sum(rejection_counts(strat.ledger).values()) >= 0
    assert len(snapshots(strat.ledger)) > 0

    before = sorted(
        p.name for p in Path(strat.ledger_url.removeprefix("sqlite:///")).parent.iterdir()
    )
    capsys.readouterr()  # drop the backtester's own output
    for cmd in ("trades", "capital"):
        assert main(["evaluate", cmd, "--ledger", strat.ledger_url, "--out", str(tmp_path)]) == 0
        report = json.loads(Path(json.loads(capsys.readouterr().out)["report"]).read_text())
        assert report
    after = sorted(
        p.name for p in Path(strat.ledger_url.removeprefix("sqlite:///")).parent.iterdir()
    )
    assert before == after  # reports write only to --out

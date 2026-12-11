"""Contract tests: block-only fundamentals inside the real Freqtrade 2026.11 backtester."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

pytest.importorskip("freqtrade")

from trading_system.domain.decisions import RiskDecision  # noqa: E402
from trading_system.domain.enums import RiskOutcome  # noqa: E402
from trading_system.domain.fundamentals import FundamentalAssessment  # noqa: E402

from .test_pipeline_contract import _conductor, _run, research_config  # noqa: E402,F401

pytestmark = pytest.mark.contract
T0 = pd.Timestamp("2025-01-01", tz="UTC")


def _write_source(config: dict[str, Any], doc: dict[str, Any] | str) -> None:
    folder = Path(config["user_data_dir"]) / "fundamentals"
    folder.mkdir(parents=True, exist_ok=True)
    text = doc if isinstance(doc, str) else json.dumps(doc)
    (folder / "announcements.json").write_text(text)


def test_macro_windows_block_every_entry(
    research_config: dict[str, Any],  # noqa: F811 - fixture imported above
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    releases = pd.date_range("2025-02-10", "2025-03-05", freq="4h", tz="UTC")
    _write_source(
        research_config,
        {
            "source": "contract-macro",
            "category": "macro",
            "reviewed_at": "2025-01-01T00:00:00Z",
            "observations": [
                {
                    "known_at": "2025-01-01T00:00:00Z",
                    "starts_at": t.isoformat(),
                    "detail": "test release",
                    "source": "contract",
                }
                for t in releases
            ],
        },
    )
    trades, strat = _run(research_config, _conductor(research_config), monkeypatch)
    assert trades == []
    decisions = strat.ledger.recorded_since(RiskDecision, T0.to_pydatetime())
    assert decisions and all(d.outcome is RiskOutcome.REJECTED for d in decisions)
    for d in decisions:
        (check,) = [c for c in d.checks if c.code == "FUNDAMENTAL_BLOCK"]
        assert not check.passed and "macro" in check.detail
    assert strat.ledger.latest(FundamentalAssessment) is not None


def test_an_invalid_fundamentals_file_stops_a_research_backtest(
    research_config: dict[str, Any],  # noqa: F811 - fixture imported above
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_source(research_config, "{not json")
    with pytest.raises(Exception, match="announcements.json"):
        _run(research_config, _conductor(research_config), monkeypatch)

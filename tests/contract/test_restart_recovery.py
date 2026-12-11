"""Restart recovery: a bot that starts before its ledger keeps refusing entries and
connects as soon as the ledger is reachable (Phase 7, Review Focus 1)."""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

pytest.importorskip("freqtrade")

from freqtrade.resolvers import StrategyResolver  # noqa: E402

from trading_system.domain.events import SystemEvent  # noqa: E402
from trading_system.integrations.freqtrade.risk_bridge import NoProposals  # noqa: E402
from trading_system.persistence.db import make_engine, run_migrations  # noqa: E402
from trading_system.persistence.ledger import Ledger  # noqa: E402

pytestmark = pytest.mark.contract
T0 = datetime(2026, 12, 11, 12, tzinfo=UTC)


class Connected:
    """Stands in for the pipeline once the ledger is reachable."""


def _strategy(config: dict[str, Any], *, research: bool, tmp_url: str) -> Any:
    strat = StrategyResolver.load_strategy(copy.deepcopy(config))
    strat.research = research
    strat.calls = 0
    strat.reachable = False

    def start() -> None:
        strat.calls += 1
        if not strat.reachable:
            raise OSError("connection refused")
        strat.ledger = Ledger(make_engine(tmp_url))
        strat.source = Connected()

    strat._start_pipeline = start
    return strat


@pytest.fixture
def url(tmp_path: Any) -> str:
    u = f"sqlite:///{tmp_path / 'ledger.sqlite'}"
    run_migrations(u)
    return u


def test_unreachable_ledger_retries_until_connected(
    offline_backtest_config: dict[str, Any], url: str
) -> None:
    strat = _strategy(offline_backtest_config, research=False, tmp_url=url)
    strat.bot_start()
    assert isinstance(strat.source, NoProposals) and strat.calls == 1
    strat.bot_loop_start(current_time=T0)  # still unreachable: retried, still no proposals
    assert isinstance(strat.source, NoProposals) and strat.calls == 2
    strat.reachable = True
    strat.bot_loop_start(current_time=T0 + timedelta(seconds=30))  # rate-limited
    assert strat.calls == 2 and isinstance(strat.source, NoProposals)
    strat.bot_loop_start(current_time=T0 + timedelta(minutes=2))
    assert strat.calls == 3 and isinstance(strat.source, Connected)
    events = Ledger(make_engine(url)).recorded_since(SystemEvent, T0 - timedelta(days=1))
    assert [e.kind for e in events] == ["ops.pipeline_connected"]
    assert events[0].payload["attempts"] == 3
    strat.bot_loop_start(current_time=T0 + timedelta(minutes=5))
    assert strat.calls == 3  # connected: no further starts


def test_research_never_retries(offline_backtest_config: dict[str, Any], url: str) -> None:
    strat = _strategy(offline_backtest_config, research=True, tmp_url=url)
    strat.bot_start()
    strat.reachable = True
    strat.bot_loop_start(current_time=T0 + timedelta(hours=1))
    assert strat.calls == 1 and isinstance(strat.source, NoProposals)

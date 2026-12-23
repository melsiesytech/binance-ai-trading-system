"""``replay`` against the pinned Freqtrade release, and its holdout limit."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("freqtrade")

from trading_system.dashboard.runs import WHOLE_BOT  # noqa: E402
from trading_system.evidence.holdout import SPAN, anchor_end  # noqa: E402
from trading_system.integrations.freqtrade import replay  # noqa: E402
from trading_system.persistence.db import make_engine, run_migrations  # noqa: E402
from trading_system.persistence.ledger import Ledger  # noqa: E402

pytestmark = pytest.mark.contract
ANCHOR = datetime(2026, 12, 21, tzinfo=UTC)
FIRST = datetime(2023, 12, 7, 5, tzinfo=UTC)


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    url = f"sqlite:///{tmp_path / 'ledger.sqlite'}"
    run_migrations(url)
    return Ledger(make_engine(url))


def test_range_stops_where_the_holdout_starts(ledger: Ledger) -> None:
    now = ANCHOR + timedelta(days=2)
    with pytest.raises(ValueError, match="anchor"):
        replay.replay_range(ledger, FIRST, None, None, now)
    anchor_end(ledger, ANCHOR)
    limit = ANCHOR - SPAN
    lo, hi = replay.replay_range(ledger, FIRST, None, None, now)
    assert (lo, hi) == (datetime(2023, 12, 7, tzinfo=UTC), limit)
    with pytest.raises(ValueError, match="unseen"):
        replay.replay_range(ledger, FIRST, None, limit + timedelta(days=1), now)
    with pytest.raises(ValueError, match="no price data"):
        replay.replay_range(ledger, FIRST, limit, None, now)


def test_whole_bot_replay(offline_backtest_config: dict[str, Any]) -> None:
    start, end = datetime(2025, 2, 12, tzinfo=UTC), datetime(2025, 3, 5, tzinfo=UTC)
    doc = replay.run_replay(
        offline_backtest_config, WHOLE_BOT, None, start, end, datetime.now(UTC), 100.0
    )
    assert doc["strategy"] == WHOLE_BOT and doc["mode"] == "historical"
    assert doc["trades"], "the synthetic data must give at least one trade"
    for t in doc["trades"]:
        assert t["entry"] > 0 and t["exit"] > 0
        gross = t["amount"] * (t["exit"] - t["entry"])
        assert t["profit"] == pytest.approx(gross - t["fees"] - t["slippage"], abs=1e-6)
    assert doc["btc"][0][0] == "2025-02-12" and doc["btc"][-1][0] == "2025-03-04"

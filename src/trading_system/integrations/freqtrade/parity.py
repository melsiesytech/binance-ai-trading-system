"""The Freqtrade side of the parity job (spec 6.4 item 6): the same candles the screener read,
written as a Freqtrade datadir, and the research backtest's trades as ``ParityTrade``.

The backtest is ``run_backtest`` (ConductorStrategy in research mode, every proposal through
the risk gate) at ``BASE_FEE`` per side and no slippage, the costs ``PARITY_COSTS`` gives the
screener. R is ``TradeResult.r_multiple``: net profit ÷ (amount × (proposal entry − stop)),
the screener's definition. A run whose numbers cannot be trusted raises
``ResearchRunBroken`` (``run_backtest``); it is never compared. Freqtrade's own
``OperationalException`` (a bad config, missing data, ...) is raised as ``ResearchRunBroken``
with its message, so the CLI reports it as its JSON error line.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from trading_system.evidence.parity import ParityTrade
from trading_system.integrations.freqtrade.validation import (
    BASE_FEE,
    ResearchRunBroken,
    run_backtest,
)

COLUMNS = ("date", "open", "high", "low", "close", "volume")


def freqtrade_version() -> str:
    """The installed Freqtrade release (recorded with every parity check)."""
    import freqtrade

    return str(freqtrade.__version__)


def datafile(datadir: Path, pair: str) -> Path:
    """``<BASE>_<QUOTE>-1h.feather``, the name Freqtrade's feather data handler reads."""
    base, sep, quote = pair.partition("/")
    if not sep or not base or not quote or "/" in quote:
        raise ValueError(f"pair {pair!r} must look like BASE/QUOTE")
    return datadir / f"{base}_{quote}-1h.feather"


def write_datadir(frames: Mapping[str, pd.DataFrame], datadir: Path) -> None:
    """One 1h feather file per pair (``date`` UTC, OHLCV as float), in date order."""
    datadir.mkdir(parents=True, exist_ok=True)
    for pair, frame in frames.items():
        missing = [c for c in COLUMNS if c not in frame]
        if missing:
            raise ValueError(f"{pair}: columns {missing} missing")
        out = pd.DataFrame(
            {"date": pd.to_datetime(frame["date"], utc=True).astype("datetime64[ms, UTC]")}
        )
        for column in COLUMNS[1:]:
            out[column] = frame[column].to_numpy(dtype=float)
        out = out.sort_values("date").reset_index(drop=True)
        if out["date"].duplicated().any():
            raise ValueError(f"{pair}: duplicate candle dates")
        out.to_feather(datafile(datadir, pair))


def freqtrade_parity_trades(
    base_config: dict[str, Any],
    strategy_key: str,
    timerange: str,
    *,
    grammar: Mapping[str, Any] | None = None,
    params: Mapping[str, float] | None = None,
) -> list[ParityTrade]:
    """The research backtest's trades over ``timerange`` (``YYYYMMDD-YYYYMMDD``)."""
    from freqtrade.exceptions import OperationalException

    try:
        run = run_backtest(
            base_config,
            strategy_key,
            timerange,
            params=dict(params) if params else None,
            fee=BASE_FEE,
            grammar=grammar,
        )
    except OperationalException as exc:
        raise ResearchRunBroken(f"Freqtrade refused the backtest {timerange}: {exc}") from exc
    return [ParityTrade(t.pair, t.opened, t.closed, t.r_multiple) for t in run.trades]

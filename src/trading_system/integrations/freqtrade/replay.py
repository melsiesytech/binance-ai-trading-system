"""``python -m trading_system replay``: what the bot would have done on past prices, written
as a run file for the dashboard (``dashboard.runs``).

It runs the strategies exactly as registered, with the risk engine and the normal costs of
``validate``. It varies nothing and selects nothing, so it registers no research trial and no
gate reads its output. It stops where the holdout window in force starts, so looking at the
dashboard never uses up unseen data, and without a recorded holdout anchor it refuses.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from trading_system.dashboard.runs import WHOLE_BOT, run_document, write_run
from trading_system.evidence.holdout import current_window, recorded_anchor
from trading_system.integrations.freqtrade import validation as v
from trading_system.persistence.ledger import Ledger


def trade_rows(trades: Iterable[v.TradeResult]) -> list[dict[str, Any]]:
    """Trades with slippage already applied, as a run file lists them."""
    return [
        {
            "pair": t.pair,
            "strategy": t.strategy_key,
            "regime": t.regime,
            "opened": t.opened,
            "closed": t.closed,
            "entry": t.entry_price,
            "exit": t.exit_price,
            "amount": t.amount,
            "stake": t.stake,
            "profit": t.profit_abs,
            "fees": t.fees,
            "slippage": t.slippage,
            "r": t.r_multiple,
            "reason": t.exit_reason,
        }
        for t in trades
    ]


def btc_days(datadir: Path, start: datetime, end: datetime) -> list[tuple[str, float]]:
    """The last BTC close of each UTC day in the range; empty without BTC data."""
    path = datadir / "BTC_USDT-1h.feather"
    if not path.is_file():
        return []
    df = pd.read_feather(path, columns=["date", "close"])
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] < pd.Timestamp(end))]
    days = df.groupby(df["date"].dt.strftime("%Y-%m-%d"))["close"].last()
    return [(str(day), float(close)) for day, close in days.items()]


def replay_range(
    ledger: Ledger, first: datetime, start: datetime | None, end: datetime | None, now: datetime
) -> tuple[datetime, datetime]:
    """The whole UTC days to replay, never past the start of the holdout window."""
    anchor = recorded_anchor(ledger)
    if anchor is None:
        raise ValueError("no holdout anchor recorded yet: run validate once first")
    limit = current_window(anchor, now).start
    lo = first if start is None else max(start, first)
    lo = lo.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    hi = limit if end is None else end
    if hi > limit:
        raise ValueError(
            f"the replay may not go past {limit:%Y-%m-%d}: later prices are kept unseen for "
            "the final test"
        )
    if lo >= hi:
        raise ValueError("no price data in this range")
    return lo, hi


def run_replay(
    base_config: dict[str, Any],
    strategy: str,
    version: str | None,
    start: datetime,
    end: datetime,
    now: datetime,
    start_equity: float,
) -> dict[str, Any]:
    key = None if strategy == WHOLE_BOT else strategy
    run = v.run_backtest(base_config, key, f"{start:%Y%m%d}-{end:%Y%m%d}")
    return run_document(
        kind="replay",
        strategy=strategy,
        version=version,
        start=start,
        end=end,
        trades=trade_rows(v.apply_slippage(run.trades, v.BASE_SLIPPAGE)),
        start_equity=start_equity,
        generated_at=now,
        refused=run.rejected,
        btc=btc_days(Path(base_config["datadir"]), start, end),
    )


def main(args: Any) -> int:
    from trading_system.config.risk import load_risk_config
    from trading_system.strategies.registry import load_registry

    registry = load_registry(v._config_dir() / "strategies")
    if args.strategy == "each":
        wanted = [WHOLE_BOT, *sorted(registry)]
    elif args.strategy == WHOLE_BOT or args.strategy in registry:
        wanted = [args.strategy]
    else:
        print(json.dumps({"error": f"unknown strategy {args.strategy!r}"}))
        return 1
    opened = v._open_ledger()
    if opened is None:
        return 1
    ledger, engine = opened
    now = datetime.now(UTC)
    try:
        cfg = v.base_config(Path(args.datadir), Path(args.user_data_dir), Path(args.config))
        first = v._first_date(Path(args.datadir), cfg["exchange"]["pair_whitelist"])
        lo, hi = replay_range(ledger, first, args.start, args.end, now)
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    finally:
        engine.dispose()
    wallet = load_risk_config(v._config_dir() / "risk" / "provisional.yaml").paper_wallet_usdt
    for strategy in wanted:  # one after another: each run needs about 1 GB of memory
        version = None if strategy == WHOLE_BOT else registry[strategy].definition.version
        doc = run_replay(cfg, strategy, version, lo, hi, now, float(wallet))
        path = write_run(Path(args.reports) / "runs", doc)
        print(json.dumps({"strategy": strategy, "file": path.name, **doc["summary"]}))
    return 0

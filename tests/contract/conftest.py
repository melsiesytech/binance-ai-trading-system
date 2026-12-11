"""Offline fixtures for contract tests against the pinned Freqtrade release.

NOTE: `offline_markets` patches Freqtrade 2026.11 internals (Exchange.reload_markets)
so tests never touch the network. Revisit on every Freqtrade upgrade.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("freqtrade")

ROOT = Path(__file__).resolve().parents[2]
PAIRS = ["BTC/USDT", "ETH/USDT"]
START_PRICE = {"BTC/USDT": 60000.0, "ETH/USDT": 3000.0}


def _market(pair: str) -> dict[str, Any]:
    base, quote = pair.split("/")
    return {
        "id": f"{base}{quote}",
        "symbol": pair,
        "base": base,
        "quote": quote,
        "baseId": base,
        "quoteId": quote,
        "type": "spot",
        "spot": True,
        "margin": False,
        "swap": False,
        "future": False,
        "option": False,
        "contract": False,
        "linear": None,
        "inverse": None,
        "active": True,
        "settle": None,
        "precision": {"amount": 0.00001, "price": 0.01},
        "limits": {
            "amount": {"min": 0.00001, "max": 9000.0},
            "price": {"min": 0.01, "max": 1000000.0},
            "cost": {"min": 5.0, "max": 9000000.0},
            "leverage": {"min": None, "max": None},
        },
        "info": {},
    }


@pytest.fixture
def offline_markets(monkeypatch: pytest.MonkeyPatch) -> None:
    from freqtrade.exchange import Exchange

    static = {p: _market(p) for p in PAIRS}

    def _reload(self: Any, force: bool = False, *, load_leverage_tiers: bool = True) -> None:
        self._markets = static
        self._api.set_markets(list(static.values()))
        self._api_async.set_markets(list(static.values()))
        self._last_markets_refresh = 1

    monkeypatch.setattr(Exchange, "reload_markets", _reload)


def _ohlcv(pair: str, n: int = 1700, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed + len(pair))
    dates = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    close = START_PRICE[pair] * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    volume = rng.uniform(100, 1000, n)
    return pd.DataFrame(
        {"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


@pytest.fixture
def offline_backtest_config(tmp_path: Path, offline_markets: None) -> dict[str, Any]:
    from freqtrade.configuration import Configuration
    from freqtrade.enums import RunMode

    user_data = tmp_path / "user_data"
    datadir = user_data / "data" / "binance"
    datadir.mkdir(parents=True)
    (user_data / "backtest_results").mkdir()
    for pair in PAIRS:
        _ohlcv(pair).to_feather(datadir / f"{pair.replace('/', '_')}-1h.feather")

    base = json.loads((ROOT / "config" / "freqtrade" / "config.json").read_text())
    base["exchange"]["pair_whitelist"] = PAIRS
    base["api_server"] |= {
        "enabled": False,
        "username": "contract-test",
        "password": "contract-test",
        "jwt_secret_key": "contract-test-" + "x" * 32,
    }
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(base))

    config = Configuration.from_files([str(cfg_file)])
    config.update(
        {
            "runmode": RunMode.BACKTEST,
            "user_data_dir": user_data,
            "datadir": datadir,
            "strategy_path": str(ROOT / "user_data" / "strategies"),
            "export": "none",
            "backtest_cache": "none",
            "timerange": "20250215-20250301",  # after 1000 startup candles
            "dataformat_ohlcv": "feather",
        }
    )
    return config

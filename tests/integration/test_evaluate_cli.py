"""`evaluate regime` on downloaded-style feather data, without Freqtrade."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_system.__main__ import main


def _ohlcv(start: float, n: int = 1500, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(0.0002, 0.004, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC"),
            "open": open_,
            "high": np.maximum(open_, close) * 1.002,
            "low": np.minimum(open_, close) * 0.998,
            "close": close,
            "volume": rng.uniform(400, 600, n),
        }
    )


def test_regime_report_from_feather(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "data"
    data.mkdir()
    pairs = ["BTC/USDT", "ETH/USDT"]
    for i, p in enumerate(pairs):
        _ohlcv(1000.0 * (i + 1), seed=i).to_feather(data / f"{p.replace('/', '_')}-1h.feather")
    allow = tmp_path / "pairs.json"
    allow.write_text(json.dumps({"allowlist": pairs}))
    out = tmp_path / "out"
    args = [
        "evaluate",
        "regime",
        "--datadir",
        str(data),
        "--allowlist",
        str(allow),
        "--out",
        str(out),
    ]
    assert main(args) == 0
    report = json.loads(Path(json.loads(capsys.readouterr().out)["report"]).read_text())
    assert report["pairs"] == pairs and report["candles"] == 2 * (1500 - 24)
    assert len(report["walk_forward_rules"]["folds"]) == 4
    assert "not evidence of future profit" in report["disclaimer"]
    allow.write_text(json.dumps({"allowlist": [*pairs, "SOL/USDT"]}))
    assert main(args) == 1
    assert "no data for SOL/USDT" in json.loads(capsys.readouterr().out)["error"]

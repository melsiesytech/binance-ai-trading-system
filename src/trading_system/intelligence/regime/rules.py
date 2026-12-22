"""Rule-based, explainable regime classifier ``regime-rules`` 1.1.0
(AI_INTELLIGENCE_SPECIFICATION.md, "Regime classification").

Row-wise on the feature frame, so it inherits the features' causality. Precedence:
STRESS > LOW_LIQUIDITY > BREAKOUT > TREND_UP / TREND_DOWN > RANGE; anything else, any
missing input, or confidence below ``min_confidence`` → UNCERTAIN (the classifier
abstains and no entry is allowed). Confidence is the normalised distance of the evidence past
the rule thresholds: 0.5 at the threshold, 1.0 at one reference distance beyond it.

Volatility is a separate axis beside the trend label (``vol_label``): the causal percentile
rank of ``atr_pct`` over ``vol_rank_window`` candles, HIGH_VOLATILITY above ``vol_high_above``,
LOW_VOLATILITY otherwise, UNCERTAIN until the window is full. It changes neither the trend
label nor its confidence.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from trading_system.domain.enums import RegimeLabel
from trading_system.domain.versions import ModelVersion
from trading_system.features import indicators

REQUIRED = [
    "close",
    "volume",
    "atr14",
    "donchian20_high",
    "vol_median20",
    "quote_vol_24h",
    "ret_z",
    "h4_ema50",
    "h4_ema200",
    "h4_adx14",
    "h4_ema50_slope",
]
EVIDENCE = [*REQUIRED, "ref_ret_z", "atr_pct", "atr_pct_rank", "vol_rank"]

RULESET = ModelVersion(
    recorded_at=datetime(2026, 12, 22, tzinfo=UTC),
    name="regime-rules",
    version="1.1.0",
    kind="ruleset",
    code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
)


class RegimeConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    min_confidence: float = Field(gt=0, le=1)
    trend_adx_min: float = Field(gt=0, le=100)
    range_adx_max: float = Field(gt=0, le=100)
    trend_ema_separation_full: float = Field(gt=0)
    stress_ref_return_z: float = Field(gt=0)
    stress_own_return_z: float = Field(gt=0)
    min_quote_volume_24h: float = Field(ge=0)
    vol_rank_window: int = Field(ge=24, le=900)
    vol_high_above: float = Field(gt=0, lt=1)


def load_regime_config(path: Path) -> RegimeConfig:
    data = yaml.safe_load(path.read_text())
    try:
        cfg = RegimeConfig.model_validate(data)
    except Exception as exc:
        raise ValueError(f"invalid regime config {path.name}: {exc}") from exc
    if cfg.range_adx_max > cfg.trend_adx_min:
        raise ValueError("range_adx_max must not exceed trend_adx_min")
    return cfg


def _conf(margin: pd.Series, scale: float) -> pd.Series:
    return (0.5 + 0.5 * margin / scale).clip(0.0, 1.0)


def classify(features: pd.DataFrame, cfg: RegimeConfig) -> pd.DataFrame:
    f = features
    missing = f[REQUIRED].isna().any(axis=1)
    ref_z = f["ref_ret_z"] if "ref_ret_z" in f else pd.Series(np.nan, index=f.index)

    stress = (ref_z.abs() >= cfg.stress_ref_return_z) | (
        f["ret_z"].abs() >= cfg.stress_own_return_z
    )
    illiquid = f["quote_vol_24h"] < cfg.min_quote_volume_24h
    vol_ratio = f["volume"] / f["vol_median20"]
    breakout = (f["close"] > f["donchian20_high"]) & (vol_ratio > 1)
    separation = f["h4_ema50"] / f["h4_ema200"] - 1
    strong = f["h4_adx14"] >= cfg.trend_adx_min
    up = strong & (separation > 0) & (f["h4_ema50_slope"] > 0)
    down = strong & (separation < 0) & (f["h4_ema50_slope"] < 0)
    ranging = f["h4_adx14"] < cfg.range_adx_max

    breakout_conf = np.minimum(
        _conf((f["close"] - f["donchian20_high"]) / f["atr14"], 1.0), _conf(vol_ratio - 1, 0.5)
    )
    trend_conf = np.minimum(
        _conf(f["h4_adx14"] - cfg.trend_adx_min, 10.0),
        _conf(separation.abs(), cfg.trend_ema_separation_full),
    )
    range_conf = _conf(cfg.range_adx_max - f["h4_adx14"], 5.0)

    labels = np.select(
        [stress, illiquid, breakout, up, down, ranging],
        [
            RegimeLabel.STRESS.value,
            RegimeLabel.LOW_LIQUIDITY.value,
            RegimeLabel.BREAKOUT.value,
            RegimeLabel.TREND_UP.value,
            RegimeLabel.TREND_DOWN.value,
            RegimeLabel.RANGE.value,
        ],
        default=RegimeLabel.UNCERTAIN.value,
    )
    conf = np.select(
        [stress, illiquid, breakout, up | down, ranging],
        [1.0, 1.0, breakout_conf, trend_conf, range_conf],
        default=0.0,
    )
    candidate = pd.Series(labels, index=f.index)
    confidence = pd.Series(conf, index=f.index).where(~missing, 0.0)
    abstain = missing | (confidence < cfg.min_confidence)
    out = f.copy()
    out["regime_candidate"] = candidate.where(~missing, RegimeLabel.UNCERTAIN.value)
    out["regime_label"] = candidate.where(~abstain, RegimeLabel.UNCERTAIN.value)
    out["regime_confidence"] = confidence
    rank = indicators.rolling_percentile(f["atr_pct"], cfg.vol_rank_window)
    out["vol_rank"] = rank
    out["vol_label"] = np.select(
        [rank.isna(), rank > cfg.vol_high_above],
        [RegimeLabel.UNCERTAIN.value, RegimeLabel.HIGH_VOLATILITY.value],
        default=RegimeLabel.LOW_VOLATILITY.value,
    )
    return out


def evidence_for(row: pd.Series) -> dict[str, Any]:
    """The values a classification rested on, as strings (stored with the classification)."""
    ev: dict[str, Any] = {k: str(row[k]) for k in EVIDENCE if k in row}
    ev["candidate"] = str(row.get("regime_candidate", RegimeLabel.UNCERTAIN.value))
    ev["volatility"] = str(row.get("vol_label", RegimeLabel.UNCERTAIN.value))
    return ev

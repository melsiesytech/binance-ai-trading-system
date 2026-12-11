from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from trading_system.config.risk import config_hash, load_risk_config
from trading_system.domain.enums import DataQualityStatus
from trading_system.domain.market import Candle, MarketObservation, TradingPair
from trading_system.domain.versions import ConfigVersion, ModelVersion

T0 = datetime(2026, 1, 1, 12, tzinfo=UTC)
ROOT = Path(__file__).resolve().parents[3]


def _candle(**kw: str) -> Candle:
    base = {"open": "100", "high": "110", "low": "95", "close": "105", "volume": "3"}
    return Candle(pair="BTC/USDT", timeframe="1h", open_time=T0, **(base | kw))  # type: ignore[arg-type]


def test_valid_candle() -> None:
    assert _candle().close == Decimal("105")


@pytest.mark.parametrize(
    "kw",
    [
        {"high": "104"},  # below close
        {"low": "101"},  # above open
        {"high": "90"},  # below low
        {"open": "0"},
        {"volume": "-1"},
    ],
)
def test_inconsistent_candle_refused(kw: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        _candle(**kw)


def test_trading_pair_quote_and_base() -> None:
    p = TradingPair(
        pair="ETH/USDT", base="ETH", price_step="0.01", amount_step="0.0001", min_notional="5"
    )
    assert p.quote == "USDT"
    with pytest.raises(ValidationError):
        TradingPair(
            pair="ETH/USDT", base="BTC", price_step="0.01", amount_step="0.0001", min_notional="5"
        )
    with pytest.raises(ValidationError):
        TradingPair(
            pair="ETH/USDT", base="ETH", price_step="0.01", amount_step="0.0001", min_notional="0"
        )


def test_market_observation_round_trips_json() -> None:
    obs = MarketObservation(
        recorded_at=T0,
        pair="BTC/USDT",
        timeframe="1h",
        candle_open_time=T0,
        quality=DataQualityStatus.STALE,
        detail="expected candle",
        last_price="100.5",
    )
    again = MarketObservation.model_validate_json(obs.model_dump_json())
    assert again == obs
    assert again.quality is DataQualityStatus.STALE


def test_config_version_for_risk_uses_existing_hash() -> None:
    risk = load_risk_config(ROOT / "config" / "risk" / "provisional.yaml")
    cv = ConfigVersion.for_risk(risk, recorded_at=T0)
    assert cv.kind == "risk"
    assert cv.config_hash == config_hash(risk)
    assert cv.content["max_concurrent_positions"] == 1


@pytest.mark.parametrize("bad", ["abc", "A" * 64, "0" * 63])
def test_config_hash_must_be_sha256_hex(bad: str) -> None:
    with pytest.raises(ValidationError):
        ConfigVersion(recorded_at=T0, kind="risk", config_hash=bad, content={})


def test_model_version() -> None:
    mv = ModelVersion(
        recorded_at=T0, name="regime-rules", version="1.0.0", kind="ruleset", code_hash="a" * 64
    )
    assert mv.trained_until is None
    with pytest.raises(ValidationError):
        ModelVersion(recorded_at=T0, name="x", version="1", kind="ruleset", code_hash="a" * 64)
    with pytest.raises(ValidationError):
        ModelVersion(recorded_at=T0, name="x", version="1.0.0", kind="llm", code_hash="a" * 64)

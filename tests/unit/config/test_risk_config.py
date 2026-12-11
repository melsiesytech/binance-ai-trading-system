from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from trading_system.config.risk import RiskConfig, config_hash, load_risk_config

ROOT = Path(__file__).resolve().parents[3]
PROVISIONAL = ROOT / "config" / "risk" / "provisional.yaml"
PINNED_HASH = "ffce93fd1ace2872cd74a12927127610abed8828b3d0da67b664cba2b4712e90"
FRACTIONS = [
    "risk_per_trade",
    "daily_loss_limit",
    "weekly_loss_limit",
    "max_drawdown",
    "max_allocation_per_asset",
    "max_total_exposure",
]


def _raw() -> dict[str, object]:
    data = yaml.safe_load(PROVISIONAL.read_text())
    assert isinstance(data, dict)
    return data


def _write(tmp_path: Path, data: dict[str, object]) -> Path:
    p = tmp_path / "risk.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_provisional_values_verbatim() -> None:
    cfg = load_risk_config(PROVISIONAL)
    assert cfg.risk_per_trade == Decimal("0.0025")
    assert cfg.daily_loss_limit == Decimal("0.01")
    assert cfg.weekly_loss_limit == Decimal("0.025")
    assert cfg.max_drawdown == Decimal("0.05")
    assert cfg.max_allocation_per_asset == Decimal("0.25")
    assert cfg.max_total_exposure == Decimal("0.50")
    assert cfg.max_concurrent_positions == 1
    assert cfg.paper_wallet_usdt == Decimal("100")
    assert cfg.status == "provisional"


def test_missing_key_rejected(tmp_path: Path) -> None:
    data = _raw()
    del data["daily_loss_limit"]
    with pytest.raises(ValidationError):
        load_risk_config(_write(tmp_path, data))


def test_unknown_key_rejected(tmp_path: Path) -> None:
    data = _raw() | {"max_leverage": 3}
    with pytest.raises(ValidationError):
        load_risk_config(_write(tmp_path, data))


@pytest.mark.parametrize("field", FRACTIONS)
@pytest.mark.parametrize("value", ["0", "-0.01", "1.01"])
def test_fractions_bounded(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        RiskConfig.model_validate(_raw() | {field: value})


@pytest.mark.parametrize(
    "override",
    [
        {"daily_loss_limit": "0.03"},
        {"weekly_loss_limit": "0.06"},
        {"max_allocation_per_asset": "0.6"},
    ],
)
def test_limit_ordering(override: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        RiskConfig.model_validate(_raw() | override)


def test_max_positions_at_least_one() -> None:
    with pytest.raises(ValidationError):
        RiskConfig.model_validate(_raw() | {"max_concurrent_positions": 0})


def test_float_values_rejected() -> None:
    # floats like 0.1 can't be represented exactly; limits must be quoted strings
    with pytest.raises(ValidationError):
        RiskConfig.model_validate(_raw() | {"risk_per_trade": 0.0025})


def test_config_is_frozen() -> None:
    cfg = load_risk_config(PROVISIONAL)
    with pytest.raises(ValidationError):
        cfg.risk_per_trade = Decimal("0.5")  # type: ignore[misc]


def test_hash_stable_and_sensitive(tmp_path: Path) -> None:
    a = config_hash(load_risk_config(PROVISIONAL))
    assert a == config_hash(load_risk_config(PROVISIONAL))
    changed = _raw() | {"risk_per_trade": "0.002"}
    assert config_hash(load_risk_config(_write(tmp_path, changed))) != a


def test_duplicate_key_rejected(tmp_path: Path) -> None:
    text = PROVISIONAL.read_text() + 'risk_per_trade: "0.9"\n'
    p = tmp_path / "dup.yaml"
    p.write_text(text)
    with pytest.raises(ValueError, match="risk_per_trade"):
        load_risk_config(p)


@pytest.mark.parametrize("value", [1, True])
def test_unquoted_numbers_rejected(value: object) -> None:
    with pytest.raises(ValidationError):
        RiskConfig.model_validate(_raw() | {"risk_per_trade": value})


@pytest.mark.parametrize("value", [True, "3", 1.0])
def test_max_positions_must_be_plain_int(value: object) -> None:
    with pytest.raises(ValidationError):
        RiskConfig.model_validate(_raw() | {"max_concurrent_positions": value})


# --- Phase 4 keys (values copied from the risk spec; slippage = owner decision) -------

NEW_KEYS = {
    "spread_limit": Decimal("0.0015"),
    "slippage_limit": Decimal("0.001"),
    "round_trip_fee": Decimal("0.002"),
    "consecutive_loss_limit": 3,
    "consecutive_loss_cooldown_hours": 24,
    "data_grace_seconds": 120,
}


def test_phase4_values_verbatim() -> None:
    cfg = load_risk_config(PROVISIONAL)
    for key, value in NEW_KEYS.items():
        assert getattr(cfg, key) == value, key


@pytest.mark.parametrize("key", list(NEW_KEYS))
def test_phase4_key_required(tmp_path: Path, key: str) -> None:
    data = _raw()
    del data[key]
    with pytest.raises(ValidationError):
        load_risk_config(_write(tmp_path, data))


@pytest.mark.parametrize(
    "key, bad",
    [
        ("spread_limit", 0.0015),
        ("slippage_limit", "0.02"),
        ("round_trip_fee", "0.03"),
        ("consecutive_loss_limit", "3"),
        ("consecutive_loss_limit", 0),
        ("consecutive_loss_cooldown_hours", 0),
        ("data_grace_seconds", -1),
    ],
)
def test_phase4_bad_values_refused(tmp_path: Path, key: str, bad: object) -> None:
    with pytest.raises(ValidationError):
        load_risk_config(_write(tmp_path, _raw() | {key: bad}))


def test_config_hash_pinned() -> None:
    # Any change to the shipped limits changes this hash; update it only with owner approval.
    assert config_hash(load_risk_config(PROVISIONAL)) == PINNED_HASH

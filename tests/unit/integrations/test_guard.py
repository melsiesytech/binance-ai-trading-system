import copy
import json
from pathlib import Path
from typing import Any

import pytest

from trading_system.config.risk import load_risk_config
from trading_system.config.safety import UnsafeConfigurationError
from trading_system.integrations.freqtrade.guard import load_allowlist, validate_freqtrade_config

ROOT = Path(__file__).resolve().parents[3]
RISK = load_risk_config(ROOT / "config" / "risk" / "provisional.yaml")
ALLOW = load_allowlist(ROOT / "config" / "freqtrade" / "pairs.json")


def _cfg() -> dict[str, Any]:
    data = json.loads((ROOT / "config" / "freqtrade" / "config.json").read_text())
    assert isinstance(data, dict)
    # API credentials come from .env at runtime (never from the file); simulate them.
    data["api_server"] |= {"username": "owner", "password": "a-long-and-unique-password"}
    return data


def _set(cfg: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    node = out
    *parents, last = dotted.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value
    return out


def test_shipped_config_passes() -> None:
    validate_freqtrade_config(_cfg(), RISK, ALLOW)


@pytest.mark.parametrize(
    "dotted, value",
    [
        ("dry_run", False),
        ("dry_run", "true"),
        ("exchange.key", "x"),
        ("exchange.secret", "x"),
        ("exchange.password", "x"),
        ("exchange.uid", "x"),
        ("trading_mode", "futures"),
        ("margin_mode", "isolated"),
        ("force_entry_enable", True),
        ("position_adjustment_enable", True),
        ("max_open_trades", 2),
        ("stake_currency", "BTC"),
        ("exchange.name", "kraken"),
        ("exchange.pair_whitelist", ["BTC/USDT", "DOGE/USDT"]),
        ("exchange.pair_whitelist", ["BTC/USDT:USDT"]),
        ("api_server.listen_ip_address", "0.0.0.0"),
        ("runmode", "live"),
    ],
)
def test_violation_refused(dotted: str, value: Any) -> None:
    with pytest.raises(UnsafeConfigurationError) as exc:
        validate_freqtrade_config(_set(_cfg(), dotted, value), RISK, ALLOW)
    assert dotted.split(".")[-1] in str(exc.value)


def test_runmode_enum_value_accepted() -> None:
    class FakeRunMode:
        value = "dry_run"

    validate_freqtrade_config(_cfg() | {"runmode": FakeRunMode()}, RISK, ALLOW)


def test_all_violations_listed() -> None:
    cfg = _set(_set(_set(_cfg(), "dry_run", False), "trading_mode", "margin"), "exchange.key", "k")
    with pytest.raises(UnsafeConfigurationError) as exc:
        validate_freqtrade_config(cfg, RISK, ALLOW)
    for name in ("dry_run", "trading_mode", "key"):
        assert name in str(exc.value)


def test_missing_dry_run_refused() -> None:
    cfg = _cfg()
    del cfg["dry_run"]
    with pytest.raises(UnsafeConfigurationError, match="dry_run"):
        validate_freqtrade_config(cfg, RISK, ALLOW)


def test_secret_value_not_in_message() -> None:
    with pytest.raises(UnsafeConfigurationError) as exc:
        validate_freqtrade_config(_set(_cfg(), "exchange.secret", "s3cr3tval"), RISK, ALLOW)
    assert "s3cr3tval" not in str(exc.value)


def test_api_disabled_any_address_ok() -> None:
    cfg = _set(_set(_cfg(), "api_server.enabled", False), "api_server.listen_ip_address", "0.0.0.0")
    validate_freqtrade_config(cfg, RISK, ALLOW)


def test_allowlist_rejects_non_usdt(tmp_path: Path) -> None:
    p = tmp_path / "pairs.json"
    p.write_text(json.dumps({"allowlist": ["BTC/EUR"]}))
    with pytest.raises(ValueError):
        load_allowlist(p)


def test_container_allows_all_interfaces_inside_namespace() -> None:
    # Inside the container 0.0.0.0 is reachable only through compose's 127.0.0.1 port
    # publish (tests/security/test_compose.py); outside a container it is refused.
    cfg = _set(_cfg(), "api_server.listen_ip_address", "0.0.0.0")
    validate_freqtrade_config(cfg, RISK, ALLOW, in_container=True)
    with pytest.raises(UnsafeConfigurationError, match="listen_ip_address"):
        validate_freqtrade_config(cfg, RISK, ALLOW, in_container=False)


def test_container_flag_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _set(_cfg(), "api_server.listen_ip_address", "0.0.0.0")
    monkeypatch.setenv("TRADING_SYSTEM_CONTAINER", "1")
    validate_freqtrade_config(cfg, RISK, ALLOW)
    monkeypatch.setenv("TRADING_SYSTEM_CONTAINER", "yes")
    with pytest.raises(UnsafeConfigurationError):
        validate_freqtrade_config(cfg, RISK, ALLOW)


def test_container_never_allows_other_addresses() -> None:
    cfg = _set(_cfg(), "api_server.listen_ip_address", "192.168.1.5")
    with pytest.raises(UnsafeConfigurationError):
        validate_freqtrade_config(cfg, RISK, ALLOW, in_container=True)


# --- final-review fixes -------------------------------------------------------------


@pytest.mark.parametrize(
    "dotted, value",
    [
        ("exchange.ccxt_config", {"apiKey": "x"}),
        ("exchange.ccxt_config", {"secret": "x"}),
        ("exchange.ccxt_async_config", {"apiKey": "x"}),
        ("exchange.ccxt_sync_config", {"secret": "x"}),
        ("exchange.api_key", "x"),
        ("exchange.private_key", "x"),
        ("exchange.wallet_address", "x"),
        ("exchange.account_id", "x"),
    ],
)
def test_other_credential_fields_refused(dotted: str, value: Any) -> None:
    with pytest.raises(UnsafeConfigurationError, match="credential"):
        validate_freqtrade_config(_set(_cfg(), dotted, value), RISK, ALLOW)


@pytest.mark.parametrize(
    "pairlists",
    [
        [{"method": "VolumePairList"}],
        [{"method": "StaticPairList"}, {"method": "VolumePairList"}],
        [],
    ],
)
def test_only_static_pairlist_allowed(pairlists: list[dict[str, str]]) -> None:
    with pytest.raises(UnsafeConfigurationError, match="pairlists"):
        validate_freqtrade_config(_cfg() | {"pairlists": pairlists}, RISK, ALLOW)


def test_missing_pairlists_refused() -> None:
    cfg = _cfg()
    del cfg["pairlists"]
    with pytest.raises(UnsafeConfigurationError, match="pairlists"):
        validate_freqtrade_config(cfg, RISK, ALLOW)


def test_paper_wallet_must_match_owner_decision() -> None:
    with pytest.raises(UnsafeConfigurationError, match="dry_run_wallet"):
        validate_freqtrade_config(_cfg() | {"dry_run_wallet": 100000}, RISK, ALLOW)


def _api(username: str, password: str) -> dict[str, Any]:
    return _set(_set(_cfg(), "api_server.username", username), "api_server.password", password)


@pytest.mark.parametrize(
    "username, password",
    [
        ("change-me", "a-long-and-unique-password"),
        ("owner", "change-me"),
        ("owner", "short"),
        ("owner", ""),
        ("", "a-long-and-unique-password"),
    ],
)
def test_default_or_weak_api_credentials_refused(username: str, password: str) -> None:
    with pytest.raises(UnsafeConfigurationError, match="api_server") as exc:
        validate_freqtrade_config(_api(username, password), RISK, ALLOW)
    assert "a-long-and-unique-password" not in str(exc.value)


def test_strong_api_credentials_accepted() -> None:
    validate_freqtrade_config(_api("owner", "a-long-and-unique-password"), RISK, ALLOW)


@pytest.mark.parametrize(
    ("cfg", "allowed"),
    [
        ({"runmode": "backtest", "dry_run": True}, True),
        ({"runmode": "dry_run", "dry_run": True}, False),
        ({"runmode": "live", "dry_run": True}, False),
        ({"runmode": "webserver", "dry_run": True}, False),
        ({"runmode": "hyperopt", "dry_run": True}, False),
        ({"dry_run": True}, False),
        ({"runmode": "backtest", "dry_run": False}, False),
        ({"runmode": "backtest"}, False),
        ({"runmode": "backtest", "dry_run": "true"}, False),
    ],
)
def test_research_allowed_only_in_backtest(cfg: dict[str, Any], allowed: bool) -> None:
    from trading_system.integrations.freqtrade.guard import research_allowed

    assert research_allowed(cfg) is allowed


def test_research_allowed_reads_runmode_enum() -> None:
    from enum import Enum

    from trading_system.integrations.freqtrade.guard import research_allowed

    class RunMode(Enum):
        BACKTEST = "backtest"

    assert research_allowed({"runmode": RunMode.BACKTEST, "dry_run": True}) is True

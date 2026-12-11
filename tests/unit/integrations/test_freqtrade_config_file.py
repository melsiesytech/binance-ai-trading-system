import json
from pathlib import Path
from typing import Any

from trading_system.config.risk import load_risk_config

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config" / "freqtrade" / "config.json"
PAIRS = ROOT / "config" / "freqtrade" / "pairs.json"
ALLOWLIST = [
    "BTC/USDT",
    "ETH/USDT",
    "BNB/USDT",
    "SOL/USDT",
    "XRP/USDT",
    "ADA/USDT",
    "LINK/USDT",
    "AVAX/USDT",
]


def _cfg() -> dict[str, Any]:
    data = json.loads(CONFIG.read_text())
    assert isinstance(data, dict)
    return data


def test_config_values_verbatim() -> None:
    cfg = _cfg()
    assert cfg["dry_run"] is True
    assert cfg["dry_run_wallet"] == 100
    assert cfg["trading_mode"] == "spot"
    assert "margin_mode" not in cfg
    assert cfg["force_entry_enable"] is False
    assert cfg["position_adjustment_enable"] is False
    assert cfg["stake_currency"] == "USDT"
    assert cfg["timeframe"] == "1h"
    assert cfg["strategy"] == "ConductorStrategy"
    assert cfg["pairlists"] == [{"method": "StaticPairList"}]
    assert cfg["exchange"]["name"] == "binance"
    assert cfg["telegram"]["enabled"] is False
    assert cfg["api_server"]["listen_ip_address"] == "127.0.0.1"


def test_allowlist_file_and_whitelist_match_proposal() -> None:
    assert json.loads(PAIRS.read_text()) == {"allowlist": ALLOWLIST}
    assert _cfg()["exchange"]["pair_whitelist"] == ALLOWLIST


def test_pairs_are_usdt_spot() -> None:
    for pair in _cfg()["exchange"]["pair_whitelist"]:
        assert pair.endswith("/USDT") and ":" not in pair


def test_max_open_trades_matches_risk_config() -> None:
    risk = load_risk_config(ROOT / "config" / "risk" / "provisional.yaml")
    assert _cfg()["max_open_trades"] == risk.max_concurrent_positions == 1


def test_no_credentials_in_file() -> None:
    cfg = _cfg()
    for k in ("key", "secret", "password", "uid"):
        assert cfg["exchange"].get(k, "") == ""
    api = cfg["api_server"]
    for k in ("username", "password", "jwt_secret_key", "ws_token"):
        assert k not in api, f"api_server.{k} must come from FREQTRADE__API_SERVER__* env"

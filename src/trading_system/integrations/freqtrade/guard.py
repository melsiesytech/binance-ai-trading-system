"""Startup guard for Freqtrade's merged configuration.

Runs on the configuration Freqtrade actually uses (files + FREQTRADE__* environment
variables + CLI flags), so no override can switch the bot to live, margin or futures
trading. Pure Python: it inspects a dict and never imports Freqtrade.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from trading_system.config.risk import RiskConfig
from trading_system.config.safety import UnsafeConfigurationError

SAFE_RUNMODES = frozenset(
    {"dry_run", "backtest", "hyperopt", "plot", "other", "util_exchange", "util_no_exchange"}
)
LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})
# Inside our container, 0.0.0.0 only exposes the API inside the container's own network
# namespace; docker-compose publishes it to the host on 127.0.0.1 only (tested).
CONTAINER_ADDRESSES = LOOPBACK | {"0.0.0.0"}  # noqa: S104
CONTAINER_ENV = "TRADING_SYSTEM_CONTAINER"
CREDENTIAL_FIELDS = (
    "key",
    "secret",
    "password",
    "uid",
    "api_key",
    "private_key",
    "wallet_address",
    "account_id",
)
CCXT_CONFIGS = ("ccxt_config", "ccxt_async_config", "ccxt_sync_config")
CCXT_CREDENTIALS = (
    "apiKey",
    "secret",
    "password",
    "uid",
    "privateKey",
    "walletAddress",
    "token",
    "accountId",
)
STATIC_PAIRLISTS = [{"method": "StaticPairList"}]
MIN_API_PASSWORD_LENGTH = 16
PLACEHOLDER = "change-me"


def load_allowlist(path: Path) -> list[str]:
    """Load the reviewed pair allowlist. Only plain spot */USDT pairs are allowed."""
    data = json.loads(path.read_text())
    pairs = data.get("allowlist") if isinstance(data, dict) else None
    if not isinstance(pairs, list) or not pairs:
        raise ValueError(f"{path}: expected {{'allowlist': [...]}} with at least one pair")
    for pair in pairs:
        if not isinstance(pair, str) or not pair.endswith("/USDT") or ":" in pair:
            raise ValueError(f"{path}: {pair!r} is not a spot */USDT pair")
    return list(pairs)


def _api_credential_problems(api: Mapping[str, Any]) -> list[str]:
    """FreqUI login must be set and not a template placeholder. Never echoes values."""
    out = []
    username = str(api.get("username") or "")
    password = str(api.get("password") or "")
    if not username or PLACEHOLDER in username:
        out.append("api_server username must be set in .env (not the change-me placeholder)")
    if PLACEHOLDER in password or len(password) < MIN_API_PASSWORD_LENGTH:
        out.append(
            f"api_server password must be set in .env, at least {MIN_API_PASSWORD_LENGTH} "
            "characters, not the change-me placeholder"
        )
    return out


def _runmode(cfg: Mapping[str, Any]) -> str | None:
    rm = cfg.get("runmode")
    if rm is None:
        return None
    return str(getattr(rm, "value", rm))


def research_allowed(cfg: Mapping[str, Any]) -> bool:
    """Research mode (untested strategies may trade) is for historical backtests only
    (owner decision 2026-12-11). It is derived from Freqtrade's runmode, which comes from
    the command being run, never from a config key or environment override."""
    return _runmode(cfg) == "backtest" and cfg.get("dry_run") is True


def validate_freqtrade_config(
    cfg: Mapping[str, Any],
    risk: RiskConfig,
    allowlist: Sequence[str],
    in_container: bool | None = None,
) -> None:
    """Raise UnsafeConfigurationError listing every violation. Values of credential
    fields are never included in the message."""
    problems: list[str] = []
    exchange: Mapping[str, Any] = cfg.get("exchange") or {}
    api: Mapping[str, Any] = cfg.get("api_server") or {}

    if cfg.get("dry_run") is not True:
        problems.append("dry_run must be true")
    for field in CREDENTIAL_FIELDS:
        if exchange.get(field):
            problems.append(f"exchange.{field} must be empty (no exchange credentials)")
    for section in CCXT_CONFIGS:
        ccxt_cfg = exchange.get(section) or {}
        for field in CCXT_CREDENTIALS:
            if isinstance(ccxt_cfg, Mapping) and ccxt_cfg.get(field):
                problems.append(f"exchange.{section}.{field} must be empty (no credentials)")
    if cfg.get("trading_mode", "spot") != "spot":
        problems.append("trading_mode must be spot")
    if cfg.get("margin_mode"):
        problems.append("margin_mode must not be set")
    if cfg.get("force_entry_enable", False) is not False:
        problems.append("force_entry_enable must be false")
    if cfg.get("position_adjustment_enable", False) is not False:
        problems.append("position_adjustment_enable must be false")
    if cfg.get("max_open_trades") != risk.max_concurrent_positions:
        problems.append(
            f"max_open_trades must equal risk max_concurrent_positions "
            f"({risk.max_concurrent_positions})"
        )
    if cfg.get("stake_currency") != "USDT":
        problems.append("stake_currency must be USDT")
    if exchange.get("name") != "binance":
        problems.append("exchange.name must be binance")
    if cfg.get("pairlists") != STATIC_PAIRLISTS:
        problems.append("pairlists must be exactly [StaticPairList] (reviewed allowlist only)")
    wallet = cfg.get("dry_run_wallet")
    if (
        isinstance(wallet, bool)
        or not isinstance(wallet, int | float)
        or (Decimal(str(wallet)) != risk.paper_wallet_usdt)
    ):
        problems.append(f"dry_run_wallet must equal the paper wallet ({risk.paper_wallet_usdt})")
    allowed = set(allowlist)
    for pair in exchange.get("pair_whitelist") or []:
        if pair not in allowed or ":" in str(pair):
            problems.append(f"pair_whitelist contains {pair!r}, not in the reviewed allowlist")
    if in_container is None:
        in_container = os.environ.get(CONTAINER_ENV) == "1"
    allowed_addresses = CONTAINER_ADDRESSES if in_container else LOOPBACK
    if api.get("enabled") and api.get("listen_ip_address") not in allowed_addresses:
        problems.append("api_server listen_ip_address must be loopback (127.0.0.1)")
    if api.get("enabled"):
        problems.extend(_api_credential_problems(api))
    runmode = _runmode(cfg)
    if runmode is not None and runmode not in SAFE_RUNMODES:
        problems.append(f"runmode {runmode!r} is not allowed")

    if problems:
        raise UnsafeConfigurationError("Refusing to start Freqtrade: " + "; ".join(problems))

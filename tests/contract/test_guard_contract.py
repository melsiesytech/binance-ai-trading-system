"""Contract: the guard sees Freqtrade's *merged* config, including FREQTRADE__* env overrides."""

from pathlib import Path

import pytest

pytest.importorskip("freqtrade")

from freqtrade.configuration import Configuration  # noqa: E402

from trading_system.config.risk import load_risk_config  # noqa: E402
from trading_system.config.safety import UnsafeConfigurationError  # noqa: E402
from trading_system.integrations.freqtrade.guard import (  # noqa: E402
    load_allowlist,
    validate_freqtrade_config,
)

pytestmark = pytest.mark.contract
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "freqtrade" / "config.json"


@pytest.fixture(autouse=True)
def _api_login(monkeypatch: pytest.MonkeyPatch) -> None:
    # FreqUI login comes from .env at runtime; the guard refuses placeholders.
    monkeypatch.setenv("FREQTRADE__API_SERVER__USERNAME", "owner")
    monkeypatch.setenv("FREQTRADE__API_SERVER__PASSWORD", "a-long-and-unique-password")


def _check() -> None:
    merged = Configuration.from_files([str(CONFIG)])
    validate_freqtrade_config(
        merged,
        load_risk_config(ROOT / "config" / "risk" / "provisional.yaml"),
        load_allowlist(ROOT / "config" / "freqtrade" / "pairs.json"),
    )


def test_merged_shipped_config_passes() -> None:
    _check()


@pytest.mark.parametrize(
    "env, name",
    [
        ({"FREQTRADE__DRY_RUN": "false"}, "dry_run"),
        ({"FREQTRADE__EXCHANGE__KEY": "abc"}, "key"),
        ({"FREQTRADE__TRADING_MODE": "futures"}, "trading_mode"),
        ({"FREQTRADE__FORCE_ENTRY_ENABLE": "true"}, "force_entry_enable"),
        ({"FREQTRADE__MAX_OPEN_TRADES": "3"}, "max_open_trades"),
    ],
)
def test_env_override_refused(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], name: str
) -> None:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(UnsafeConfigurationError, match=name):
        _check()

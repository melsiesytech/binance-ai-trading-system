"""Contract: the launcher validates Freqtrade's merged config BEFORE Freqtrade starts.

FreqtradeBot strips exchange credentials and builds the exchange before it loads the
strategy, so the strategy-level guard alone is too late for `freqtrade trade`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("freqtrade")

from trading_system.integrations.freqtrade import launch  # noqa: E402

pytestmark = pytest.mark.contract
ROOT = Path(__file__).resolve().parents[2]
CONFIG = str(ROOT / "config" / "freqtrade" / "config.json")
API_ENV = {
    "FREQTRADE__API_SERVER__USERNAME": "owner",
    "FREQTRADE__API_SERVER__PASSWORD": "a-long-and-unique-password",
    "FREQTRADE__API_SERVER__JWT_SECRET_KEY": "contract-test-" + "x" * 32,
}


@pytest.fixture
def execs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[list[str]]:
    calls: list[list[str]] = []

    def _fake_exec(file: str, args: list[str]) -> Any:
        calls.append([file, *args])
        return 0

    monkeypatch.setattr(launch.os, "execvp", _fake_exec)
    for k, v in API_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("TRADING_SYSTEM_CONTAINER", raising=False)
    (tmp_path / "user_data").mkdir()
    return calls


def _trade(tmp_path: Path) -> list[str]:
    return [
        "trade",
        "--config",
        CONFIG,
        "--strategy",
        "ConductorStrategy",
        "--userdir",
        str(tmp_path / "user_data"),
    ]


def test_safe_trade_starts_freqtrade(execs: list[list[str]], tmp_path: Path) -> None:
    argv = _trade(tmp_path)
    assert launch.main(argv) == 0
    assert execs == [["freqtrade", "freqtrade", *argv]]


@pytest.mark.parametrize(
    "env, name",
    [
        ({"FREQTRADE__DRY_RUN": "false"}, "dry_run"),
        ({"FREQTRADE__EXCHANGE__KEY": "abc"}, "exchange.key"),
        ({"FREQTRADE__EXCHANGE__SECRET": "abc"}, "exchange.secret"),
        ({"FREQTRADE__TRADING_MODE": "futures"}, "trading_mode"),
        ({"FREQTRADE__API_SERVER__PASSWORD": "change-me"}, "api_server password"),
    ],
)
def test_unsafe_trade_never_starts_freqtrade(
    execs: list[list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    env: dict[str, str],
    name: str,
) -> None:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert launch.main(_trade(tmp_path)) == 1
    assert execs == []
    err = capsys.readouterr().err
    assert name in err
    assert "abc" not in err


def test_trade_with_unreadable_config_fails_closed(execs: list[list[str]], tmp_path: Path) -> None:
    argv = ["trade", "--config", str(tmp_path / "missing.json"), "--userdir", str(tmp_path)]
    assert launch.main(argv) == 1
    assert execs == []


def test_other_commands_pass_through(execs: list[list[str]]) -> None:
    assert launch.main(["--version"]) == 0
    assert execs == [["freqtrade", "freqtrade", "--version"]]


def test_config_errors_do_not_echo_values(
    execs: list[list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # e.g. a jsonschema ValidationError quotes the offending config value.
    def _boom(argv: list[str]) -> None:
        raise ValueError("'tinysecretvalue' is not of type 'integer'")

    monkeypatch.setattr(launch, "check", _boom)
    assert launch.main(_trade(tmp_path)) == 1
    assert execs == []
    assert "tinysecretvalue" not in capsys.readouterr().err

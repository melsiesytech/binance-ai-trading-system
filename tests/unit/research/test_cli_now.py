"""The hidden ``--now`` of the holdout-guarded research commands may only move the clock back:
a later or naive value is refused before the ledger, the store or any data is touched."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import trading_system.__main__ as cli

COMMANDS = {
    "screen run": ["research", "screen", "run", "--spec", "spec.json"],
    "screen bench": ["research", "screen", "bench"],
    "parity": ["research", "parity", "--spec", "spec.json", "--from", "20240101", "--to",
               "20240201"],
    "inbox pull": ["research", "inbox", "pull"],
    "governance reference": ["research", "governance", "reference", "--strategy", "x"],
    "governance forward": ["research", "governance", "forward", "--strategy", "x"],
}  # fmt: skip


@pytest.fixture
def no_ledger(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    opened: list[int] = []

    def ledger() -> None:
        opened.append(1)
        return None  # the command then exits 1 without reading anything

    monkeypatch.setattr(cli, "_ledger_from_settings", ledger)
    return opened


def _run(capsys: Any, argv: list[str], tmp_path: Path, now: str) -> tuple[int, dict[str, Any]]:
    code = cli.main([*argv, "--root", str(tmp_path), "--now", now])
    lines = capsys.readouterr().out.strip().splitlines()
    return code, json.loads(lines[-1]) if lines else {}


def _key(name: str) -> str:
    """The governance commands report a refusal as ``refused``, the others as ``error``."""
    return "refused" if name.startswith("governance") else "error"


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_future_now_is_refused(
    name: str, tmp_path: Path, capsys: Any, no_ledger: list[int]
) -> None:
    later = (datetime.now(UTC) + timedelta(days=400)).isoformat()
    code, out = _run(capsys, COMMANDS[name], tmp_path, later)
    assert code == 1 and "in the future" in out[_key(name)] and "holdout" in out[_key(name)]
    assert no_ledger == []  # refused before the ledger is opened


@pytest.mark.parametrize("name", sorted(COMMANDS))
def test_naive_now_is_refused(name: str, tmp_path: Path, capsys: Any, no_ledger: list[int]) -> None:
    code, out = _run(capsys, COMMANDS[name], tmp_path, "2025-09-01T12:00:00")
    assert code == 1 and "timezone" in out[_key(name)]
    assert no_ledger == []


def test_naive_future_now_is_refused(capsys: Any, tmp_path: Path, no_ledger: list[int]) -> None:
    later = (datetime.now(UTC) + timedelta(days=400)).replace(tzinfo=None).isoformat()
    code, out = _run(capsys, COMMANDS["screen run"], tmp_path, later)
    assert code == 1 and "timezone" in out["error"] and no_ledger == []


@pytest.mark.parametrize(
    "name",
    ["screen run", "screen bench", "parity", "governance reference", "governance forward"],
)
def test_past_aware_now_passes_the_clock_check(
    name: str, tmp_path: Path, capsys: Any, no_ledger: list[int]
) -> None:
    code, _out = _run(capsys, COMMANDS[name], tmp_path, "2025-09-01T12:00:00+00:00")
    assert code == 1 and no_ledger == [1]  # got as far as opening the ledger


def test_past_now_helper() -> None:
    past = datetime(2025, 9, 1, 12, tzinfo=UTC)
    assert cli._past_now(past) == past
    assert cli._past_now(None).tzinfo is not None
    with pytest.raises(ValueError, match="future"):
        cli._past_now(datetime.now(UTC) + timedelta(minutes=5))
    with pytest.raises(ValueError, match="timezone"):
        cli._past_now(datetime(2025, 9, 1))

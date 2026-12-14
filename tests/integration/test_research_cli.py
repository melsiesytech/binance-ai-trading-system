"""`python -m trading_system research data sync | verify | report` with a fake archive."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from research.helpers import ArchiveWorld, kline_zip  # pythonpath = tests/unit (pyproject)

import trading_system.__main__ as cli


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> ArchiveWorld:
    w = ArchiveWorld()
    monkeypatch.setattr(cli, "_archive_fetch", lambda: w)
    return w


def _run(capsys: Any, *argv: str) -> tuple[int, dict[str, Any]]:
    code = cli.main(["research", "data", *argv])
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _add(w: ArchiveWorld, symbol: str = "BTCUSDT", checksum: bytes | None = None) -> str:
    return w.add(
        symbol,
        "1h",
        "monthly",
        "2024-01",
        kline_zip(symbol, "1h", "2024-01", 24, start=datetime(2024, 1, 1, tzinfo=UTC)),
        checksum=checksum,
    )


def test_sync_verify_report(world: ArchiveWorld, tmp_path: Path, capsys: Any) -> None:
    _add(world)
    root = str(tmp_path / "md")
    code, out = _run(capsys, "sync", "--interval", "1h", "--root", root)
    assert code == 0 and out["downloaded"] == 1 and out["refused"] == []
    code, out = _run(
        capsys,
        "verify",
        "--interval",
        "1h",
        "--period",
        "2024-01",
        "--symbols",
        "BTCUSDT",
        "--root",
        root,
    )
    assert code == 0 and out["results"][0]["match"] is True
    code, out = _run(
        capsys, "report", "--interval", "1h", "--root", root, "--out", str(tmp_path / "rep")
    )
    assert code == 0 and out["symbols"] == 1
    report = json.loads(Path(out["report"]).read_text())
    assert report[0]["symbol"] == "BTCUSDT" and report[0]["delisted"] is True
    code, out = _run(  # the clock is injectable: two days after the last candle is not delisted
        capsys, "report", "--interval", "1h", "--root", root, "--out", str(tmp_path / "rep"),
        "--now", "2024-01-03T00:00:00+00:00",
    )  # fmt: skip
    assert json.loads(Path(out["report"]).read_text())[0]["delisted"] is False


def test_checksum_refusal_exits_1(world: ArchiveWorld, tmp_path: Path, capsys: Any) -> None:
    url = _add(world, checksum=b"0" * 64 + b"  BTCUSDT-1h-2024-01.zip\n")
    code, out = _run(capsys, "sync", "--interval", "1h", "--root", str(tmp_path))
    assert code == 1 and out["refused"] == [url]
    assert not list(tmp_path.rglob("*.parquet"))


def test_budget_stop_exits_1(
    world: ArchiveWorld, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trading_system.ops import disk

    _add(world)

    monkeypatch.setattr(disk, "usage_bytes", lambda _root: 10**15)  # the volume is full
    code, out = _run(capsys, "sync", "--interval", "1h", "--root", str(tmp_path))
    assert code == 1 and out["budget_stop"] is True
    assert not list(tmp_path.rglob("*.parquet"))


def test_1m_needs_symbols(world: ArchiveWorld, tmp_path: Path, capsys: Any) -> None:
    code, out = _run(capsys, "sync", "--interval", "1m", "--root", str(tmp_path))
    assert code == 1 and "symbols" in out["error"]


def test_from_must_be_year_month(world: ArchiveWorld, tmp_path: Path, capsys: Any) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["research", "data", "sync", "--interval", "1h", "--from", "2024-13"])
    assert exc.value.code == 2
    assert "YYYY-MM" in capsys.readouterr().err


def test_verify_fetch_failure_exits_1_with_json(
    world: ArchiveWorld, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trading_system.research.data.fetch import FetchError

    _add(world)
    root = str(tmp_path / "md")
    assert _run(capsys, "sync", "--interval", "1h", "--root", root)[0] == 0

    def boom(url: str) -> bytes:
        raise FetchError("503")

    monkeypatch.setattr(cli, "_archive_fetch", lambda: boom)
    code, out = _run(
        capsys, "verify", "--interval", "1h", "--period", "2024-01",
        "--symbols", "BTCUSDT", "--root", root,
    )  # fmt: skip
    assert code == 1 and out["results"][0]["match"] is False


def test_sync_refuses_while_the_store_is_locked(
    world: ArchiveWorld, tmp_path: Path, capsys: Any
) -> None:
    from trading_system.research.data.store import ResearchStore

    _add(world)
    root = tmp_path / "md"
    with ResearchStore(root).lock():  # the research service is syncing
        code, out = _run(capsys, "sync", "--interval", "1h", "--root", str(root))
    assert code == 1 and "busy" in out["error"]
    assert world.downloads() == [] and not list(root.rglob("*.parquet"))
    assert _run(capsys, "sync", "--interval", "1h", "--root", str(root))[0] == 0

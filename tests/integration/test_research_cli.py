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


def test_sync_progress_goes_to_stderr_not_into_the_json(
    world: ArchiveWorld, tmp_path: Path, capsys: Any
) -> None:
    _add(world)
    argv = ["research", "data", "sync", "--interval", "1h", "--root", str(tmp_path)]
    assert cli.main(argv) == 0
    got = capsys.readouterr()
    assert json.loads(got.out)["downloaded"] == 1
    events = [json.loads(line)["event"] for line in got.err.splitlines()]
    assert events == ["archive_sync_started", "archive_sync_finished"]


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


# --- research screen bench -------------------------------------------------------------


def test_screen_bench_prints_rate(
    tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import timedelta

    from research.helpers import put_hourly
    from research.screenkit import save_week

    from trading_system.evidence.holdout import anchor_end
    from trading_system.persistence.db import make_engine, run_migrations
    from trading_system.persistence.ledger import Ledger
    from trading_system.research.data.store import ResearchStore
    from trading_system.research.screener import run as run_module

    root = tmp_path / "md"
    store = ResearchStore(root)
    start = datetime(2025, 1, 6, tzinfo=UTC)
    for symbol in ("BTCUSDT", "ETHUSDT"):
        put_hourly(store, symbol, start, start + timedelta(days=21), quote_volume=1e7)
    for week in range(3):
        save_week(store, (start + timedelta(days=7 * week)).date(), ["ETHUSDT"])
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    now = datetime(2026, 3, 2, 12, tzinfo=UTC)  # holdout window starts 2025-03-03
    anchor_end(Ledger(engine), now)
    engine.dispose()
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.chdir(tmp_path)
    # save_week stores selections without metric rows; the member listing is tested elsewhere
    monkeypatch.setattr(run_module, "universe_members", lambda _store: ["ETHUSDT"])
    code = cli.main(
        ["research", "screen", "bench", "--variants", "4", "--root", str(root),
         "--now", now.isoformat()]
    )  # fmt: skip
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0, out
    assert out["variants_per_hour"] > 0 and out["pairs"] == 1 and out["variants"] == 4
    assert out["in_sample_end"].startswith("2025-03-03")


def test_screen_bench_refuses_without_anchor(
    tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trading_system.persistence.db import run_migrations

    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.chdir(tmp_path)
    code = cli.main(["research", "screen", "bench", "--root", str(tmp_path / "md")])
    assert code == 1
    assert "no holdout anchor recorded yet" in json.loads(capsys.readouterr().out)["error"]


# --- the trading image: no research package ----------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["run"],
        ["data", "report", "--interval", "1h"],
        ["data", "sync", "--interval", "1h", "--from", "2024-01"],  # argparse type callback
        ["screen", "bench"],
        ["governance", "forward", "--strategy", "trend-pullback"],
    ],
)
def test_research_cli_without_package_exits_2(
    argv: list[str], capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import sys

    real = importlib.util.find_spec

    def missing(name: str, package: str | None = None) -> Any:
        return None if name == "trading_system.research" else real(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", missing)
    for name in [m for m in sys.modules if m.startswith("trading_system.research")]:
        monkeypatch.setitem(sys.modules, name, None)  # importing it now raises
    assert cli.main(["research", *argv]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": "research commands run in the research image: "
        "docker compose exec research python -m trading_system research ..."
    }

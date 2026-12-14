"""Universe selection on the ledger and the `research universe` CLI, offline."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from research.helpers import ArchiveWorld, FakeFetch, kline_zip, put_hourly

import trading_system.__main__ as cli
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger
from trading_system.research.config import load_research_data_config
from trading_system.research.data.store import ResearchStore
from trading_system.research.universe.select import (
    EXCHANGE_INFO_URL,
    LiveInputs,
    load_selection,
    record_selection,
    select_universe,
)

ROOT = Path(__file__).resolve().parents[2]
START = datetime(2023, 1, 2, tzinfo=UTC)
AS_OF = datetime(2024, 1, 8, tzinfo=UTC)
NOW = AS_OF + timedelta(hours=5)
KIND = "research.universe.selected"


def _stops(k1h: pd.DataFrame) -> pd.Series:
    return pd.Series(0.05, index=pd.DatetimeIndex(pd.to_datetime(k1h["known_at"], utc=True)))


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    eng = make_engine(ledger_url)
    yield Ledger(eng)
    eng.dispose()


def _store(root: Path) -> ResearchStore:
    store = ResearchStore(root)
    for s in ("AAAUSDT", "BBBUSDT"):
        put_hourly(store, s, START, AS_OF)
    return store


def test_selection_recorded_in_ledger(ledger: Ledger, tmp_path: Path) -> None:
    store = _store(tmp_path)
    cfg = load_research_data_config(ROOT / "config" / "research" / "data.yaml").universe
    live = LiveInputs(trading=frozenset({"AAAUSDT", "BBBUSDT"}), notices={})
    sel = select_universe(store, AS_OF, cfg, _stops, live)
    record_selection(ledger, sel, NOW)
    event = ledger.latest_event([KIND])
    assert event is not None and event.recorded_at == NOW
    assert event.payload == {
        "week": "2024-01-08",
        "sha256": sel.sha256,
        "selected": ["AAAUSDT", "BBBUSDT"],
        "live": True,
    }


# --- CLI --------------------------------------------------------------------------------


def _announcements() -> Mapping[str, Any]:
    article = {"title": "Binance Will Delist BBB", "code": "x", "releaseDate": 1704067200000}
    return {"success": True, "data": {"catalogs": [{"catalogId": 161, "articles": [article]}]}}


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> FakeFetch:
    info = {"symbols": [{"symbol": s, "status": "TRADING"} for s in ("AAAUSDT", "BBBUSDT")]}
    fetch = FakeFetch({EXCHANGE_INFO_URL: json.dumps(info).encode()})
    monkeypatch.setattr(cli, "_archive_fetch", lambda: fetch)
    monkeypatch.setattr(cli, "_announcements_fetch", lambda: _announcements)
    monkeypatch.setattr(cli, "_universe_stops", lambda: _stops)
    monkeypatch.setattr(cli, "_ledger_from_settings", lambda: (ledger, ledger._engine))  # noqa: SLF001
    return fetch


def _run(capsys: Any, *argv: str) -> tuple[int, dict[str, Any]]:
    code = cli.main(["research", "universe", *argv])
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_cli_select_live_publishes_reports_and_records(
    wired: FakeFetch, ledger: Ledger, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    store = _store(root)
    out = tmp_path / "rep"
    code, res = _run(
        capsys, "select", "--root", str(root), "--out", str(out), "--now", NOW.isoformat()
    )
    assert code == 0, res
    assert res["live"] is True and res["week"] == "2024-01-08" and res["published"] is True
    current = json.loads((root / "universe" / "current.json").read_text())
    assert current["pairs"] == ["AAA/USDT"] and current["week"] == "2024-01-08"
    sel = load_selection(store, AS_OF.date())
    assert sel is not None and sel.live and current["sha256"] == sel.sha256
    report = json.loads((out / "2024-01-08.json").read_text())
    assert report["excluded"][0]["symbol"] == "BBBUSDT"
    assert report["excluded"][0]["reasons"] == ["notice"]
    assert "BBB/USDT" in (out / "2024-01-08.md").read_text()
    event = ledger.latest_event([KIND])
    assert event is not None and event.payload["sha256"] == sel.sha256
    # a re-run with the same inputs is a no-op on the stored week
    code, res = _run(
        capsys, "select", "--root", str(root), "--out", str(out), "--now", NOW.isoformat()
    )
    assert code == 0 and res["sha256"] == sel.sha256


def test_cli_select_fetch_failure_publishes_nothing(
    wired: FakeFetch, ledger: Ledger, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    _store(root)
    current = root / "universe" / "current.json"
    current.parent.mkdir(parents=True)
    current.write_text('{"week": "2024-01-01", "pairs": ["OLD/USDT"], "sha256": "x"}')
    wired.responses.clear()
    code, res = _run(capsys, "select", "--root", str(root), "--now", NOW.isoformat())
    assert code == 1 and "error" in res
    assert json.loads(current.read_text())["pairs"] == ["OLD/USDT"]
    assert not list((root / "universe").glob("week=*"))
    assert ledger.latest_event([KIND]) is None


def test_cli_select_past_week_is_not_live(wired: FakeFetch, tmp_path: Path, capsys: Any) -> None:
    root = tmp_path / "md"
    _store(root)
    code, res = _run(
        capsys,
        "select",
        "--root",
        str(root),
        "--out",
        str(tmp_path / "rep"),
        "--as-of",
        AS_OF.isoformat(),
        "--now",
        (NOW + timedelta(days=30)).isoformat(),
    )
    assert code == 0 and res["live"] is False and res["published"] is False
    assert not (root / "universe" / "current.json").exists()
    assert wired.calls == []  # past weeks fetch nothing live
    code, res = _run(capsys, "select", "--root", str(root), "--as-of", "2024-01-08T00:00:00")
    assert code == 1 and "timezone" in res["error"]


def test_cli_backfill_stops_before_current_week(
    wired: FakeFetch, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    _store(root)
    code, res = _run(
        capsys,
        "backfill",
        "--root",
        str(root),
        "--from",
        "2024-01-01",
        "--to",
        "2024-02-01",
        "--now",
        NOW.isoformat(),
    )
    assert code == 0, res
    assert res["weeks"] == 1 and res["first"] == "2024-01-01" and res["last"] == "2024-01-01"
    assert [p.parent.name for p in (root / "universe").glob("week=*/data.parquet")] == [
        "week=2024-01-01"
    ]


def test_cli_sync_universe_members(
    wired: FakeFetch, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    world = ArchiveWorld()
    monkeypatch.setattr(cli, "_archive_fetch", lambda: world)
    argv = ["research", "data", "sync", "--interval", "1m", "--root", str(root)]
    assert cli.main([*argv, "--universe-members"]) == 1  # no universe yet
    assert "no universe members" in capsys.readouterr().out
    _store(root)
    assert _run(capsys, "backfill", "--root", str(root), "--from", "2024-01-08",
                "--now", (NOW + timedelta(days=7)).isoformat())[0] == 0  # fmt: skip
    for s in ("AAAUSDT", "BBBUSDT"):
        world.add(s, "1m", "monthly", "2023-01", kline_zip(s, "1m", "2023-01", 3,
                  start=datetime(2023, 1, 1, tzinfo=UTC)))  # fmt: skip
    code = cli.main([*argv, "--universe-members", "--now", NOW.isoformat()])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0 and out["downloaded"] == 2
    assert sorted(u.split("/")[-3] for u in world.downloads()) == ["AAAUSDT", "BBBUSDT"]
    both = [*argv, "--universe-members", "--symbols", "AAAUSDT"]
    with pytest.raises(SystemExit):
        cli.main(both)

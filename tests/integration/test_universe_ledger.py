"""Universe selection on the ledger and the `research universe` CLI, offline."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from research.helpers import ArchiveWorld, FakeFetch, kline_zip, mark_ingested, put_hourly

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
    mark_ingested(store, ["AAAUSDT", "BBBUSDT"])
    return store


def _live_store(root: Path) -> ResearchStore:
    """``_store`` plus the BTCUSDT reference pair that the archive-ready check looks at."""
    store = _store(root)
    put_hourly(store, "BTCUSDT", START, AS_OF)
    mark_ingested(store, ["BTCUSDT"])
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
    info = {
        "symbols": [{"symbol": s, "status": "TRADING"} for s in ("AAAUSDT", "BBBUSDT", "BTCUSDT")]
    }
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
    store = _live_store(root)
    out = tmp_path / "rep"
    code, res = _run(
        capsys, "select", "--root", str(root), "--out", str(out), "--now", NOW.isoformat()
    )
    assert code == 0, res
    assert res["live"] is True and res["week"] == "2024-01-08" and res["published"] is True
    current = json.loads((root / "universe" / "current.json").read_text())
    assert current["pairs"] == ["AAA/USDT", "BTC/USDT"] and current["week"] == "2024-01-08"
    sel = load_selection(store, AS_OF.date())
    assert sel is not None and sel.live and current["sha256"] == sel.sha256
    report = json.loads((out / "2024-01-08.json").read_text())
    assert report["excluded"][0]["symbol"] == "BBBUSDT"
    assert report["excluded"][0]["reasons"] == ["notice"]
    assert "BBB/USDT" in (out / "2024-01-08.md").read_text()
    calls = list(wired.calls)
    event = ledger.latest_event([KIND])
    assert event is not None and event.payload["sha256"] == sel.sha256
    # a re-run for the stored week: "already selected", no report rewrite, no new event
    (out / "2024-01-08.json").write_text("sentinel")
    again = (NOW + timedelta(hours=1)).isoformat()
    code, res = _run(capsys, "select", "--root", str(root), "--out", str(out), "--now", again)
    assert code == 0
    assert res == {"week": "2024-01-08", "sha256": sel.sha256, "status": "already selected"}
    assert (out / "2024-01-08.json").read_text() == "sentinel"
    event = ledger.latest_event([KIND])
    assert event is not None and event.recorded_at == NOW
    assert wired.calls == calls  # nothing was fetched again


def test_cli_select_fetch_failure_publishes_nothing(
    wired: FakeFetch, ledger: Ledger, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    _live_store(root)
    current = root / "universe" / "current.json"
    current.parent.mkdir(parents=True)
    current.write_text('{"week": "2024-01-01", "pairs": ["OLD/USDT"], "sha256": "x"}')
    wired.responses.clear()
    code, res = _run(capsys, "select", "--root", str(root), "--now", NOW.isoformat())
    assert code == 1 and "error" in res
    assert json.loads(current.read_text())["pairs"] == ["OLD/USDT"]
    assert not list((root / "universe").glob("week=*"))
    assert ledger.latest_event([KIND]) is None


def test_cli_select_past_week_is_not_live(
    wired: FakeFetch, ledger: Ledger, tmp_path: Path, capsys: Any
) -> None:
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
    assert ledger.latest_event([KIND]) is None  # and are not ledgered


@pytest.mark.parametrize(
    "as_of",
    [
        "2024-01-08T00:00:00",  # no timezone
        "2024-01-09T00:00:00+00:00",  # a Tuesday
        "2024-01-08T01:00:00+00:00",  # Monday, not 00:00
        "2024-01-08T00:00:00+02:00",  # Sunday 22:00 UTC
        "next monday",
    ],
)
def test_cli_select_as_of_must_be_monday_midnight_utc(
    wired: FakeFetch, tmp_path: Path, capsys: Any, as_of: str
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["research", "universe", "select", "--root", str(tmp_path), "--as-of", as_of])
    assert exc.value.code == 2
    assert "Monday 00:00 UTC" in capsys.readouterr().err


def test_cli_select_accepts_monday_midnight_in_another_offset(
    wired: FakeFetch, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    _store(root)
    code, res = _run(
        capsys, "select", "--root", str(root), "--out", str(tmp_path / "rep"),
        "--as-of", "2024-01-08T02:00:00+02:00", "--now", (NOW + timedelta(days=30)).isoformat(),
    )  # fmt: skip
    assert code == 0 and res["week"] == "2024-01-08" and res["live"] is False


def test_cli_select_and_backfill_refuse_while_the_store_is_locked(
    wired: FakeFetch, ledger: Ledger, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    store = _live_store(root)
    with store.lock():  # the research service is running a job
        code, res = _run(capsys, "select", "--root", str(root), "--now", NOW.isoformat())
        assert code == 1 and "busy" in res["error"] and res["published"] is False
        code, res = _run(
            capsys, "backfill", "--root", str(root), "--from", "2024-01-01",
            "--now", NOW.isoformat(),
        )  # fmt: skip
        assert code == 1 and "busy" in res["error"]
    assert not (root / "universe").exists() and wired.calls == []
    assert ledger.latest_event([KIND]) is None


def test_cli_select_lists_archive_stragglers(
    wired: FakeFetch, ledger: Ledger, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    store = _live_store(root)
    for i in range(18):
        put_hourly(store, f"S{i:02d}USDT", AS_OF - timedelta(days=3), AS_OF)
        mark_ingested(store, [f"S{i:02d}USDT"])
    put_hourly(store, "LATEUSDT", AS_OF - timedelta(days=3), AS_OF - timedelta(hours=5))
    code, res = _run(capsys, "select", "--root", str(root), "--now", NOW.isoformat())
    assert code == 1 and res["missing"] == ["LATEUSDT"] and res["published"] is False
    assert "have no ingested archive file for 2024-01-07" in res["error"]
    late = (AS_OF + timedelta(hours=25)).isoformat()
    out = tmp_path / "rep"
    code, res = _run(capsys, "select", "--root", str(root), "--out", str(out), "--now", late)
    assert code == 0, res
    assert res["archive_stragglers"] == ["LATEUSDT"] and res["published"] is True
    assert json.loads((out / "2024-01-08.json").read_text())["archive_stragglers"] == ["LATEUSDT"]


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


def test_cli_select_waits_for_the_archive(
    wired: FakeFetch, ledger: Ledger, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    store = _store(root)
    put_hourly(store, "BTCUSDT", START, AS_OF - timedelta(hours=3))  # Sunday's file not in
    code, res = _run(capsys, "select", "--root", str(root), "--now", NOW.isoformat())
    assert code == 1 and "archive not ready" in res["error"] and res["published"] is False
    assert not (root / "universe").exists() and ledger.latest_event([KIND]) is None
    assert wired.calls == []  # nothing fetched, nothing decided


def test_cli_select_refuses_an_empty_live_selection(
    wired: FakeFetch, ledger: Ledger, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    _live_store(root)
    info = {"symbols": [{"symbol": "AAAUSDT", "status": "BREAK"}]}
    wired.responses[EXCHANGE_INFO_URL] = json.dumps(info).encode()
    code, res = _run(
        capsys,
        "select",
        "--root",
        str(root),
        "--out",
        str(tmp_path / "r"),
        "--now",
        NOW.isoformat(),
    )
    assert code == 1 and "empty" in res["error"] and res["published"] is False
    assert not list((root / "universe").glob("*")) and ledger.latest_event([KIND]) is None
    assert not (tmp_path / "r").exists()


def test_cli_live_select_needs_the_ledger(
    wired: FakeFetch, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    _live_store(root)
    monkeypatch.setattr(cli, "_ledger_from_settings", lambda: None)
    code, res = _run(capsys, "select", "--root", str(root), "--now", NOW.isoformat())
    assert code == 1 and "ledger" in res["error"] and res["published"] is False
    assert not (root / "universe").exists()
    # a past week needs no ledger at all
    code, res = _run(
        capsys,
        "select",
        "--root",
        str(root),
        "--out",
        str(tmp_path / "r"),
        "--as-of",
        AS_OF.isoformat(),
        "--now",
        (NOW + timedelta(days=30)).isoformat(),
    )
    assert code == 0 and res["live"] is False


def test_cli_backfill_skips_stored_weeks_and_verify_reports_changes(
    wired: FakeFetch, tmp_path: Path, capsys: Any
) -> None:
    root = tmp_path / "md"
    store = _store(root)
    late = NOW + timedelta(days=30)
    args = ["--root", str(root), "--from", "2024-01-01", "--to", "2024-01-08"]
    args += ["--now", late.isoformat()]
    code, res = _run(capsys, "backfill", *args)
    assert code == 0 and res["weeks"] == 2
    code, res = _run(capsys, "backfill", *args)  # stored weeks are skipped, not recomputed
    assert code == 0 and res["weeks"] == 2
    code, res = _run(capsys, "backfill", "--verify", *args)
    assert code == 0 and res["verified"] == 2 and res["mismatches"] == []
    files = {p: p.read_bytes() for p in root.glob("universe/**/*.parquet")}
    put_hourly(store, "AAAUSDT", START, AS_OF, quote_volume=1e5)  # the archive changed
    code, res = _run(capsys, "backfill", "--verify", *args)
    assert code == 1
    assert [m["week"] for m in res["mismatches"]] == ["2024-01-01", "2024-01-08"]
    assert all(m["stored_sha256"] != m["recomputed_sha256"] for m in res["mismatches"])
    assert {p: p.read_bytes() for p in root.glob("universe/**/*.parquet")} == files


def test_cli_backfill_empty_range_warns(wired: FakeFetch, tmp_path: Path, capsys: Any) -> None:
    root = tmp_path / "md"
    _store(root)
    base = ["backfill", "--root", str(root), "--from", "2024-01-09", "--to", "2024-01-14"]
    base += ["--now", NOW.isoformat()]
    code, res = _run(capsys, *base)  # no Monday inside the range
    assert code == 0 and res["weeks"] == 0 and res["warning"] == "no weeks in range"
    code, res = _run(capsys, *base, "--verify")
    assert code == 0 and res["verified"] == 0 and res["warning"] == "no weeks in range"


def test_cli_select_publishes_a_stored_week_missing_from_current(
    wired: FakeFetch, ledger: Ledger, tmp_path: Path, capsys: Any
) -> None:
    """Carried finding: a run that stopped between saving and publishing the current week is
    finished by the next `select` (record and publish), never left with a stale current.json."""
    root = tmp_path / "md"
    store = _live_store(root)
    from trading_system.research.universe.select import save_selection

    live = LiveInputs(trading=frozenset({"AAAUSDT", "BTCUSDT"}), notices={})
    sel = select_universe(
        store,
        AS_OF,
        load_research_data_config(ROOT / "config" / "research" / "data.yaml").universe,
        _stops,
        live,
    )
    save_selection(store, sel)
    out = tmp_path / "rep"
    code, res = _run(
        capsys, "select", "--root", str(root), "--out", str(out), "--now", NOW.isoformat()
    )
    assert code == 0, res
    assert res["status"] == "already selected" and res["published"] is True
    current = json.loads((root / "universe" / "current.json").read_text())
    assert current["week"] == "2024-01-08" and current["sha256"] == sel.sha256
    event = ledger.latest_event([KIND])
    assert event is not None and event.payload["sha256"] == sel.sha256
    assert (out / "2024-01-08.json").is_file()
    assert wired.calls == []  # not selected again


def _custom_root_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of config/ whose ops.yaml marketdata.root is somewhere else."""
    import shutil

    import trading_system.integrations.freqtrade.launch as launch

    cfg_dir = tmp_path / "config"
    shutil.copytree(ROOT / "config", cfg_dir)
    custom = tmp_path / "elsewhere"
    ops = cfg_dir / "ops" / "ops.yaml"
    ops.write_text(ops.read_text().replace("root: user_data/marketdata", f"root: {custom}"))
    assert str(custom) in ops.read_text()
    monkeypatch.setattr(launch, "_config_dir", lambda: cfg_dir)
    return custom


def test_cli_research_run_wires_the_configured_root(
    wired: FakeFetch, ledger: Ledger, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import trading_system.research.service as service

    custom = _custom_root_config(tmp_path, monkeypatch)
    built: dict[str, Any] = {}
    real = service.build_research_scheduler

    def spy(*args: Any, **kwargs: Any) -> Any:
        built["store"] = args[2]
        built["scheduler"] = real(*args, **kwargs)
        return built["scheduler"]

    monkeypatch.setattr(service, "build_research_scheduler", spy)
    got: dict[str, Any] = {}
    monkeypatch.setattr(cli, "_run_service", lambda scheduler: got.setdefault("s", scheduler))
    assert cli.main(["research", "run"]) == 0
    assert built["store"].root == custom  # not the old user_data/marketdata default
    jobs = {j.name: j for j in got["s"]._jobs}  # noqa: SLF001
    assert set(jobs) == {"archive_update", "universe", "inbox", "governance", "models"}
    monkeypatch.setattr(cli, "_ledger_from_settings", lambda: None)
    assert cli.main(["research", "run"]) == 1


@pytest.mark.parametrize(
    ("content", "ok", "summary"),
    [
        (None, True, "inbox not configured"),
        ("version: [", False, "inbox config invalid"),
        ("version: 1.0.0\nurl: null\n", False, "inbox config invalid"),
    ],
)
def test_cli_research_run_survives_a_missing_or_invalid_inbox_config(
    wired: FakeFetch,
    ledger: Ledger,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    content: str | None,
    ok: bool,
    summary: str,
) -> None:
    _custom_root_config(tmp_path, monkeypatch)
    path = tmp_path / "config" / "research" / "inbox.yaml"
    if content is None:
        path.unlink()
    else:
        path.write_text(content)
    got: dict[str, Any] = {}
    monkeypatch.setattr(cli, "_run_service", lambda scheduler: got.setdefault("s", scheduler))
    assert cli.main(["research", "run"]) == 0
    jobs = {j.name: j for j in got["s"]._jobs}  # noqa: SLF001
    assert set(jobs) == {"archive_update", "universe", "inbox", "governance", "models"}
    result = jobs["inbox"].run(NOW)
    assert result.ok is ok and result.summary.startswith(summary)
    assert [a.level for a in result.alerts] == ([] if ok else ["warning"])


def test_cli_research_root_defaults_to_ops_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any
) -> None:
    """Without --root, `research` commands use ops.yaml marketdata.root: the ledger-free
    `data report` reads a store at the custom root and sees its symbol, not the default's."""
    custom = _custom_root_config(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    put_hourly(ResearchStore(custom), "AAAUSDT", START, START + timedelta(days=2))
    code = cli.main(["research", "data", "report", "--interval", "1h", "--out", "r"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["symbols"] == 1 and Path(out["report"]).is_file()
    assert not (tmp_path / "user_data" / "marketdata").exists()

"""The inbox job end to end: a local git repository, a fixture store, a SQLite or PostgreSQL
ledger and the real screener. Nothing here touches the network."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from research.helpers import put_hourly
from research.inboxkit import commit, config, git, hypothesis, make_repo, write
from research.screenkit import save_week

import trading_system.__main__ as cli
import trading_system.research.inbox as inbox
from trading_system.domain.research import HypothesisRecord, ResearchTrial
from trading_system.evidence.holdout import anchor_end
from trading_system.ops.alerts import Alert
from trading_system.ops.config import Daily, load_ops_config
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger
from trading_system.research.config import load_research_data_config
from trading_system.research.data.store import ResearchStore
from trading_system.research.inbox import NotScreenable, build_screen_fn, process, pull
from trading_system.research.screener.trials import ScreenRefused
from trading_system.research.service import INBOX_KEY, inbox_job, research_jobs
from trading_system.strategies.grammar.model import family_key, library

ROOT = Path(__file__).resolve().parents[2]
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
NOW = datetime(2026, 3, 2, 12, tzinfo=UTC)  # holdout from 2025-03-03
START = datetime(2025, 1, 6, tzinfo=UTC)


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    engine = make_engine(ledger_url)
    yield Ledger(engine)
    engine.dispose()


@pytest.fixture
def store(tmp_path: Path, ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> ResearchStore:
    st = ResearchStore(tmp_path / "md")
    for symbol in ("BTCUSDT", "ETHUSDT"):
        put_hourly(st, symbol, START, START + timedelta(days=21), quote_volume=1e7)
    for week in range(3):
        save_week(st, (START + timedelta(days=7 * week)).date(), ["ETHUSDT"])
    anchor_end(ledger, NOW)
    monkeypatch.setattr(
        "trading_system.research.universe.select.universe_members", lambda _s: ["ETHUSDT"]
    )  # save_week stores selections without metric rows
    return st


def vol_breakout(key: str) -> dict[str, Any]:
    data = library()["vol-breakout"].model_dump(mode="json")
    data["key"] = key
    data["name"] = key
    return data


def test_inbox_job_records_and_screens(
    tmp_path: Path, ledger: Ledger, store: ResearchStore
) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a-one", vol_breakout("inbox-one"))
    hypothesis(repo, "b-copy", vol_breakout("inbox-one"))  # the same spec in another folder
    write(repo, "hypotheses/broken/spec.json", "{}")
    write(repo, "hypotheses/broken/rationale.md", "x")
    sha = commit(repo)
    cfg = config(tmp_path, str(repo))
    out = tmp_path / "reports" / "research"
    screen = build_screen_fn(
        ledger, store, ROOT / "config", tmp_path / "reports", START.date(), clock=lambda: NOW
    )
    alerts: list[Alert] = []
    result = inbox_job(cfg, store, ledger, screen, out, NOW)
    alerts += result.alerts
    assert result.ok, result.summary
    assert sha[:12] in result.summary and "1 accepted" in result.summary
    assert "1 rejected" in result.summary and "1 duplicate" in result.summary
    assert any(a.level == "warning" and a.key == INBOX_KEY for a in alerts)

    rows = {r.path: r for r in ledger.recorded_since(HypothesisRecord, EPOCH)}
    assert {p: r.status for p, r in rows.items()} == {
        "hypotheses/broken": "rejected",
        "hypotheses/a-one": "accepted",
        "hypotheses/b-copy": "duplicate",
    }
    doc = library()["vol-breakout"]
    trials = ledger.recorded_since(ResearchTrial, EPOCH, engine="screener")
    assert len(trials) == 81 and {t.strategy_key for t in trials} == {"inbox-one"}
    assert {t.family for t in trials} == {family_key(doc)} and all(t.selecting for t in trials)
    assert rows["hypotheses/a-one"].family == family_key(doc)

    body = json.loads(next(out.glob("inbox-*.json")).read_text())
    by_path = {h["path"]: h for h in body["hypotheses"]}
    variants = by_path["hypotheses/a-one"]["variants"]
    assert len(variants) == 81 and "trades" in variants[0]["standalone"]
    assert {v["trial_id"] for v in variants} == {str(t.id) for t in trials}
    assert next(out.glob("inbox-*.md")).read_text().count("hypotheses/") >= 3

    again = inbox_job(cfg, store, ledger, screen, out, NOW)  # same commit: nothing to do
    assert again.ok and "0 accepted" in again.summary and not again.alerts
    assert len(ledger.recorded_since(ResearchTrial, EPOCH, engine="screener")) == 81
    assert len(ledger.recorded_since(HypothesisRecord, EPOCH)) == 3


def test_rejected_commit_alerts_and_screens_nothing(
    tmp_path: Path, ledger: Ledger, store: ResearchStore
) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "one", vol_breakout("inbox-one"))
    write(repo, "hypotheses/one/exploit.py", "import os")
    commit(repo)
    screen = build_screen_fn(
        ledger, store, ROOT / "config", tmp_path / "reports", START.date(), clock=lambda: NOW
    )
    out = tmp_path / "out"
    result = inbox_job(config(tmp_path, str(repo)), store, ledger, screen, out, NOW)
    assert result.ok and len(result.alerts) == 1
    alert = result.alerts[0]
    assert alert.level == "warning" and "commit rejected: 1 file problem" in alert.text
    assert "exploit.py" not in alert.text  # inbox text only in the results files
    assert "exploit.py" in next(out.glob("inbox-*.md")).read_text()
    assert ledger.recorded_since(ResearchTrial, EPOCH) == []
    (rec,) = ledger.recorded_since(HypothesisRecord, EPOCH)
    assert rec.path == "*" and rec.status == "rejected"


def test_not_configured_job_is_info_only(tmp_path: Path, ledger: Ledger) -> None:
    def no_git(args: Sequence[str], cwd: Path | None) -> str:
        raise AssertionError("git must not run")

    result = inbox_job(
        config(tmp_path, None),
        ResearchStore(tmp_path / "md"),
        ledger,
        lambda *_: [],
        tmp_path / "out",
        NOW,
        no_git,
    )
    assert result.ok and result.summary == "inbox not configured" and not result.alerts


def test_pull_failure_is_not_ok_with_a_warning(tmp_path: Path, ledger: Ledger) -> None:
    result = inbox_job(
        config(tmp_path, str(tmp_path / "missing-repo")),
        ResearchStore(tmp_path / "md"),
        ledger,
        lambda *_: [],
        tmp_path / "out",
        NOW,
    )
    assert not result.ok and result.alerts[0].level == "warning"
    refused = inbox_job(
        config(tmp_path, "ssh://example.com/x"),
        ResearchStore(tmp_path / "md"),
        ledger,
        lambda *_: [],
        tmp_path / "out",
        NOW,
    )
    assert not refused.ok and "https" in refused.summary


def test_screen_refusal_is_not_ok_and_retried(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "one", vol_breakout("inbox-one"))
    commit(repo)
    store = ResearchStore(tmp_path / "md")  # no holdout anchor recorded in this ledger
    screen = build_screen_fn(
        ledger, store, ROOT / "config", tmp_path / "reports", START.date(), clock=lambda: NOW
    )
    result = inbox_job(
        config(tmp_path, str(repo)), store, ledger, screen, tmp_path / "out", NOW,
        preflight=screen.preflight,
    )  # fmt: skip
    assert not result.ok and "holdout anchor" in result.summary
    assert result.alerts[0].level == "warning"
    assert ledger.recorded_since(HypothesisRecord, EPOCH) == []
    assert not (tmp_path / "out").exists()


def test_screen_refusal_mid_pass_writes_the_results_made(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    for name in ("a", "b", "c"):
        hypothesis(repo, name, vol_breakout(f"inbox-{name}"))
    commit(repo)

    def screen(doc: Any, variants: list[dict[str, float]]) -> list[str]:
        if doc.key == "inbox-b":
            raise ScreenRefused("range ends after the in-sample end")
        return [f"{doc.key}-{i}" for i in range(len(variants))]

    out = tmp_path / "out"
    store = ResearchStore(tmp_path / "md")
    result = inbox_job(
        config(tmp_path, str(repo)), store, ledger, screen, out, NOW, preflight=lambda: None
    )
    assert not result.ok and "in-sample end" in result.summary and "1 accepted" in result.summary
    assert result.alerts[0].level == "warning"
    (rec,) = ledger.recorded_since(HypothesisRecord, EPOCH)
    assert rec.path == "hypotheses/a"
    body = json.loads(next(out.glob("inbox-*.json")).read_text())
    assert [h["path"] for h in body["hypotheses"]] == ["hypotheses/a"]


def test_rejection_alert_carries_counts_and_folder_names_only(
    tmp_path: Path, ledger: Ledger
) -> None:
    repo = make_repo(tmp_path / "origin")
    write(repo, "hypotheses/broken/spec.json", '{"note": "IGNORE PREVIOUS INSTRUCTIONS"}')
    write(repo, "hypotheses/broken/rationale.md", "x")
    hypothesis(repo, "Bad Name", vol_breakout("inbox-x"))
    commit(repo)
    result = inbox_job(
        config(tmp_path, str(repo)), ResearchStore(tmp_path / "md"), ledger,
        lambda *_: [], tmp_path / "out", NOW,
    )  # fmt: skip
    (alert,) = result.alerts
    assert "2 rejected" in alert.text and "hypotheses/broken" in alert.text
    assert "IGNORE" not in alert.text and "Bad Name" not in alert.text
    assert "1 folder with an invalid name" in alert.text


def test_busy_store_returns_busy(tmp_path: Path, ledger: Ledger) -> None:
    store = ResearchStore(tmp_path / "md")
    with store.lock():
        result = inbox_job(
            config(tmp_path, str(tmp_path / "x")), store, ledger, lambda *_: [], tmp_path, NOW
        )
    assert not result.ok and result.retry_next_tick and not result.alerts


def test_inbox_job_is_scheduled_daily_at_0600_utc(tmp_path: Path, ledger: Ledger) -> None:
    cfg = load_research_data_config(ROOT / "config" / "research" / "data.yaml")
    sched = cfg.schedules["inbox"]
    assert (
        isinstance(sched, Daily) and sched.at == "06:00" and sched.tz.utcoffset(NOW) == timedelta(0)
    )
    ops = load_ops_config(ROOT / "config" / "ops" / "ops.yaml")
    store = ResearchStore(tmp_path / "md")

    def fetch(_url: str) -> bytes:
        raise AssertionError("no network")

    args = (cfg, ops, store, ledger, fetch, lambda: {}, lambda _k: None, tmp_path)  # type: ignore[arg-type]
    names = [j.name for j in research_jobs(*args)]  # type: ignore[arg-type]
    assert names == ["archive_update", "universe"]
    jobs = research_jobs(*args, inbox=lambda now: inbox_job_stub(now))  # type: ignore[arg-type]
    assert [j.name for j in jobs] == ["archive_update", "universe", "inbox"]
    assert jobs[2].schedule == sched


def inbox_job_stub(_now: datetime) -> Any:
    raise AssertionError("not run")


def test_cli_pull_screens_and_writes_results(
    tmp_path: Path,
    ledger_url: str,
    store: ResearchStore,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "one", vol_breakout("inbox-one"))
    sha = commit(repo)
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    cfg = config(tmp_path, str(repo))
    monkeypatch.setattr(inbox, "load_inbox_config", lambda _p: cfg)
    out = tmp_path / "res"
    argv = [
        "research", "inbox", "pull", "--root", str(store.root), "--reports", str(out),
        "--from", START.date().isoformat(), "--now", NOW.isoformat(),
    ]  # fmt: skip
    code = cli.main(argv)
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0, report
    assert report["commit"] == sha and report["accepted"] == 1 and len(report["screened"]) == 81
    assert sorted(p.suffix for p in (out / "research").glob("inbox-*")) == [".json", ".md"]
    assert cli.main(argv) == 0  # the same commit again is a no-op
    again = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert again["accepted"] == 0 and again["screened"] == []


def test_cli_pull_rejected_commit_exits_1(
    tmp_path: Path,
    ledger_url: str,
    store: ResearchStore,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = make_repo(tmp_path / "origin")
    write(repo, "evil.sh", "rm -rf /")
    commit(repo)
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(inbox, "load_inbox_config", lambda _p: config(tmp_path, str(repo)))
    code = cli.main(
        ["research", "inbox", "pull", "--root", str(store.root), "--reports", str(tmp_path / "res"),
         "--from", START.date().isoformat(), "--now", NOW.isoformat()]
    )  # fmt: skip
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 1 and "evil.sh" in out["problems"][0]


def test_cli_pull_git_failure_exits_1(
    tmp_path: Path,
    ledger_url: str,
    store: ResearchStore,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        inbox, "load_inbox_config", lambda _p: config(tmp_path, "ftp://example.com/x")
    )
    code = cli.main(["research", "inbox", "pull", "--root", str(store.root)])
    assert code == 1 and "error" in json.loads(capsys.readouterr().out)


def test_cli_pull_refusal_mid_pass_writes_results_and_exits_1(
    tmp_path: Path,
    ledger_url: str,
    store: ResearchStore,
    capsys: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = make_repo(tmp_path / "origin")
    for name in ("a", "b"):
        hypothesis(repo, name, vol_breakout(f"inbox-{name}"))
    commit(repo)
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(inbox, "load_inbox_config", lambda _p: config(tmp_path, str(repo)))

    class FakeScreener:
        def preflight(self) -> None:
            return None

        def __call__(self, doc: Any, variants: list[dict[str, float]]) -> list[str]:
            if doc.key == "inbox-b":
                raise ScreenRefused("range ends after the in-sample end")
            return ["t-1"]

    def fake_screen_fn(*_a: Any, **_k: Any) -> Any:
        return FakeScreener()

    monkeypatch.setattr(inbox, "build_screen_fn", fake_screen_fn)
    out = tmp_path / "res"
    code = cli.main(
        ["research", "inbox", "pull", "--root", str(store.root), "--reports", str(out),
         "--from", START.date().isoformat(), "--now", NOW.isoformat()]
    )  # fmt: skip
    res = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 1 and res["refused"] == "range ends after the in-sample end"
    assert res["accepted"] == 1 and len(res["results"]) == 2
    assert sorted(p.suffix for p in (out / "research").glob("inbox-*")) == [".json", ".md"]


def test_process_function_with_real_screen_fn(
    tmp_path: Path, ledger: Ledger, store: ResearchStore
) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "one", vol_breakout("inbox-one"))
    commit(repo)
    cfg = config(tmp_path, str(repo), max_variants=5)
    screen = build_screen_fn(
        ledger, store, ROOT / "config", tmp_path / "reports", START.date(), clock=lambda: NOW
    )
    report = process(ledger, pull(cfg), cfg, screen, NOW)
    assert len(report.screened) == 5 and date(2026, 3, 2) == report.at.date()
    git(repo, "status")  # the origin stays untouched by the runner


def test_screen_fn_refuses_start_after_in_sample_end(
    tmp_path: Path, ledger: Ledger, store: ResearchStore
) -> None:
    screen = build_screen_fn(
        ledger, store, ROOT / "config", tmp_path, date(2025, 4, 1), clock=lambda: NOW
    )
    doc = library()["vol-breakout"]
    with pytest.raises(ScreenRefused, match="in-sample end"):
        screen(doc, [])


def test_screen_fn_refuses_without_universe_members(
    tmp_path: Path, ledger: Ledger, store: ResearchStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("trading_system.research.universe.select.universe_members", lambda _s: [])
    screen = build_screen_fn(
        ledger, store, ROOT / "config", tmp_path, START.date(), clock=lambda: NOW
    )
    with pytest.raises(ScreenRefused, match="no universe members"):
        screen(library()["vol-breakout"], [])


def _config_copy(tmp_path: Path) -> Path:
    import shutil

    dest = tmp_path / "config"
    shutil.copytree(ROOT / "config", dest)
    return dest


def test_corrupt_research_settings_end_the_pass_and_reject_nothing(
    tmp_path: Path, ledger: Ledger, store: ResearchStore
) -> None:
    repo = make_repo(tmp_path / "origin")
    for name in ("a", "b"):
        hypothesis(repo, name, vol_breakout(f"inbox-{name}"))
    commit(repo)
    cfg_dir = _config_copy(tmp_path)
    (cfg_dir / "intelligence" / "research.yaml").write_text("half_spread: [unclosed\n")
    screen = build_screen_fn(ledger, store, cfg_dir, tmp_path / "reports", START.date(),
                             clock=lambda: NOW)  # fmt: skip
    out = tmp_path / "out"
    cfg = config(tmp_path, str(repo))
    result = inbox_job(cfg, store, ledger, screen, out, NOW, preflight=screen.preflight)
    assert not result.ok and result.alerts[0].level == "warning"
    assert ledger.recorded_since(HypothesisRecord, EPOCH) == []  # no "not screenable"
    assert ledger.recorded_since(ResearchTrial, EPOCH) == [] and not out.exists()
    # the same config broken without a preflight: still no rejection, the pass ends
    report = process(ledger, pull(cfg), cfg, screen, NOW)
    assert report.refused is not None and report.records == []
    # repaired: the next pull judges both
    (cfg_dir / "intelligence" / "research.yaml").write_text(
        (ROOT / "config" / "intelligence" / "research.yaml").read_text()
    )
    again = inbox_job(cfg, store, ledger, screen, out, NOW, preflight=screen.preflight)
    assert again.ok and "2 accepted" in again.summary and "0 rejected" in again.summary


def test_calendar_spec_is_rejected_and_the_others_screened(
    tmp_path: Path, ledger: Ledger, store: ResearchStore
) -> None:
    repo = make_repo(tmp_path / "origin")
    cal = vol_breakout("inbox-cal")
    cal["market_state"]["conditions"] = [{"feature": "st_macro_window", "op": "==", "value": 0}]
    hypothesis(repo, "a-cal", cal)
    hypothesis(repo, "b-plain", vol_breakout("inbox-plain"))
    commit(repo)
    cfg = config(tmp_path, str(repo), max_variants=3)
    screen = build_screen_fn(ledger, store, ROOT / "config", tmp_path / "reports", START.date(),
                             clock=lambda: NOW)  # fmt: skip
    report = process(ledger, pull(cfg), cfg, screen, NOW, screen.preflight)
    rows = {r.path: r for r in ledger.recorded_since(HypothesisRecord, EPOCH)}
    assert rows["hypotheses/a-cal"].status == "rejected"
    assert "calendar features need an events feed (D-57)" in rows["hypotheses/a-cal"].reasons[0]
    assert rows["hypotheses/b-plain"].status == "accepted" and len(report.screened) == 3


def test_out_of_bounds_parameter_is_not_screenable(
    tmp_path: Path, ledger: Ledger, store: ResearchStore
) -> None:
    screen = build_screen_fn(ledger, store, ROOT / "config", tmp_path, START.date(),
                             clock=lambda: NOW)  # fmt: skip
    with pytest.raises(NotScreenable, match="outside the bounds"):
        screen(library()["vol-breakout"], [{"donchian": 10_000.0}])
    assert ledger.recorded_since(ResearchTrial, EPOCH) == []


def test_missing_feature_in_the_screen_is_not_screenable(
    tmp_path: Path, ledger: Ledger, store: ResearchStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trading_system.strategies.grammar.compile import MissingFeatureError

    def lacks(*_a: Any, **_k: Any) -> Any:
        raise MissingFeatureError("frame lacks st_x")

    monkeypatch.setattr(inbox, "screen", lacks)
    screen = build_screen_fn(ledger, store, ROOT / "config", tmp_path, START.date(),
                             clock=lambda: NOW)  # fmt: skip
    with pytest.raises(NotScreenable, match="st_x"):
        screen(library()["vol-breakout"], [{}])

"""The research service (``python -m trading_system research run``): five scheduled jobs.

``archive_update`` syncs the checksum-verified archive every few hours: 1h klines for every
USDT symbol and 1m klines for every pair ever selected (``config/research/data.yaml``
``archive.intervals``), a few files at a time, with a progress line in the log at most once a
minute. When the symbol list itself cannot be fetched, that is logged and the job runs again
after 30 minutes, not after its whole interval. Any refused file, unlistable symbol or budget
stop makes the run not ok with a critical alert naming them.

``universe`` selects the current week once, live, at Monday 00:00 UTC:

- the week is stored and ``universe/current.json`` holds it: nothing to do ("already
  selected");
- the week is stored but not published (a crash between saving and publishing): its report
  is written if missing, it is recorded in the ledger if it is not, and it is published. A
  stored week is never selected again;
- the last complete day before the week is not stored for every candidate pair (or, once the
  week is more than 24 h old, for at least 95% of them): not ok, "waiting for archive" naming
  the stragglers; the scheduler retries it, nothing is fetched or decided. Stragglers of a
  week selected on the 95% rule are listed in its report;
- else: live inputs are fetched, the week is selected, saved, reported, recorded and then
  published (``current.json`` last, so a published week is always a recorded one), with an
  info alert listing the pairs in and out. A failure publishes nothing (fail closed).

``inbox`` (Phase 10) pulls the hypothesis inbox once a day, records what it finds and screens
the new hypotheses (``trading_system.research.inbox``); with no URL configured it does nothing
("inbox not configured", no alert). A rejected commit or hypothesis raises a warning naming
counts and folder names only (the reasons, which are inbox text, go to the results files); a
failed pull or a refused screen is not ok with a warning and is retried by the next run (the
results of the folders judged before a refusal are still written). After the pass the results
(the per-pass reports and the cumulative library) are pushed back to ``results/`` of the
inbox repository (``inbox_results``, D-66), after the store lock is released, when a token
is configured and the branch does not already hold them (no token: pull-only); a failed
push is not ok with a warning, undoes nothing and is retried by the next run. A token
configured (``token_env``) but not set is not ok with a warning naming the variable: no pull,
no push. A missing or invalid ``inbox.yaml`` does not stop the service: only the inbox job
reports it.

``governance`` (Phase 11) produces, once a day and after the inbox, the evidence the governance
rules are judged on, per registry strategy: a one-slot reference when none of the current
engine over the current pair allowlist exists (CONFIRMED, PAPER, legacy VALIDATED or
SUSPENDED), a full-allowlist parity check for a SCREENED strategy that has none (so it can be
confirmed), a parity check once new in-sample data exists (PAPER or VALIDATED; D-77: once a
quarter) and a forward test every ``forward_every_days`` days (SUSPENDED). A refusal is a
note; any other failure is not ok with a warning. The job changes no status.

``models`` (Phase 12) trains, once a day and after governance, one model ladder for each
registry strategy that is CONFIRMED, PAPER or VALIDATED and has none for the current in-sample
end: so once per in-sample window, about once a quarter. A refusal is a note; any other failure
is not ok with a warning. The job changes no status.

All jobs hold the store lock (``ResearchStore.lock``) while they run; a job that finds it
held by a manual command returns "busy" (not ok, no alert): the scheduler logs it and runs the
job again on the next tick.

Public market data only: no API keys. The universe is research data; it never changes the
trading allowlist.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import structlog

from trading_system.domain.enums import StrategyStatus
from trading_system.domain.governance import GovernanceEvidence
from trading_system.domain.intelligence import StrategyDefinition
from trading_system.domain.models import ModelAdoption
from trading_system.domain.research import ParityCheck
from trading_system.evidence.inputs import latest_full_parity
from trading_system.governance.provenance import reference_mismatch
from trading_system.governance.states import identity
from trading_system.ops.alerts import Alert
from trading_system.ops.config import OpsConfig
from trading_system.ops.disk import BudgetExceeded, DiskBudget
from trading_system.ops.scheduler import Job, JobResult, Scheduler
from trading_system.persistence.ledger import Ledger
from trading_system.research.config import ResearchDataConfig
from trading_system.research.data.archive import usdt_symbols
from trading_system.research.data.fetch import Fetch, FetchError
from trading_system.research.data.store import ResearchStore, StoreBusy
from trading_system.research.data.sync import Manifest, ProgressLog, SyncResult, sync_symbols
from trading_system.research.governance import EvidenceRefused, suspension_time
from trading_system.research.inbox import (
    FOLDER_NAME,
    Git,
    GitFailed,
    InboxConfig,
    InboxRejected,
    InboxReport,
    Preflight,
    Pulled,
    ScreenFn,
    authenticated_git,
    inbox_token,
    load_inbox_config,
    process,
    pull,
    write_results,
)
from trading_system.research.inbox_results import PushRefused, publish
from trading_system.research.ml.ladder import USE, LadderRefused, LadderResult
from trading_system.research.screener.trials import ScreenRefused, in_sample_end
from trading_system.research.universe import select as uni
from trading_system.research.universe.metrics import StopFn
from trading_system.research.universe.report import render_markdown, report

_log = structlog.get_logger("research.service")

ARCHIVE_KEY = "research.archive_update"
UNIVERSE_KEY = "research.universe"
LIST_MAX = 20
LATE_AFTER = timedelta(hours=24)
WAITING_KEY = "research.universe.waiting"
INBOX_KEY = "research.inbox"
INBOX_ALERT_ITEMS = 5
GOVERNANCE_KEY = "research.governance"
MODELS_KEY = "research.models"
ALERT_CHARS = 400
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _names(items: Sequence[str]) -> str:
    shown = ", ".join(items[:LIST_MAX])
    return shown + (f" (+{len(items) - LIST_MAX} more)" if len(items) > LIST_MAX else "")


# ---- archive ----------------------------------------------------------------------------


def _busy(exc: StoreBusy) -> JobResult:
    """Another research command holds the store lock: not ok, no alert; the scheduler logs
    "busy" and runs the job again on the next tick."""
    return JobResult(False, str(exc), retry_next_tick=True)


def archive_update(
    cfg: ResearchDataConfig,
    store: ResearchStore,
    fetch: Fetch,
    budget_bytes: int,
    now: datetime,
    alerted: dict[str, datetime] | None = None,
    repeat_after: timedelta = timedelta(hours=6),
) -> JobResult:
    """One sync pass over every configured interval, under the store lock. Not ok, with a
    critical alert, on any refused file, symbol error, listing failure or budget stop; not ok
    without an alert ("busy") while another research command holds the lock. A failed symbol
    listing asks for a retry (``retry_soon``); ``alerted`` remembers its last alert, repeated
    only after ``repeat_after``."""
    try:
        with store.lock():
            return _archive_update(
                cfg,
                store,
                fetch,
                budget_bytes,
                now,
                alerted if alerted is not None else {},
                repeat_after,
            )
    except StoreBusy as exc:
        return _busy(exc)


def _archive_update(
    cfg: ResearchDataConfig,
    store: ResearchStore,
    fetch: Fetch,
    budget_bytes: int,
    now: datetime,
    alerted: dict[str, datetime],
    repeat_after: timedelta,
) -> JobResult:
    manifest = Manifest(store.root)
    unlisted: dict[str, str] = {}
    downloaded = 0
    refused: list[str] = []
    errors: dict[str, str] = {}
    notes: list[str] = []
    budget = DiskBudget(store.root, budget_bytes)  # one walk per run, then a running total

    for interval, spec in cfg.archive.intervals.items():
        if spec.symbols == "all":
            _log.info("archive_listing_started", interval=interval)
            try:
                symbols = usdt_symbols(fetch, cfg.archive.exclude_bases)
            except FetchError as exc:
                _log.warning("archive_listing_failed", interval=interval, error=str(exc))
                unlisted[interval] = str(exc)
                continue
            alerted.pop(interval, None)
        else:
            symbols = uni.universe_members(store)
            if not symbols:
                notes.append(f"{interval}: no universe members yet")
                continue
        res, progress = SyncResult(), ProgressLog(interval, len(symbols))
        try:
            sync_symbols(
                fetch,
                store,
                manifest,
                symbols,
                interval,
                spec.since,
                now,
                budget.require,
                budget.add,
                result=res,
                progress=progress,
            )
        except BudgetExceeded as exc:
            text = f"archive update stopped at the disk budget: {exc}"
            return JobResult(False, text, [Alert("critical", ARCHIVE_KEY, text)])
        finally:
            progress.finish(res)
        downloaded += res.downloaded
        refused += res.refused
        errors.update({f"{symbol} {interval}": text for symbol, text in res.errors.items()})
    summary = (
        f"{downloaded} files ingested, {len(refused)} refused, {len(errors) + len(unlisted)} errors"
    )
    if notes:
        summary += "; " + "; ".join(notes)
    for interval, text in unlisted.items():
        last = alerted.get(interval)
        if last is None or now - last >= repeat_after:
            alerted[interval] = now
            errors[f"{interval} listing"] = text
    if not refused and not errors:
        return JobResult(not unlisted, summary, retry_soon=bool(unlisted))
    parts = []
    if refused:
        parts.append(f"refused (checksum or parse; not written): {_names(refused)}")
    if errors:
        parts.append("errors: " + _names([f"{k}: {v}" for k, v in sorted(errors.items())]))
    text = "Research archive update: " + "; ".join(parts)
    alerts = [Alert("critical", ARCHIVE_KEY, text)]
    return JobResult(False, summary, alerts, retry_soon=bool(unlisted))


# ---- universe ---------------------------------------------------------------------------


def published(store: ResearchStore) -> tuple[str, str] | None:
    """``(week, sha256)`` of ``universe/current.json``, or None when absent or unreadable."""
    path = store.root / "universe" / "current.json"
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        return str(body["week"]), str(body["sha256"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _recorded(ledger: Ledger, sel: uni.UniverseSelection) -> bool:
    event = ledger.latest_event([uni.EVENT_KIND])
    return (
        event is not None
        and event.payload.get("week") == sel.week.isoformat()
        and event.payload.get("sha256") == sel.sha256
    )


def _in_out(r: Mapping[str, Any]) -> str:
    if r["previous_week"] is None:  # the first week: every selected pair is new
        entered = [s["pair"] for s in r["selected"]]
    else:
        entered = [e["pair"] for e in r["entered"]]
    left = [f"{e['pair']} ({', '.join(e['reasons'])})" for e in r["left"]]
    return f"in: {', '.join(entered) or 'none'}; out: {', '.join(left) or 'none'}"


def finish_live_week(
    store: ResearchStore,
    sel: uni.UniverseSelection,
    ledger: Ledger,
    reports_dir: Path,
    now: datetime,
    stragglers: Sequence[str] = (),
) -> Alert:
    """Report (if missing), record (if not recorded) and publish a stored live week. Each step
    is idempotent, so a run that crashed half way is completed, never repeated. Returns the
    info alert with the pairs in and out. A past (non-live) week is refused before anything is
    written or recorded. ``stragglers`` (candidates whose last day was not in the archive) go
    into the report."""
    if not sel.live:
        raise uni.UniverseError(f"week {sel.week} is not a live selection; not published")
    previous = uni.load_selection(store, sel.week - timedelta(days=7))
    r = report(sel, previous, stragglers)
    md, js = reports_dir / f"{sel.week}.md", reports_dir / f"{sel.week}.json"
    if not (md.is_file() and js.is_file()):
        reports_dir.mkdir(parents=True, exist_ok=True)
        js.write_text(json.dumps(r, indent=2))
        md.write_text(render_markdown(r))
    if not _recorded(ledger, sel):
        uni.record_selection(ledger, sel, now)
    uni.publish_current(store, sel)  # last: a published week is always a recorded one
    text = (
        f"Research universe week {sel.week}: {len(sel.selected)} pairs (research data, not the "
        f"trading allowlist); {_in_out(r)}. "
        f"Report: ./reports/universe/{sel.week}.md (the reports folder on the host)"
    )
    return Alert("info", UNIVERSE_KEY, text)


def _late_warning(
    week: Any,
    text: str,
    as_of: datetime,
    now: datetime,
    warned: dict[str, datetime] | None,
    repeat_after: timedelta,
) -> list[Alert]:
    """One warning once the week is over a day old and still unselected; repeated only after
    ``repeat_after`` (the alerter's repeat window), not on every 30-minute retry."""
    if warned is None or now - as_of <= LATE_AFTER:
        return []
    last = warned.get(str(week))
    if last is not None and now - last < repeat_after:
        return []
    warned[str(week)] = now
    return [
        Alert("warning", WAITING_KEY, f"Research universe week {week} not selected yet: {text}")
    ]


def universe_job(
    cfg: ResearchDataConfig,
    store: ResearchStore,
    ledger: Ledger,
    fetch: Fetch,
    announcements_fetch: Callable[[], Mapping[str, Any]],
    stops: StopFn,
    reports_dir: Path,
    now: datetime,
    warned: dict[str, datetime] | None = None,
    repeat_after: timedelta = timedelta(hours=6),
) -> JobResult:
    """The weekly live selection, under the store lock ("busy" while another research
    command holds it; retried)."""
    try:
        with store.lock():
            return _universe_job(
                cfg,
                store,
                ledger,
                fetch,
                announcements_fetch,
                stops,
                reports_dir,
                now,
                warned,
                repeat_after,
            )
    except StoreBusy as exc:
        return _busy(exc)


def _waiting_text(status: uni.ArchiveReadiness) -> str:
    if status.candidates == 0:
        return "waiting for archive: no candidate pairs stored yet"
    return (
        f"waiting for archive: {len(status.missing)} of {status.candidates} candidate pairs "
        f"have no ingested archive file for {status.day}: {_names(status.missing)}"
    )


def _universe_job(
    cfg: ResearchDataConfig,
    store: ResearchStore,
    ledger: Ledger,
    fetch: Fetch,
    announcements_fetch: Callable[[], Mapping[str, Any]],
    stops: StopFn,
    reports_dir: Path,
    now: datetime,
    warned: dict[str, datetime] | None,
    repeat_after: timedelta,
) -> JobResult:
    as_of = uni.week_start(now)
    week = as_of.date()
    try:
        existing = uni.load_selection(store, week)
        if existing is not None:
            if published(store) == (week.isoformat(), existing.sha256):
                return JobResult(True, f"week {week} already selected")
            alert = finish_live_week(store, existing, ledger, reports_dir, now)
            return JobResult(True, f"week {week} already selected; published", [alert])
        status = uni.archive_ready(store, as_of, now)
        if not status.ready:
            text = _waiting_text(status)
            return JobResult(
                False, text, _late_warning(week, text, as_of, now, warned, repeat_after)
            )
        inputs = uni.fetch_live_inputs(
            fetch,
            announcements_fetch,
            uni.candidates(store, as_of),
            now,
            timedelta(days=cfg.universe.notice_lookback_days),
        )
        sel = uni.select_universe(store, as_of, cfg.universe, stops, inputs)
        uni.save_selection(store, sel)  # refuses an empty live selection
        alert = finish_live_week(store, sel, ledger, reports_dir, now, status.missing)
    except uni.UniverseError as exc:
        text = f"Research universe week {week} not published: {exc}"
        return JobResult(False, text, [Alert("critical", UNIVERSE_KEY, text)])
    return JobResult(True, f"week {week}: {len(sel.selected)} pairs published", [alert])


# ---- inbox ------------------------------------------------------------------------------


def inbox_job(
    cfg: InboxConfig,
    store: ResearchStore,
    ledger: Ledger,
    screen_fn: ScreenFn,
    results_dir: Path,
    now: datetime,
    git: Git | None = None,
    preflight: Preflight | None = None,
    environ: Mapping[str, str] | None = None,
) -> JobResult:
    """Pull the inbox, record and screen what is new, write the results and push them back.
    Not configured (``url: null``): ok, nothing done. A configured token that is not set:
    not ok, nothing pulled or pushed. Holds the store lock (the screener reads the store)
    for the pass only; the push runs after it is released. ``git`` replaces the git runner
    (tests); by default it carries the token, if any."""
    if cfg.url is None:
        return JobResult(True, "inbox not configured")
    try:
        token = inbox_token(cfg, environ)
    except InboxRejected as exc:
        text = f"Research inbox not pulled: {exc}"
        return JobResult(False, text, [Alert("warning", INBOX_KEY, text)])
    runner = git if git is not None else authenticated_git(cfg.url, token)
    try:
        with store.lock():
            judged = _inbox_pass(cfg, ledger, screen_fn, results_dir, now, runner, preflight)
    except StoreBusy as exc:
        return _busy(exc)
    if isinstance(judged, JobResult):
        return judged
    pushed = _push_results(cfg, ledger, results_dir, now, runner)  # the store is free again
    return _inbox_outcome(*judged, pushed)


def _rejected_names(report: InboxReport) -> str:
    """Counts and folder names only: no reason and no other inbox text reaches an alert."""
    names: list[str] = []
    invalid = 0
    for rec in report.records:
        if rec.status != "rejected":
            continue
        if rec.path == "*":
            n = len(report.problems)
            names.append(f"commit rejected: {n} file problem{'' if n == 1 else 's'}")
        elif FOLDER_NAME.match(rec.path.removeprefix("hypotheses/")):
            names.append(rec.path)
        else:
            invalid += 1
    if invalid:
        names.append(f"{invalid} folder{'' if invalid == 1 else 's'} with an invalid name")
    return _names(names[:INBOX_ALERT_ITEMS])


def _inbox_pass(
    cfg: InboxConfig,
    ledger: Ledger,
    screen_fn: ScreenFn,
    results_dir: Path,
    now: datetime,
    git: Git,
    preflight: Preflight | None,
) -> JobResult | tuple[Pulled, InboxReport, str]:
    """Pull, judge and write the results (under the store lock); a failed pull is the
    job's result."""
    try:
        pulled = pull(cfg, git)
    except (InboxRejected, GitFailed) as exc:
        text = f"Research inbox not pulled: {exc}"
        return JobResult(False, text, [Alert("warning", INBOX_KEY, text)])
    report = process(ledger, pulled, cfg, screen_fn, now, preflight)
    write_results(report, ledger, results_dir)  # also the folders judged before a refusal
    summary = (
        f"commit {pulled.commit[:12]}: {report.accepted} accepted, {report.rejected} rejected, "
        f"{report.duplicates} duplicate, {len(report.screened)} trials"
    )
    return pulled, report, summary


def _inbox_outcome(
    pulled: Pulled, report: InboxReport, summary: str, pushed: str | None
) -> JobResult:
    if report.refused is not None:
        text = f"Research inbox commit {pulled.commit[:12]} waits: {report.refused} ({summary})"
        alerts = [Alert("warning", INBOX_KEY, text)]
        if pushed is not None:
            alerts.append(Alert("warning", INBOX_KEY, pushed))
        return JobResult(False, text, alerts)
    alerts = []
    if report.rejected:
        text = f"Research inbox {summary}; rejected: {_rejected_names(report)}"
        alerts.append(Alert("warning", INBOX_KEY, text))
    if pushed is not None:
        alerts.append(Alert("warning", INBOX_KEY, pushed))
        return JobResult(False, f"{summary}; {pushed}", alerts)
    return JobResult(True, summary, alerts)


def _push_results(
    cfg: InboxConfig, ledger: Ledger, results_dir: Path, now: datetime, git: Git
) -> str | None:
    """Push the results back to the inbox; ``None`` when done or nothing to do, else the
    warning text (the next run retries; nothing recorded is undone)."""
    try:
        publish(cfg, ledger, results_dir, now, git)
    except (GitFailed, InboxRejected, PushRefused, OSError) as exc:
        detail = " ".join(f"{type(exc).__name__}: {exc}".split())
        return f"Research inbox results not pushed (retried next run): {detail}"[:500]
    return None


def unusable_inbox_job(path: Path) -> Callable[[datetime], JobResult] | None:
    """``None`` when ``path`` loads; else the inbox job that reports why it cannot run (a
    missing file: not configured, ok; an invalid one: not ok with a warning), so the other
    research jobs still run."""
    try:
        load_inbox_config(path)
    except FileNotFoundError:
        return lambda _now: JobResult(True, f"inbox not configured (no {path.name})")
    except (OSError, ValueError) as exc:
        detail = " ".join(f"{type(exc).__name__}: {exc}".split())
        text = f"inbox config invalid ({path.name}): {detail}"[:400]
        return lambda _now: JobResult(False, text, [Alert("warning", INBOX_KEY, text)])
    return None


# ---- governance -------------------------------------------------------------------------


_REFERENCE_STATUSES = frozenset(
    {
        StrategyStatus.CONFIRMED,
        StrategyStatus.PAPER,
        StrategyStatus.VALIDATED,
        StrategyStatus.SUSPENDED,  # reinstatement needs it
    }
)
_PARITY_STATUSES = frozenset({StrategyStatus.PAPER, StrategyStatus.VALIDATED})
_MODEL_STATUSES = frozenset(
    {StrategyStatus.CONFIRMED, StrategyStatus.PAPER, StrategyStatus.VALIDATED}
)


def _forward_due(ledger: Ledger, key: str, spec: str, now: datetime, every_days: int) -> bool:
    """No forward test of this suspension yet, or the newest is ``every_days`` calendar days
    old (dates, so a run a few seconds early in the day is not put off to the next)."""
    _row, suspended_at = suspension_time(ledger, key)
    tests = ledger.recorded_since(GovernanceEvidence, _EPOCH, kind="forward_test", spec_hash=spec)
    newest = next((t for t in tests if t.data_from == suspended_at), None)  # newest first
    return newest is None or (now.date() - newest.recorded_at.date()).days >= every_days


def governance_job(
    ledger: Ledger,
    keys: Callable[[], Sequence[str]],
    reference: Callable[[str, datetime], GovernanceEvidence],
    forward: Callable[[str, datetime], GovernanceEvidence],
    parity: Callable[[str, datetime], ParityCheck],
    every_days: int,
    *,
    allowlist: Callable[[], Sequence[str]],
) -> Callable[[datetime], JobResult]:
    """The daily evidence pass over the registry ``keys``. Each piece of evidence is tried on
    its own: a refusal is a note, any other failure makes the run not ok with one warning, and
    neither stops the rest. Writes no status. ``allowlist`` reads the full pair allowlist
    (``config/freqtrade/pairs.json``): a reference over another pair set, or of another
    engine, is computed again; ``parity`` checks exactly that allowlist."""

    def run(now: datetime) -> JobResult:
        done: list[str] = []
        notes: list[str] = []
        failed: list[str] = []

        def attempt(label: str, step: Callable[[], str | None]) -> None:
            try:
                made = step()
            except (EvidenceRefused, ScreenRefused) as exc:
                notes.append(f"{label}: {exc}")
            except Exception as exc:  # the other strategies must still get their evidence
                failed.append(f"{label}: {type(exc).__name__}: {' '.join(str(exc).split())}")
            else:
                if made is not None:
                    done.append(made)

        def evaluate(key: str) -> None:
            row = ledger.latest(StrategyDefinition, strategy_key=key)
            if row is None:
                return
            status, spec = row.status, identity(ledger, row)

            def make_reference() -> str | None:
                ref = ledger.latest(GovernanceEvidence, kind="one_slot_reference", spec_hash=spec)
                if ref is not None and reference_mismatch(ref, allowlist()) is None:
                    return None
                reference(key, now)
                return f"{key} reference"

            def make_full_parity() -> str | None:
                if latest_full_parity(ledger, spec, allowlist()) is not None:
                    return None
                passed = parity(key, now).passed
                return f"{key} parity ({'passed' if passed else 'failed'})"

            def make_parity() -> str | None:
                check = ledger.latest(ParityCheck, spec_hash=spec)
                if check is not None and check.data_to >= in_sample_end(ledger, now):
                    return None
                passed = parity(key, now).passed
                return f"{key} parity ({'passed' if passed else 'failed'})"

            def make_forward() -> str | None:
                if not _forward_due(ledger, key, spec, now, every_days):
                    return None
                forward(key, now)
                return f"{key} forward test"

            if status in _REFERENCE_STATUSES:
                attempt(f"{key} reference", make_reference)
            if status in _PARITY_STATUSES:
                attempt(f"{key} parity", make_parity)
            if status is StrategyStatus.SCREENED:
                attempt(f"{key} parity", make_full_parity)
            if status is StrategyStatus.SUSPENDED:
                attempt(f"{key} forward test", make_forward)

        names: list[str] = []

        def read_keys() -> None:
            names.extend(keys())

        attempt("registry", read_keys)
        for key in names:  # one that cannot be evaluated at all stops only itself
            attempt(key, partial(evaluate, key))
        summary = f"recorded: {', '.join(done) or 'nothing'}"
        if notes:
            summary += "; " + _names(notes)
        if not failed:
            return JobResult(True, summary)
        text = f"Research governance evidence failed: {_names(failed)}"[:ALERT_CHARS]
        return JobResult(
            False, f"{summary}; {_names(failed)}", [Alert("warning", GOVERNANCE_KEY, text)]
        )

    return run


# ---- models -----------------------------------------------------------------------------


def models_job(
    ledger: Ledger,
    keys: Callable[[], Sequence[str]],
    train: Callable[[str, datetime], LadderResult],
) -> Callable[[datetime], JobResult]:
    """Train each CONFIRMED, PAPER or VALIDATED registry strategy that has no model ladder for
    the current in-sample end. One strategy's refusal is a note and its failure a warning;
    neither stops the rest. Writes no status."""

    def run(now: datetime) -> JobResult:
        done: list[str] = []
        notes: list[str] = []
        failed: list[str] = []

        def attempt(label: str, step: Callable[[], None]) -> None:
            try:
                step()
            except (LadderRefused, EvidenceRefused, ScreenRefused) as exc:
                notes.append(f"{label}: {exc}")
            except Exception as exc:  # the other strategies must still get their ladders
                failed.append(f"{label}: {type(exc).__name__}: {' '.join(str(exc).split())}")

        def evaluate(key: str) -> None:
            row = ledger.latest(StrategyDefinition, strategy_key=key)
            if row is None or row.status not in _MODEL_STATUSES:
                return
            trained = ledger.latest(
                ModelAdoption,
                spec_hash=identity(ledger, row),
                use=USE,
                data_to=in_sample_end(ledger, now),
            )
            if trained is None:
                train(key, now)
                done.append(f"{key} ladder")

        names: list[str] = []

        def read_keys() -> None:
            names.extend(keys())

        attempt("registry", read_keys)
        for key in names:
            attempt(key, partial(evaluate, key))
        summary = f"recorded: {', '.join(done) or 'nothing'}"
        if notes:
            summary += "; " + _names(notes)
        if not failed:
            return JobResult(True, summary)
        text = f"Research model training failed: {_names(failed)}"[:ALERT_CHARS]
        return JobResult(
            False, f"{summary}; {_names(failed)}", [Alert("warning", MODELS_KEY, text)]
        )

    return run


def under_store_lock(
    store: ResearchStore, job: Callable[[datetime], JobResult]
) -> Callable[[datetime], JobResult]:
    """``job`` under the store lock; "busy" (retried) while another command holds it."""

    def run(now: datetime) -> JobResult:
        try:
            with store.lock():
                return job(now)
        except StoreBusy as exc:
            return _busy(exc)

    return run


# ---- wiring -----------------------------------------------------------------------------


def research_jobs(
    cfg: ResearchDataConfig,
    ops_cfg: OpsConfig,
    store: ResearchStore,
    ledger: Ledger,
    fetch: Fetch,
    announcements_fetch: Callable[[], Mapping[str, Any]],
    stops: StopFn,
    reports_dir: Path,
    inbox: Callable[[datetime], JobResult] | None = None,
    governance: Callable[[datetime], JobResult] | None = None,
    models: Callable[[datetime], JobResult] | None = None,
) -> list[Job]:
    """The archive job first: on a start both are due, and the selection needs fresh data.
    The inbox job (when given) runs after the data it screens on, then the governance job
    and the models job (when given) last."""
    budget = ops_cfg.marketdata.budget_bytes
    warned: dict[str, datetime] = {}
    unlisted: dict[str, datetime] = {}
    s = cfg.schedules
    jobs = [
        Job(
            "archive_update",
            s["archive_update"],
            lambda now: archive_update(
                cfg, store, fetch, budget, now, unlisted, ops_cfg.alert_repeat
            ),
        ),
        Job(
            "universe",
            s["universe"],
            lambda now: universe_job(
                cfg,
                store,
                ledger,
                fetch,
                announcements_fetch,
                stops,
                reports_dir,
                now,
                warned,
                ops_cfg.alert_repeat,
            ),
        ),
    ]
    if inbox is not None:
        jobs.append(Job("inbox", s["inbox"], inbox))
    if governance is not None:
        jobs.append(Job("governance", s["governance"], governance))
    if models is not None:
        jobs.append(Job("models", s["models"], models))
    return jobs


def build_research_scheduler(
    cfg: ResearchDataConfig,
    ops_cfg: OpsConfig,
    store: ResearchStore,
    ledger: Ledger,
    fetch: Fetch,
    announcements_fetch: Callable[[], Mapping[str, Any]],
    stops: StopFn,
    reports_dir: Path,
    notify: Callable[[Alert], object],
    inbox: Callable[[datetime], JobResult] | None = None,
    governance: Callable[[datetime], JobResult] | None = None,
    models: Callable[[datetime], JobResult] | None = None,
) -> Scheduler:
    jobs = research_jobs(
        cfg,
        ops_cfg,
        store,
        ledger,
        fetch,
        announcements_fetch,
        stops,
        reports_dir,
        inbox,
        governance,
        models,
    )
    # one archive pass can outlast several ticks: that is not a resume from sleep
    return Scheduler(jobs, ledger, notify=notify, tick=ops_cfg.tick, detect_resume=False)

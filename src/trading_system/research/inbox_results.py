"""Results back to the inbox repository (owner decision D-66, 2026-12-23).

The weekly research session learns from what the runner judged: after each inbox pass the
runner pushes, to the inbox repository's configured branch and **only under ``results/``**,
and only when a token is configured (``InboxConfig.token_env``; without one the runner is
pull-only and nothing is pushed),

* the per-pass reports ``inbox-<date>[-n].json`` / ``.md`` that ``inbox.write_results``
  already writes below ``reports/research/``, and
* ``library.json`` / ``library.md``: a cumulative summary regenerated from the ledger on every
  run: every ``HypothesisRecord`` (folder, spec hash, family, status, reasons) and, for an
  accepted one, the screener's recorded standalone and one-slot summary of each variant, plus
  the family's trial count so far. Deterministic: the same ledger and reports give the same
  bytes.

A record's variants are its own trials, read from the per-pass report that judged it (the
report's ``hypotheses[].variants[].trial_id``, matched by folder path and commit):
``"link": "exact"``. Only when no report covers the record (a report deleted by hand) are
the screener trials of its key and family shown instead, labelled
``"link": "key_family_fallback"``; those may include another spec's trials of that key.

Size: no file in ``results/`` may exceed ``inbox.RESULTS_MAX_FILE_BYTES`` (the pull rejects a
tree with a larger one) and ``results/`` holds at most ``inbox.RESULTS_MAX_FILES`` files.
When ``library.json`` would be too large, the variant lists of the oldest accepted records
are replaced by a summary (``variants_omitted``: count, with trades, best variant) until it
fits; their full detail stays in the per-pass reports. A per-pass report over the limit is
left out of ``results/`` and named in the library (``omitted_reports``). Anything still over
a limit is refused: nothing is pushed, the job is not ok and warns.

Nothing is invented: a variant shows only what the screener recorded (``trades``,
``expectancy_r``, ``lower_bound_r``); win rate, drawdown, profit factor and stressed-cost
figures are not recorded by the screener and so are not shown.

Mechanics: a working clone separate from the read checkout (``InboxConfig.push_checkout``),
refreshed by a shallow fetch and a hard reset to the branch tip; the files are copied under
``results/``; ``git add -- results``; the commit is refused if ``git status`` shows any path
outside ``results/`` or any file that is not ``.md`` / ``.json``. The commit has a fixed author
and message ``results: <date>``; the push is never forced and never touches ``hypotheses/``.
A rejected push (the session pushed meanwhile) is retried once after a fresh fetch and reset;
any other failure raises, and the next run tries again: the files are regenerated from the
ledger and ``reports/research/``, so nothing is lost. A push failure never undoes screening
or ledger records. When the branch already holds exactly these files nothing is committed.

Like the pull, inbox-derived text in ``library.md`` is escaped as inert markdown.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from trading_system.domain.research import HypothesisRecord, ResearchTrial
from trading_system.persistence.ledger import Ledger
from trading_system.research.inbox import (
    _COMMIT,
    _EPOCH,
    RESULTS_DIR,
    RESULTS_MAX_FILE_BYTES,
    RESULTS_MAX_FILES,
    SUFFIXES,
    Git,
    GitFailed,
    InboxConfig,
    InboxRejected,
    _code,
    _md,
    _redacting,
    _validated_url,
)

AUTHOR_NAME = "trading-system research runner"
AUTHOR_EMAIL = "runner@localhost"
LIBRARY_VERSION = 2
REPORT_NAME = re.compile(r"^inbox-\d{4}-\d{2}-\d{2}(-\d+)?\.(json|md)$")
_SUMMARY_KEYS = ("trades", "expectancy_r", "lower_bound_r")


class PushRefused(RuntimeError):
    """The results commit would hold something other than ``results/*.md|json``."""


@dataclass(frozen=True)
class Pushed:
    commit: str | None
    """The pushed commit; ``None`` when the branch already held these results."""
    files: int
    attempts: int


# ---- the library ------------------------------------------------------------------------


def _summary(block: Any) -> dict[str, Any] | None:
    if not isinstance(block, dict):
        return None
    return {k: block.get(k) for k in _SUMMARY_KEYS}


def _variant(trial: ResearchTrial) -> dict[str, Any]:
    return {
        "trial_id": str(trial.id),
        "params": trial.metrics.get("params"),
        "data_from": trial.data_from.isoformat(),
        "data_to": trial.data_to.isoformat(),
        "standalone": _summary(trial.metrics.get("standalone")),
        "one_slot": _summary(trial.metrics.get("one_slot")),
    }


def _missing_variant(trial_id: str) -> dict[str, Any]:
    """A trial id a report names that the ledger does not hold (shown, never invented)."""
    return {
        "trial_id": trial_id,
        "params": None,
        "data_from": "",
        "data_to": "",
        "standalone": None,
        "one_slot": None,
    }


def _variant_order(v: dict[str, Any]) -> tuple[str, str, str]:
    return (json.dumps(v["params"], sort_keys=True), v["data_from"], v["trial_id"])


def _reports(reports_dir: Path | None) -> list[Path]:
    if reports_dir is None or not reports_dir.is_dir():
        return []
    return [
        p
        for p in sorted(reports_dir.iterdir())
        if REPORT_NAME.match(p.name) and p.is_file() and not p.is_symlink()
    ]


def report_trials(reports_dir: Path | None) -> dict[tuple[str, str], list[str]]:
    """``(folder path, commit) -> trial ids`` from the per-pass ``inbox-*.json`` reports: the
    exact trials each judged folder got. An unreadable report is skipped (its records fall
    back to key and family)."""
    links: dict[tuple[str, str], list[str]] = {}
    for path in _reports(reports_dir):
        if path.suffix != ".json":
            continue
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
            commit = body["commit"]
            for h in body["hypotheses"]:
                ids = [str(v["trial_id"]) for v in h["variants"]]
                links.setdefault((str(h["path"]), str(commit)), []).extend(ids)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return links


def library(ledger: Ledger, reports_dir: Path | None = None) -> dict[str, Any]:
    """Every hypothesis record in the ledger, oldest first (then by folder and id), with the
    variants of accepted ones (exactly linked through the per-pass reports in
    ``reports_dir``, else by key and family) and the family trial counts. No timestamp of its
    own."""
    records = sorted(
        ledger.recorded_since(HypothesisRecord, _EPOCH),
        key=lambda r: (r.recorded_at, r.path, str(r.id)),
    )
    trials = ledger.recorded_since(ResearchTrial, _EPOCH)
    family_trials = Counter(t.family for t in trials)
    by_id = {str(t.id): t for t in trials}
    screened: dict[tuple[str, str], list[ResearchTrial]] = {}
    for t in trials:
        if t.engine == "screener":
            screened.setdefault((t.strategy_key, t.family), []).append(t)
    links = report_trials(reports_dir)
    entries: list[dict[str, Any]] = []
    for rec in records:
        variants: list[dict[str, Any]] = []
        link: str | None = None
        if rec.status == "accepted":
            exact = links.get((rec.path, rec.commit))
            if exact is not None:
                link = "exact"
                unique = dict.fromkeys(exact)
                variants = [
                    _variant(by_id[i]) if i in by_id else _missing_variant(i) for i in unique
                ]
            elif rec.key is not None and rec.family is not None:
                link = "key_family_fallback"
                variants = [_variant(t) for t in screened.get((rec.key, rec.family), [])]
            variants.sort(key=_variant_order)
        entries.append(
            {
                "folder": rec.path.removeprefix("hypotheses/"),
                "path": rec.path,
                "commit": rec.commit,
                "recorded_at": rec.recorded_at.isoformat(),
                "status": rec.status,
                "reasons": list(rec.reasons),
                "key": rec.key,
                "spec_hash": rec.spec_hash,
                "content_hash": rec.content_hash,
                "family": rec.family,
                "evidence_label": rec.evidence_label,
                "family_trials": family_trials.get(rec.family, 0) if rec.family else None,
                "link": link,
                "variants": variants,
            }
        )
    return {
        "version": LIBRARY_VERSION,
        "note": (
            "Screener summaries are research only, not evidence of profit. Variants are the "
            "hypothesis's own trials from its per-pass report (link: exact); without such a "
            "report, the screener trials of its key and family (link: key_family_fallback)."
        ),
        "counts": dict(sorted(Counter(r.status for r in records).items())),
        "families": dict(sorted(family_trials.items())),
        "hypotheses": entries,
        "omitted_reports": [],
    }


def _rated(variants: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        v for v in variants if v["standalone"] and v["standalone"].get("expectancy_r") is not None
    ]


def _best(variants: list[dict[str, Any]]) -> dict[str, Any] | None:
    rated = _rated(variants)
    if not rated:
        return None
    return max(rated, key=lambda v: (float(v["standalone"]["expectancy_r"]), v["trial_id"]))


def _compacted(body: dict[str, Any], oldest: int) -> dict[str, Any]:
    """``body`` with the variant lists of its ``oldest`` accepted records summarised."""
    entries: list[dict[str, Any]] = []
    left = oldest
    for h in body["hypotheses"]:
        if left > 0 and h["variants"]:
            left -= 1
            vs = h["variants"]
            h = {
                **h,
                "variants": [],
                "variants_omitted": {
                    "count": len(vs),
                    "with_trades": len(_rated(vs)),
                    "best": _best(vs),
                    "see": "the per-pass report of this hypothesis",
                },
            }
        entries.append(h)
    return {**body, "hypotheses": entries}


def _json(body: dict[str, Any]) -> bytes:
    return (json.dumps(body, indent=2, sort_keys=True) + "\n").encode()


def library_json(body: dict[str, Any], max_bytes: int = RESULTS_MAX_FILE_BYTES) -> bytes:
    """``body`` as JSON within ``max_bytes`` if summarising the oldest variant lists can make
    it fit (fewest summarised); otherwise everything summarised (the push then refuses)."""
    data = _json(body)
    if len(data) <= max_bytes:
        return data
    n = sum(1 for h in body["hypotheses"] if h["variants"])
    lo, hi = 1, n  # the smallest number of summarised records that fits
    while lo < hi:
        mid = (lo + hi) // 2
        if len(_json(_compacted(body, mid))) <= max_bytes:
            hi = mid
        else:
            lo = mid + 1
    return _json(_compacted(body, lo))


def _r(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def library_markdown(body: dict[str, Any]) -> str:
    counts = ", ".join(f"{n} {s}" for s, n in body["counts"].items()) or "nothing judged yet"
    lines = [
        "# Research inbox library",
        "",
        "Every hypothesis the runner judged, oldest first. Research only: a screener summary",
        "is not evidence of profit.",
        "",
        f"Judged: {counts}.",
        "",
    ]
    for h in body["hypotheses"]:
        lines += [f"## {_md(h['folder'])}: {h['status']}", ""]
        lines.append(f"- commit `{_code(h['commit'][:12])}`, recorded {h['recorded_at']}")
        if h["spec_hash"]:
            lines.append(f"- key `{_code(h['key'])}`, spec hash `{_code(h['spec_hash'][:16])}`")
        if h["family"]:
            lines.append(
                f"- family `{_code(h['family'])}` ({h['family_trials']} trials so far); "
                f"evidence label: {_md(h['evidence_label'])}"
            )
        lines += [f"- reason: {_md(r)}" for r in h["reasons"]]
        if h["variants"]:
            link = "own trials" if h["link"] == "exact" else "trials of its key and family"
            lines.append(
                f"- variants ({link}): {len(h['variants'])}; "
                f"with trades: {len(_rated(h['variants']))}"
            )
        best = _best(h["variants"])
        if best is not None:
            alone = best["standalone"]
            lines.append(
                f"- best standalone expectancy {_r(alone['expectancy_r'])} R over "
                f"{_md(alone['trades'])} trades (lower bound {_r(alone['lower_bound_r'])} R; "
                f"trial `{_code(best['trial_id'])}`)"
            )
        lines.append("")
    if body.get("omitted_reports"):
        names = ", ".join(_md(n) for n in body["omitted_reports"])
        lines += [f"Per-pass reports too large for results/ (kept on the PC): {names}.", ""]
    return "\n".join(lines)


def result_files(
    ledger: Ledger, reports_dir: Path, max_bytes: int = RESULTS_MAX_FILE_BYTES
) -> dict[str, bytes]:
    """What ``results/`` should hold: name -> bytes. Empty when nothing was ever judged and
    no per-pass report exists (then nothing is pushed). A per-pass report over ``max_bytes``
    is left out and named in the library; ``library.json`` is summarised to fit."""
    files: dict[str, bytes] = {}
    omitted: list[str] = []
    for path in _reports(reports_dir):
        if path.stat().st_size > max_bytes:
            omitted.append(path.name)
        else:
            files[path.name] = path.read_bytes()
    body = library(ledger, reports_dir)
    if not files and not omitted and not body["hypotheses"]:
        return {}
    body["omitted_reports"] = omitted
    files["library.json"] = library_json(body, max_bytes)
    files["library.md"] = library_markdown(body).encode()
    return files


# ---- the push ---------------------------------------------------------------------------


def _sync(git: Git, url: str, root: Path, branch: str) -> None:
    """Clone the branch shallowly into ``root``, or fetch it and reset hard to its tip."""
    if (root / ".git").exists():
        git(["remote", "set-url", "origin", url], root)
        git(
            [
                "fetch",
                "--prune",
                "--no-tags",
                "--depth",
                "1",
                "origin",
                f"+refs/heads/{branch}:refs/remotes/origin/{branch}",
            ],
            root,
        )
        git(["checkout", "--quiet", "-B", branch, f"refs/remotes/origin/{branch}"], root)
        git(["reset", "--hard", f"refs/remotes/origin/{branch}"], root)
        git(["clean", "-ffdxq"], root)
        return
    if root.exists():
        shutil.rmtree(root)  # a half-made clone (no .git): ours, start again
    root.parent.mkdir(parents=True, exist_ok=True)
    local = ["--no-local"] if not url.startswith("https://") else []
    git(
        [
            "clone",
            "--quiet",
            *local,
            "--depth",
            "1",
            "--branch",
            branch,
            "--single-branch",
            "--no-tags",
            "--",
            url,
            str(root),
        ],
        None,
    )


def _copy(root: Path, files: dict[str, bytes]) -> None:
    out = root / RESULTS_DIR
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise PushRefused(f"{RESULTS_DIR} in the inbox is not a plain folder")
    out.mkdir(exist_ok=True)
    for name, data in files.items():
        target = out / name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise PushRefused(f"{RESULTS_DIR}/{name} in the inbox is not a plain file")
        target.write_bytes(data)
    count = sum(1 for _ in out.iterdir())
    if count > RESULTS_MAX_FILES:
        raise PushRefused(f"{RESULTS_DIR}/ would hold {count} files, more than {RESULTS_MAX_FILES}")


def _changed_paths(git: Git, root: Path) -> list[str]:
    """Paths ``git status`` reports (staged, unstaged or untracked), renames' sources too."""
    raw = git(["status", "--porcelain=v1", "-z", "--untracked-files=all"], root)
    tokens = [t for t in raw.split("\0") if t]
    paths: list[str] = []
    i = 0
    while i < len(tokens):
        entry = tokens[i]
        status, path = entry[:2], entry[3:]
        paths.append(path)
        if "R" in status or "C" in status:
            i += 1
            if i < len(tokens):
                paths.append(tokens[i])
        i += 1
    return paths


def _check_paths(paths: list[str]) -> None:
    bad = [
        p
        for p in paths
        if not p.startswith(f"{RESULTS_DIR}/")
        or "/" in p.removeprefix(f"{RESULTS_DIR}/")
        or Path(p).suffix not in SUFFIXES
    ]
    if bad:
        shown = ", ".join(repr(p) for p in bad[:5])
        raise PushRefused(
            f"results commit refused: {len(bad)} path(s) outside {RESULTS_DIR}/*.md|json ({shown})"
        )


def _commit(git: Git, root: Path, files: dict[str, bytes], day: str) -> str | None:
    _copy(root, files)
    git(["add", "--", RESULTS_DIR], root)
    paths = _changed_paths(git, root)
    if not paths:
        return None
    _check_paths(paths)
    git(["config", "user.name", AUTHOR_NAME], root)
    git(["config", "user.email", AUTHOR_EMAIL], root)
    git(["config", "commit.gpgsign", "false"], root)
    git(["commit", "--quiet", "--no-verify", "-m", f"results: {day}"], root)
    commit = git(["rev-parse", "HEAD"], root)
    if not _COMMIT.match(commit):
        raise InboxRejected(f"git returned no commit id ({commit[:60]!r})")
    return commit


def push_results(
    cfg: InboxConfig, files: dict[str, bytes], now: datetime, git: Git
) -> Pushed | None:
    """Push ``files`` to ``results/`` on the inbox branch; ``None`` when there is nothing to
    push or no token is configured (``cfg.token_env`` unset: pull-only, no push attempted).
    Raises ``GitFailed`` / ``InboxRejected`` / ``PushRefused`` / ``OSError``: the caller
    reports it and the next run tries again."""
    if cfg.token_env is None or not files:
        return None
    if len(files) > RESULTS_MAX_FILES:
        raise PushRefused(f"{len(files)} results files, more than {RESULTS_MAX_FILES}")
    for name, data in files.items():
        if "/" in name or Path(name).suffix not in SUFFIXES or name.startswith("."):
            raise PushRefused(f"not a results file name: {name!r}")
        if len(data) > RESULTS_MAX_FILE_BYTES:
            raise PushRefused(
                f"{RESULTS_DIR}/{name}: {len(data)} bytes exceeds the limit of "
                f"{RESULTS_MAX_FILE_BYTES}"
            )
    url = _validated_url(cfg.url)
    git = _redacting(git, url)
    root, branch, day = cfg.push_checkout, cfg.branch, now.date().isoformat()
    for attempt in (1, 2):
        _sync(git, url, root, branch)
        commit = _commit(git, root, files, day)
        if commit is None:
            return Pushed(None, len(files), attempt)
        try:
            git(["push", "--quiet", "--no-verify", "origin", f"HEAD:refs/heads/{branch}"], root)
        except GitFailed:
            if attempt == 2:
                raise
            continue  # most likely the session pushed meanwhile: fetch, reset and copy again
        return Pushed(commit, len(files), attempt)
    raise AssertionError("unreachable")  # pragma: no cover


def publish(
    cfg: InboxConfig, ledger: Ledger, reports_dir: Path, now: datetime, git: Git
) -> Pushed | None:
    """Regenerate the results from the ledger and ``reports_dir`` and push them."""
    return push_results(cfg, result_files(ledger, reports_dir), now, git)

"""Results back to the inbox repository (owner decision D-66, 2026-12-23).

The weekly research session learns from what the runner judged: after each inbox pass the
runner pushes, to the inbox repository's configured branch and **only under ``results/``**,

* the per-pass reports ``inbox-<date>[-n].json`` / ``.md`` that ``inbox.write_results``
  already writes below ``reports/research/``, and
* ``library.json`` / ``library.md``: a cumulative summary regenerated from the ledger on every
  run: every ``HypothesisRecord`` (folder, spec hash, family, status, reasons) and, for an
  accepted one, the screener's recorded standalone and one-slot summary of each variant, plus
  the family's trial count so far. Deterministic: the same ledger gives the same bytes.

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
LIBRARY_VERSION = 1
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


def _variant_order(v: dict[str, Any]) -> tuple[str, str, str]:
    return (json.dumps(v["params"], sort_keys=True), v["data_from"], v["trial_id"])


def library(ledger: Ledger) -> dict[str, Any]:
    """Every hypothesis record in the ledger, oldest first (then by folder and id), with the
    variants of accepted ones and the family trial counts. No timestamp of its own."""
    records = sorted(
        ledger.recorded_since(HypothesisRecord, _EPOCH),
        key=lambda r: (r.recorded_at, r.path, str(r.id)),
    )
    trials = ledger.recorded_since(ResearchTrial, _EPOCH)
    family_trials = Counter(t.family for t in trials)
    screened: dict[tuple[str, str], list[ResearchTrial]] = {}
    for t in trials:
        if t.engine == "screener":
            screened.setdefault((t.strategy_key, t.family), []).append(t)
    entries: list[dict[str, Any]] = []
    for rec in records:
        variants: list[dict[str, Any]] = []
        if rec.status == "accepted" and rec.key is not None and rec.family is not None:
            variants = sorted(
                (_variant(t) for t in screened.get((rec.key, rec.family), [])),
                key=_variant_order,
            )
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
                "variants": variants,
            }
        )
    return {
        "version": LIBRARY_VERSION,
        "note": (
            "Screener summaries are research only, not evidence of profit. Variants are the "
            "screener trials recorded for the hypothesis's key and family."
        ),
        "counts": dict(sorted(Counter(r.status for r in records).items())),
        "families": dict(sorted(family_trials.items())),
        "hypotheses": entries,
    }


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
        rated = [
            v
            for v in h["variants"]
            if v["standalone"] and v["standalone"].get("expectancy_r") is not None
        ]
        if h["variants"]:
            lines.append(f"- variants: {len(h['variants'])}; with trades: {len(rated)}")
        if rated:
            best = max(rated, key=lambda v: float(v["standalone"]["expectancy_r"]))
            alone = best["standalone"]
            lines.append(
                f"- best standalone expectancy {_r(alone['expectancy_r'])} R over "
                f"{_md(alone['trades'])} trades (lower bound {_r(alone['lower_bound_r'])} R; "
                f"trial `{_code(best['trial_id'])}`)"
            )
        lines.append("")
    return "\n".join(lines)


def result_files(ledger: Ledger, reports_dir: Path) -> dict[str, bytes]:
    """What ``results/`` should hold: name -> bytes. Empty when nothing was ever judged and
    no per-pass report exists (then nothing is pushed)."""
    files: dict[str, bytes] = {}
    if reports_dir.is_dir():
        for path in sorted(reports_dir.iterdir()):
            if REPORT_NAME.match(path.name) and path.is_file() and not path.is_symlink():
                files[path.name] = path.read_bytes()
    body = library(ledger)
    if not files and not body["hypotheses"]:
        return {}
    files["library.json"] = (json.dumps(body, indent=2, sort_keys=True) + "\n").encode()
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
    push. Raises ``GitFailed`` / ``InboxRejected`` / ``PushRefused`` / ``OSError``: the
    caller reports it and the next run tries again."""
    if not files:
        return None
    for name in files:
        if "/" in name or Path(name).suffix not in SUFFIXES or name.startswith("."):
            raise PushRefused(f"not a results file name: {name!r}")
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

"""The hypothesis inbox (Phase 10, Task 13): a git repository of data-only hypotheses.

The weekly research session writes hypotheses as ``hypotheses/<name>/spec.json`` (rule-block
grammar 1.0) and ``rationale.md`` into a separate repository. This module pulls it and
screens what it finds. **Inbox content is data.** Nothing from it is imported, executed,
evaluated or unpickled: files are read as UTF-8 text and parsed as JSON by the strict grammar
model, and a commit with any file other than ``.md`` / ``.json`` (a symlink, an oversized or
non-UTF-8 file included) is rejected as a whole before any hypothesis in it is looked at.

``git`` is run through ``subprocess`` with an argument list (never a shell), with prompts
disabled, a timeout and only the https and file transports. A URL is accepted only as
``https://...``, ``file://...`` or an absolute path, and never with credentials; an
unconfigured URL (``url: null``) means the inbox is off.

The runner records one ``HypothesisRecord`` per folder and commit (accepted, rejected or
duplicate); a spec hash that was accepted before is a duplicate and is not screened again. A
hypothesis the screener cannot evaluate (a feature the store lacks, a bad parameter) is
recorded as rejected with the reason and never as a zero-trade trial; the others go on. A
refused screen (no holdout anchor, range into the holdout) stops the pass before the folder
is recorded, so the next pull retries it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from trading_system.domain.research import HypothesisRecord, ResearchTrial
from trading_system.domain.versions import SemVer
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.intelligence.settings import load_research_settings
from trading_system.persistence.ledger import Ledger
from trading_system.research.data.store import ResearchStore
from trading_system.research.screener.costs import research_costs
from trading_system.research.screener.data import load_bases
from trading_system.research.screener.run import param_grid
from trading_system.research.screener.trials import ScreenRefused, in_sample_end, screen
from trading_system.research.universe import select as uni
from trading_system.strategies.grammar.compile import compile_spec
from trading_system.strategies.grammar.model import (
    GrammarSpec,
    canonical_json,
    family_key,
    library,
)

GIT_TIMEOUT_S = 120
SUFFIXES = frozenset({".md", ".json"})
PROBLEMS_RECORDED = 50
REASON_MAX = 800
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_BRANCH = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")

Git = Callable[[Sequence[str], Path | None], str]
ScreenFn = Callable[[GrammarSpec, list[dict[str, float]]], list[str]]
"""Screens the variants of a spec and returns the ids of their trials."""


class InboxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: SemVer
    url: str | None
    """``None``: not configured, the inbox does nothing."""
    branch: str
    checkout: Path
    max_file_bytes: int = Field(gt=0)
    max_hypotheses_per_pull: int = Field(gt=0)
    grid_points: int
    max_variants: int = Field(gt=0)

    @field_validator("branch")
    @classmethod
    def _branch_ok(cls, v: str) -> str:
        if not _BRANCH.match(v) or ".." in v:
            raise ValueError(f"branch {v!r} is not a plain branch name")
        return v

    @field_validator("grid_points")
    @classmethod
    def _three(cls, v: int) -> int:
        if v != 3:
            raise ValueError("grid_points must be 3 (min, default, max)")
        return v


def load_inbox_config(path: Path) -> InboxConfig:
    return InboxConfig.model_validate(yaml.safe_load(path.read_text()))


class InboxRejected(ValueError):
    """The inbox refuses to pull (an unusable URL)."""


class GitFailed(RuntimeError):
    """A git command failed, timed out or could not start."""


def run_git(args: Sequence[str], cwd: Path | None = None) -> str:
    """``git <args>`` without a shell: no prompts, https and file transports only, a timeout.
    Returns stdout, stripped."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ALLOW_PROTOCOL": "https:file"}
    cmd = ["git", "-c", "protocol.ext.allow=never", *args]
    try:
        done = subprocess.run(  # noqa: S603 - argument list, fixed executable, no shell
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitFailed(f"git {args[0]} timed out after {GIT_TIMEOUT_S} s") from exc
    except OSError as exc:
        raise GitFailed(f"git {args[0]} could not run: {exc}") from exc
    if done.returncode != 0:
        raise GitFailed(
            f"git {args[0]} failed (exit {done.returncode}): {done.stderr.strip()[:300]}"
        )
    return done.stdout.strip()


@dataclass(frozen=True)
class Pulled:
    commit: str
    root: Path


def _validated_url(url: str | None) -> str:
    """https://, file:// or an absolute path; never credentials."""
    if url is None:
        raise InboxRejected("inbox url is not configured")
    if not url or any(ord(c) < 32 or ord(c) == 127 for c in url):
        raise InboxRejected("inbox url must be https://..., file://... or an absolute path")
    if url.startswith("/"):
        return url
    parts = urlsplit(url)
    if parts.scheme not in {"https", "file"}:
        raise InboxRejected("inbox url must be https://..., file://... or an absolute path")
    if "@" in parts.netloc or parts.username is not None or parts.password is not None:
        raise InboxRejected("inbox url must not carry credentials")
    if parts.scheme == "https" and not parts.hostname:
        raise InboxRejected("inbox https url needs a host")
    if parts.scheme == "file" and parts.netloc not in {"", "localhost"}:
        raise InboxRejected("inbox file url must be local")
    return url


def pull(cfg: InboxConfig, git: Git = run_git) -> Pulled:
    """Clone the inbox when the checkout is missing, else fetch and hard-reset it to the
    remote branch (the checkout is never edited by hand; untracked files are removed)."""
    url = _validated_url(cfg.url)
    root, branch = Path(cfg.checkout), cfg.branch
    if (root / ".git").exists():
        git(["remote", "set-url", "origin", url], root)
        git(
            [
                "fetch",
                "--prune",
                "--no-tags",
                "origin",
                f"+refs/heads/{branch}:refs/remotes/origin/{branch}",
            ],
            root,
        )
        git(["reset", "--hard", f"refs/remotes/origin/{branch}"], root)
        git(["clean", "-ffdxq"], root)
    else:
        root.parent.mkdir(parents=True, exist_ok=True)
        git(
            [
                "clone",
                "--quiet",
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
    commit = git(["rev-parse", "HEAD"], root)
    if not _COMMIT.match(commit):
        raise InboxRejected(f"git returned no commit id ({commit[:60]!r})")
    return Pulled(commit=commit, root=root)


def check_tree(root: Path, max_file_bytes: int) -> list[str]:
    """Problems in the tree (outside ``.git``): anything but a regular ``.md`` or ``.json``
    file (suffix compared case-sensitively), a symlink, a file over ``max_file_bytes`` or one
    that is not UTF-8. Empty: the tree is acceptable."""
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a folder")
    problems: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        if here == root and ".git" in dirnames:
            dirnames.remove(".git")
        dirnames.sort()
        for name in sorted([*dirnames, *filenames]):
            path = here / name
            rel = path.relative_to(root).as_posix()
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                problems.append(f"{rel}: symlink")
            elif stat.S_ISDIR(mode):
                continue
            elif not stat.S_ISREG(mode):
                problems.append(f"{rel}: not a regular file")
            elif path.suffix not in SUFFIXES:
                problems.append(f"{rel}: only .md and .json files are allowed")
            elif (size := path.lstat().st_size) > max_file_bytes:
                problems.append(f"{rel}: {size} bytes exceeds the limit of {max_file_bytes}")
            else:
                try:
                    path.read_bytes().decode("utf-8")
                except UnicodeDecodeError:
                    problems.append(f"{rel}: not valid UTF-8")
    return problems


@dataclass(frozen=True)
class Hypothesis:
    path: str
    spec: GrammarSpec
    rationale: str


def _reason(exc: ValidationError) -> str:
    errors = exc.errors(include_input=False, include_url=False)
    parts = [
        f"{'.'.join(str(p) for p in e['loc']) or '(document)'}: {e['msg']}" for e in errors[:5]
    ]
    if len(errors) > 5:
        parts.append(f"(+{len(errors) - 5} more)")
    return "; ".join(parts)[:REASON_MAX]


def _plain_file(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def read_hypotheses(root: Path) -> tuple[list[Hypothesis], list[tuple[str, str]]]:
    """The folders of ``hypotheses/``: ``(parsed, [(path, reason)])``. A folder needs a
    ``spec.json`` that passes the grammar and a non-empty ``rationale.md``; anything else is
    rejected with its reason. Files are read as text and parsed as JSON only."""
    ok: list[Hypothesis] = []
    bad: list[tuple[str, str]] = []
    base = root / "hypotheses"
    if not base.is_dir():
        return ok, bad
    for entry in sorted(base.iterdir(), key=lambda p: p.name):
        rel = f"hypotheses/{entry.name}"
        if entry.is_symlink() or not entry.is_dir():
            bad.append(
                (rel, "not a hypothesis folder (hypotheses/<name>/spec.json + rationale.md)")
            )
            continue
        spec_path, rationale_path = entry / "spec.json", entry / "rationale.md"
        missing = [p.name for p in (spec_path, rationale_path) if not _plain_file(p)]
        if missing:
            bad.append((rel, f"missing {', '.join(missing)}"))
            continue
        try:
            rationale = rationale_path.read_text(encoding="utf-8").strip()
            spec = GrammarSpec.model_validate_json(spec_path.read_bytes())
        except UnicodeDecodeError:
            bad.append((rel, "rationale.md is not valid UTF-8"))
        except ValidationError as exc:
            bad.append((rel, f"spec.json: {_reason(exc)}"))
        except (OSError, RecursionError) as exc:
            bad.append((rel, f"unreadable: {type(exc).__name__}"))
        else:
            if rationale:
                ok.append(Hypothesis(rel, spec, rationale))
            else:
                bad.append((rel, "rationale.md is empty"))
    return ok, bad


@dataclass
class InboxReport:
    commit: str
    accepted: int = 0
    rejected: int = 0
    duplicates: int = 0
    screened: list[str] = field(default_factory=list)
    """Ids of the trials of the variants screened (or reused) in this pass."""
    problems: list[str] = field(default_factory=list)
    """File problems of the commit; the whole commit is rejected when there are any."""
    at: datetime = _EPOCH
    records: list[HypothesisRecord] = field(default_factory=list)
    trials: dict[str, list[str]] = field(default_factory=dict)
    """Trial ids by hypothesis path."""


def _spec_fields(doc: GrammarSpec) -> dict[str, Any]:
    data = doc.model_dump(mode="json")
    return {
        "spec_hash": hashlib.sha256(canonical_json(doc)).hexdigest(),
        "key": doc.key,
        "family": family_key(doc),
        "evidence_label": doc.evidence_label,
        "mechanism": doc.mechanism,
        "market_state": data["market_state"],
        "sources": data["sources"],
    }


def process(
    ledger: Ledger,
    pulled: Pulled,
    cfg: InboxConfig,
    screen_fn: ScreenFn,
    now: datetime,
) -> InboxReport:
    """Judge the folders of ``pulled`` not yet recorded for its commit, at most
    ``max_hypotheses_per_pull`` of them (the rest wait for the next pull of the same commit).
    A commit with any file problem is rejected whole, recorded once as path ``*``. A folder
    unchanged since an earlier commit (same path, same verdict) is not recorded again."""
    report = InboxReport(commit=pulled.commit, at=now)
    prior = ledger.recorded_since(HypothesisRecord, _EPOCH)  # newest first
    done = {r.path for r in prior if r.commit == pulled.commit}
    latest: dict[str, HypothesisRecord] = {}
    first_accepted: dict[str, HypothesisRecord] = {}
    for rec in prior:
        latest.setdefault(rec.path, rec)
    for rec in reversed(prior):
        if rec.status == "accepted" and rec.spec_hash is not None:
            first_accepted.setdefault(rec.spec_hash, rec)

    def record(path: str, status: str, reasons: list[str], extra: dict[str, Any]) -> None:
        before = latest.get(path)
        if (
            before is not None
            and (before.status, before.spec_hash, before.reasons)
            == (status, extra.get("spec_hash"), reasons)
            and path != "*"
        ):
            return  # unchanged since an earlier commit: nothing new to record
        stored = ledger.record(
            HypothesisRecord.model_validate(
                {
                    "recorded_at": now,
                    "commit": pulled.commit,
                    "path": path,
                    "status": status,
                    "reasons": reasons,
                    **extra,
                }
            )
        )
        latest[path] = stored
        if status == "accepted" and stored.spec_hash is not None:
            first_accepted.setdefault(stored.spec_hash, stored)
        report.records.append(stored)
        if status == "accepted":
            report.accepted += 1
        elif status == "rejected":
            report.rejected += 1
        else:
            report.duplicates += 1

    report.problems = check_tree(pulled.root, cfg.max_file_bytes)
    if report.problems:
        if "*" not in done:
            shown = report.problems[:PROBLEMS_RECORDED]
            if len(report.problems) > PROBLEMS_RECORDED:
                shown.append(f"... and {len(report.problems) - PROBLEMS_RECORDED} more")
            record("*", "rejected", shown, {})
        return report

    ok, bad = read_hypotheses(pulled.root)
    items: list[tuple[str, Hypothesis | str]] = [*((h.path, h) for h in ok), *bad]
    shipped = set(library())
    budget = cfg.max_hypotheses_per_pull
    for path, item in sorted(items, key=lambda x: x[0]):
        if path in done:
            continue
        if budget == 0:
            break
        budget -= 1
        if isinstance(item, str):
            record(path, "rejected", [item], {})
            continue
        extra = _spec_fields(item.spec)
        if item.spec.key in shipped:
            reason = f"key {item.spec.key!r} belongs to a shipped strategy; use another key"
            record(path, "rejected", [reason], extra)
            continue
        original = first_accepted.get(str(extra["spec_hash"]))
        if original is not None:
            before = latest.get(path)
            if (
                before is None
                or before.status not in {"accepted", "duplicate"}
                or (before.spec_hash != original.spec_hash)
            ):
                note = f"same spec as {original.path} (commit {original.commit[:12]})"
                record(path, "duplicate", [note], extra)
            continue
        try:
            variants = param_grid(item.spec, cfg.grid_points, cfg.max_variants)
            ids = screen_fn(item.spec, variants)
        except ScreenRefused:
            raise
        except ValueError as exc:  # MissingFeatureError, a parameter out of bounds, ...
            record(path, "rejected", [f"not screenable: {exc}"[:REASON_MAX]], extra)
            continue
        record(path, "accepted", [], extra)
        report.screened += ids
        report.trials[path] = ids
    return report


def _variant(ledger: Ledger, trial_id: str) -> dict[str, Any]:
    try:
        trial = ledger.get(ResearchTrial, uuid.UUID(trial_id))
    except ValueError:
        trial = None
    if trial is None:
        return {"trial_id": trial_id, "params": None, "standalone": None}
    return {
        "trial_id": trial_id,
        "params": trial.metrics.get("params"),
        "standalone": trial.metrics.get("standalone"),
    }


def _entry(report: InboxReport, ledger: Ledger, rec: HypothesisRecord) -> dict[str, Any]:
    return {
        "path": rec.path,
        "status": rec.status,
        "reasons": rec.reasons,
        "key": rec.key,
        "spec_hash": rec.spec_hash,
        "family": rec.family,
        "evidence_label": rec.evidence_label,
        "mechanism": rec.mechanism,
        "market_state": rec.market_state,
        "sources": rec.sources,
        "variants": [_variant(ledger, t) for t in report.trials.get(rec.path, [])],
    }


def _markdown(body: dict[str, Any]) -> str:
    lines = [
        f"# Research inbox {body['date']}",
        "",
        f"Commit `{body['commit']}`: {body['counts']['accepted']} accepted, "
        f"{body['counts']['rejected']} rejected, {body['counts']['duplicates']} duplicate.",
        "",
    ]
    if body["problems"]:
        lines += ["## Commit rejected", *(f"- {p}" for p in body["problems"]), ""]
    for h in body["hypotheses"]:
        lines += [f"## {h['path']}: {h['status']}", ""]
        lines += [f"- reason: {r}" for r in h["reasons"]]
        if h["family"]:
            lines.append(f"- family: `{h['family']}`; evidence label: {h['evidence_label']}")
        lines += [f"- source: {s.get('title')}" for s in h["sources"]]
        rated = [
            v
            for v in h["variants"]
            if v["standalone"] and v["standalone"].get("expectancy_r") is not None
        ]
        if h["variants"]:
            lines.append(f"- variants screened: {len(h['variants'])}; with trades: {len(rated)}")
        if rated:
            best = max(rated, key=lambda v: float(v["standalone"]["expectancy_r"]))
            lines.append(
                f"- best standalone expectancy: {float(best['standalone']['expectancy_r']):.3f} R "
                f"over {best['standalone']['trades']} trades (trial `{best['trial_id']}`)"
            )
        lines.append("")
    return "\n".join(lines)


def write_results(report: InboxReport, ledger: Ledger, out: Path) -> list[Path]:
    """``inbox-<date>.md`` and ``.json`` below ``out``: each hypothesis judged in this pass with
    its status, family, sources, label and the standalone summary of each variant. A pass
    that judged nothing writes nothing; a second report on one day gets a numbered name."""
    if not report.records:
        return []
    day = report.at.date().isoformat()
    stem, n = f"inbox-{day}", 1
    while (out / f"{stem}.json").exists() or (out / f"{stem}.md").exists():
        n += 1
        stem = f"inbox-{day}-{n}"
    body = {
        "date": day,
        "commit": report.commit,
        "counts": {
            "accepted": report.accepted,
            "rejected": report.rejected,
            "duplicates": report.duplicates,
        },
        "problems": report.problems,
        "hypotheses": [_entry(report, ledger, r) for r in report.records if r.path != "*"],
    }
    out.mkdir(parents=True, exist_ok=True)
    js, md = out / f"{stem}.json", out / f"{stem}.md"
    js.write_text(json.dumps(body, indent=2))
    md.write_text(_markdown(body))
    return [md, js]


def build_screen_fn(
    ledger: Ledger,
    store: ResearchStore,
    config_dir: Path,
    reports_dir: Path,
    start: date,
    *,
    jobs: int = 1,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> ScreenFn:
    """The screener as ``process`` uses it: the in-sample range from ``start`` to the holdout
    window in force, over the stored universe members, every variant registered as a trial.
    No holdout anchor, a range into the holdout or an empty universe raise ``ScreenRefused``
    (nothing is recorded; the pass is retried)."""

    def screen_spec(doc: GrammarSpec, variants: list[dict[str, float]]) -> list[str]:
        now = clock()
        end = in_sample_end(ledger, now)  # before any data is read
        first = datetime(start.year, start.month, start.day, tzinfo=UTC)
        if first >= end:
            raise ScreenRefused(f"start {first:%Y-%m-%d} is not before the in-sample end")
        symbols = uni.universe_members(store)
        if not symbols:
            raise ScreenRefused("no universe members yet: run research universe first")
        settings = load_research_settings(config_dir / "intelligence" / "research.yaml")
        regime_cfg = load_regime_config(config_dir / "intelligence" / "regime.yaml")
        state = sorted(c for c in compile_spec(doc).features if c.startswith("st_"))
        bases = load_bases(store, symbols, first, end, end, regime_cfg, state)
        screened = screen(
            ledger,
            bases,
            doc,
            variants,
            start=first,
            end=end,
            costs=research_costs(settings),
            settings=settings,
            regime_cfg=regime_cfg,
            reports_dir=reports_dir,
            now=now,
            jobs=jobs,
        )
        return [str(v.trial.id) for v in screened]

    return screen_spec

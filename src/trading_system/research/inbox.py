"""The hypothesis inbox (Phase 10, Task 13): a git repository of data-only hypotheses.

The weekly research session writes hypotheses as ``hypotheses/<name>/spec.json`` (rule-block
grammar 1.0) and ``rationale.md`` into a separate repository. This module pulls it and
screens what it finds; with a token configured (D-66) the runner also pushes its results
back to the repository's ``results/`` folder (``inbox_results``), and to nothing else.
**Inbox content is data.** Nothing from it is imported, executed,
evaluated or unpickled: files are read as UTF-8 text and parsed as JSON by the strict grammar
model, and a commit with any file other than ``.md`` / ``.json`` (a symlink, an oversized or
non-UTF-8 file, or more than ``max_files`` files included) is rejected as a whole before any
hypothesis in it is looked at. A folder name must match ``^[a-z0-9][a-z0-9._-]{0,79}$``.

``git`` is run through ``subprocess`` with an argument list (never a shell), with prompts
disabled, a timeout and only the https and file transports; clones and fetches are shallow
(depth 1) and a local repository is cloned as a remote one (``--no-local``: no hard links,
no shared object store). A URL is accepted only as ``https://...``, ``file://...`` or an
absolute path, never with credentials, a query or a fragment, and it is redacted from git
error messages; an unconfigured URL (``url: null``) means the inbox is off.

A private inbox on GitHub is reached with a token (owner decision D-66, 2026-12-23) named by
``token_env``: it is read from that environment variable, used only for a URL of the form
``https://github.com/<owner>/<repo>.git`` and handed to git only through environment config
(``GIT_CONFIG_COUNT`` / ``GIT_CONFIG_KEY_n`` / ``GIT_CONFIG_VALUE_n``: an ``http.extraheader``
for ``https://github.com/``), never on the command line or in the URL; system config and
credential helpers are switched off. The token and the header are redacted from every git
error. A configured but empty or missing variable means no pull and no push (fail closed).
The runner pushes its results back under ``results/`` only (``inbox_results``); the pull
reads ``hypotheses/<name>/`` only, so ``results/`` is never judged as a hypothesis.

The runner records one ``HypothesisRecord`` per folder whose content (``content_hash``) it
has not judged before (accepted, rejected or duplicate); an unchanged folder is skipped
before the per-pull budget is counted and is never screened again, whatever its earlier
verdict: to retry, the author changes the folder. A spec hash that was accepted before is a
duplicate and is not screened again. Only an error caused by the hypothesis itself
(``NotScreenable``: a feature the store lacks, a calendar feature without an events feed, a
parameter outside a block argument's bounds) records it as rejected with the reason, never as
a zero-trade trial; the others go on. Everything pass-wide (no holdout anchor, range into the
holdout, no universe members, an unusable research or regime config) is checked and loaded
once before anything of the pass is recorded and then records nothing; a refusal or any other
error that still comes mid-pass ends the pass with the folders judged so far kept
(``InboxReport.refused``), so the next pull retries the rest.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import stat
import subprocess
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from trading_system.domain.research import HypothesisRecord, ResearchTrial
from trading_system.domain.versions import SemVer
from trading_system.intelligence.regime.rules import RegimeConfig, load_regime_config
from trading_system.intelligence.settings import ResearchSettings, load_research_settings
from trading_system.persistence.ledger import Ledger
from trading_system.research.data.store import ResearchStore
from trading_system.research.screener.costs import research_costs
from trading_system.research.screener.data import (
    CALENDAR_COLUMNS,
    CALENDAR_NEEDS_EVENTS,
    load_bases,
)
from trading_system.research.screener.run import param_grid
from trading_system.research.screener.trials import ScreenRefused, in_sample_end, screen
from trading_system.research.universe import select as uni
from trading_system.strategies.grammar.compile import (
    MissingFeatureError,
    compile_spec,
    registry_item,
)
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
FOLDER_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,79}$")
REDACTED = "<inbox url>"
REDACTED_TOKEN = "<inbox token>"  # noqa: S105 - the placeholder, not a token
RESULTS_DIR = "results"
RESULTS_MAX_FILE_BYTES = 16 * 1024 * 1024
"""``results/`` holds the runner's own reports (``inbox_results``): its files are checked for
type, symlinks and UTF-8 like the rest, but against this size limit and outside the file
count, so the growing results never reject a commit of hypotheses."""
RESULTS_MAX_FILES = 2000
"""At most this many files in ``results/``: the runner refuses to push more, and a pulled
tree with more is rejected like one over ``max_files``."""
_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]{0,127}$")
_GITHUB_REPO = re.compile(r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.git$")
GITHUB_PREFIX = "https://github.com/"

Git = Callable[[Sequence[str], Path | None], str]
ScreenFn = Callable[[GrammarSpec, list[dict[str, float]]], list[str]]
"""Screens the variants of a spec and returns the ids of their trials."""
Preflight = Callable[[], None]
"""Raises ``ScreenRefused`` when nothing could be screened now, or any other error when the
pass-wide setup is unusable (checked once per pass, before anything is recorded)."""

_log = logging.getLogger(__name__)


class NotScreenable(ValueError):  # noqa: N818 - a verdict on the hypothesis, not a failure
    """The hypothesis itself cannot be screened: it is recorded as rejected with the reason.
    Any other error from a screen ends the pass instead (nothing more is recorded)."""


class InboxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: SemVer
    url: str | None
    """``None``: not configured, the inbox does nothing."""
    branch: str
    checkout: Path
    max_file_bytes: int = Field(gt=0)
    max_files: int = Field(default=500, gt=0)
    """More files than this (outside ``.git``) reject the whole commit."""
    max_hypotheses_per_pull: int = Field(gt=0)
    grid_points: int
    max_variants: int = Field(gt=0)
    token_env: str | None = None
    """Name of the environment variable that holds the GitHub token (D-66); ``None``: no
    token. Used only for an ``https://github.com/<owner>/<repo>.git`` URL."""
    results_checkout: Path | None = None
    """The runner's separate clone for pushing results; default: ``<checkout>-results``."""

    @field_validator("token_env")
    @classmethod
    def _env_name(cls, v: str | None) -> str | None:
        if v is not None and not _ENV_NAME.match(v):
            raise ValueError("token_env must be an environment variable name ([A-Z_][A-Z0-9_]*)")
        return v

    @property
    def push_checkout(self) -> Path:
        if self.results_checkout is not None:
            return Path(self.results_checkout)
        checkout = Path(self.checkout)
        return checkout.with_name(f"{checkout.name}-results")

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
    """Raises ``OSError`` (missing file) or ``ValueError`` (not YAML, not a valid config)."""
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"{path.name} is not valid YAML: {type(exc).__name__}") from exc
    return InboxConfig.model_validate(raw)


class InboxRejected(ValueError):
    """The inbox refuses to pull (an unusable URL)."""


class GitFailed(RuntimeError):
    """A git command failed, timed out or could not start."""


def run_git(
    args: Sequence[str], cwd: Path | None = None, extra_env: Mapping[str, str] | None = None
) -> str:
    """``git <args>`` without a shell: no prompts or askpass programs, no system config, no
    credential helper, no http redirects, https and file transports only, a timeout.
    ``extra_env`` adds environment variables (the token header, see ``authenticated_git``).
    Returns stdout, stripped."""
    env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "",
        "SSH_ASKPASS": "",
        "GIT_ALLOW_PROTOCOL": "https:file",
        "GIT_CONFIG_NOSYSTEM": "1",
        **(extra_env or {}),
    }
    cmd = [
        "git",
        *("-c", "protocol.ext.allow=never"),
        *("-c", "credential.helper="),
        *("-c", "core.askPass="),
        *("-c", "http.followRedirects=false"),
        *args,
    ]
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


class TokenMissing(InboxRejected):
    """``token_env`` is configured but the variable is empty or not set."""


_TOKENS: dict[str, str] = {}
"""Tokens taken out of this process's environment (``inbox_token``), by variable name."""


def inbox_token(cfg: InboxConfig, environ: Mapping[str, str] | None = None) -> str | None:
    """The token named by ``cfg.token_env`` (``None`` when none is configured). A configured
    but empty or missing variable raises ``TokenMissing`` naming the variable only.

    Without ``environ`` the variable is read from ``os.environ`` and then **removed** from it,
    so no child process (git included) inherits it; the value is kept in this module only
    and reaches git only through ``auth_env``. Later calls reuse the kept value."""
    if cfg.token_env is None:
        return None
    if environ is None:
        name = cfg.token_env
        taken = os.environ.pop(name, None)
        if taken is not None and taken.strip():
            _TOKENS[name] = taken
        value = _TOKENS.get(name, "").strip()
    else:
        value = environ.get(cfg.token_env, "").strip()
    if not value:
        raise TokenMissing(
            f"{cfg.token_env} is empty or not set: the inbox is not pulled and no results "
            "are pushed"
        )
    if any(ord(c) < 33 or ord(c) == 127 for c in value):
        raise TokenMissing(f"{cfg.token_env} holds whitespace or control characters")
    return value


def _auth_header(token: str) -> str:
    raw = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")
    return f"AUTHORIZATION: basic {raw}"


def auth_env(url: str, token: str | None) -> dict[str, str]:
    """Environment config that sends ``token`` as an ``http.extraheader`` to github.com
    only; empty without a token or for any URL other than ``https://github.com/<o>/<r>.git``."""
    if token is None or not _GITHUB_REPO.match(url):
        return {}
    return {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"http.{GITHUB_PREFIX}.extraheader",
        "GIT_CONFIG_VALUE_0": _auth_header(token),
    }


def _scrub(text: str, secrets: set[str], replacement: str) -> str:
    for secret in sorted(secrets - {""}, key=len, reverse=True):
        text = text.replace(secret, replacement)
    return text


def authenticated_git(url: str, token: str | None) -> Git:
    """``run_git`` with the token header for ``url`` (see ``auth_env``); its failures never
    carry the token, the header or the header's base64 value."""
    extra = auth_env(url, token)
    if not extra:
        return run_git
    header = extra["GIT_CONFIG_VALUE_0"]
    secrets = {str(token), header, header.split(" ", 2)[-1]}

    def run(args: Sequence[str], cwd: Path | None) -> str:
        try:
            return run_git(args, cwd, extra)
        except GitFailed as exc:
            raise GitFailed(_scrub(str(exc), secrets, REDACTED_TOKEN)) from None

    return run


def inbox_git(cfg: InboxConfig, environ: Mapping[str, str] | None = None) -> Git:
    """The git runner for ``cfg``: with the configured token (``TokenMissing`` when it is
    configured but not set) or plain ``run_git``."""
    if cfg.url is None:
        return run_git
    return authenticated_git(cfg.url, inbox_token(cfg, environ))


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
    if "?" in url or "#" in url:
        raise InboxRejected("inbox url must not carry a query or a fragment")
    if "@" in parts.netloc or parts.username is not None or parts.password is not None:
        raise InboxRejected("inbox url must not carry credentials")
    if parts.scheme == "https" and not parts.hostname:
        raise InboxRejected("inbox https url needs a host")
    if parts.scheme == "file" and parts.netloc not in {"", "localhost"}:
        raise InboxRejected("inbox file url must be local")
    return url


def _redacting(git: Git, url: str) -> Git:
    """``git`` whose failures never name the inbox URL (or its host)."""
    secrets = {url, url.rstrip("/"), url.removesuffix(".git")}
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.hostname:
        secrets.add(parts.hostname)
    elif parts.scheme == "file":
        secrets.add(parts.path)
    secrets -= {"", "/"}

    def run(args: Sequence[str], cwd: Path | None) -> str:
        try:
            return git(args, cwd)
        except GitFailed as exc:
            text = _scrub(str(exc), secrets, REDACTED)
            raise GitFailed("".join(c if c.isprintable() else " " for c in text)) from None

    return run


def pull(cfg: InboxConfig, git: Git = run_git) -> Pulled:
    """Clone the inbox (shallow) when the checkout is missing, else fetch the branch tip and
    hard-reset to it (the checkout is never edited by hand; untracked files are removed)."""
    url = _validated_url(cfg.url)
    git = _redacting(git, url)
    root, branch = Path(cfg.checkout), cfg.branch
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
        git(["reset", "--hard", f"refs/remotes/origin/{branch}"], root)
        git(["clean", "-ffdxq"], root)
    else:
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
    commit = git(["rev-parse", "HEAD"], root)
    if not _COMMIT.match(commit):
        raise InboxRejected(f"git returned no commit id ({commit[:60]!r})")
    return Pulled(commit=commit, root=root)


def check_tree(root: Path, max_file_bytes: int, max_files: int = 500) -> list[str]:
    """Problems in the tree (outside ``.git``): anything but a regular ``.md`` or ``.json``
    file (suffix compared case-sensitively), a symlink, a file over ``max_file_bytes`` or one
    that is not UTF-8. More than ``max_files`` files stop the walk with that one problem.
    The runner's own ``results/`` (top level) is checked the same way, except that its files
    are counted apart (at most ``RESULTS_MAX_FILES``) and may be up to
    ``RESULTS_MAX_FILE_BYTES``; nothing in it is ever read as a hypothesis. Empty: the tree
    is acceptable."""
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a folder")
    problems: list[str] = []
    files = results_files = 0
    results = root / RESULTS_DIR
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        if here == root and ".git" in dirnames:
            dirnames.remove(".git")
        dirnames.sort()
        in_results = here == results or results in here.parents
        if in_results:
            results_files += len(filenames)
        else:
            files += len(filenames)
        if files > max_files:
            return [f"more than {max_files} files: the inbox holds at most {max_files}"]
        if results_files > RESULTS_MAX_FILES:
            return [f"more than {RESULTS_MAX_FILES} files in {RESULTS_DIR}/"]
        limit = RESULTS_MAX_FILE_BYTES if in_results else max_file_bytes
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
            elif (size := path.lstat().st_size) > limit:
                problems.append(f"{rel}: {size} bytes exceeds the limit of {limit}")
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
        if not FOLDER_NAME.match(entry.name):
            bad.append((rel, f"folder name must match {FOLDER_NAME.pattern}"))
            continue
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


def content_hash(path: Path) -> str:
    """sha256 over the relative names and bytes of the files below ``path`` (or of ``path``
    itself when it is a file); symlinks are hashed by their target text, never followed."""
    digest = hashlib.sha256()

    def add(rel: str, item: Path) -> None:
        if item.is_symlink():
            data = b"symlink:" + os.readlink(item).encode("utf-8", "surrogateescape")
        else:
            try:
                data = item.read_bytes()
            except OSError as exc:
                data = f"unreadable:{type(exc).__name__}".encode()
        name = rel.encode("utf-8", "surrogateescape")
        digest.update(b"%d:" % len(name) + name + b"%d:" % len(data) + data)

    if path.is_symlink() or not path.is_dir():
        add(path.name, path)
        return digest.hexdigest()
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        here = Path(dirpath)
        dirnames.sort()
        for name in sorted(filenames):
            add((here / name).relative_to(path).as_posix(), here / name)
        for name in dirnames:
            if (here / name).is_symlink():
                add((here / name).relative_to(path).as_posix(), here / name)
    return digest.hexdigest()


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
    refused: str | None = None
    """Set when a screen was refused: the pass stopped there (records made so far are kept;
    the next pull retries the rest)."""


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


def _needs_screen(
    item: Hypothesis | str, shipped: set[str], accepted: dict[str, HypothesisRecord]
) -> bool:
    if isinstance(item, str) or item.spec.key in shipped:
        return False
    return str(_spec_fields(item.spec)["spec_hash"]) not in accepted


def process(
    ledger: Ledger,
    pulled: Pulled,
    cfg: InboxConfig,
    screen_fn: ScreenFn,
    now: datetime,
    preflight: Preflight | None = None,
) -> InboxReport:
    """Judge the folders of ``pulled`` whose content was not judged before, at most
    ``max_hypotheses_per_pull`` of them (the rest wait for the next pull). An unchanged
    folder is skipped before the budget is counted, so it never holds back a new one. A
    commit with any file problem is rejected whole, recorded once as path ``*``.

    ``preflight`` runs once, before anything of the pass is recorded, when a folder of it
    would be screened; its ``ScreenRefused`` ends the pass with nothing recorded. A refusal
    from ``screen_fn`` itself ends the pass where it is; either way ``report.refused`` says
    why and the folders not judged are retried by the next pull."""
    report = InboxReport(commit=pulled.commit, at=now)
    prior = ledger.recorded_since(HypothesisRecord, _EPOCH)  # newest first
    done = {r.path for r in prior if r.commit == pulled.commit}
    judged = {(r.path, r.content_hash) for r in prior if r.content_hash is not None}
    first_accepted: dict[str, HypothesisRecord] = {}
    for rec in reversed(prior):
        if rec.status == "accepted" and rec.spec_hash is not None:
            first_accepted.setdefault(rec.spec_hash, rec)

    def record(path: str, status: str, reasons: list[str], extra: dict[str, Any]) -> None:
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
        if status == "accepted" and stored.spec_hash is not None:
            first_accepted.setdefault(stored.spec_hash, stored)
        report.records.append(stored)
        if status == "accepted":
            report.accepted += 1
        elif status == "rejected":
            report.rejected += 1
        else:
            report.duplicates += 1

    report.problems = check_tree(pulled.root, cfg.max_file_bytes, cfg.max_files)
    if report.problems:
        if "*" not in done:
            shown = report.problems[:PROBLEMS_RECORDED]
            if len(report.problems) > PROBLEMS_RECORDED:
                shown.append(f"... and {len(report.problems) - PROBLEMS_RECORDED} more")
            record("*", "rejected", shown, {})
        return report

    ok, bad = read_hypotheses(pulled.root)
    items: list[tuple[str, Hypothesis | str]] = [*((h.path, h) for h in ok), *bad]
    pending: list[tuple[str, Hypothesis | str, str]] = []
    for path, item in sorted(items, key=lambda x: x[0]):
        if path in done:
            continue
        digest = content_hash(pulled.root / path)
        if (path, digest) in judged:
            continue  # unchanged since it was judged: never again, whatever the verdict
        if len(pending) == cfg.max_hypotheses_per_pull:
            break  # the budget counts only folders that get a record
        pending.append((path, item, digest))

    shipped = set(library())
    if preflight is not None and any(
        _needs_screen(i, shipped, first_accepted) for _, i, _ in pending
    ):
        try:
            preflight()
        except ScreenRefused as exc:
            report.refused = str(exc)
            return report
        except Exception as exc:  # noqa: BLE001 - pass-wide setup (configs, ledger, store)
            report.refused = f"{type(exc).__name__}: {exc}"
            return report

    for path, item, digest in pending:
        if isinstance(item, str):
            record(path, "rejected", [item], {"content_hash": digest})
            continue
        extra = {**_spec_fields(item.spec), "content_hash": digest}
        if item.spec.key in shipped:
            reason = f"key {item.spec.key!r} belongs to a shipped strategy; use another key"
            record(path, "rejected", [reason], extra)
            continue
        original = first_accepted.get(str(extra["spec_hash"]))
        if original is not None:
            note = f"same spec as {original.path} (commit {original.commit[:12]})"
            record(path, "duplicate", [note], extra)
            continue
        try:
            # param_grid raises only for the pass-wide grid settings: that ends the pass
            variants = param_grid(item.spec, cfg.grid_points, cfg.max_variants)
            ids = screen_fn(item.spec, variants)
        except ScreenRefused as exc:
            report.refused = str(exc)
            break
        except (NotScreenable, MissingFeatureError) as exc:  # caused by this hypothesis
            record(path, "rejected", [f"not screenable: {exc}"[:REASON_MAX]], extra)
            continue
        except Exception as exc:  # noqa: BLE001 - anything else is not the hypothesis's fault
            # The message may quote inbox text (a key): it goes to the log, not to an alert.
            _log.warning("inbox pass stopped at %s", path, exc_info=True)
            report.refused = f"screening stopped by {type(exc).__name__}; the next pull retries"
            break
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


_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>#|!~])")


def _flat(value: object) -> str:
    """One line: control characters (newlines included) become spaces."""
    return "".join(c if c.isprintable() else " " for c in str(value))


def _md(value: object) -> str:
    """Inbox-derived text as inert markdown: one line, markdown punctuation escaped."""
    return _MD_SPECIAL.sub(r"\\\1", _flat(value))


def _code(value: object) -> str:
    """Inbox-derived text inside a code span: one line, no backtick to close the span."""
    return _flat(value).replace("`", "'")


def _markdown(body: dict[str, Any]) -> str:
    lines = [
        f"# Research inbox {body['date']}",
        "",
        f"Commit `{_code(body['commit'])}`: {body['counts']['accepted']} accepted, "
        f"{body['counts']['rejected']} rejected, {body['counts']['duplicates']} duplicate.",
        "",
    ]
    if body["problems"]:
        lines += ["## Commit rejected", *(f"- {_md(p)}" for p in body["problems"]), ""]
    for h in body["hypotheses"]:
        lines += [f"## {_md(h['path'])}: {h['status']}", ""]
        lines += [f"- reason: {_md(r)}" for r in h["reasons"]]
        if h["family"]:
            lines.append(
                f"- family: `{_code(h['family'])}`; evidence label: {_md(h['evidence_label'])}"
            )
        lines += [f"- source: {_md(s.get('title'))}" for s in h["sources"]]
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
                f"over {_md(best['standalone']['trades'])} trades "
                f"(trial `{_code(best['trial_id'])}`)"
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


def _screen_range(
    ledger: Ledger, store: ResearchStore, start: date, now: datetime
) -> tuple[datetime, datetime, list[str]]:
    """``(first, end, symbols)`` of a screen at ``now``, or ``ScreenRefused``: no holdout
    anchor, ``start`` not before the in-sample end, no universe members."""
    end = in_sample_end(ledger, now)  # before any data is read
    first = datetime(start.year, start.month, start.day, tzinfo=UTC)
    if first >= end:
        raise ScreenRefused(f"start {first:%Y-%m-%d} is not before the in-sample end")
    symbols = uni.universe_members(store)
    if not symbols:
        raise ScreenRefused("no universe members yet: run research universe first")
    return first, end, symbols


@dataclass(frozen=True)
class _PassSetup:
    """What every screen of one pass shares, loaded once."""

    now: datetime
    first: datetime
    end: datetime
    symbols: list[str]
    settings: ResearchSettings
    regime_cfg: RegimeConfig


class InboxScreener:
    """The screener as ``process`` uses it (a ``ScreenFn``): the in-sample range from
    ``start`` to the holdout window in force, over the stored universe members, every variant
    registered as a trial.

    ``preflight`` (a ``Preflight``) checks the refusals (no holdout anchor, a range into the
    holdout, an empty universe: ``ScreenRefused``) and loads the research settings and the
    regime config once for the pass; an unusable file raises there, before anything is
    recorded. The screens of the pass then reuse that setup. Without a preflight each screen
    sets itself up. Only errors caused by the spec become ``NotScreenable``."""

    def __init__(
        self,
        ledger: Ledger,
        store: ResearchStore,
        config_dir: Path,
        reports_dir: Path,
        start: date,
        *,
        jobs: int = 1,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._ledger = ledger
        self._store = store
        self._config_dir = config_dir
        self._reports_dir = reports_dir
        self._start = start
        self._jobs = jobs
        self._clock = clock
        self._setup: _PassSetup | None = None

    def _load(self) -> _PassSetup:
        now = self._clock()
        first, end, symbols = _screen_range(self._ledger, self._store, self._start, now)
        intelligence = self._config_dir / "intelligence"
        settings = load_research_settings(intelligence / "research.yaml")
        regime_cfg = load_regime_config(intelligence / "regime.yaml")
        return _PassSetup(now, first, end, symbols, settings, regime_cfg)

    def preflight(self) -> None:
        self._setup = None  # a failed preflight leaves no stale setup behind
        self._setup = self._load()

    def __call__(self, doc: GrammarSpec, variants: list[dict[str, float]]) -> list[str]:
        setup = self._setup if self._setup is not None else self._load()
        try:
            features = compile_spec(doc).features
            for variant in variants:  # the grammar's parameter checks, before any data is read
                registry_item(doc, variant, setup.now)
        except ValueError as exc:
            raise NotScreenable(str(exc)) from exc
        state = sorted(c for c in features if c.startswith("st_"))
        calendar = [c for c in state if c in CALENDAR_COLUMNS]
        if calendar:
            raise NotScreenable(f"{CALENDAR_NEEDS_EVENTS}: {', '.join(calendar)}")
        try:
            bases = load_bases(
                self._store,
                setup.symbols,
                setup.first,
                setup.end,
                setup.end,
                setup.regime_cfg,
                state,
            )
            screened = screen(
                self._ledger,
                bases,
                doc,
                variants,
                start=setup.first,
                end=setup.end,
                costs=research_costs(setup.settings),
                settings=setup.settings,
                regime_cfg=setup.regime_cfg,
                reports_dir=self._reports_dir,
                runs_dir=self._reports_dir.parent / "runs",  # <reports>/runs: the dashboard
                now=setup.now,
                jobs=self._jobs,
            )
        except MissingFeatureError as exc:
            raise NotScreenable(str(exc)) from exc
        return [str(v.trial.id) for v in screened]


def build_screen_fn(
    ledger: Ledger,
    store: ResearchStore,
    config_dir: Path,
    reports_dir: Path,
    start: date,
    *,
    jobs: int = 1,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> InboxScreener:
    """The screener for ``process``; pass its ``preflight`` to ``process`` as well."""
    return InboxScreener(ledger, store, config_dir, reports_dir, start, jobs=jobs, clock=clock)

"""The hypothesis inbox: git pull of a data-only repository, file checks, parsing, and the
runner's verdicts. Repositories are built locally under ``tmp_path``; no network, and nothing
from the inbox is ever imported or executed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import trading_system.__main__ as cli
import trading_system.research.inbox as inbox
from research.inboxkit import Screen, commit, config, git, hypothesis, make_repo, spec_dict, write
from trading_system.domain.research import HypothesisRecord
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.research.inbox import (
    InboxConfig,
    InboxRejected,
    NotScreenable,
    Pulled,
    check_tree,
    load_inbox_config,
    process,
    pull,
    read_hypotheses,
    run_git,
    write_results,
)
from trading_system.research.screener.run import param_grid
from trading_system.research.screener.trials import ScreenRefused
from trading_system.strategies.grammar.compile import MissingFeatureError

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / "docs" / "research" / "inbox-template"
NOW = datetime(2026, 12, 21, 6, 0, tzinfo=UTC)
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    url = f"sqlite:///{tmp_path / 'l.db'}"
    run_migrations(url)
    engine = make_engine(url)
    yield Ledger(engine)
    engine.dispose()


def records(ledger: Ledger) -> list[HypothesisRecord]:
    return sorted(ledger.recorded_since(HypothesisRecord, EPOCH), key=lambda r: r.path)


# --- config ------------------------------------------------------------------------------


def test_shipped_config_is_the_owner_inbox_with_a_token() -> None:
    """Owner decision D-66 (2026-12-23): the private GitHub inbox, reached with a token."""
    cfg = load_inbox_config(ROOT / "config" / "research" / "inbox.yaml")
    assert cfg.url == "https://github.com/melsiesytech/trading-research-inbox.git"
    assert cfg.token_env == "INBOX_GITHUB_TOKEN"
    assert cfg.push_checkout == Path("user_data/marketdata/inbox-results")
    assert cfg.push_checkout != Path(cfg.checkout)
    assert cfg.branch == "main" and cfg.max_files == 500
    assert (cfg.max_file_bytes, cfg.max_hypotheses_per_pull) == (262144, 20)
    assert (cfg.grid_points, cfg.max_variants) == (3, 81)


@pytest.mark.parametrize("branch", ["-x", "a b", "a;b", "", "a..b"])
def test_bad_branch_refused(tmp_path: Path, branch: str) -> None:
    with pytest.raises(ValueError, match="branch"):
        config(tmp_path, None, branch=branch)


# --- pull --------------------------------------------------------------------------------


def test_pull_clones_then_fast_forwards(tmp_path: Path) -> None:
    origin = make_repo(tmp_path / "origin")
    hypothesis(origin, "a")
    first = commit(origin)
    cfg = config(tmp_path, str(origin))
    pulled = pull(cfg)
    assert pulled.commit == first and pulled.root == Path(cfg.checkout)
    assert (pulled.root / "hypotheses" / "a" / "spec.json").is_file()
    hypothesis(origin, "b")
    second = commit(origin)
    again = pull(cfg)
    assert again.commit == second
    assert (again.root / "hypotheses" / "b" / "spec.json").is_file()
    assert pull(cfg).commit == second  # nothing new: the same commit


def test_pull_follows_force_push_and_drops_untracked(tmp_path: Path) -> None:
    origin = make_repo(tmp_path / "origin")
    hypothesis(origin, "a")
    commit(origin)
    cfg = config(tmp_path, str(origin))
    pulled = pull(cfg)
    write(pulled.root, "hypotheses/x/evil.py", "print(1)")  # never edited by hand: removed
    git(origin, "commit", "-q", "--amend", "-m", "rewritten")
    new = git(origin, "rev-parse", "HEAD")
    again = pull(cfg)
    assert again.commit == new
    assert not (again.root / "hypotheses" / "x").exists()


def test_pull_accepts_file_url(tmp_path: Path) -> None:
    origin = make_repo(tmp_path / "origin")
    hypothesis(origin, "a")
    head = commit(origin)
    assert pull(config(tmp_path, origin.as_uri())).commit == head


@pytest.mark.parametrize(
    "url",
    [
        "ssh://git@example.com/x.git",
        "git@example.com:x/y.git",
        "git://example.com/x.git",
        "http://example.com/x.git",
        "ext::sh -c touch% /tmp/pwned",
        "relative/path",
        "./relative",
        "-oProxyCommand=x",
        "https://user:pw@example.com/x.git",
        "https://user@example.com/x.git",
        "https://:pw@example.com/x.git",
        "file://user@/tmp/x",
        "https:///nohost",
        "file://host/tmp/x",
        "",
        "https://example.com/x.git?token=abc",
        "https://example.com/x.git#frag",
        "https://example.com/x.git?",
        "file:///tmp/x?y",
    ],
)
def test_url_scheme_and_credentials_refused(tmp_path: Path, url: str) -> None:
    calls: list[Sequence[str]] = []

    def fake(args: Sequence[str], cwd: Path | None) -> str:
        calls.append(args)
        return ""

    with pytest.raises(InboxRejected):
        pull(config(tmp_path, url), fake)
    assert calls == []


def test_pull_with_unconfigured_url_refused(tmp_path: Path) -> None:
    with pytest.raises(InboxRejected, match="not configured"):
        pull(config(tmp_path, None), lambda *_: "")


def test_pull_https_url_reaches_git_without_a_shell(tmp_path: Path) -> None:
    calls: list[tuple[Sequence[str], Path | None]] = []

    def fake(args: Sequence[str], cwd: Path | None) -> str:
        calls.append((args, cwd))
        return "a" * 40

    cfg = config(tmp_path, "https://example.com/inbox.git")
    pulled = pull(cfg, fake)
    assert pulled.commit == "a" * 40
    first = calls[0][0]
    assert first[0] == "clone" and "--" in first and "https://example.com/inbox.git" in first
    assert all(isinstance(a, str) for args, _ in calls for a in args)


def test_pull_is_shallow_and_never_a_local_clone(tmp_path: Path) -> None:
    origin = make_repo(tmp_path / "origin")
    hypothesis(origin, "a")
    commit(origin)
    hypothesis(origin, "b")
    commit(origin)
    for i, url in enumerate((str(origin), origin.as_uri())):
        cfg = config(tmp_path / str(i), url)
        pulled = pull(cfg)
        assert git(pulled.root, "rev-parse", "--is-shallow-repository") == "true"
        assert git(pulled.root, "rev-list", "--count", "HEAD") == "1"
        objects = pulled.root / ".git" / "objects" / "info" / "alternates"
        assert not objects.exists()
        hypothesis(origin, f"c{i}")
        commit(origin)
        assert pull(cfg).commit == git(origin, "rev-parse", "HEAD")
        assert git(pulled.root, "rev-list", "--count", "HEAD") == "1"


@pytest.mark.parametrize(
    ("url", "local"),
    [("/srv/inbox", True), ("file:///srv/inbox", True), ("https://example.com/x.git", False)],
)
def test_pull_arguments(tmp_path: Path, url: str, local: bool) -> None:
    calls: list[Sequence[str]] = []

    def fake(args: Sequence[str], cwd: Path | None) -> str:
        calls.append(args)
        return "a" * 40

    cfg = config(tmp_path, url)
    pull(cfg, fake)
    clone = calls[0]
    assert clone[0] == "clone" and "--depth" in clone
    assert clone[clone.index("--depth") + 1] == "1"
    assert ("--no-local" in clone) is local
    assert clone.index("--") < clone.index(url)
    (Path(cfg.checkout) / ".git").mkdir(parents=True)
    calls.clear()
    pull(cfg, fake)
    fetch = next(c for c in calls if c[0] == "fetch")
    assert fetch[fetch.index("--depth") + 1] == "1"


def test_git_failure_messages_do_not_carry_the_url(tmp_path: Path) -> None:
    url = "https://inbox.example.com/team/secret-inbox.git"

    def fake(args: Sequence[str], cwd: Path | None) -> str:
        raise inbox.GitFailed(
            f"git {args[0]} failed (exit 128): fatal: repository '{url}/' not found; "
            "fatal: unable to access 'https://inbox.example.com/team/secret-inbox/'"
        )

    with pytest.raises(inbox.GitFailed) as err:
        pull(config(tmp_path, url), fake)
    text = str(err.value)
    assert "inbox.example.com" not in text and "secret-inbox" not in text
    assert "<inbox url>" in text and text.startswith("git clone failed")
    missing = tmp_path / "private-place" / "repo"
    with pytest.raises(inbox.GitFailed) as err:
        pull(config(tmp_path, str(missing)))
    assert "private-place" not in str(err.value)


def test_pull_bad_commit_output_refused(tmp_path: Path) -> None:
    with pytest.raises(InboxRejected, match="commit"):
        pull(config(tmp_path, "https://example.com/x.git"), lambda *_: "not-a-sha")


def test_run_git_failure_and_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    real = subprocess.run

    def spy(cmd: list[str], **kw: Any) -> Any:
        seen.update(kw, cmd=cmd)
        return real(cmd, **kw)

    monkeypatch.setattr(subprocess, "run", spy)
    assert run_git(["--version"], None).startswith("git version")
    assert seen["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert seen["timeout"] == 120 and not seen.get("shell")
    assert seen["cmd"][0] == "git"
    with pytest.raises(inbox.GitFailed, match="rev-parse"):
        run_git(["rev-parse", "HEAD"], tmp_path)  # not a repository


def test_run_git_timeout_is_a_git_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise subprocess.TimeoutExpired("git", 120)

    monkeypatch.setattr(subprocess, "run", boom)
    with pytest.raises(inbox.GitFailed, match="timed out"):
        run_git(["fetch"], None)


# --- check_tree --------------------------------------------------------------------------


def test_clean_tree_has_no_problems(tmp_path: Path) -> None:
    hypothesis(tmp_path, "a")
    write(tmp_path, "README.md", "hello")
    git(tmp_path, "init", "-q")  # .git is not checked
    assert check_tree(tmp_path, 262144) == []


def test_non_md_json_rejects_commit(tmp_path: Path) -> None:
    hypothesis(tmp_path, "a")
    write(tmp_path, "hypotheses/a/helper.py", "import os\n")
    problems = check_tree(tmp_path, 262144)
    assert len(problems) == 1 and "helper.py" in problems[0]


@pytest.mark.parametrize(
    "name", ["spec.JSON", "notes.MD", "Spec.Json", "noext", ".json", "a.json.py"]
)
def test_suffix_check_is_case_sensitive(tmp_path: Path, name: str) -> None:
    write(tmp_path, f"hypotheses/a/{name}", "{}")
    problems = check_tree(tmp_path, 262144)
    assert len(problems) == 1 and name in problems[0]


def test_symlink_rejects_commit(tmp_path: Path) -> None:
    hypothesis(tmp_path, "a")
    (tmp_path / "hypotheses" / "a" / "link.json").symlink_to("spec.json")
    (tmp_path / "dirlink").symlink_to(tmp_path / "hypotheses", target_is_directory=True)
    problems = check_tree(tmp_path, 262144)
    assert len(problems) == 2 and all("symlink" in p for p in problems)


def test_oversized_file_rejects_commit(tmp_path: Path) -> None:
    write(tmp_path, "hypotheses/a/spec.json", "x" * 101)
    write(tmp_path, "hypotheses/a/ok.md", "x" * 100)
    problems = check_tree(tmp_path, 100)
    assert len(problems) == 1 and "spec.json" in problems[0] and "101" in problems[0]


def test_non_utf8_file_rejects_commit(tmp_path: Path) -> None:
    write(tmp_path, "hypotheses/a/rationale.md", b"\xff\xfe bad")
    problems = check_tree(tmp_path, 262144)
    assert len(problems) == 1 and "UTF-8" in problems[0]


def test_too_many_files_reject_the_commit(tmp_path: Path) -> None:
    for i in range(6):
        write(tmp_path, f"notes/n{i}.md", "x")
    assert check_tree(tmp_path, 262144, max_files=6) == []
    problems = check_tree(tmp_path, 262144, max_files=5)
    assert problems == ["more than 5 files: the inbox holds at most 5"]


def test_too_many_files_reject_the_commit_in_process(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    hypothesis(repo, "b")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo, max_files=3)
    screen = Screen()
    report = process(ledger, pulled, cfg, screen, NOW)
    assert screen.calls == [] and report.problems == [
        "more than 3 files: the inbox holds at most 3"
    ]
    (rec,) = records(ledger)
    assert rec.path == "*" and rec.status == "rejected"


def test_git_directory_is_not_checked(tmp_path: Path) -> None:
    write(tmp_path, ".git/objects/ab/cdef", b"\x00\xff")
    write(tmp_path, ".git/HEAD", "ref")
    assert check_tree(tmp_path, 10) == []


# --- read_hypotheses ---------------------------------------------------------------------


def test_read_hypotheses_valid_and_rejected(tmp_path: Path) -> None:
    hypothesis(tmp_path, "good")
    write(tmp_path, "hypotheses/no-rationale/spec.json", json.dumps(spec_dict("nr")))
    write(tmp_path, "hypotheses/no-spec/rationale.md", "words")
    write(tmp_path, "hypotheses/empty-rationale/spec.json", json.dumps(spec_dict("er")))
    write(tmp_path, "hypotheses/empty-rationale/rationale.md", "  \n")
    write(tmp_path, "hypotheses/loose.json", "{}")
    write(tmp_path, "hypotheses/bad-json/spec.json", "{not json")
    write(tmp_path, "hypotheses/bad-json/rationale.md", "words")
    write(tmp_path, "hypotheses/deep/spec.json", "[" * 100000)
    write(tmp_path, "hypotheses/deep/rationale.md", "words")
    ok, bad = read_hypotheses(tmp_path)
    assert [h.path for h in ok] == ["hypotheses/good"]
    assert ok[0].spec.key == "good" and ok[0].rationale.startswith("# why")
    reasons = dict(bad)
    assert set(reasons) == {
        "hypotheses/no-rationale",
        "hypotheses/no-spec",
        "hypotheses/empty-rationale",
        "hypotheses/loose.json",
        "hypotheses/bad-json",
        "hypotheses/deep",
    }
    assert "rationale.md" in reasons["hypotheses/no-rationale"]
    assert "spec.json" in reasons["hypotheses/no-spec"]
    assert "rationale.md" in reasons["hypotheses/empty-rationale"]
    assert "folder" in reasons["hypotheses/loose.json"]


@pytest.mark.parametrize(
    "name", ["Upper", "a b", "-dash", ".dot", "_under", "x" * 81, "bad\nname", "tick`s", "é"]
)
def test_folder_names_outside_the_pattern_are_rejected(tmp_path: Path, name: str) -> None:
    hypothesis(tmp_path, name, spec_dict("named"))
    hypothesis(tmp_path, "fine-name_1.2", spec_dict("fine"))
    hypothesis(tmp_path, "x" * 80, spec_dict("long"))
    ok, bad = read_hypotheses(tmp_path)
    assert sorted(h.path for h in ok) == ["hypotheses/fine-name_1.2", f"hypotheses/{'x' * 80}"]
    ((path, reason),) = bad
    assert path == f"hypotheses/{name}" and "folder name" in reason


def test_content_hash_covers_names_and_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hypothesis(tmp_path / "one", "a")
    hypothesis(tmp_path / "two", "a")
    first = inbox.content_hash(tmp_path / "one" / "hypotheses" / "a")
    assert first == inbox.content_hash(tmp_path / "two" / "hypotheses" / "a")  # path-free
    folder = tmp_path / "two" / "hypotheses" / "a"
    write(folder, "deeper/notes.md", "x")
    second = inbox.content_hash(folder)
    assert second != first
    (folder / "deeper" / "notes.md").rename(folder / "deeper" / "other.md")
    assert inbox.content_hash(folder) not in {first, second}  # a name is content too
    loose = tmp_path / "loose.json"
    loose.write_text("{}")
    assert inbox.content_hash(loose) != inbox.content_hash(folder)
    (folder / "link.json").symlink_to("spec.json")  # hashed by its target text, not followed
    (folder / "dirlink").symlink_to(tmp_path / "one", target_is_directory=True)
    linked = inbox.content_hash(folder)
    real = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        if self.name == "rationale.md":
            raise PermissionError("denied")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert inbox.content_hash(folder) != linked


def test_read_hypotheses_without_a_hypotheses_folder(tmp_path: Path) -> None:
    write(tmp_path, "README.md", "x")
    assert read_hypotheses(tmp_path) == ([], [])


def test_every_hypothesis_has_sources_and_label(tmp_path: Path) -> None:
    no_sources = spec_dict("ns")
    del no_sources["sources"]
    no_label = spec_dict("nl")
    del no_label["evidence_label"]
    bad_label = spec_dict("bl", evidence_label="owner decision")
    empty_sources = spec_dict("es", sources=[])
    for name, data in (
        ("ns", no_sources),
        ("nl", no_label),
        ("bl", bad_label),
        ("es", empty_sources),
    ):
        hypothesis(tmp_path, name, data)
    ok, bad = read_hypotheses(tmp_path)
    assert ok == []
    reasons = dict(bad)
    assert "sources" in reasons["hypotheses/ns"]
    assert "evidence_label" in reasons["hypotheses/nl"]
    assert "evidence_label" in reasons["hypotheses/bl"]
    assert "sources" in reasons["hypotheses/es"]
    assert all(len(r) <= 1000 for r in reasons.values())


def test_inbox_content_never_imported(tmp_path: Path) -> None:
    marker = tmp_path / "pwned-by-inbox"
    payload = f"import os; os.system('touch {marker}')\n__import__('antigravity')\n"
    write(tmp_path, "hypotheses/py/spec.json", payload)
    write(tmp_path, "hypotheses/py/rationale.md", "words")
    write(tmp_path, "hypotheses/py/spec.py", payload)  # not even looked at by the reader
    before = set(sys.modules)
    ok, bad = read_hypotheses(tmp_path)
    assert ok == [] and [p for p, _ in bad] == ["hypotheses/py"]
    assert set(sys.modules) == before
    assert "antigravity" not in sys.modules
    assert not marker.exists()


# --- process -----------------------------------------------------------------------------


def pulled_from(tmp_path: Path, repo: Path, **over: Any) -> tuple[InboxConfig, Pulled]:
    cfg = config(tmp_path, str(repo), **over)
    return cfg, pull(cfg)


def test_process_accepts_and_screens(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    sha = commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    screen = Screen()
    report = process(ledger, pulled, cfg, screen, NOW)
    assert (report.commit, report.accepted, report.rejected, report.duplicates) == (sha, 1, 0, 0)
    assert report.screened == [f"a-{i}" for i in range(81)] and report.problems == []
    (rec,) = records(ledger)
    assert (rec.status, rec.path, rec.commit, rec.key) == ("accepted", "hypotheses/a", sha, "a")
    assert rec.family == "trigger=rsi_cross_up|filters=h4_uptrend"
    assert rec.evidence_label == "assumption" and rec.reasons == []
    assert rec.spec_hash and len(rec.spec_hash) == 64
    assert rec.mechanism and rec.market_state and rec.market_state["regimes"] == ["TREND_UP"]
    assert rec.sources[0]["title"] == "Strategy baselines, section 1"
    assert rec.recorded_at == NOW


def test_grid_uses_inbox_config(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo, max_variants=10)
    screen = Screen()
    report = process(ledger, pulled, cfg, screen, NOW)
    doc, variants = screen.calls[0]
    assert variants == param_grid(doc, 3, 10) and len(variants) == 10
    assert len(report.screened) == 10


def test_non_md_json_commit_is_one_rejected_record(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    write(repo, "hypotheses/a/run.py", "print(1)")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    screen = Screen()
    report = process(ledger, pulled, cfg, screen, NOW)
    assert screen.calls == [] and report.accepted == 0 and report.rejected == 1
    assert len(report.problems) == 1 and "run.py" in report.problems[0]
    (rec,) = records(ledger)
    assert rec.path == "*" and rec.status == "rejected" and "run.py" in rec.reasons[0]
    assert process(ledger, pulled, cfg, screen, NOW).rejected == 0  # once
    assert len(records(ledger)) == 1


def test_tree_problems_are_capped_in_the_record(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    for i in range(80):
        write(repo, f"junk/f{i}.txt", "x")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    report = process(ledger, pulled, cfg, Screen(), NOW)
    (rec,) = records(ledger)
    assert len(report.problems) == 80 and len(rec.reasons) == 51
    assert rec.reasons[-1] == "... and 30 more"


def test_duplicate_hypothesis_not_rescreened(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    screen = Screen()
    process(ledger, pulled, cfg, screen, NOW)
    write(repo, "hypotheses/again/spec.json", (repo / "hypotheses/a/spec.json").read_text())
    write(repo, "hypotheses/again/rationale.md", "same thing, new folder")
    commit(repo)
    pulled = pull(cfg)
    report = process(ledger, pulled, cfg, screen, NOW)
    assert (report.accepted, report.duplicates, report.screened) == (0, 1, [])
    assert len(screen.calls) == 1  # the first one only
    dup = next(r for r in records(ledger) if r.path == "hypotheses/again")
    assert dup.status == "duplicate" and "hypotheses/a" in dup.reasons[0]
    # an unchanged folder in a later commit is not recorded again
    write(repo, "README.md", "later")
    commit(repo)
    report = process(ledger, pull(cfg), cfg, screen, NOW)
    assert (report.accepted, report.rejected, report.duplicates) == (0, 0, 0)
    assert len(records(ledger)) == 2


def test_duplicate_inside_one_pull(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    write(repo, "hypotheses/b/spec.json", (repo / "hypotheses/a/spec.json").read_text())
    write(repo, "hypotheses/b/rationale.md", "copy")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    screen = Screen()
    report = process(ledger, pulled, cfg, screen, NOW)
    assert (report.accepted, report.duplicates) == (1, 1) and len(screen.calls) == 1


def test_same_commit_processed_once(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    write(repo, "hypotheses/bad/spec.json", "{}")
    write(repo, "hypotheses/bad/rationale.md", "x")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    screen = Screen()
    first = process(ledger, pulled, cfg, screen, NOW)
    assert (first.accepted, first.rejected) == (1, 1)
    again = process(ledger, pulled, cfg, screen, NOW)
    assert (again.accepted, again.rejected, again.duplicates, again.screened) == (0, 0, 0, [])
    assert len(screen.calls) == 1 and len(records(ledger)) == 2


def test_changed_rejection_is_recorded_again(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    write(repo, "hypotheses/bad/spec.json", "{}")
    write(repo, "hypotheses/bad/rationale.md", "x")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    process(ledger, pulled, cfg, Screen(), NOW)
    write(repo, "hypotheses/bad/spec.json", '{"grammar": "1.0"}')
    commit(repo)
    report = process(ledger, pull(cfg), cfg, Screen(), NOW)
    assert report.rejected == 1 and len(records(ledger)) == 2


def test_limit_per_pull_leaves_the_rest_for_the_next(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    for name in ("a", "b", "c"):
        hypothesis(repo, name)
    write(repo, "hypotheses/bad/spec.json", "{}")
    write(repo, "hypotheses/bad/rationale.md", "x")
    sha = commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo, max_hypotheses_per_pull=2)
    screen = Screen()
    one = process(ledger, pulled, cfg, screen, NOW)
    assert one.accepted + one.rejected == 2  # hypotheses/a and hypotheses/b
    two = process(ledger, pull(cfg), cfg, screen, NOW)
    assert two.commit == sha and two.accepted + two.rejected == 2
    three = process(ledger, pull(cfg), cfg, screen, NOW)
    assert three.accepted + three.rejected + three.duplicates == 0
    assert [r.path for r in records(ledger)] == [
        "hypotheses/a",
        "hypotheses/b",
        "hypotheses/bad",
        "hypotheses/c",
    ]


def test_missing_feature_is_rejected_and_others_continue(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    for name in ("a", "b", "c"):
        hypothesis(repo, name)
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    screen = Screen({"b": MissingFeatureError("spec reads st_x, which the store lacks")})
    report = process(ledger, pulled, cfg, screen, NOW)
    assert (report.accepted, report.rejected) == (2, 1)
    by_path = {r.path: r for r in records(ledger)}
    b = by_path["hypotheses/b"]
    assert b.status == "rejected" and "st_x" in b.reasons[0] and "not screenable" in b.reasons[0]
    assert b.spec_hash and b.family  # the spec itself was fine
    assert by_path["hypotheses/c"].status == "accepted"
    assert not any(t.startswith("b-") for t in report.screened)


def test_not_screenable_from_screen_is_rejected(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    report = process(ledger, pulled, cfg, Screen({"a": NotScreenable("param out of bounds")}), NOW)
    assert report.rejected == 1 and "out of bounds" in records(ledger)[0].reasons[0]


@pytest.mark.parametrize(
    "error", [ValueError("research.yaml unusable"), OSError("store unreadable"), KeyError("x")]
)
def test_other_errors_from_screen_end_the_pass(
    tmp_path: Path, ledger: Ledger, error: Exception
) -> None:
    repo = make_repo(tmp_path / "origin")
    for name in ("a", "b", "c"):
        hypothesis(repo, name)
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    screen = Screen({"b": error})
    report = process(ledger, pulled, cfg, screen, NOW, preflight=lambda: None)
    assert report.refused is not None and type(error).__name__ in report.refused
    assert "unusable" not in report.refused and "unreadable" not in report.refused  # no text
    assert [r.path for r in records(ledger)] == ["hypotheses/a"]  # b is not rejected
    assert [d.key for d, _ in screen.calls] == ["a", "b"]  # c is never screened
    later = process(ledger, pulled, cfg, Screen(), NOW)  # the next pull retries b and c
    assert [r.path for r in later.records] == ["hypotheses/b", "hypotheses/c"]
    assert later.accepted == 2


def test_unusable_preflight_setup_ends_the_pass_with_nothing_recorded(
    tmp_path: Path, ledger: Ledger
) -> None:
    cfg, pulled = multi(tmp_path)

    def broken() -> None:
        raise ValueError("research.yaml is not valid YAML")

    screen = Screen()
    report = process(ledger, pulled, cfg, screen, NOW, preflight=broken)
    assert report.refused == "ValueError: research.yaml is not valid YAML"
    assert report.records == [] and records(ledger) == [] and screen.calls == []


def test_screen_refused_stops_the_pass_and_records_nothing(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    report = process(ledger, pulled, cfg, Screen({"a": ScreenRefused("no holdout anchor")}), NOW)
    assert report.refused == "no holdout anchor" and report.records == []
    assert records(ledger) == []
    # retried on the next pull once the refusal is gone
    assert process(ledger, pulled, cfg, Screen(), NOW).accepted == 1


def multi(tmp_path: Path) -> tuple[InboxConfig, Pulled]:
    repo = make_repo(tmp_path / "origin")
    for name in ("a", "b", "c"):
        hypothesis(repo, name)
    write(repo, "hypotheses/bad/spec.json", "{}")
    write(repo, "hypotheses/bad/rationale.md", "x")
    commit(repo)
    return pulled_from(tmp_path, repo)


def test_preflight_refusal_records_nothing_in_a_multi_folder_commit(
    tmp_path: Path, ledger: Ledger
) -> None:
    cfg, pulled = multi(tmp_path)
    calls: list[int] = []

    def refuse() -> None:
        calls.append(1)
        raise ScreenRefused("no universe members yet")

    screen = Screen()
    report = process(ledger, pulled, cfg, screen, NOW, preflight=refuse)
    assert report.refused == "no universe members yet" and calls == [1]
    assert report.records == [] and records(ledger) == [] and screen.calls == []
    again = process(ledger, pulled, cfg, screen, NOW, preflight=lambda: None)
    assert (again.accepted, again.rejected, again.refused) == (3, 1, None)


def test_preflight_runs_once_and_only_when_something_is_screened(
    tmp_path: Path, ledger: Ledger
) -> None:
    cfg, pulled = multi(tmp_path)
    calls: list[int] = []
    process(ledger, pulled, cfg, Screen(), NOW, preflight=lambda: calls.append(1))
    assert calls == [1]
    repo = tmp_path / "origin"
    write(repo, "hypotheses/bad/spec.json", '{"grammar": "1.0"}')  # a rejection, no screen
    commit(repo)

    def refuse() -> None:
        raise ScreenRefused("must not be asked")

    report = process(ledger, pull(cfg), cfg, Screen(), NOW, preflight=refuse)
    assert report.rejected == 1 and report.refused is None


def test_screen_refused_mid_pass_keeps_the_records_made(tmp_path: Path, ledger: Ledger) -> None:
    cfg, pulled = multi(tmp_path)
    screen = Screen({"b": ScreenRefused("range ends after the in-sample end")})
    report = process(ledger, pulled, cfg, screen, NOW, preflight=lambda: None)
    assert report.refused == "range ends after the in-sample end"
    assert [r.path for r in report.records] == ["hypotheses/a"] == [r.path for r in records(ledger)]
    assert report.trials == {"hypotheses/a": [f"a-{i}" for i in range(81)]}
    files = write_results(report, ledger, tmp_path / "out")
    assert len(files) == 2 and "hypotheses/a" in files[0].read_text()
    later = process(ledger, pulled, cfg, Screen(), NOW)
    assert [r.path for r in later.records] == ["hypotheses/b", "hypotheses/bad", "hypotheses/c"]


def test_budget_is_not_spent_on_unchanged_folders(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    for name in ("a", "b"):
        hypothesis(repo, name)
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo, max_hypotheses_per_pull=2)
    screen = Screen()
    assert process(ledger, pulled, cfg, screen, NOW).accepted == 2  # the budget is full
    hypothesis(repo, "c")
    second = commit(repo)
    report = process(ledger, pull(cfg), cfg, screen, NOW)
    assert report.commit == second and [r.path for r in report.records] == ["hypotheses/c"]
    third = process(ledger, pull(cfg), cfg, screen, NOW)  # the same commit again
    assert third.records == [] and len(screen.calls) == 3
    for name in ("d", "e", "f"):
        hypothesis(repo, name)
    commit(repo)
    pulled = pull(cfg)
    assert [r.path for r in process(ledger, pulled, cfg, screen, NOW).records] == [
        "hypotheses/d",
        "hypotheses/e",
    ]
    assert [r.path for r in process(ledger, pulled, cfg, screen, NOW).records] == ["hypotheses/f"]
    assert process(ledger, pulled, cfg, screen, NOW).records == []


def test_key_of_a_shipped_strategy_is_refused(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "squat", spec_dict("trend-pullback"))
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    screen = Screen()
    report = process(ledger, pulled, cfg, screen, NOW)
    assert report.rejected == 1 and screen.calls == []
    assert "shipped strategy" in records(ledger)[0].reasons[0]


# --- results -----------------------------------------------------------------------------


def test_write_results(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    write(repo, "hypotheses/bad/spec.json", "{}")
    write(repo, "hypotheses/bad/rationale.md", "x")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    report = process(ledger, pulled, cfg, Screen(), NOW)
    out = tmp_path / "reports" / "research"
    files = write_results(report, ledger, out)
    assert sorted(f.name for f in files) == ["inbox-2026-12-21.json", "inbox-2026-12-21.md"]
    body = json.loads((out / "inbox-2026-12-21.json").read_text())
    assert body["commit"] == report.commit
    by_path = {h["path"]: h for h in body["hypotheses"]}
    good = by_path["hypotheses/a"]
    assert good["status"] == "accepted" and good["family"].startswith("trigger=")
    assert good["evidence_label"] == "assumption" and good["sources"][0]["title"]
    assert len(good["variants"]) == 81 and good["variants"][0]["trial_id"] == "a-0"
    assert good["variants"][0]["standalone"] is None  # the fake trial ids are not in the ledger
    assert by_path["hypotheses/bad"]["status"] == "rejected"
    md = (out / "inbox-2026-12-21.md").read_text()
    assert "hypotheses/a" in md and "accepted" in md and "rejected" in md
    # a second report on the same day does not overwrite the first
    again = write_results(report, ledger, out)
    assert {f.name for f in again}.isdisjoint({f.name for f in files})


def test_write_results_escapes_inbox_text(tmp_path: Path, ledger: Ledger) -> None:
    evil = "T`x`\n# injected heading\n<script>alert(1)</script> [link](https://e.x)"
    rec = HypothesisRecord(
        recorded_at=NOW, commit="c" * 40, path="hypotheses/we`ird\n## name", status="rejected",
        reasons=["spec.json: bad `thing`\n## also injected"], key="k", family="fam`ily\nx",
        evidence_label="assumption", sources=[{"title": evil}],
    )  # fmt: skip
    report = inbox.InboxReport(
        commit="c" * 40, rejected=1, at=NOW, records=[rec],
        problems=["notes/a`b\n# c.txt: only .md and .json files are allowed"],
    )  # fmt: skip
    md, js = write_results(report, ledger, tmp_path)
    text = md.read_text()
    lines = text.splitlines()
    assert not any(
        line.startswith(("# injected", "## also", "## name", "# c.txt")) for line in lines
    )
    assert "<script>" not in text and "\\`x\\`" in text
    assert "`fam'ily x`" in text  # a code span cannot be closed from inside
    assert json.loads(js.read_text())["hypotheses"][0]["sources"][0]["title"] == evil


def test_write_results_nothing_to_report(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    process(ledger, pulled, cfg, Screen(), NOW)
    again = process(ledger, pulled, cfg, Screen(), NOW)
    assert write_results(again, ledger, tmp_path / "out") == []
    assert not (tmp_path / "out").exists()


def test_write_results_for_a_rejected_commit(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    write(repo, "evil.py", "x")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    report = process(ledger, pulled, cfg, Screen(), NOW)
    (md, js) = write_results(report, ledger, tmp_path / "out")
    assert json.loads(js.read_text())["problems"] == report.problems
    assert "evil.py" in md.read_text()


# --- template and CLI --------------------------------------------------------------------


def test_inbox_template_passes_checks() -> None:
    assert check_tree(TEMPLATE, 262144) == []
    ok, bad = read_hypotheses(TEMPLATE)
    assert bad == [] and len(ok) == 1
    assert ok[0].spec.sources and ok[0].spec.evidence_label


def run_cli(capsys: Any, *argv: str) -> tuple[int, dict[str, Any]]:
    code = cli.main(["research", "inbox", *argv])
    return code, json.loads(capsys.readouterr().out)


def test_cli_check_template(capsys: Any) -> None:
    code, out = run_cli(capsys, "check", str(TEMPLATE))
    assert code == 0 and out["problems"] == [] and out["rejected"] == []
    assert out["hypotheses"] == ["hypotheses/2026-12-14-example"]


def test_cli_check_reports_problems(tmp_path: Path, capsys: Any) -> None:
    write(tmp_path, "hypotheses/a/spec.json", "{}")
    write(tmp_path, "hypotheses/a/rationale.md", "x")
    write(tmp_path, "evil.py", "x")
    code, out = run_cli(capsys, "check", str(tmp_path))
    assert code == 1
    assert len(out["problems"]) == 1 and out["rejected"][0]["path"] == "hypotheses/a"


def test_cli_check_missing_folder(tmp_path: Path, capsys: Any) -> None:
    code, out = run_cli(capsys, "check", str(tmp_path / "nope"))
    assert code == 1 and "error" in out


def test_not_configured_is_noop(
    tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = f"sqlite:///{tmp_path / 'l.db'}"
    run_migrations(url)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.chdir(tmp_path)
    called: list[Any] = []
    monkeypatch.setattr(inbox, "run_git", lambda *a: called.append(a) or "")
    monkeypatch.setattr(inbox, "load_inbox_config", lambda _p: config(tmp_path, None))
    code, out = run_cli(capsys, "pull", "--root", str(tmp_path / "md"))
    assert code == 0 and out == {"status": "inbox not configured"} and called == []


def test_cli_pull_with_unset_token_fails_closed(
    tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shipped config names INBOX_GITHUB_TOKEN (D-66); unset, nothing is pulled."""
    url = f"sqlite:///{tmp_path / 'l.db'}"
    run_migrations(url)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.delenv("INBOX_GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(inbox, "_TOKENS", {})  # no token kept from an earlier read
    monkeypatch.chdir(tmp_path)
    called: list[Any] = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(a))
    code, out = run_cli(capsys, "pull", "--root", str(tmp_path / "md"))
    assert code == 1 and "INBOX_GITHUB_TOKEN" in out["error"] and called == []


def test_check_tree_refuses_a_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        check_tree(tmp_path / "nope", 10)


def test_grid_points_must_be_three(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="grid_points"):
        config(tmp_path, None, grid_points=5)


def test_run_git_missing_executable(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", boom)
    with pytest.raises(inbox.GitFailed, match="could not run"):
        run_git(["fetch"], None)


def test_fifo_is_not_a_regular_file(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe.json")
    problems = check_tree(tmp_path, 100)
    assert len(problems) == 1 and "not a regular file" in problems[0]


def test_read_hypotheses_non_utf8_and_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path, "hypotheses/utf/spec.json", json.dumps(spec_dict("u")))
    write(tmp_path, "hypotheses/utf/rationale.md", b"\xff\xfe")
    hypothesis(tmp_path, "locked")
    real = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        if self.parent.name == "locked":
            raise PermissionError("denied")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    ok, bad = read_hypotheses(tmp_path)
    assert ok == []
    reasons = dict(bad)
    assert "UTF-8" in reasons["hypotheses/utf"]
    assert "PermissionError" in reasons["hypotheses/locked"]


def test_unchanged_rejection_in_a_later_commit_is_not_recorded_again(
    tmp_path: Path, ledger: Ledger
) -> None:
    repo = make_repo(tmp_path / "origin")
    write(repo, "hypotheses/bad/spec.json", "{}")
    write(repo, "hypotheses/bad/rationale.md", "x")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    process(ledger, pulled, cfg, Screen(), NOW)
    write(repo, "README.md", "unrelated change")
    commit(repo)
    report = process(ledger, pull(cfg), cfg, Screen(), NOW)
    assert report.rejected == 0 and len(records(ledger)) == 1


def test_unchanged_not_screenable_is_not_recorded_again(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a")
    commit(repo)
    cfg, pulled = pulled_from(tmp_path, repo)
    fail = {"a": MissingFeatureError("lacks st_x")}
    assert process(ledger, pulled, cfg, Screen(fail), NOW).rejected == 1
    write(repo, "README.md", "unrelated change")
    commit(repo)
    again = Screen(fail)
    assert process(ledger, pull(cfg), cfg, again, NOW).rejected == 0
    assert again.calls == []  # an unchanged folder is not screened again
    assert len(records(ledger)) == 1
    # to retry, the author changes the folder (here the rationale only)
    write(repo, "hypotheses/a/rationale.md", "# why\nthe store has st_x now.\n")
    commit(repo)
    retry = Screen()
    assert process(ledger, pull(cfg), cfg, retry, NOW).accepted == 1
    assert len(retry.calls) == 1 and len(records(ledger)) == 2


def test_write_results_best_variant(tmp_path: Path, ledger: Ledger) -> None:
    from trading_system.domain.research import ResearchTrial

    trials = [
        ledger.record(
            ResearchTrial(
                recorded_at=NOW,
                spec_hash=f"{i}" * 64,
                strategy_key="inbox-one",
                version="1.0.0",
                config_hash="a" * 64,
                family="f",
                data_from=NOW,
                data_to=NOW,
                engine="screener",
                selecting=True,
                metrics={
                    "params": {"x": float(i)},
                    "standalone": {"trades": 10 + i, "expectancy_r": e},
                },
            )
        )
        for i, e in ((1, 0.1), (2, 0.4), (3, None))
    ]
    rec = HypothesisRecord(
        recorded_at=NOW, commit="c" * 40, path="hypotheses/a", status="accepted", key="inbox-one",
        family="f", evidence_label="assumption", sources=[{"title": "T"}],
    )  # fmt: skip
    report = inbox.InboxReport(
        commit="c" * 40, accepted=1, at=NOW, records=[rec],
        trials={"hypotheses/a": [str(t.id) for t in trials]},
    )  # fmt: skip
    md, js = write_results(report, ledger, tmp_path)
    text = md.read_text()
    assert "variants screened: 3; with trades: 2" in text
    assert "0.400 R over 12 trades" in text and str(trials[1].id) in text
    body = json.loads(js.read_text())
    assert [v["params"] for v in body["hypotheses"][0]["variants"]] == [
        {"x": 1.0},
        {"x": 2.0},
        {"x": 3.0},
    ]


def test_missing_grammar_library_records_nothing(
    tmp_path: Path, ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    import trading_system.strategies.grammar.model as model

    cfg, pulled = multi(tmp_path)
    monkeypatch.setattr(model, "LIBRARY_DIR", tmp_path / "no-library")
    with pytest.raises(FileNotFoundError):  # no shipped keys to check against: fail closed
        process(ledger, pulled, cfg, Screen(), NOW, preflight=lambda: None)
    assert records(ledger) == []

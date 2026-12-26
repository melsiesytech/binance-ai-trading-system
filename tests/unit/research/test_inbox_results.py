"""D-66 (owner decision 2026-12-23): token auth for a private GitHub inbox and the results
pushed back to ``results/``. Local ``file://`` repositories only; the token path is checked by
the environment handed to git, never by a network call."""

from __future__ import annotations

import base64
import json
import os
import subprocess
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import trading_system.research.inbox as inbox
import trading_system.research.inbox_results as inbox_results
from research.inboxkit import Screen, commit, config, git, hypothesis, make_bare, make_repo, write
from trading_system.domain.research import HypothesisRecord, ResearchTrial
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.research.data.store import ResearchStore, StoreBusy
from trading_system.research.inbox import (
    GitFailed,
    TokenMissing,
    auth_env,
    authenticated_git,
    check_tree,
    inbox_git,
    inbox_token,
    process,
    pull,
    read_hypotheses,
    run_git,
    write_results,
)
from trading_system.research.inbox_results import (
    AUTHOR_EMAIL,
    AUTHOR_NAME,
    PushRefused,
    library,
    library_markdown,
    publish,
    push_results,
    result_files,
)
from trading_system.research.service import INBOX_KEY, inbox_job

NOW = datetime(2026, 12, 23, 6, 0, tzinfo=UTC)
TOKEN = "github_pat_11SECRETVALUE0123456789abcdef"  # noqa: S105 - a fake token for the test
GITHUB = "https://github.com/melsiesytech/trading-research-inbox.git"
ENV = {"INBOX_GITHUB_TOKEN": "unused-for-file-transport"}  # noqa: S105 - set, never sent
FIXED = [
    "git",
    *("-c", "protocol.ext.allow=never"),
    *("-c", "credential.helper="),
    *("-c", "core.askPass="),
    *("-c", "http.followRedirects=false"),
]


def pushing(tmp_path: Path, url: str) -> inbox.InboxConfig:
    """A config that pushes (a token is configured); a file URL gets no auth header."""
    return config(tmp_path, url, token_env="INBOX_GITHUB_TOKEN")


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    url = f"sqlite:///{tmp_path / 'l.db'}"
    run_migrations(url)
    engine = make_engine(url)
    yield Ledger(engine)
    engine.dispose()


def _remote(tmp_path: Path) -> Path:
    """A bare ``origin`` with one hypothesis on ``main``, as the session leaves it."""
    seed = make_repo(tmp_path / "seed")
    write(seed, "README.md", "# inbox\n")
    hypothesis(seed, "a-one")
    commit(seed)
    return make_bare(tmp_path / "origin.git", seed)


def _tree(remote: Path, rev: str = "main") -> set[str]:
    return set(git(remote, "ls-tree", "-r", "--name-only", rev).splitlines())


# ---- config -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["inbox_token", "1ABC", "A-B", "A B", "$X", ""])
def test_token_env_must_be_an_env_var_name(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="token_env"):
        config(tmp_path, GITHUB, token_env=name)


def test_token_env_defaults_to_none_and_push_clone_is_separate(tmp_path: Path) -> None:
    cfg = config(tmp_path, GITHUB)
    assert cfg.token_env is None
    assert cfg.push_checkout == tmp_path / "clone-results" != cfg.checkout
    other = config(tmp_path, GITHUB, results_checkout=str(tmp_path / "r"))
    assert other.push_checkout == tmp_path / "r"


# ---- token ------------------------------------------------------------------------------


def test_token_read_from_the_named_variable(tmp_path: Path) -> None:
    cfg = config(tmp_path, GITHUB, token_env="INBOX_GITHUB_TOKEN")
    assert inbox_token(cfg, {"INBOX_GITHUB_TOKEN": f" {TOKEN}\n"}) == TOKEN
    assert inbox_token(config(tmp_path, GITHUB), {"INBOX_GITHUB_TOKEN": TOKEN}) is None


@pytest.mark.parametrize("environ", [{}, {"INBOX_GITHUB_TOKEN": ""}, {"INBOX_GITHUB_TOKEN": " "}])
def test_missing_token_fails_closed_naming_only_the_variable(
    tmp_path: Path, environ: dict[str, str]
) -> None:
    cfg = config(tmp_path, GITHUB, token_env="INBOX_GITHUB_TOKEN")
    with pytest.raises(TokenMissing, match="INBOX_GITHUB_TOKEN"):
        inbox_token(cfg, environ)
    with pytest.raises(TokenMissing):
        inbox_git(cfg, environ)


def test_auth_env_only_for_a_github_repository_url() -> None:
    env = auth_env(GITHUB, TOKEN)
    assert env["GIT_CONFIG_COUNT"] == "1"
    assert env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
    expected = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()
    assert env["GIT_CONFIG_VALUE_0"] == f"AUTHORIZATION: basic {expected}"
    assert auth_env(GITHUB, None) == {}
    for url in (
        "https://github.com.evil.example/o/r.git",
        "https://gitlab.com/o/r.git",
        "https://github.com/o/r",
        "https://github.com/o/r/extra.git",
        "file:///srv/x",
        "/srv/x",
    ):
        assert auth_env(url, TOKEN) == {}, url


def _spy(monkeypatch: pytest.MonkeyPatch, *, fail_with: str | None = None) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def run(cmd: list[str], **kw: Any) -> Any:
        calls.append({"cmd": cmd, **kw})
        if fail_with is not None:
            return subprocess.CompletedProcess(cmd, 128, "", fail_with)
        return subprocess.CompletedProcess(cmd, 0, "a" * 40, "")

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_token_reaches_git_only_through_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy(monkeypatch)
    cfg = config(tmp_path, GITHUB, token_env="INBOX_GITHUB_TOKEN")
    pull(cfg, inbox_git(cfg, {"INBOX_GITHUB_TOKEN": TOKEN}))
    assert calls
    b64 = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()
    for call in calls:
        argv = " ".join(call["cmd"])
        assert TOKEN not in argv and b64 not in argv and "@github.com" not in argv
        assert GITHUB in argv or call["cmd"][-2:] == ["rev-parse", "HEAD"]
        env = call["env"]
        assert env["GIT_CONFIG_VALUE_0"] == f"AUTHORIZATION: basic {b64}"
        assert env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
        assert env["GIT_TERMINAL_PROMPT"] == "0" and env["GIT_CONFIG_NOSYSTEM"] == "1"
        assert env["GIT_ASKPASS"] == "" and env["SSH_ASKPASS"] == ""
        assert call["cmd"][: len(FIXED)] == FIXED
        assert not call.get("shell")


def test_without_a_token_git_gets_no_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy(monkeypatch)
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)
    pull(config(tmp_path, GITHUB), inbox_git(config(tmp_path, GITHUB), {}))
    assert calls and all("GIT_CONFIG_COUNT" not in c["env"] for c in calls)
    assert all("credential.helper=" in c["cmd"] for c in calls)


def test_git_failure_carrying_the_token_is_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b64 = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()
    _spy(
        monkeypatch,
        fail_with=f"fatal: bad header 'AUTHORIZATION: basic {b64}' token {TOKEN} for {GITHUB}",
    )
    cfg = config(tmp_path, GITHUB, token_env="INBOX_GITHUB_TOKEN")
    with pytest.raises(GitFailed) as err:
        pull(cfg, inbox_git(cfg, {"INBOX_GITHUB_TOKEN": TOKEN}))
    text = str(err.value)
    assert TOKEN not in text and b64 not in text and "trading-research-inbox" not in text
    assert "<inbox token>" in text and err.value.__cause__ is None
    run = authenticated_git(GITHUB, TOKEN)
    with pytest.raises(GitFailed) as err2:
        run(["fetch"], None)
    assert TOKEN not in str(err2.value) and b64 not in str(err2.value)


def test_inbox_job_with_unset_token_is_not_ok_and_touches_nothing(
    tmp_path: Path, ledger: Ledger
) -> None:
    called: list[Any] = []

    def no_git(args: Sequence[str], cwd: Path | None) -> str:
        called.append(args)
        return ""

    cfg = config(tmp_path, GITHUB, token_env="INBOX_GITHUB_TOKEN")
    store = ResearchStore(tmp_path / "md")
    result = inbox_job(cfg, store, ledger, Screen(), tmp_path / "out", NOW, no_git, environ={})
    assert not result.ok and called == []
    (alert,) = result.alerts
    assert alert.level == "warning" and alert.key == INBOX_KEY
    assert "INBOX_GITHUB_TOKEN" in alert.text and "not pulled" in alert.text


def test_credentials_in_the_url_still_refused(tmp_path: Path) -> None:
    cfg = config(tmp_path, f"https://x:{TOKEN}@github.com/o/r.git")
    with pytest.raises(inbox.InboxRejected, match="credentials"):
        pull(cfg, run_git)


# ---- results/ is never a hypothesis -----------------------------------------------------


def test_results_folder_is_never_read_as_hypotheses(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    hypothesis(root, "a-one")
    hypothesis(root / "results", "sneaky")  # results/hypotheses/sneaky/...
    write(root, "results/spec.json", json.dumps({"key": "x"}))
    write(root, "results/library.json", "x" * (300 * 1024))  # over max_file_bytes: allowed
    assert check_tree(root, 262144, max_files=6) == []  # results/ not counted either
    ok, bad = read_hypotheses(root)
    assert [h.path for h in ok] == ["hypotheses/a-one"] and bad == []


def test_results_folder_still_checked_for_file_types(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    write(root, "results/run.py", "import os")
    write(root, "results/x.json", b"\xff\xfe")
    write(root, "results/big.md", "x" * (inbox.RESULTS_MAX_FILE_BYTES + 1))
    problems = check_tree(root, 262144)
    assert any("results/run.py" in p for p in problems)
    assert any("results/x.json: not valid UTF-8" in p for p in problems)
    assert any("results/big.md" in p and "exceeds" in p for p in problems)
    write(root, "hypotheses/big/spec.json", "x" * 300)
    assert any("hypotheses/big/spec.json" in p for p in check_tree(root, 100))


def test_pulled_results_are_not_judged(tmp_path: Path, ledger: Ledger) -> None:
    repo = make_repo(tmp_path / "origin")
    hypothesis(repo, "a-one")
    commit(repo)
    cfg = config(tmp_path, str(repo))
    first = process(ledger, pull(cfg), cfg, Screen(), NOW)
    assert first.accepted == 1
    hypothesis(repo / "results", "planted")
    write(repo, "results/library.json", "{}")
    commit(repo)
    again = process(ledger, pull(cfg), cfg, Screen(), NOW)
    assert (again.accepted, again.rejected, again.duplicates, again.problems) == (0, 0, 0, [])


# ---- the library ------------------------------------------------------------------------


def _trial(ledger: Ledger, key: str, family: str, x: float, at: datetime, **std: Any) -> None:
    ledger.record(
        ResearchTrial(
            recorded_at=at,
            spec_hash=f"{int(x) % 10}" * 64,
            strategy_key=key,
            version="1.0.0",
            config_hash="a" * 64,
            family=family,
            data_from=datetime(2025, 1, 6, tzinfo=UTC),
            data_to=datetime(2025, 3, 3, tzinfo=UTC),
            engine="screener",
            selecting=True,
            metrics={
                "params": {"x": x},
                "standalone": {"trades": 12, "expectancy_r": 0.2, "lower_bound_r": -0.1,
                               "per_pair": {"ETHUSDT": {}}, **std},
                "one_slot": {"trades": 10, "expectancy_r": 0.1, "lower_bound_r": None},
            },
        )
    )  # fmt: skip


def _fixture_ledger(ledger: Ledger) -> None:
    for x, exp in ((2.0, 0.4), (1.0, None)):
        _trial(ledger, "inbox-one", "fam-a", x, NOW, expectancy_r=exp)
    _trial(ledger, "other", "fam-a", 9.0, NOW)  # same family, another key: count only
    base = {"commit": "c" * 40, "sources": [{"title": "T"}], "evidence_label": "assumption"}
    ledger.record(
        HypothesisRecord(
            recorded_at=NOW, path="hypotheses/a-one", status="accepted", key="inbox-one",
            family="fam-a", spec_hash="1" * 64, content_hash="2" * 64, **base,
        )
    )  # fmt: skip
    ledger.record(
        HypothesisRecord(
            recorded_at=NOW - timedelta(days=1), path="hypotheses/b-bad", status="rejected",
            reasons=["spec.json: entry: field required"], **base,
        )
    )  # fmt: skip
    ledger.record(
        HypothesisRecord(
            recorded_at=NOW, path="hypotheses/c-copy", status="duplicate", key="inbox-one",
            family="fam-a", spec_hash="1" * 64, reasons=["same spec as hypotheses/a-one"],
            **base,
        )
    )  # fmt: skip


def test_library_from_a_ledger_fixture(ledger: Ledger) -> None:
    _fixture_ledger(ledger)
    body = library(ledger)
    assert body["counts"] == {"accepted": 1, "duplicate": 1, "rejected": 1}
    assert body["families"] == {"fam-a": 3}
    assert [h["folder"] for h in body["hypotheses"]] == ["b-bad", "a-one", "c-copy"]
    bad, good, dup = body["hypotheses"]
    assert bad["status"] == "rejected" and bad["reasons"] == ["spec.json: entry: field required"]
    assert bad["variants"] == [] and bad["family_trials"] is None
    assert good["spec_hash"] == "1" * 64 and good["family"] == "fam-a"
    assert good["family_trials"] == 3
    assert good["link"] == "key_family_fallback"  # no per-pass report covers it
    assert bad["link"] is None and dup["link"] is None
    assert [v["params"] for v in good["variants"]] == [{"x": 1.0}, {"x": 2.0}]
    assert good["variants"][1]["standalone"] == {
        "trades": 12,
        "expectancy_r": 0.4,
        "lower_bound_r": -0.1,
    }  # fmt: skip  (only what the screener recorded; per_pair left out)
    assert good["variants"][1]["one_slot"]["trades"] == 10
    assert dup["status"] == "duplicate" and dup["variants"] == []


def test_library_files_are_deterministic(tmp_path: Path, ledger: Ledger) -> None:
    _fixture_ledger(ledger)
    first = result_files(ledger, tmp_path / "none")
    second = result_files(ledger, tmp_path / "none")
    assert first == second and set(first) == {"library.json", "library.md"}
    md = first["library.md"].decode()
    assert "## a-one: accepted" in md and "## b-bad: rejected" in md
    assert "best standalone expectancy 0.400 R over 12 trades" in md
    assert "fam-a" in md and "3 trials so far" in md
    assert library_markdown(library(ledger)) == md


def test_library_escapes_inbox_text(ledger: Ledger) -> None:
    ledger.record(
        HypothesisRecord(
            recorded_at=NOW, commit="c" * 40, path="hypotheses/x", status="rejected",
            reasons=["<script>alert(1)</script>\n# heading"],
        )
    )  # fmt: skip
    md = library_markdown(library(ledger))
    assert "<script>" not in md and "\n# heading" not in md


def test_nothing_judged_means_nothing_to_push(tmp_path: Path, ledger: Ledger) -> None:
    assert result_files(ledger, tmp_path / "reports") == {}
    cfg = config(tmp_path, "file:///nowhere")
    assert push_results(cfg, {}, NOW, run_git) is None


def test_result_files_take_only_inbox_reports(tmp_path: Path, ledger: Ledger) -> None:
    out = tmp_path / "reports"
    for name in ("inbox-2026-12-23.json", "inbox-2026-12-23-2.md", "other.json", "inbox-x.md"):
        write(out, name, "{}")
    files = result_files(ledger, out)
    assert set(files) == {
        "inbox-2026-12-23.json", "inbox-2026-12-23-2.md", "library.json", "library.md",
    }  # fmt: skip


# ---- the push ---------------------------------------------------------------------------


def test_push_writes_only_results(tmp_path: Path) -> None:
    remote = _remote(tmp_path)
    before = _tree(remote)
    cfg = pushing(tmp_path, remote.as_uri())
    files = {"library.json": b"{}\n", "library.md": b"# lib\n", "inbox-2026-12-23.json": b"{}"}
    pushed = push_results(cfg, files, NOW, run_git)
    assert pushed is not None and pushed.commit is not None and pushed.attempts == 1
    after = _tree(remote)
    assert after - before == {f"results/{n}" for n in files}
    assert before <= after  # hypotheses/ untouched
    assert git(remote, "log", "-1", "--format=%an <%ae>|%s", "main") == (
        f"{AUTHOR_NAME} <{AUTHOR_EMAIL}>|results: 2026-12-23"
    )
    assert git(remote, "rev-parse", "main") == pushed.commit
    again = push_results(cfg, files, NOW, run_git)  # same content: nothing to commit
    assert again is not None and again.commit is None
    assert git(remote, "rev-parse", "main") == pushed.commit
    assert not (tmp_path / "clone").exists()  # the read checkout is not used


def test_planted_file_outside_results_refuses_the_commit(tmp_path: Path) -> None:
    remote = _remote(tmp_path)
    head = git(remote, "rev-parse", "main")
    cfg = pushing(tmp_path, remote.as_uri())

    def planting(args: Sequence[str], cwd: Path | None) -> str:
        if args[0] == "add" and cwd is not None:
            write(cwd, "hypotheses/evil/spec.json", "{}")
        return run_git(args, cwd)

    with pytest.raises(PushRefused, match="outside results"):
        push_results(cfg, {"library.json": b"{}"}, NOW, planting)
    assert git(remote, "rev-parse", "main") == head


def test_non_results_file_name_refused(tmp_path: Path) -> None:
    cfg = pushing(tmp_path, "file:///nowhere")
    for name in ("run.py", "../x.json", "a/b.json", ".hidden.json"):
        with pytest.raises(PushRefused):
            push_results(cfg, {name: b"{}"}, NOW, run_git)


def test_non_fast_forward_is_retried_once(tmp_path: Path) -> None:
    remote = _remote(tmp_path)
    cfg = pushing(tmp_path, remote.as_uri())
    session = tmp_path / "session"
    git(tmp_path, "clone", "-q", remote.as_uri(), str(session))
    raced: list[bool] = []

    def racing(args: Sequence[str], cwd: Path | None) -> str:
        if args[0] == "push" and not raced:  # the session pushes between our commit and push
            raced.append(True)
            hypothesis(session, "b-two")
            commit(session, "session")
            git(session, "push", "-q", "origin", "main")
        return run_git(args, cwd)

    pushed = push_results(cfg, {"library.json": b"{}"}, NOW, racing)
    assert pushed is not None and pushed.attempts == 2
    tree = _tree(remote)
    assert {"results/library.json", "hypotheses/b-two/spec.json"} <= tree
    parent = git(remote, "log", "-1", "--format=%s", "main~1")
    assert parent == "session"  # never forced: the session's commit is kept


def test_push_failing_twice_raises_and_keeps_the_remote(tmp_path: Path) -> None:
    remote = _remote(tmp_path)
    head = git(remote, "rev-parse", "main")
    cfg = pushing(tmp_path, remote.as_uri())

    def refusing(args: Sequence[str], cwd: Path | None) -> str:
        if args[0] == "push":
            raise GitFailed(f"git push failed (exit 1): rejected by {remote}")
        return run_git(args, cwd)

    with pytest.raises(GitFailed) as err:
        push_results(cfg, {"library.json": b"{}"}, NOW, refusing)
    assert str(remote) not in str(err.value)
    assert git(remote, "rev-parse", "main") == head


def test_push_never_forces(tmp_path: Path) -> None:
    remote = _remote(tmp_path)
    cfg = pushing(tmp_path, remote.as_uri())
    seen: list[list[str]] = []

    def spying(args: Sequence[str], cwd: Path | None) -> str:
        seen.append(list(args))
        return run_git(args, cwd)

    push_results(cfg, {"library.json": b"{}"}, NOW, spying)
    pushes = [a for a in seen if a[0] == "push"]
    assert pushes == [["push", "--quiet", "--no-verify", "origin", "HEAD:refs/heads/main"]]
    assert not any(a.startswith("+") or a in {"-f", "--force"} for p in pushes for a in p)


def test_inbox_job_pushes_results_and_library(tmp_path: Path, ledger: Ledger) -> None:
    remote = _remote(tmp_path)
    cfg = pushing(tmp_path, remote.as_uri())
    store = ResearchStore(tmp_path / "md")
    out = tmp_path / "reports" / "research"
    result = inbox_job(cfg, store, ledger, Screen(), out, NOW, environ=ENV)
    assert result.ok, result.summary
    tree = _tree(remote)
    assert {"results/inbox-2026-12-23.json", "results/inbox-2026-12-23.md"} <= tree
    assert {"results/library.json", "results/library.md"} <= tree
    lib = json.loads(git(remote, "show", "main:results/library.json"))
    assert [h["folder"] for h in lib["hypotheses"]] == ["a-one"]
    head = git(remote, "rev-parse", "main")
    again = inbox_job(cfg, store, ledger, Screen(), out, NOW, environ=ENV)  # results/ pulled back
    assert again.ok and "0 accepted" in again.summary and not again.alerts
    assert git(remote, "rev-parse", "main") == head  # nothing new: nothing pushed


def test_unpushed_results_are_pushed_by_the_next_run(tmp_path: Path, ledger: Ledger) -> None:
    remote = _remote(tmp_path)
    cfg = pushing(tmp_path, remote.as_uri())
    store = ResearchStore(tmp_path / "md")
    out = tmp_path / "reports" / "research"

    def no_push(args: Sequence[str], cwd: Path | None) -> str:
        if args[0] == "push":
            raise GitFailed("git push failed (exit 1): network down")
        return run_git(args, cwd)

    failed = inbox_job(cfg, store, ledger, Screen(), out, NOW, no_push, environ=ENV)
    assert not failed.ok and "results not pushed" in failed.summary
    assert any("results not pushed" in a.text for a in failed.alerts)
    assert len(ledger.recorded_since(HypothesisRecord, datetime(1970, 1, 1, tzinfo=UTC))) == 1
    assert not any(p.startswith("results/") for p in _tree(remote))
    later = inbox_job(cfg, store, ledger, Screen(), out, NOW + timedelta(days=1), environ=ENV)
    assert later.ok, later.summary  # nothing new judged, the earlier results go out now
    assert "results/inbox-2026-12-23.json" in _tree(remote)


def test_write_results_files_match_the_pushed_ones(tmp_path: Path, ledger: Ledger) -> None:
    remote = _remote(tmp_path)
    cfg = pushing(tmp_path, remote.as_uri())
    report = process(ledger, pull(cfg), cfg, Screen(), NOW)
    out = tmp_path / "reports"
    written = write_results(report, ledger, out)
    publish(cfg, ledger, out, NOW, run_git)
    for path in written:
        assert git(remote, "show", f"main:results/{path.name}") == path.read_text().strip()


# ---- fix round 1: pull-only without a token, exact links, size caps, token handling -----


def test_without_a_token_configured_nothing_is_pushed(tmp_path: Path, ledger: Ledger) -> None:
    remote = _remote(tmp_path)
    head = git(remote, "rev-parse", "main")
    cfg = config(tmp_path, remote.as_uri())  # token_env null: today's pull-only behaviour
    seen: list[str] = []

    def spying(args: Sequence[str], cwd: Path | None) -> str:
        seen.append(args[0])
        return run_git(args, cwd)

    out = tmp_path / "reports" / "research"
    result = inbox_job(cfg, ResearchStore(tmp_path / "md"), ledger, Screen(), out, NOW, spying)
    assert result.ok, result.summary
    assert (out / "inbox-2026-12-23.json").exists()  # still written on the PC
    assert "push" not in seen and not cfg.push_checkout.exists()
    assert git(remote, "rev-parse", "main") == head
    assert push_results(cfg, {"library.json": b"{}"}, NOW, spying) is None


def _report(out: Path, name: str, commit_id: str, path: str, ids: list[str]) -> None:
    body = {
        "commit": commit_id,
        "hypotheses": [{"path": path, "variants": [{"trial_id": i} for i in ids]}],
    }
    write(out, name, json.dumps(body))


def test_a_revised_spec_with_the_same_key_shows_only_its_own_trials(
    tmp_path: Path, ledger: Ledger
) -> None:
    _trial(ledger, "inbox-one", "fam-a", 1.0, NOW - timedelta(days=1))
    _trial(ledger, "inbox-one", "fam-a", 2.0, NOW)
    ids = {
        t.metrics["params"]["x"]: str(t.id)
        for t in ledger.recorded_since(ResearchTrial, datetime(1970, 1, 1, tzinfo=UTC))
    }
    common = {"path": "hypotheses/a-one", "status": "accepted", "key": "inbox-one",
              "family": "fam-a"}  # fmt: skip
    first, revised, unreported = "c" * 40, "d" * 40, "e" * 40
    for at, commit_id, spec in ((NOW - timedelta(days=1), first, "1"), (NOW, revised, "3"),
                                (NOW + timedelta(days=1), unreported, "4")):  # fmt: skip
        ledger.record(
            HypothesisRecord(recorded_at=at, commit=commit_id, spec_hash=spec * 64, **common)
        )
    out = tmp_path / "reports"
    _report(out, "inbox-2026-12-22.json", first, "hypotheses/a-one", [ids[1.0]])
    _report(out, "inbox-2026-12-23.json", revised, "hypotheses/a-one", [ids[2.0]])
    old, new, lost = library(ledger, out)["hypotheses"]
    assert old["link"] == new["link"] == "exact"
    assert [v["trial_id"] for v in old["variants"]] == [ids[1.0]]
    assert [v["trial_id"] for v in new["variants"]] == [ids[2.0]]
    assert lost["link"] == "key_family_fallback"  # no report covers it: labelled
    assert {v["trial_id"] for v in lost["variants"]} == {ids[1.0], ids[2.0]}
    md = library_markdown(library(ledger, out))
    assert "variants (own trials): 1" in md and "trials of its key and family" in md


def test_library_json_is_summarised_to_fit_the_cap(ledger: Ledger) -> None:
    for i in range(3):
        rec_at = NOW + timedelta(hours=i)
        for x in range(5):
            _trial(ledger, f"k{i}", f"f{i}", float(x), rec_at, expectancy_r=0.1 * x)
        ledger.record(
            HypothesisRecord(recorded_at=rec_at, commit="c" * 40, path=f"hypotheses/h{i}",
                             status="accepted", key=f"k{i}", family=f"f{i}")
        )  # fmt: skip
    body = library(ledger)
    full = inbox_results.library_json(body)
    cap = len(full) - 10
    data = inbox_results.library_json(body, cap)
    assert len(data) <= cap
    first, *rest = json.loads(data)["hypotheses"]
    assert first["variants"] == [] and first["variants_omitted"]["count"] == 5
    assert first["variants_omitted"]["best"]["params"] == {"x": 4.0}
    assert all(len(h["variants"]) == 5 for h in rest)  # only as many as needed, oldest first
    assert inbox_results.library_json(body, cap) == data  # deterministic


def test_an_oversized_report_is_left_out_and_named(tmp_path: Path, ledger: Ledger) -> None:
    out = tmp_path / "reports"
    write(out, "inbox-2026-12-22.json", "{}")
    write(out, "inbox-2026-12-23.md", "x" * 5000)
    files = result_files(ledger, out, max_bytes=4096)
    assert set(files) == {"inbox-2026-12-22.json", "library.json", "library.md"}
    assert json.loads(files["library.json"])["omitted_reports"] == ["inbox-2026-12-23.md"]
    assert "inbox-2026-12-23.md" in files["library.md"].decode()


def test_push_refuses_a_file_over_the_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    remote = _remote(tmp_path)
    head = git(remote, "rev-parse", "main")
    monkeypatch.setattr(inbox_results, "RESULTS_MAX_FILE_BYTES", 10)
    with pytest.raises(PushRefused, match="exceeds the limit"):
        push_results(pushing(tmp_path, remote.as_uri()), {"library.json": b"x" * 11}, NOW, run_git)
    assert git(remote, "rev-parse", "main") == head


def test_push_refuses_more_results_files_than_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _remote(tmp_path)
    cfg = pushing(tmp_path, remote.as_uri())
    monkeypatch.setattr(inbox_results, "RESULTS_MAX_FILES", 3)
    too_many = {f"inbox-2026-12-2{i}.md": b"x" for i in range(4)}
    with pytest.raises(PushRefused, match="more than 3"):
        push_results(cfg, too_many, NOW, run_git)
    push_results(cfg, {"library.json": b"{}", "library.md": b"#"}, NOW, run_git)
    head = git(remote, "rev-parse", "main")
    with pytest.raises(PushRefused, match="would hold 4 files"):  # counted with what is there
        push_results(cfg, {"inbox-2026-12-22.md": b"a", "inbox-2026-12-23.md": b"b"}, NOW, run_git)
    assert git(remote, "rev-parse", "main") == head


def test_pulled_results_over_the_file_count_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "tree"
    for i in range(3):
        write(root, f"results/inbox-2026-12-2{i}.md", "x")
    assert check_tree(root, 262144) == []
    monkeypatch.setattr(inbox, "RESULTS_MAX_FILES", 2)
    assert check_tree(root, 262144) == ["more than 2 files in results/"]


def test_token_is_taken_out_of_the_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inbox, "_TOKENS", {})
    monkeypatch.setenv("INBOX_GITHUB_TOKEN", TOKEN)
    cfg = config(tmp_path, GITHUB, token_env="INBOX_GITHUB_TOKEN")
    assert inbox_token(cfg) == TOKEN
    assert "INBOX_GITHUB_TOKEN" not in os.environ  # no child process inherits it
    assert inbox_token(cfg) == TOKEN  # kept for the next scheduled run
    calls = _spy(monkeypatch)
    pull(cfg, inbox_git(cfg))
    assert calls and all("INBOX_GITHUB_TOKEN" not in c["env"] for c in calls)
    assert all(TOKEN not in json.dumps(c["env"]) for c in calls)  # only the base64 header


def test_push_to_github_carries_the_token_only_in_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def run(cmd: list[str], **kw: Any) -> Any:
        calls.append({"cmd": cmd, **kw})
        sub = cmd[len(FIXED)]
        out = ""
        if sub == "clone":
            Path(cmd[-1]).mkdir(parents=True)
        elif sub == "status":
            out = "A  results/library.json\0"
        elif sub == "rev-parse":
            out = "b" * 40
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(subprocess, "run", run)
    cfg = pushing(tmp_path, GITHUB)
    pushed = push_results(
        cfg, {"library.json": b"{}"}, NOW, inbox_git(cfg, {"INBOX_GITHUB_TOKEN": TOKEN})
    )
    assert pushed is not None and pushed.commit == "b" * 40
    b64 = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()
    subs = [c["cmd"][len(FIXED)] for c in calls]
    assert "clone" in subs and "push" in subs
    for call in calls:
        argv = " ".join(call["cmd"])
        assert TOKEN not in argv and b64 not in argv and "@github.com" not in argv
        assert call["cmd"][: len(FIXED)] == FIXED and not call.get("shell")
        assert call["env"]["GIT_CONFIG_VALUE_0"] == f"AUTHORIZATION: basic {b64}"
        assert call["env"]["GIT_ASKPASS"] == "" and call["env"]["SSH_ASKPASS"] == ""
    (clone,) = [c["cmd"] for c in calls if c["cmd"][len(FIXED)] == "clone"]
    assert clone[-2] == GITHUB  # the URL exactly as configured: no credentials in it


def test_inbox_job_pushes_after_the_store_lock_is_released(tmp_path: Path, ledger: Ledger) -> None:
    remote = _remote(tmp_path)
    cfg = pushing(tmp_path, remote.as_uri())
    store = ResearchStore(tmp_path / "md")
    free_at_push: list[bool] = []

    def checking(args: Sequence[str], cwd: Path | None) -> str:
        if args[0] == "push":
            try:
                with store.lock():
                    free_at_push.append(True)
            except StoreBusy:
                free_at_push.append(False)
        return run_git(args, cwd)

    out = tmp_path / "reports" / "research"
    result = inbox_job(cfg, store, ledger, Screen(), out, NOW, checking, environ=ENV)
    assert result.ok, result.summary
    assert free_at_push == [True]

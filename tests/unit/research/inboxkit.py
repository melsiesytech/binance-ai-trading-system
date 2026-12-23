"""Builders for the inbox tests: local git repositories, spec documents and a fake screener."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from trading_system.research.inbox import InboxConfig
from trading_system.strategies.grammar.model import GrammarSpec, library


def git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    cmd = ["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args]
    r = subprocess.run(  # noqa: S603 - test repositories under tmp_path
        cmd,
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip()


def spec_dict(key: str = "inbox-one", **over: Any) -> dict[str, Any]:
    data = library()["trend-pullback"].model_dump(mode="json")
    data["key"] = key
    data["name"] = key
    data.update(over)
    return data


def write(root: Path, rel: str, content: str | bytes) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())


def hypothesis(root: Path, name: str, data: dict[str, Any] | None = None) -> None:
    write(root, f"hypotheses/{name}/spec.json", json.dumps(data or spec_dict(name)))
    write(root, f"hypotheses/{name}/rationale.md", "# why\nmechanism, state, sources.\n")


def make_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    git(path, "init", "-q", "-b", "main")
    # the runner pushes its results back: let a push update this working repository
    git(path, "config", "receive.denyCurrentBranch", "updateInstead")
    return path


def make_bare(path: Path, seed: Path) -> Path:
    """A bare repository holding the commits of ``seed`` (the remote of the push tests)."""
    git(path.parent, "clone", "-q", "--bare", str(seed), str(path))
    return path


def commit(repo: Path, message: str = "c") -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def config(tmp_path: Path, url: str | None, **over: Any) -> InboxConfig:
    raw: dict[str, Any] = {
        "version": "1.0.0",
        "url": url,
        "branch": "main",
        "checkout": str(tmp_path / "clone"),
        "max_file_bytes": 262144,
        "max_hypotheses_per_pull": 20,
        "grid_points": 3,
        "max_variants": 81,
    }
    return InboxConfig.model_validate(raw | over)


class Screen:
    """A screen_fn that records its calls and returns fake trial ids."""

    def __init__(self, fail: dict[str, Exception] | None = None) -> None:
        self.calls: list[tuple[GrammarSpec, list[dict[str, float]]]] = []
        self.fail = fail or {}

    def __call__(self, doc: GrammarSpec, variants: list[dict[str, float]]) -> list[str]:
        self.calls.append((doc, variants))
        if doc.key in self.fail:
            raise self.fail[doc.key]
        return [f"{doc.key}-{i}" for i in range(len(variants))]

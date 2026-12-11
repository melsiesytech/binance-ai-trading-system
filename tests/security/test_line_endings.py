"""Shell scripts are bind-mounted into Linux containers from the owner's Windows checkout:
they must keep LF line endings there (Git for Windows defaults to CRLF)."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_shell_scripts_are_checked_out_with_lf() -> None:
    out = subprocess.run(  # noqa: S603
        ["git", "check-attr", "eol", "--", "deployment/backup/backup.sh"],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.strip().endswith("eol: lf"), out

"""scripts/init_env.sh and scripts/init_env.ps1: create or complete .env so that every
variable compose needs exists, fill empty secrets with random letters and digits, never
change a value the owner already set and never print a value."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
SECRETS = {
    "POSTGRES_PASSWORD": 32,
    "POSTGRES_APP_PASSWORD": 32,
    "FREQTRADE__API_SERVER__PASSWORD": 32,
    "FREQTRADE__API_SERVER__JWT_SECRET_KEY": 64,
}


def _project(tmp_path: Path) -> Path:
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / ".env.example", tmp_path / ".env.example")
    return tmp_path


def _sh(root: Path) -> subprocess.CompletedProcess[str]:
    sh = shutil.which("sh") or "sh"
    return subprocess.run(  # noqa: S603 - fixed arguments in a test
        [sh, str(ROOT / "scripts" / "init_env.sh"), str(root)],
        capture_output=True,
        text=True,
        check=True,
    )


def _ps(root: Path) -> subprocess.CompletedProcess[str]:
    pwsh = shutil.which("pwsh") or "pwsh"
    return subprocess.run(  # noqa: S603 - fixed arguments in a test
        [pwsh, "-NoProfile", "-File", str(ROOT / "scripts" / "init_env.ps1"), "-Root", str(root)],
        capture_output=True,
        text=True,
        check=True,
    )


RUNNERS = [
    pytest.param(_sh, id="sh"),
    pytest.param(
        _ps,
        id="powershell",
        marks=pytest.mark.skipif(shutil.which("pwsh") is None, reason="pwsh not installed"),
    ),
]
Runner = Callable[[Path], subprocess.CompletedProcess[str]]


@pytest.mark.parametrize("run", RUNNERS)
def test_fresh_install_gets_every_variable(tmp_path: Path, run: Runner) -> None:
    root = _project(tmp_path)
    out = run(root)
    env = dotenv_values(root / ".env")
    assert set(dotenv_values(root / ".env.example")) <= set(env)
    for name, length in SECRETS.items():
        value = env[name] or ""
        assert len(value) == length and value.isascii() and value.isalnum(), name
        assert value not in out.stdout + out.stderr  # never printed
    assert env["POSTGRES_APP_PASSWORD"] != env["POSTGRES_PASSWORD"]
    assert env["FREQTRADE__API_SERVER__USERNAME"] == "owner"
    assert "TELEGRAM_BOT_TOKEN" not in env  # optional: stays commented out
    assert env["INBOX_GITHUB_TOKEN"] == ""  # D-66: pasted by the owner, never generated
    assert "WARNING" not in (out.stdout + out.stderr).upper()


@pytest.mark.parametrize("run", RUNNERS)
def test_older_env_keeps_its_values_and_gains_missing_ones(tmp_path: Path, run: Runner) -> None:
    """The owner's case: a Phase 2 .env has POSTGRES_PASSWORD and the Freqtrade values,
    but no POSTGRES_APP_PASSWORD. Windows line endings are kept."""
    root = _project(tmp_path)
    old = (
        "TRADING_MODE=paper\r\nPOSTGRES_PASSWORD=OwnerSecret123456789\r\n"
        "DATABASE_URL=sqlite:///./trading_system.db\r\n"
        "FREQTRADE__API_SERVER__USERNAME=me\r\n"
        "FREQTRADE__API_SERVER__PASSWORD=MyUiPassword1234567\r\n"
        "FREQTRADE__API_SERVER__JWT_SECRET_KEY=" + "j" * 40 + "\r\n"
        "TELEGRAM_BOT_TOKEN=keep-me\r\n"
    )
    (root / ".env").write_bytes(old.encode())
    out = run(root)
    text = (root / ".env").read_bytes().decode()
    assert text.startswith(old)  # nothing before the appended lines changed
    assert "\n" not in text.replace("\r\n", "")  # still CRLF throughout
    env = dotenv_values(root / ".env")
    app = env["POSTGRES_APP_PASSWORD"] or ""
    assert len(app) == 32 and app.isalnum() and app != env["POSTGRES_PASSWORD"]
    assert "added POSTGRES_APP_PASSWORD (generated)" in out.stdout
    assert "POSTGRES_PASSWORD (generated)" not in out.stdout.replace("APP_PASSWORD", "")
    assert app not in out.stdout + out.stderr
    assert "OwnerSecret" not in out.stdout + out.stderr


@pytest.mark.parametrize("run", RUNNERS)
def test_second_run_changes_nothing(tmp_path: Path, run: Runner) -> None:
    root = _project(tmp_path)
    run(root)
    before = (root / ".env").read_bytes()
    out = run(root)
    assert (root / ".env").read_bytes() == before
    assert "nothing changed" in out.stdout


@pytest.mark.parametrize("run", RUNNERS)
def test_warns_about_unusable_values_by_name_only(tmp_path: Path, run: Runner) -> None:
    root = _project(tmp_path)
    (root / ".env").write_text("POSTGRES_PASSWORD=change-me\nPOSTGRES_APP_PASSWORD=change-me\n")
    out = run(root)
    err = out.stderr + out.stdout
    assert "POSTGRES_PASSWORD is still the old change-me placeholder" in err
    assert "POSTGRES_APP_PASSWORD must be at least 20 characters" in err
    assert "POSTGRES_APP_PASSWORD must differ from POSTGRES_PASSWORD" in err
    assert dotenv_values(root / ".env")["POSTGRES_PASSWORD"] == "change-me"  # not changed


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="pwsh not installed")
@pytest.mark.parametrize("how", ["file", "relative-root"])
def test_powershell_finds_the_project_without_root(tmp_path: Path, how: str) -> None:
    """The owner's command: `powershell -File scripts\\init_env.ps1` with no -Root. The
    script must find the project from its own location (the 5.1 param-default bug), and a
    relative -Root must resolve against PowerShell's location."""
    root = _project(tmp_path)
    shutil.copy(ROOT / "scripts" / "init_env.ps1", root / "scripts" / "init_env.ps1")
    pwsh = shutil.which("pwsh") or "pwsh"
    args = [pwsh, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
    if how == "file":
        args += [str(Path("scripts") / "init_env.ps1")]
    else:
        args += [str(root / "scripts" / "init_env.ps1"), "-Root", "."]
    first = subprocess.run(args, cwd=root, capture_output=True, text=True, check=True)  # noqa: S603
    assert "created .env from .env.example" in first.stdout
    before = (root / ".env").read_bytes()
    again = subprocess.run(args, cwd=root, capture_output=True, text=True, check=True)  # noqa: S603
    assert "nothing changed" in again.stdout
    assert (root / ".env").read_bytes() == before

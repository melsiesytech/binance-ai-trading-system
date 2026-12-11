import os
import subprocess
import sys
from pathlib import Path

from sqlalchemy import inspect

from trading_system.persistence.db import downgrade_base, make_engine, run_migrations


def _url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'test.db'}"


def test_upgrade_creates_system_events(tmp_path: Path) -> None:
    url = _url(tmp_path)
    run_migrations(url)
    run_migrations(url)  # second run is a no-op
    cols = {c["name"] for c in inspect(make_engine(url)).get_columns("system_events")}
    assert cols == {"id", "occurred_at", "kind", "payload"}


def test_downgrade_base_then_upgrade(tmp_path: Path) -> None:
    url = _url(tmp_path)
    run_migrations(url)
    downgrade_base(url)
    assert "system_events" not in inspect(make_engine(url)).get_table_names()
    run_migrations(url)
    assert "system_events" in inspect(make_engine(url)).get_table_names()


def _health(url: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "DATABASE_URL": url}
    return subprocess.run(
        [sys.executable, "-m", "trading_system", "health"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_exit_codes(tmp_path: Path) -> None:
    url = _url(tmp_path)
    unmigrated = _health(url)
    assert unmigrated.returncode == 1, unmigrated.stdout + unmigrated.stderr
    run_migrations(url)
    healthy = _health(url)
    assert healthy.returncode == 0, healthy.stdout + healthy.stderr
    assert '"healthy": true' in healthy.stdout


def test_cli_refuses_unsafe_config(tmp_path: Path) -> None:
    url = _url(tmp_path)
    run_migrations(url)
    env = {**os.environ, "DATABASE_URL": url, "ALLOW_FUTURES": "true"}
    r = subprocess.run(
        [sys.executable, "-m", "trading_system", "health"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r.returncode == 1
    assert "ALLOW_FUTURES" in r.stdout + r.stderr

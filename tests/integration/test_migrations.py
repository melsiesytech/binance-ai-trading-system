import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import inspect

from trading_system.persistence.db import downgrade_base, make_engine, run_migrations


def _url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'test.db'}"


def test_upgrade_creates_system_events(tmp_path: Path) -> None:
    url = _url(tmp_path)
    run_migrations(url)
    run_migrations(url)  # second run is a no-op
    engine = make_engine(url)
    cols = {c["name"] for c in inspect(engine).get_columns("system_events")}
    engine.dispose()
    assert cols == {"id", "occurred_at", "kind", "payload"}


def test_downgrade_base_then_upgrade(tmp_path: Path) -> None:
    url = _url(tmp_path)
    run_migrations(url)
    downgrade_base(url)
    assert "system_events" not in _tables(url)
    run_migrations(url)
    assert "system_events" in _tables(url)


def _tables(url: str) -> list[str]:
    engine = make_engine(url)
    try:
        return inspect(engine).get_table_names()
    finally:
        engine.dispose()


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


@pytest.mark.parametrize("url", ["postgresql://u:pw@host:notaport/db", "", "mysql://u:pw9z@h/db"])
def test_cli_bad_url_reports_unhealthy(url: str) -> None:
    r = _health(url)
    assert r.returncode == 1
    assert "Traceback" not in r.stderr
    assert '"healthy": false' in r.stdout
    assert "pw9z" not in r.stdout + r.stderr

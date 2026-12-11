"""Ledger backup and restore on PostgreSQL, with the real sidecar script in the official
postgres:17 image (the image compose runs), dumping as the app role (D-24)."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url

from trading_system.domain.events import SystemEvent
from trading_system.persistence.db import downgrade_base, make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.persistence.roles import ensure_app_role

pytestmark = pytest.mark.postgres
ROOT = Path(__file__).resolve().parents[2]
PG_URL = os.environ.get("TEST_DATABASE_URL", "")
ROLE, PASSWORD = "trading_app_test", "app-pw-test"
RESTORED = "ledger_test_restored"


def _docker(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    flags = [f"--env={k}" for k in env or {}]
    docker = shutil.which("docker") or "docker"
    return subprocess.run(  # noqa: S603 - fixed docker arguments in a test
        [docker, "run", "--rm", "--network=host", *flags, *args],
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


@pytest.fixture
def pg() -> Iterator[str]:
    if not PG_URL:
        pytest.skip("TEST_DATABASE_URL not set")
    if shutil.which("docker") is None:
        pytest.skip("docker not available")
    assert "test" in (make_url(PG_URL).database or "")
    downgrade_base(PG_URL)
    run_migrations(PG_URL)
    owner = make_engine(PG_URL)
    ensure_app_role(owner, ROLE, PASSWORD)
    with owner.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text(f"DROP DATABASE IF EXISTS {RESTORED}"))
        conn.execute(text(f"CREATE DATABASE {RESTORED}"))
    owner.dispose()
    yield PG_URL
    owner = make_engine(PG_URL)
    with owner.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text(f"DROP DATABASE IF EXISTS {RESTORED} WITH (FORCE)"))
    owner.dispose()
    downgrade_base(PG_URL)


def test_dump_verify_restore(pg: str, tmp_path: Path) -> None:
    url = make_url(pg)
    ledger = Ledger(make_engine(pg))
    events = [
        ledger.record(SystemEvent(recorded_at=datetime.now(UTC), kind=f"ops.test{i}"))
        for i in range(3)
    ]
    out = tmp_path / "backups"
    out.mkdir()
    out.chmod(0o777)
    conn = {
        "PGHOST": url.host or "127.0.0.1",
        "PGPORT": str(url.port or 5432),
        "PGUSER": ROLE,
        "PGPASSWORD": PASSWORD,
        "PGDATABASE": url.database or "",
    }
    run = _docker(
        f"--volume={out}:/backups",
        f"--volume={ROOT / 'deployment/backup/backup.sh'}:/backup.sh:ro",
        "postgres:17",
        "sh",
        "/backup.sh",
        env=conn | {"BACKUP_ONCE": "1"},
    )
    assert run.returncode == 0, run.stderr
    (dump,) = out.glob("ledger-*.dump")
    assert not list(out.glob(".*"))
    restore = _docker(
        f"--volume={out}:/backups:ro",
        "postgres:17",
        "pg_restore",
        "--no-owner",
        "--no-privileges",
        f"--dbname={RESTORED}",
        f"/backups/{dump.name}",
        env=conn | {"PGUSER": url.username or "", "PGPASSWORD": url.password or ""},
    )
    assert restore.returncode == 0, restore.stderr
    restored_url = url.set(database=RESTORED).render_as_string(hide_password=False)
    copy = Ledger(make_engine(restored_url))
    for e in events:
        assert copy.get(SystemEvent, e.id) == e
    with make_engine(restored_url).connect() as c:
        triggers = c.execute(
            text("SELECT count(*) FROM pg_trigger WHERE NOT tgisinternal")
        ).scalar_one()
    assert triggers > 0  # append-only protection comes back with the restore

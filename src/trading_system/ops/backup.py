"""Backups of Freqtrade's trade database (SQLite) from the ops service. The ledger
(PostgreSQL) is dumped by the ``backup`` sidecar with a matching ``pg_dump``
(deployment/backup/backup.sh); health checks watch both. An old backup is deleted only
after a newer one has been written and verified."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from trading_system.ops.alerts import Alert
from trading_system.ops.scheduler import JobResult


class BackupError(RuntimeError):
    pass


def backup_sqlite(src: Path, dest_dir: Path, now: datetime) -> Path:
    """Online copy with SQLite's backup API (consistent while the bot writes), checked
    with ``PRAGMA integrity_check`` before it takes its final name."""
    if not src.is_file():
        raise BackupError(f"{src.name} not found")
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / f"freqtrade-{now:%Y%m%dT%H%M%SZ}.sqlite"
    fd, tmp = tempfile.mkstemp(dir=dest_dir, prefix=".freqtrade-", suffix=".tmp")
    os.close(fd)
    try:
        source = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
        target = sqlite3.connect(tmp)
        try:
            source.backup(target)
            ok = target.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            target.close()
            source.close()
        if ok != "ok":
            raise BackupError(f"backup failed integrity check: {ok}")
        os.replace(tmp, final)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return final


def prune(dest_dir: Path, pattern: str, keep: int, newest_verified: bool) -> list[Path]:
    """Delete all but the ``keep`` newest files (names sort by time). Nothing is deleted
    unless the newest backup was just written and verified."""
    if not newest_verified:
        return []
    files = sorted(dest_dir.glob(pattern))
    old = files[:-keep] if keep > 0 else []
    for f in old:
        f.unlink()
    return old


def backup_job(src: Path, dest_dir: Path, keep: int) -> Callable[[datetime], JobResult]:
    def run(now: datetime) -> JobResult:
        try:
            out = backup_sqlite(src, dest_dir, now)
        except Exception as exc:
            text = f"Freqtrade database backup failed: {type(exc).__name__}: {exc}"[:300]
            return JobResult(False, text, [Alert("critical", "job.backup", text)])
        removed = prune(dest_dir, "freqtrade-*.sqlite", keep, newest_verified=True)
        return JobResult(True, f"wrote {out.name}, removed {len(removed)} old")

    return run

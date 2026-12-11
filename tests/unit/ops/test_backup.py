"""Backups: a consistent SQLite copy even while the bot writes, and pruning that never
deletes an old backup unless a newer one verified."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from trading_system.ops.backup import BackupError, backup_sqlite, prune

NOW = datetime(2026, 12, 11, 1, tzinfo=UTC)


def make_db(path: Path, rows: int = 100) -> None:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, v TEXT)")
    con.executemany("INSERT INTO trades (v) VALUES (?)", [("x",)] * rows)
    con.commit()
    con.close()


def test_sqlite_backup_is_consistent_while_writing(tmp_path: Path) -> None:
    src = tmp_path / "tradesv3.sqlite"
    make_db(src)
    stop = threading.Event()

    def writer() -> None:
        con = sqlite3.connect(src)
        while not stop.is_set():
            con.execute("INSERT INTO trades (v) VALUES ('y')")
            con.commit()
        con.close()

    t = threading.Thread(target=writer)
    t.start()
    try:
        out = backup_sqlite(src, tmp_path / "backups", NOW)
    finally:
        stop.set()
        t.join()
    assert out.name == "freqtrade-20261211T010000Z.sqlite"
    con = sqlite3.connect(out)
    assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert con.execute("SELECT COUNT(*) FROM trades").fetchone()[0] >= 100
    con.close()
    assert not list((tmp_path / "backups").glob(".*"))  # no temp files left


def test_missing_source_raises(tmp_path: Path) -> None:
    with pytest.raises(BackupError, match="not found"):
        backup_sqlite(tmp_path / "nope.sqlite", tmp_path / "b", NOW)
    assert not (tmp_path / "nope.sqlite").exists()  # never created by the backup


def test_prune_keeps_newest(tmp_path: Path) -> None:
    for i in range(20):
        (tmp_path / f"freqtrade-202612{i + 1:02d}T010000Z.sqlite").write_bytes(b"x")
    removed = prune(tmp_path, "freqtrade-*.sqlite", keep=14, newest_verified=True)
    assert len(removed) == 6
    left = sorted(p.name for p in tmp_path.iterdir())
    assert left[0] == "freqtrade-20261207T010000Z.sqlite" and len(left) == 14


def test_prune_deletes_nothing_when_the_newest_failed(tmp_path: Path) -> None:
    for i in range(20):
        (tmp_path / f"ledger-202612{i + 1:02d}T010000Z.dump").write_bytes(b"x")
    assert prune(tmp_path, "ledger-*.dump", keep=14, newest_verified=False) == []
    assert len(list(tmp_path.iterdir())) == 20


def test_backup_job(tmp_path: Path) -> None:
    from trading_system.ops.backup import backup_job

    src = tmp_path / "tradesv3.sqlite"
    make_db(src)
    dest = tmp_path / "backups"
    for i in range(15):
        day = NOW - timedelta(days=i + 1)
        dest.mkdir(exist_ok=True)
        (dest / f"freqtrade-{day:%Y%m%dT%H%M%SZ}.sqlite").write_bytes(b"x")
    result = backup_job(src, dest, keep=14)(NOW)
    assert result.ok, result.summary
    assert (dest / "freqtrade-20261211T010000Z.sqlite").is_file()
    assert len(list(dest.glob("freqtrade-*.sqlite"))) == 14
    src.unlink()
    failed = backup_job(src, dest, keep=14)(NOW + timedelta(days=1))
    assert not failed.ok and failed.alerts and failed.alerts[0].level == "critical"
    assert len(list(dest.glob("freqtrade-*.sqlite"))) == 14  # nothing pruned

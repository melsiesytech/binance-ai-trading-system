"""Engine factory and programmatic Alembic migrations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
CONNECT_TIMEOUT_SECONDS = 3


def make_engine(url: str, *, durable: bool = True) -> Engine:
    """``durable=False`` is only for throwaway SQLite files such as a research backtest's
    own ledger: SQLite then skips the disk sync after every commit (``synchronous=OFF``,
    journal in memory). A crash can corrupt that file; the run is simply repeated. Every
    other ledger, and every PostgreSQL ledger, keeps full durability."""
    connect_args: dict[str, object] = {}
    if url.startswith("postgresql"):
        connect_args["connect_timeout"] = CONNECT_TIMEOUT_SECONDS
    engine = create_engine(url, pool_pre_ping=True, connect_args=connect_args)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", _sqlite_foreign_keys)
        if not durable:
            event.listen(engine, "connect", _sqlite_scratch)
    return engine


def _sqlite_scratch(dbapi_connection: Any, _record: Any) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA synchronous=OFF")
    cursor.execute("PRAGMA journal_mode=MEMORY")
    cursor.close()


def _sqlite_foreign_keys(dbapi_connection: Any, _record: Any) -> None:
    """Per-connection SQLite settings the ledger relies on: foreign keys, and recursive
    triggers so that REPLACE (which deletes the conflicting row) fires the append-only
    DELETE trigger. Connections not made through make_engine lack both."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA recursive_triggers=ON")
    cursor.close()


def alembic_config(url: str) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    cfg.attributes["url"] = url
    return cfg


def run_migrations(url: str) -> None:
    command.upgrade(alembic_config(url), "head")


def downgrade_base(url: str) -> None:
    command.downgrade(alembic_config(url), "base")

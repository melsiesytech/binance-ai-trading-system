"""The ledger's application role (D-24). Migrations run as the database owner; the bot
and the ops service connect as a role that may only SELECT and INSERT, so nothing it
runs can update, delete or truncate a ledger row, or disable the append-only triggers."""

from __future__ import annotations

import re

from sqlalchemy import Engine, text

_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


def ensure_app_role(engine: Engine, role: str, password: str) -> None:
    """Create or update ``role`` and grant it read and append rights on every table in
    the public schema, now and for tables later migrations create. Idempotent. A no-op
    on SQLite, which has no roles."""
    if not _NAME.match(role):
        raise ValueError("role name must be lower-case letters, digits and underscores")
    if not password:
        raise ValueError("an app role password is required")
    if engine.dialect.name != "postgresql":
        return
    with engine.begin() as conn:
        owner = conn.execute(text("SELECT current_user")).scalar_one()
        exists = conn.execute(
            text("SELECT 1 FROM pg_roles WHERE rolname = :r"), {"r": role}
        ).first()
        verb = "ALTER" if exists else "CREATE"
        # Identifiers are validated above. The password is quoted by the server and sent
        # through the driver directly, so ':' or quotes in it are never parsed as SQL or
        # as bind parameters.
        quoted = conn.execute(text("SELECT quote_literal(:p)"), {"p": password}).scalar_one()
        conn.exec_driver_sql(
            f"{verb} ROLE {role} LOGIN PASSWORD {quoted} "
            "NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT".replace("%", "%%")
        )
        db = conn.execute(text("SELECT current_database()")).scalar_one()
        conn.execute(text(f'GRANT CONNECT ON DATABASE "{db}" TO {role}'))
        conn.execute(text(f"REVOKE CREATE ON SCHEMA public FROM {role}"))
        conn.execute(text("REVOKE CREATE ON SCHEMA public FROM PUBLIC"))
        conn.execute(text(f"GRANT USAGE ON SCHEMA public TO {role}"))
        conn.execute(text(f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {role}"))
        conn.execute(text(f"GRANT SELECT, INSERT ON ALL TABLES IN SCHEMA public TO {role}"))
        conn.execute(text(f"REVOKE INSERT ON alembic_version FROM {role}"))
        conn.execute(text(f"GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO {role}"))
        conn.execute(
            text(
                f'ALTER DEFAULT PRIVILEGES FOR ROLE "{owner}" IN SCHEMA public '
                f"GRANT SELECT, INSERT ON TABLES TO {role}"
            )
        )

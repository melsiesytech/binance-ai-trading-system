"""Alembic environment. The database URL comes from application settings or the caller,
never from alembic.ini, so credentials stay out of the repository."""

from alembic import context

from trading_system.persistence.db import make_engine
from trading_system.persistence.models import Base

config = context.config


def _url() -> str:
    url = config.attributes.get("url")
    if url:
        return str(url)
    from trading_system.config.settings import load_app_settings

    return load_app_settings().database_url.get_secret_value()


def run_migrations_online() -> None:
    engine = make_engine(_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    raise RuntimeError("Offline migrations are not supported")
run_migrations_online()

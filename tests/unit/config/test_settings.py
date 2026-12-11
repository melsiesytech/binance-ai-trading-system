import pytest

from trading_system.config.safety import UnsafeConfigurationError
from trading_system.config.settings import load_app_settings


def test_defaults() -> None:
    s = load_app_settings({"DATABASE_URL": "sqlite:///x.db"})
    assert s.app_env == "development"
    assert s.log_level == "INFO"
    assert s.safety.trading_mode == "paper"


def test_database_url_required() -> None:
    with pytest.raises(ValueError, match="DATABASE_URL"):
        load_app_settings({})


def test_app_settings_refuses_unsafe() -> None:
    with pytest.raises(UnsafeConfigurationError):
        load_app_settings({"DATABASE_URL": "sqlite:///x.db", "ALLOW_MARGIN": "true"})


def test_invalid_log_level_rejected() -> None:
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        load_app_settings({"DATABASE_URL": "sqlite:///x.db", "LOG_LEVEL": "LOUD"})


def test_database_url_not_in_repr() -> None:
    s = load_app_settings({"DATABASE_URL": "postgresql://u:hunter2@h/db"})
    assert "hunter2" not in repr(s)
    assert "hunter2" not in str(s.model_dump())
    assert s.database_url.get_secret_value() == "postgresql://u:hunter2@h/db"

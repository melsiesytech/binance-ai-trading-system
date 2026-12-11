import io

import structlog

from trading_system.config.settings import load_app_settings
from trading_system.core.logging import configure_logging


def test_app_settings_logged_safely() -> None:
    s = io.StringIO()
    configure_logging("INFO", stream=s)
    settings = load_app_settings({"DATABASE_URL": "postgresql://u:hunter2@h/db"})
    structlog.get_logger().info("settings", settings=settings.model_dump(mode="json"))
    structlog.get_logger().info("raw", url=settings.database_url.get_secret_value())
    assert "hunter2" not in s.getvalue()

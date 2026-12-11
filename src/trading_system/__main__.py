"""Command line entry point: ``python -m trading_system health``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from trading_system.config.safety import UnsafeConfigurationError
from trading_system.config.settings import ConfigurationError, load_app_settings
from trading_system.core.logging import configure_logging
from trading_system.monitoring.health import check_health
from trading_system.persistence.db import make_engine


def _health() -> int:
    env_file = Path(".env")
    try:
        settings = load_app_settings(env_file=env_file if env_file.is_file() else None)
    except (UnsafeConfigurationError, ConfigurationError) as exc:
        print(json.dumps({"healthy": False, "error": str(exc)}))
        return 1
    configure_logging(settings.log_level, stream=sys.stderr)
    try:
        engine = make_engine(settings.database_url.get_secret_value())
    except Exception as exc:  # bad/unsupported URL: report the type only, never the URL
        print(json.dumps({"healthy": False, "error": f"database url: {type(exc).__name__}"}))
        return 1
    try:
        report = check_health(engine, settings.safety)
    finally:
        engine.dispose()
    print(json.dumps({"healthy": report.healthy, "checks": report.checks}))
    return 0 if report.healthy else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trading_system")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("health", help="check database, schema and safety settings")
    args = parser.parse_args(argv)
    if args.command == "health":
        return _health()
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())

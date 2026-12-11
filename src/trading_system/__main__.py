"""Command line entry point: ``python -m trading_system health``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from trading_system.config.safety import UnsafeConfigurationError
from trading_system.config.settings import ConfigurationError, load_app_settings
from trading_system.core.logging import configure_logging
from trading_system.monitoring.health import check_health
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger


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


def _data_quality(
    datadir: Path, timeframe: str, now: datetime, allowlist: Path | None = None
) -> int:
    from trading_system.data.quality import DataStatus, assess_directory

    expected: list[str] | None = None
    if allowlist is not None:
        from trading_system.integrations.freqtrade.guard import load_allowlist  # pure Python

        expected = load_allowlist(allowlist)
    reports = assess_directory(datadir, timeframe, now, expected_pairs=expected)
    all_ok = bool(reports) and all(r.status is DataStatus.OK for r in reports)
    print(json.dumps({"all_ok": all_ok, "pairs": [r.to_json() for r in reports]}))
    return 0 if all_ok else 1


def _risk(args: argparse.Namespace) -> int:
    from trading_system.risk import controls

    try:
        settings = load_app_settings(env_file=Path(".env") if Path(".env").is_file() else None)
        engine = make_engine(settings.database_url.get_secret_value())
    except Exception as exc:  # never print the URL
        print(json.dumps({"error": f"configuration: {type(exc).__name__}"}))
        return 1
    ledger = Ledger(engine)
    try:
        if args.risk_command == "status":
            report = controls.status(ledger)
            print(json.dumps(report))
            return 0 if report["readable"] else 1
        now = datetime.now(UTC)
        if args.risk_command == "emergency-stop":
            event = controls.set_emergency_stop(ledger, args.state == "on", args.reason, now)
        else:
            event = controls.reset_breaker(ledger, args.reason, now)
    except controls.ControlError as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    finally:
        engine.dispose()
    out = {"event": event.kind, "id": str(event.id), "at": event.recorded_at.isoformat()}
    if "peak_baseline" in event.payload:
        out["peak_baseline"] = event.payload["peak_baseline"]
    print(json.dumps(out))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trading_system")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("health", help="check database, schema and safety settings")
    dq = sub.add_parser("data-quality", help="check downloaded OHLCV files")
    dq.add_argument("--datadir", type=Path, required=True)
    dq.add_argument("--timeframe", default="1h")
    dq.add_argument("--now", type=datetime.fromisoformat, default=None)
    dq.add_argument(
        "--allowlist", type=Path, default=None, help="pairs.json; missing pairs fail the check"
    )
    risk = sub.add_parser("risk", help="emergency stop and drawdown breaker (owner only)")
    risk_sub = risk.add_subparsers(dest="risk_command", required=True)
    risk_sub.add_parser("status", help="show emergency stop and breaker state")
    stop = risk_sub.add_parser("emergency-stop", help="set or clear the global emergency stop")
    stop.add_argument("state", choices=["on", "off"])
    stop.add_argument("--reason", required=True)
    reset = risk_sub.add_parser(
        "breaker-reset",
        help="reset a tripped drawdown breaker; current equity becomes the new peak (D-27)",
    )
    reset.add_argument("--reason", required=True)
    val = sub.add_parser(
        "validate", help="research backtests and a validation report for one strategy"
    )
    val.add_argument("--strategy", required=True, help="strategy key, e.g. trend-pullback")
    val.add_argument("--datadir", required=True, help="downloaded Binance 1h data (feather)")
    val.add_argument("--end", required=True, help="last day of data, YYYYMMDD")
    val.add_argument("--holdout", action="store_true", help="also run the locked holdout")
    val.add_argument("--user-data-dir", default="user_data")
    val.add_argument("--config", default="config/freqtrade/config.json")
    val.add_argument("--out", default="reports/validation")
    args = parser.parse_args(argv)
    if args.command == "validate":
        from trading_system.integrations.freqtrade import validation

        return validation.main(args)
    if args.command == "health":
        return _health()
    if args.command == "data-quality":
        return _data_quality(
            args.datadir, args.timeframe, args.now or datetime.now(UTC), args.allowlist
        )
    if args.command == "risk":
        return _risk(args)
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())

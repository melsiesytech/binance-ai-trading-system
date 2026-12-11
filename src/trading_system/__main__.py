"""Command line entry point: ``python -m trading_system health``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import Engine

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


def _ledger_from_settings() -> tuple[Ledger, Engine] | None:
    try:
        settings = load_app_settings(env_file=Path(".env") if Path(".env").is_file() else None)
        engine = make_engine(settings.database_url.get_secret_value())
    except Exception as exc:  # never print the URL
        print(json.dumps({"error": f"configuration: {type(exc).__name__}"}))
        return None
    return Ledger(engine), engine


def _strategy(args: argparse.Namespace) -> int:
    """Owner-only strategy status changes; nothing here changes a strategy by itself."""
    from trading_system.domain.intelligence import StrategyDefinition
    from trading_system.integrations.freqtrade.launch import _config_dir
    from trading_system.strategies import promotion as pr
    from trading_system.strategies.registry import load_registry

    if args.strategy_command == "thresholds-hash":
        cfg = pr.load_promotion(_config_dir() / "intelligence" / "promotion.yaml")
        print(
            json.dumps(
                {"thresholds_sha256": cfg.thresholds_sha256(), "approved": cfg.owner_approved}
            )
        )
        return 0
    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    now = datetime.now(UTC)
    try:
        if args.strategy_command == "status":
            out = {}
            for key in sorted(load_registry(_config_dir() / "strategies")):
                row = ledger.latest(StrategyDefinition, strategy_key=key)
                out[key] = (
                    {"status": None}
                    if row is None
                    else {
                        "status": row.status.value,
                        "version": row.version,
                        "enabled": row.enabled,
                    }
                )
            print(json.dumps(out))
            return 0
        if args.strategy_command == "mark-backtested":
            row = pr.mark_backtested(ledger, args.key, args.report, args.reason, now)
        elif args.strategy_command == "promote":
            cfg = pr.load_promotion(_config_dir() / "intelligence" / "promotion.yaml")
            row = pr.promote(ledger, args.key, args.report, args.reason, cfg, now)
        elif args.strategy_command == "suspend":
            row = pr.suspend(ledger, args.key, args.reason, now)
        else:
            row = pr.retire(ledger, args.key, args.reason, now)
    except pr.PromotionRefused as exc:
        print(json.dumps({"refused": exc.reasons}))
        return 1
    finally:
        engine.dispose()
    print(
        json.dumps(
            {"strategy": row.strategy_key, "version": row.version, "status": row.status.value}
        )
    )
    return 0


def _write_report(out_dir: Path, name: str, report: dict[str, object]) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({"report": str(path)}))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    """Reports only: they never change a setting, threshold or strategy status."""
    from trading_system.intelligence import evaluation as ev
    from trading_system.intelligence.evaluation import ledger_view

    if args.evaluate_command == "regime":
        import pandas as pd

        from trading_system.integrations.freqtrade import pipeline as pl
        from trading_system.integrations.freqtrade.guard import load_allowlist
        from trading_system.integrations.freqtrade.launch import _config_dir
        from trading_system.intelligence.regime.rules import load_regime_config
        from trading_system.intelligence.selection import Evidence

        regime = load_regime_config(_config_dir() / "intelligence" / "regime.yaml")
        frames = {}
        for pair in load_allowlist(args.allowlist):
            path = args.datadir / f"{pair.replace('/', '_')}-1h.feather"
            if not path.is_file():
                print(json.dumps({"error": f"no data for {pair}: {path.name}"}))
                return 1
            raw = pd.read_feather(path)
            frames[pair] = pl.analyse(raw, {}, regime, research=True, evidence=Evidence())
        report = ev.regime_report(frames, horizon=args.horizon)
        report["walk_forward_rules"] = ev.walk_forward(ev.RuleBaseline(), frames, 4, args.horizon)
        return _write_report(args.out, "regime", report)
    if args.ledger:
        engine = make_engine(args.ledger)
        ledger = Ledger(engine)
    else:
        opened = _ledger_from_settings()
        if opened is None:
            return 1
        ledger, engine = opened
    try:
        if args.evaluate_command == "trades":
            outcomes = ledger_view.trade_outcomes(ledger)
            report = {
                "ranking": ev.ranking_report(outcomes),
                "strategy_by_regime": ev.strategy_by_regime(outcomes),
            }
            return _write_report(args.out, "trades", report)
        from trading_system.config.risk import load_risk_config
        from trading_system.integrations.freqtrade.launch import _config_dir
        from trading_system.portfolio.capital import capital_report

        cfg = load_risk_config(_config_dir() / "risk" / "provisional.yaml")
        report = capital_report(
            ledger_view.snapshots(ledger), ledger_view.rejection_counts(ledger), cfg
        )
        return _write_report(args.out, "capital", report)
    finally:
        engine.dispose()


def _fundamentals(args: argparse.Namespace) -> int:
    from trading_system.integrations.freqtrade.guard import load_allowlist  # pure Python
    from trading_system.intelligence.fundamentals import FundamentalsError, announcements

    allowlist = load_allowlist(args.allowlist)
    try:
        written = announcements.refresh(
            announcements.fetch_latest, args.out, allowlist, datetime.now(UTC)
        )
    except FundamentalsError as exc:
        print(json.dumps({"error": str(exc), "cache": str(args.out)}))
        return 1
    print(
        json.dumps(
            {
                "cache": str(args.out),
                "reviewed_at": written.reviewed_at.isoformat(),
                "notices": [f"{o.asset}: {o.detail}" for o in written.observations],
            }
        )
    )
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
    strat = sub.add_parser("strategy", help="strategy status changes (owner only)")
    strat_sub = strat.add_subparsers(dest="strategy_command", required=True)
    strat_sub.add_parser("status", help="each strategy's current status in the ledger")
    strat_sub.add_parser(
        "thresholds-hash", help="the value the owner copies to approved_sha256 (D-31)"
    )
    for name, text in (
        ("mark-backtested", "DRAFT -> BACKTESTED from a validation report of this version"),
        ("promote", "BACKTESTED -> VALIDATED; refused unless the gate and holdout pass"),
    ):
        cmd = strat_sub.add_parser(name, help=text)
        cmd.add_argument("key")
        cmd.add_argument("--report", type=Path, required=True, help="the report's .json file")
        cmd.add_argument("--reason", required=True)
    for name, text in (("suspend", "VALIDATED -> SUSPENDED"), ("retire", "any -> RETIRED")):
        cmd = strat_sub.add_parser(name, help=text)
        cmd.add_argument("key")
        cmd.add_argument("--reason", required=True)
    evaluate = sub.add_parser("evaluate", help="evaluation reports (they change nothing)")
    ev_sub = evaluate.add_subparsers(dest="evaluate_command", required=True)
    reg = ev_sub.add_parser("regime", help="do the regime labels separate what happens next?")
    reg.add_argument("--datadir", type=Path, required=True, help="downloaded 1h feather data")
    reg.add_argument("--allowlist", type=Path, default=Path("config/freqtrade/pairs.json"))
    reg.add_argument("--horizon", type=int, default=24, help="forward candles")
    for name, text in (
        ("trades", "ranking calibration and strategy results by regime"),
        ("capital", "how much of the wallet the limits let the system use"),
    ):
        cmd = ev_sub.add_parser(name, help=text)
        cmd.add_argument("--ledger", default=None, help="ledger URL; default DATABASE_URL")
        cmd.add_argument("--out", type=Path, default=Path("reports/evaluation"))
    reg.add_argument("--out", type=Path, default=Path("reports/evaluation"))
    fund = sub.add_parser("fundamentals", help="fundamentals sources (block-only)")
    fund_sub = fund.add_subparsers(dest="fundamentals_command", required=True)
    ref = fund_sub.add_parser(
        "refresh", help="update the Binance delisting announcements cache (no keys)"
    )
    ref.add_argument("--out", type=Path, default=Path("user_data/fundamentals/announcements.json"))
    ref.add_argument("--allowlist", type=Path, default=Path("config/freqtrade/pairs.json"))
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
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "strategy":
        return _strategy(args)
    if args.command == "fundamentals":
        return _fundamentals(args)
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())

"""Command line entry point: ``python -m trading_system health``."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from sqlalchemy import Engine

from trading_system.config.safety import UnsafeConfigurationError
from trading_system.config.settings import ConfigurationError, load_app_settings
from trading_system.core.logging import configure_logging
from trading_system.monitoring.health import check_health
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger

if TYPE_CHECKING:
    from trading_system.config.risk import RiskConfig
    from trading_system.evidence.gate import GateConfig, ParityGate
    from trading_system.evidence.regime_cells import CellParams
    from trading_system.governance.states import RuleStamp
    from trading_system.research.ml.ladder import LadderResult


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


APP_ROLE = "trading_app"
APP_PASSWORD_MIN_LENGTH = 20


def _app_password_problem(password: str, owner_url: str) -> str | None:
    """Why the app role password is unusable, or None. Never includes the value.

    Letters and digits only: compose writes it into the bot's connection URL unescaped,
    where ``@ : / # % ?`` would break it. It must differ from the owner password, or the
    add-and-read role (D-24) would protect nothing once either leaks."""
    from sqlalchemy.engine import make_url

    if not password.isascii() or not password.isalnum():
        return "POSTGRES_APP_PASSWORD must be letters and digits only (run scripts/init_env.ps1)"
    if len(password) < APP_PASSWORD_MIN_LENGTH:
        return (
            f"POSTGRES_APP_PASSWORD must be at least {APP_PASSWORD_MIN_LENGTH} characters "
            "(run scripts/init_env.ps1)"
        )
    try:
        owner_password = make_url(owner_url).password
    except Exception:  # an unparsable owner URL fails later, without printing it
        owner_password = None
    if owner_password is not None and password == owner_password:
        return "POSTGRES_APP_PASSWORD must differ from POSTGRES_PASSWORD"
    return None


def _db_setup() -> int:
    """Run by the one-shot ``migrate`` service before the bot starts. The owner URL and
    the app password come from the environment; neither is ever printed."""
    import os

    from trading_system.persistence.db import run_migrations
    from trading_system.persistence.roles import ensure_app_role

    url = os.environ.get("MIGRATION_DATABASE_URL", "")
    password = os.environ.get("POSTGRES_APP_PASSWORD", "")
    missing = [
        n
        for n, v in (("MIGRATION_DATABASE_URL", url), ("POSTGRES_APP_PASSWORD", password))
        if not v
    ]
    if missing:
        print(json.dumps({"error": f"set {', '.join(missing)} in .env"}))
        return 1
    problem = _app_password_problem(password, url)
    if problem:
        print(json.dumps({"error": problem}))
        return 1
    try:
        run_migrations(url)
        engine = make_engine(url)
        try:
            ensure_app_role(engine, APP_ROLE, password)
        finally:
            engine.dispose()
    except Exception as exc:  # type name only: never the URL or password
        print(json.dumps({"error": f"database setup failed: {type(exc).__name__}"}))
        return 1
    print(json.dumps({"migrated": True, "app_role": APP_ROLE}))
    return 0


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


def _gate_and_risk(config_dir: Path) -> tuple[GateConfig, RiskConfig]:
    """gate.yaml and the provisional risk limits for ``strategy promote``; unusable files
    refuse the promotion."""
    import yaml

    from trading_system.config.risk import load_risk_config
    from trading_system.evidence.gate import load_gate
    from trading_system.strategies.promotion import PromotionRefused

    try:
        gate_cfg = load_gate(config_dir / "intelligence" / "gate.yaml")
        risk_cfg = load_risk_config(config_dir / "risk" / "provisional.yaml")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise PromotionRefused([f"gate or risk config unusable: {exc}"]) from exc
    return gate_cfg, risk_cfg


def _rule_stamp(ledger: Ledger, config_dir: Path) -> RuleStamp:
    """The rule set and gate thresholds in force, recorded with an owner change. Unusable
    files leave their hash empty: they never block a suspension or retirement."""
    import yaml

    from trading_system.evidence.gate import load_gate
    from trading_system.governance import rules as gr

    try:
        gate = load_gate(config_dir / "intelligence" / "gate.yaml")
    except (OSError, ValueError, yaml.YAMLError):
        gate = None
    return gr.stamp(gr.rule_state(config_dir / "intelligence" / "governance.yaml", ledger), gate)


def _cell_params(ledger: Ledger, config_dir: Path) -> CellParams | None:
    """The ``regime_cells`` section of governance.yaml for ``strategy promote``. The promotion
    also needs the file signed (``_rule_stamp``). None refuses the promotion."""
    from trading_system.governance import rules as gr

    rules = gr.rule_state(config_dir / "intelligence" / "governance.yaml", ledger).current
    return None if rules is None or rules.regime_cells is None else rules.regime_cells.params()


def _min_reference_trades(ledger: Ledger, config_dir: Path) -> int | None:
    """The largest ``suspension.min_reference_trades`` of the rule sets suspension runs with
    (governance.yaml and the last signed rules, D-76); None when the rules are unusable, which
    refuses (fail closed)."""
    from trading_system.governance import rules as gr
    from trading_system.governance.decisions import risk_rule_sets

    state = gr.rule_state(config_dir / "intelligence" / "governance.yaml", ledger)
    sets = risk_rule_sets(state)
    return max((r.suspension.min_reference_trades for r in sets), default=None)


def _demote(
    ledger: Ledger, key: str, to: Literal["SUSPENDED", "RETIRED"], reason: str, now: datetime
) -> dict[str, str]:
    """The owner's forced demotion, and the strategy's row afterwards. A suspension of an
    already SUSPENDED strategy writes no new row, only the force: ``held`` then names the
    ``governance.forced`` event recorded (the rules never reinstate it until ``release``)."""
    from trading_system.domain.events import SystemEvent
    from trading_system.domain.intelligence import StrategyDefinition
    from trading_system.governance import owner
    from trading_system.integrations.freqtrade.launch import _config_dir

    if to == "RETIRED":
        print(
            "RETIRED is permanent for this spec: it can never be promoted again.",
            file=sys.stderr,
        )
    done = owner.demote(ledger, key, to, reason, now, _rule_stamp(ledger, _config_dir()))
    row = ledger.latest(StrategyDefinition, strategy_key=key)
    if row is None:  # unreachable: demote refuses an unknown strategy
        raise RuntimeError(f"no ledger row for {key}")
    out = {"strategy": row.strategy_key, "version": row.version, "status": row.status.value}
    if isinstance(done, SystemEvent):
        out["held"] = done.kind
    return out


def _governance_owner(args: argparse.Namespace) -> int:
    """``governance kill-switch | demote | release``: the owner's commands. They work signed
    or unsigned and change no limit."""
    from trading_system.governance import owner
    from trading_system.governance.states import TransitionRefused
    from trading_system.risk import controls

    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    now = datetime.now(UTC)
    try:
        if args.governance_command == "demote":
            out = _demote(ledger, args.key, args.to, args.reason, now)
        else:
            if args.governance_command == "kill-switch":
                event = owner.kill_switch(ledger, args.state == "on", args.reason, now)
            else:
                event = owner.release(ledger, args.key, args.reason, now)
            out = {"event": event.kind, "at": event.recorded_at.isoformat()}
    except TransitionRefused as exc:
        print(json.dumps({"refused": exc.reasons}))
        return 1
    except controls.ControlError as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    except Exception as exc:  # type name only: never the URL
        print(json.dumps({"error": f"not written: {type(exc).__name__}"}))
        return 1
    finally:
        engine.dispose()
    print(json.dumps(out))
    return 0


def _strategy(args: argparse.Namespace) -> int:
    """Owner-only strategy status changes; nothing here changes a strategy by itself."""
    from trading_system.domain.intelligence import StrategyDefinition
    from trading_system.governance.states import TransitionRefused
    from trading_system.integrations.freqtrade.launch import _config_dir
    from trading_system.strategies import promotion as pr
    from trading_system.strategies.registry import load_registry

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
        if args.strategy_command == "promote":
            from trading_system.integrations.freqtrade.guard import load_allowlist

            gate_cfg, risk_cfg = _gate_and_risk(_config_dir())
            try:
                allowlist = load_allowlist(_config_dir() / "freqtrade" / "pairs.json")
            except (OSError, ValueError) as exc:
                raise pr.PromotionRefused([f"pair allowlist unusable: {exc}"]) from exc
            row = pr.promote(
                ledger,
                args.key,
                args.report,
                args.reason,
                gate_cfg,
                risk_cfg.max_drawdown,
                risk_cfg.risk_per_trade,
                now,
                stamp=_rule_stamp(ledger, _config_dir()),
                allowlist=allowlist,
                cell_params=_cell_params(ledger, _config_dir()),
                min_reference_trades=_min_reference_trades(ledger, _config_dir()),
            )
        else:  # suspend | retire: the same forced demotion as `governance demote`
            to: Literal["SUSPENDED", "RETIRED"] = (
                "SUSPENDED" if args.strategy_command == "suspend" else "RETIRED"
            )
            try:
                demoted = _demote(ledger, args.key, to, args.reason, now)
            except TransitionRefused:
                raise
            except Exception as exc:  # type name only: never the URL (as `governance demote`)
                print(json.dumps({"error": f"not written: {type(exc).__name__}"}))
                return 1
            print(json.dumps(demoted))
            return 0
    except (pr.PromotionRefused, TransitionRefused) as exc:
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


def _governance_replay(args: argparse.Namespace) -> int:
    """``governance replay``: the suspension and retirement rules on synthetic trades. It
    changes nothing. Without ``--seed`` it runs the averaged replay the rules are judged on
    (owner decision D-82: the mean over ``REPLAY_RUNS`` replays); with ``--seed`` one replay
    of that seed, for diagnosis. Exit 1 when a target is missed or the rules are unusable."""
    import yaml

    from trading_system.governance.replay import averaged_replay, replay, write_replay
    from trading_system.governance.rules import load_rules
    from trading_system.integrations.freqtrade.launch import _config_dir

    try:
        rules = load_rules(_config_dir() / "intelligence" / "governance.yaml")
    except (OSError, ValueError, yaml.YAMLError) as exc:  # this file holds no secrets
        print(json.dumps({"error": f"governance rules unusable: {type(exc).__name__}: {exc}"}))
        return 1
    result = (
        averaged_replay(rules, runs=args.runs)
        if args.seed is None
        else replay(rules, runs=args.runs, seed=args.seed)
    )
    try:
        write_replay(result, args.out)
    except OSError as exc:
        print(json.dumps({"error": f"cannot write the report: {type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(result.to_json()))
    return 0 if result.passed else 1


def _governance_adoption_calibration(args: argparse.Namespace) -> int:
    """``governance adoption-calibration``: the model adoption test on synthetic trades. It
    changes nothing; exit 1 when a target is missed or the rules are unusable."""
    import yaml

    from trading_system.governance.adoption import calibrate_adoption, write_adoption
    from trading_system.governance.rules import load_rules
    from trading_system.integrations.freqtrade.launch import _config_dir

    try:
        rules = load_rules(_config_dir() / "intelligence" / "governance.yaml")
        result = calibrate_adoption(rules)
    except (OSError, ValueError, yaml.YAMLError) as exc:  # this file holds no secrets
        print(json.dumps({"error": f"governance rules unusable: {type(exc).__name__}: {exc}"}))
        return 1
    try:
        write_adoption(result, args.out)
    except OSError as exc:
        print(json.dumps({"error": f"cannot write the report: {type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(result.to_json()))
    return 0 if result.passed else 1


def _governance_rulebook(args: argparse.Namespace) -> int:
    """``governance rulebook``: write the rulebook, or with ``--check`` exit 1 when the file
    differs from a fresh generation. Incomplete evidence is shown in it, not an error."""
    from trading_system.config.risk import load_risk_config
    from trading_system.evidence.gate import load_gate
    from trading_system.governance import rulebook as rb
    from trading_system.governance.rules import load_rules
    from trading_system.integrations.freqtrade.launch import _config_dir

    config_dir = _config_dir()
    try:
        load_rules(config_dir / "intelligence" / "governance.yaml")
        load_gate(config_dir / "intelligence" / "gate.yaml")
        load_risk_config(config_dir / "risk" / "provisional.yaml")
    except Exception as exc:  # these files hold no secrets
        print(json.dumps({"error": f"rulebook config unreadable: {type(exc).__name__}: {exc}"}))
        return 1
    try:
        book = rb.build(config_dir, args.calibration)
    except Exception as exc:  # no secrets: rule files and synthetic trades only
        print(json.dumps({"error": f"rulebook could not be built: {type(exc).__name__}: {exc}"}))
        return 1
    out: dict[str, Any] = {
        "out": str(args.out),
        "rules_sha256": book.rules_sha256,
        "evidence_complete": book.complete,
        "evidence": {item.name: item.status for item in book.evidence},
    }
    data = book.text.encode()
    if args.check:
        try:
            out["current"] = args.out.read_bytes() == data
        except OSError:
            out["current"] = False
        print(json.dumps(out))
        return 0 if out["current"] else 1
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(data)
    except OSError as exc:
        print(json.dumps({"error": f"cannot write the rulebook: {type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(out))
    return 0


def _governance_sign(args: argparse.Namespace) -> int:
    """``governance sign``: the owner's signature. Refused (exit 1, nothing changed) unless the
    rulebook is current and its evidence passes."""
    print(
        "WARNING (owner only): signing authorises autonomous promotion, suspension and "
        "retirement of strategies under these rules. It never authorises live trading.",
        file=sys.stderr,
    )
    from trading_system.governance import signing
    from trading_system.integrations.freqtrade.launch import _config_dir

    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        signed = signing.sign_rules(
            _config_dir(), args.rulebook, args.calibration, ledger, datetime.now(UTC)
        )
    except signing.SignRefused as exc:
        print(json.dumps({"refused": exc.reasons}))
        return 1
    finally:
        engine.dispose()
    print(json.dumps({"approved_sha256": signed}))
    return 0


def _governance_run_once() -> int:
    """``governance run-once``: one pass of the ops governance job (suspension and retirement
    always; promotion only when every signature holds). Prints what it did; exit 1 when the
    ledger cannot be read or a wanted change was not written."""
    from trading_system.integrations.freqtrade.launch import _config_dir
    from trading_system.ops.governance import GovernancePaths, condition_alerts, run_once
    from trading_system.ops.service import REPORTS_ROOT, _keys

    config_dir = _config_dir()
    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        result = run_once(  # an unreadable registry still evaluates the live strategies
            ledger,
            lambda: _keys(config_dir),
            GovernancePaths(config_dir, REPORTS_ROOT),
            datetime.now(UTC),
        )
    except Exception as exc:  # type name only: never the URL
        print(json.dumps({"error": f"governance run failed: {type(exc).__name__}"}))
        return 1
    finally:
        engine.dispose()
    print(
        json.dumps(
            {
                "transitions": [
                    {
                        "strategy": t.strategy_key,
                        "version": t.version,
                        "from": t.from_status.value,
                        "to": t.to_status.value,
                        "rule": t.rule,
                        "reason": t.reason,
                    }
                    for t in result.transitions
                ],
                "model_transitions": [
                    {
                        "model": t.name,
                        "version": t.version,
                        "strategy": t.strategy_key,
                        "from": t.from_status.value,
                        "to": t.to_status.value,
                        "rule": t.rule,
                        "reason": t.reason,
                    }
                    for t in result.model_transitions
                ],
                "frozen": result.frozen,
                "notes": result.notes,
                "alerts": [
                    {"level": a.level, "key": a.key, "text": a.text}
                    for a in [*result.alerts, *condition_alerts(result)]
                ],
            }
        )
    )
    return 1 if result.failed else 0


def _dashboard(args: argparse.Namespace) -> int:
    """``dashboard serve`` and ``dashboard snapshot``. Both only read. Without a usable ledger
    the page still opens and says that the ledger could not be read."""
    from trading_system.config.risk import load_risk_config
    from trading_system.dashboard.server import serve, snapshot_page
    from trading_system.dashboard.sources import ledger_reader
    from trading_system.dashboard.state import Dashboard
    from trading_system.integrations.freqtrade.launch import _config_dir

    env = Path(".env")
    try:
        url = load_app_settings(env_file=env if env.is_file() else None).database_url
        ledger = ledger_reader(url.get_secret_value())
    except Exception as exc:  # type name only: never the URL
        print(json.dumps({"warning": f"no ledger: {type(exc).__name__}"}), file=sys.stderr)
        ledger = None
    wallet = load_risk_config(_config_dir() / "risk" / "provisional.yaml").paper_wallet_usdt
    dash = Dashboard(
        reports=args.reports,
        paper_db=args.user_data_dir / "db" / "tradesv3.dryrun.sqlite",
        start_equity=float(wallet),
        ledger=ledger,
    )
    if args.dashboard_command == "snapshot":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(snapshot_page(dash), encoding="utf-8")
        print(json.dumps({"file": str(args.out)}))
        return 0
    configure_logging("INFO", stream=sys.stderr)
    serve(dash, args.host, args.port).serve_forever()  # pragma: no cover - runs until stopped
    return 0  # pragma: no cover


def _governance_library() -> int:
    """``governance library``: the strategy library as a JSON list. Read only."""
    from trading_system.integrations.freqtrade.launch import _config_dir
    from trading_system.ops.governance import GovernancePaths, library_rows
    from trading_system.ops.service import REPORTS_ROOT, _keys

    config_dir = _config_dir()
    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        rows = library_rows(ledger, _keys(config_dir), GovernancePaths(config_dir, REPORTS_ROOT))
    except Exception as exc:  # type name only: never the URL
        print(json.dumps({"error": f"library unavailable: {type(exc).__name__}"}))
        return 1
    finally:
        engine.dispose()
    print(json.dumps([row.to_json() for row in rows]))
    return 0


def _governance_models() -> int:
    """``governance models``: every model with its status and, under the current
    governance.yaml (signed or not), whether the adoption test adopts its rung. Read only."""
    from trading_system.governance import rules as gr
    from trading_system.governance.models import model_rows
    from trading_system.integrations.freqtrade.launch import _config_dir

    config_dir = _config_dir()
    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        rules = gr.rule_state(config_dir / "intelligence" / "governance.yaml", ledger).current
        rows = model_rows(ledger, None if rules is None else rules.models)
    except Exception as exc:  # type name only: never the URL
        print(json.dumps({"error": f"models unavailable: {type(exc).__name__}"}))
        return 1
    finally:
        engine.dispose()
    print(json.dumps(rows))
    return 0


def _governance_model_retire(args: argparse.Namespace) -> int:
    """``governance model-retire``: the owner retires one model, signed or not. Replacing an
    ACTIVE model is only done this way."""
    from trading_system.governance import owner
    from trading_system.governance.states import TransitionRefused
    from trading_system.integrations.freqtrade.launch import _config_dir

    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        stamp = _rule_stamp(ledger, _config_dir())
        owner.retire_model(ledger, args.name, args.version, args.reason, datetime.now(UTC), stamp)
    except TransitionRefused as exc:
        print(json.dumps({"refused": exc.reasons}))
        return 1
    except Exception as exc:  # type name only: never the URL
        print(json.dumps({"error": f"not written: {type(exc).__name__}"}))
        return 1
    finally:
        engine.dispose()
    print(json.dumps({"retired": f"{args.name}@{args.version}"}))
    return 0


def _governance(args: argparse.Namespace) -> int:
    """``governance status``: the rule set's hash and signature, and why promotion is frozen.
    Read only. Unusable governance rules are a freeze reason; an unusable gate or risk file
    or ledger is an error (exit 1)."""
    from trading_system.config.risk import load_risk_config
    from trading_system.evidence.gate import load_gate
    from trading_system.governance import rules as gr
    from trading_system.integrations.freqtrade.launch import _config_dir
    from trading_system.risk import controls

    config_dir = _config_dir()
    try:
        gate = load_gate(config_dir / "intelligence" / "gate.yaml")
        risk = load_risk_config(config_dir / "risk" / "provisional.yaml")
    except Exception as exc:  # these files hold no secrets
        print(json.dumps({"error": f"gate or risk config unusable: {type(exc).__name__}: {exc}"}))
        return 1
    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        state = gr.rule_state(config_dir / "intelligence" / "governance.yaml", ledger)
        kill_switch = controls.emergency_stop_active(ledger)
    except Exception as exc:  # type name only: never the URL
        print(json.dumps({"error": f"ledger unreadable: {type(exc).__name__}"}))
        return 1
    finally:
        engine.dispose()
    frozen = gr.freeze_reasons(state, gate, risk.max_drawdown, risk.risk_per_trade, kill_switch)
    print(
        json.dumps(
            {
                "rules_sha256": gr.stamp(state, gate).rules_sha256,
                "signed": state.signed,
                "snapshot_unusable": state.snapshot_unusable,
                "frozen": frozen,
                "kill_switch": kill_switch,
                "gate_signed": gate.owner_approved,
            }
        )
    )
    return 0


def _evidence_cells(report_path: Path, config_dir: Path) -> int:
    """``evidence cells``: the regime cells a promotion on this report would store, from the
    current gate.yaml and governance.yaml. Read only; no ledger."""
    import yaml

    from trading_system.evidence.gate import load_gate
    from trading_system.governance.rules import load_rules
    from trading_system.strategies import promotion as pr

    intelligence = config_dir / "intelligence"
    try:
        cfg = load_gate(intelligence / "gate.yaml")
        section = load_rules(intelligence / "governance.yaml").regime_cells
        if section is None:
            raise ValueError(pr.NO_CELL_RULE)
        report, _ = pr.read_report(report_path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    try:
        cells = pr.cells_for(report, cfg, section.params())
    except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError) as exc:
        print(json.dumps({"error": f"{pr.NO_CELLS}: {type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps({"cells": cells.to_json(), "alpha": cells.alpha, "tested": cells.tested}))
    return 0


def _evidence(args: argparse.Namespace) -> int:
    """Gate calibration, the owner's signature, the trial registry, regime cells and legacy
    imports.
    An unusable gate.yaml or risk file prints a JSON error and exits 1 (as ``validate`` and
    ``strategy promote`` do)."""
    from datetime import timedelta

    import yaml
    from pydantic import ValidationError

    from trading_system.config.risk import load_risk_config
    from trading_system.evidence import calibration as cal
    from trading_system.evidence.gate import load_gate
    from trading_system.integrations.freqtrade.launch import _config_dir

    gate_path = _config_dir() / "intelligence" / "gate.yaml"
    risk_path = _config_dir() / "risk" / "provisional.yaml"
    unusable = (OSError, ValueError, yaml.YAMLError, ValidationError)

    def config_error(exc: Exception) -> int:
        print(json.dumps({"error": f"gate or risk config unusable: {type(exc).__name__}: {exc}"}))
        return 1

    if args.evidence_command == "cells":
        return _evidence_cells(args.report, _config_dir())
    if args.evidence_command == "calibrate":
        try:
            cfg = load_gate(gate_path)
            risk = load_risk_config(risk_path)
        except unusable as exc:
            return config_error(exc)
        runs = cfg.calibration.runs if args.runs is None else args.runs
        result = cal.calibrate(
            cfg, risk.max_drawdown, risk.risk_per_trade, runs=runs, seed=args.seed
        )
        json_path, md_path = cal.write_reports(cfg, result, args.seed, args.out, datetime.now(UTC))
        out: dict[str, Any] = {
            "passed": result.passed,
            "null_single_pass": result.null_single_pass,
            "null_best_of_50_pass": result.null_best_of_50_pass,
            "null_clustered_pass": result.null_clustered_pass,
            "power_pass": result.power_pass,
            "runs": result.runs,
            "risk_max_drawdown": result.risk_max_drawdown,
            "risk_per_trade": result.risk_per_trade,
            "failed": cal.failed_targets(cfg, result),
            "report": str(json_path),
            "markdown": str(md_path),
        }
        if result.passed:
            try:
                cal.record_calibration(gate_path, result)
            except cal.CalibrationWriteRefused as exc:
                print(json.dumps(out | {"refused": f"calibration_sha256 not written: {exc}"}))
                return 1
        print(json.dumps(out))
        return 0 if result.passed else 1
    if args.evidence_command == "sign":
        print(
            "WARNING (owner only): signing authorises autonomous promotion of strategies "
            "under these gate thresholds.",
            file=sys.stderr,
        )
        try:
            risk = load_risk_config(risk_path)
            signed = cal.sign_gate(gate_path, args.result, risk.max_drawdown, risk.risk_per_trade)
        except cal.SignRefused as exc:  # a ValueError too: caught first
            print(json.dumps({"refused": str(exc)}))
            return 1
        except unusable as exc:
            return config_error(exc)
        print(json.dumps({"approved_sha256": signed}))
        return 0
    from trading_system.evidence.holdout import import_holdout_log
    from trading_system.evidence.trials import family_of, import_legacy_reports, selecting_trials

    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        if args.evidence_command == "trials":
            # a strategy key maps to its family, a family key maps to itself
            try:
                family = None if args.family is None else family_of(args.family)
            except OSError as exc:  # no grammar library: never fall back to the bare key
                print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
                return 1
            rows = selecting_trials(ledger, family)
            print(json.dumps([t.model_dump(mode="json") for t in rows]))
            return 0
        try:
            cfg = load_gate(gate_path)
        except unusable as exc:
            return config_error(exc)
        trials_added = import_legacy_reports(ledger, args.reports, datetime.now(UTC))
        log = args.reports / "holdout-log.jsonl"
        accesses = import_holdout_log(
            ledger,
            log,
            timedelta(days=cfg.holdout.span_days),
            timedelta(days=cfg.holdout.roll_days),
        )
        print(json.dumps({"trials_added": trials_added, "holdout_accesses_added": accesses}))
        return 0
    finally:
        engine.dispose()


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


def _ops(args: argparse.Namespace) -> int:
    """The ops service (Phase 7) and its one-off owner commands. Nothing here can create,
    size or approve a trade."""
    import os
    from datetime import date

    from trading_system.integrations.freqtrade.launch import _config_dir
    from trading_system.ops.alerts import Alerter, LogSink, TelegramSink
    from trading_system.ops.config import load_ops_config
    from trading_system.ops.service import Layout, build

    try:
        settings = load_app_settings(env_file=Path(".env") if Path(".env").is_file() else None)
        engine = make_engine(settings.database_url.get_secret_value())
    except Exception as exc:  # never print the URL
        print(json.dumps({"error": f"configuration: {type(exc).__name__}"}))
        return 1
    config_dir = _config_dir()
    cfg = load_ops_config(config_dir / "ops" / "ops.yaml")
    telegram = TelegramSink.from_env(os.environ)
    alerter = Alerter(telegram or LogSink(), cfg.alert_repeat)
    layout = Layout(
        config_dir,
        Path("user_data"),
        Path("backups"),
        Path("reports/daily"),
        cfg.marketdata.root,  # health.disk and health.capture measure the configured root
    )
    ledger = Ledger(engine)
    if args.ops_command == "run":  # pragma: no cover - the long-running service
        configure_logging(settings.log_level, stream=sys.stderr)
        build(cfg, engine, ledger, layout, settings.safety, alerter).run_forever()
        return 0
    now = datetime.now(UTC)
    if args.ops_command == "status":
        from trading_system.ops.monitor import HealthMonitor

        monitor = HealthMonitor(cfg, engine, ledger, layout.paths, settings.safety)
        if args.no_ping:
            monitor = HealthMonitor(
                cfg, engine, ledger, layout.paths, settings.safety, ping=lambda url: True
            )
        try:
            states = monitor.check(now)
        finally:
            engine.dispose()
        off = "off (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env)"
        print(
            json.dumps(
                {
                    "alerts": "telegram" if telegram else off,
                    "checks": {
                        k: {"level": v.level, "detail": v.detail} for k, v in states.items()
                    },
                }
            )
        )
        return 0 if all(v.level == "ok" for v in states.values()) else 1
    # report
    from trading_system.ops.governance import GovernancePaths, governance_view
    from trading_system.ops.report import daily_report, render_markdown
    from trading_system.ops.service import REPORTS_ROOT, _keys

    day = date.fromisoformat(args.date)
    try:
        keys = _keys(config_dir)
        library, header = governance_view(ledger, keys, GovernancePaths(config_dir, REPORTS_ROOT))
        r = daily_report(
            ledger,
            day,
            cfg.timezone,
            strategy_keys=keys,
            health={},
            library=library,
            governance=header,
            now=now,
        )
    finally:
        engine.dispose()
    layout.reports.mkdir(parents=True, exist_ok=True)
    path = layout.reports / f"{day}.md"
    path.write_text(render_markdown(r))
    print(json.dumps({"report": str(path)}))
    return 0


def _archive_fetch() -> Any:
    """The network fetcher for the research archive; tests replace this with a fake."""
    from trading_system.research.data.fetch import http_fetch  # pragma: no cover - network

    return http_fetch  # pragma: no cover - network


def _research_installed() -> bool:
    """False in the trading image, which is built without ``trading_system.research``."""
    return importlib.util.find_spec("trading_system.research") is not None


def _year_month(value: str) -> str:
    if not _research_installed():
        return value  # _research refuses the command before the value is used
    from trading_system.research.config import MONTH_PATTERN

    if not MONTH_PATTERN.match(value):
        raise argparse.ArgumentTypeError(f"expected YYYY-MM, got {value!r}")
    return value


CAPTURE_COMMANDS = ("capture", "capture-health", "capture-report")


def _capture(args: argparse.Namespace) -> int:
    """The book-capture sidecar and its checks. Public market data only: no API keys, no
    database, no .env (dispatched before ``_ops`` loads database settings)."""
    from trading_system.integrations.freqtrade.launch import _config_dir
    from trading_system.ops import capture as cap
    from trading_system.ops.config import load_ops_config

    config_dir = _config_dir()
    cfg = load_ops_config(config_dir / "ops" / "ops.yaml")
    root: Path = args.root if args.root is not None else cfg.marketdata.root
    now = datetime.now(UTC)
    if args.ops_command == "capture-health":
        path = root / "capture" / "status.json"
        try:
            status = json.loads(path.read_text()) if path.is_file() else None
        except (OSError, ValueError) as exc:
            print(json.dumps({"level": "critical", "detail": f"status: {type(exc).__name__}"}))
            return 1
        state = cap.capture_state(status, now, cfg)
        print(json.dumps({"level": state.level, "detail": state.detail}))
        return 1 if state.level == "critical" else 0
    if args.ops_command == "capture-report":
        end = now.replace(second=0, microsecond=0)
        days = getattr(args, "days", None)
        start = end - (timedelta(days=days) if days else cfg.capture.uptime_window)
        uptime = cap.capture_uptime(root, start, end)
        status_path = root / "capture" / "status.json"
        try:
            silent = list(json.loads(status_path.read_text()).get("silent_pairs") or [])
        except (OSError, ValueError, AttributeError):
            silent = []
        print(
            json.dumps(
                {
                    "silent_pairs": silent,
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "uptime": uptime,
                    "target": float(cfg.capture.uptime_target),
                    "meets_target": uptime >= float(cfg.capture.uptime_target),
                }
            )
        )
        return 0
    return _capture_run(root, cfg, config_dir / "freqtrade" / "pairs.json")


def _capture_run(root: Path, cfg: Any, allowlist: Path) -> int:  # pragma: no cover - service
    import signal

    from trading_system.ops import capture as cap

    stop = {"now": False}

    def _stop(signum: int, frame: object) -> None:
        stop["now"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    configure_logging("INFO", stream=sys.stderr)
    cap.run_capture(
        root,
        cfg,
        cap.websocket_source,
        lambda: datetime.now(UTC),
        lambda: cap.read_pairs(root, allowlist),
        lambda: stop["now"],
    )
    return 0


def _research_report(args: argparse.Namespace, store: Any, symbols: list[str] | None) -> int:
    from trading_system.research.data.quality import data_report

    report = data_report(store, args.interval, args.now or datetime.now(UTC), symbols)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"data-report-{args.interval}.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps({"report": str(path), "symbols": len(report)}))
    return 0


def _research_verify(args: argparse.Namespace, store: Any, symbols: list[str] | None) -> int:
    from dataclasses import asdict

    from trading_system.research.data.sync import Manifest, verify_period

    if not args.period or symbols is None:
        print(json.dumps({"error": "verify needs --period and --symbols"}))
        return 1
    fetch, manifest = _archive_fetch(), Manifest(args.root)
    results = [
        verify_period(fetch, store, manifest, s, args.interval, args.period) for s in symbols
    ]
    print(json.dumps({"results": [asdict(r) for r in results]}))
    return 0 if all(r.match for r in results) else 1


def _research_sync(
    args: argparse.Namespace, store: Any, symbols: list[str] | None, config_dir: Path
) -> int:
    """Archive sync under the store lock: exits 1 ("busy") while the research service or
    another command holds it."""
    from trading_system.research.data.store import StoreBusy

    try:
        with store.lock():
            return _research_sync_locked(args, store, symbols, config_dir)
    except StoreBusy as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


def _research_sync_locked(
    args: argparse.Namespace, store: Any, symbols: list[str] | None, config_dir: Path
) -> int:
    from trading_system.ops.config import load_ops_config
    from trading_system.ops.disk import BudgetExceeded, DiskBudget
    from trading_system.research.config import load_research_data_config
    from trading_system.research.data.archive import usdt_symbols
    from trading_system.research.data.fetch import FetchError
    from trading_system.research.data.sync import Manifest, ProgressLog, SyncResult, sync_symbols

    cfg = load_research_data_config(config_dir / "research" / "data.yaml")
    budget = load_ops_config(config_dir / "ops" / "ops.yaml").marketdata.budget_bytes
    root: Path = args.root
    now = args.now or datetime.now(UTC)
    fetch = _archive_fetch()
    manifest = Manifest(root)
    spec = cfg.archive.intervals.get(args.interval)
    if spec is None:
        print(json.dumps({"error": f"interval {args.interval} is not configured"}))
        return 1
    if getattr(args, "universe_members", False):
        from trading_system.research.universe.select import universe_members

        symbols = universe_members(store)
        if not symbols:
            print(json.dumps({"error": "no universe members yet: run research universe first"}))
            return 1
    try:
        if symbols is None:
            if spec.symbols != "all":
                print(json.dumps({"error": f"{args.interval} needs --symbols (universe members)"}))
                return 1
            symbols = usdt_symbols(fetch, cfg.archive.exclude_bases)
    except FetchError as exc:
        print(json.dumps({"error": f"symbol listing failed: {exc}"}))
        return 1
    disk = DiskBudget(root, budget)  # one walk per run, then a running total
    configure_logging("INFO", stream=sys.stderr)  # progress lines; stdout is the JSON summary
    res, progress = SyncResult(), ProgressLog(args.interval, len(symbols))
    try:
        sync_symbols(
            fetch,
            store,
            manifest,
            symbols,
            args.interval,
            args.since or spec.since,
            now,
            disk.require,
            disk.add,
            result=res,
            progress=progress,
        )
    except BudgetExceeded as exc:
        print(json.dumps({"error": str(exc), "budget_stop": True, "downloaded": res.downloaded}))
        return 1
    finally:
        progress.finish(res)
    print(
        json.dumps(
            {
                "downloaded": res.downloaded,
                "skipped": res.skipped,
                "refused": res.refused,
                "errors": res.errors,
            }
        )
    )
    return 1 if res.refused or res.errors else 0


def _announcements_fetch() -> Any:
    """The keyless Binance announcements fetch; tests replace this with a fake."""
    from trading_system.intelligence.fundamentals import announcements  # pragma: no cover

    return announcements.fetch_latest  # pragma: no cover - network


def _universe_stops() -> Any:
    """The library's 1R stop distances (every registered strategy); tests replace this."""
    from trading_system.integrations.freqtrade.launch import _config_dir
    from trading_system.research.universe.metrics import library_stop_distances
    from trading_system.strategies.registry import load_registry

    return library_stop_distances(load_registry(_config_dir() / "strategies"))


def _aware(value: datetime | None, name: str) -> datetime | None:
    if value is not None and (value.tzinfo is None or value.utcoffset() is None):
        raise ValueError(f"{name} must include a timezone, e.g. +00:00")
    return value


def _past_now(value: datetime | None) -> datetime:
    """The clock of a holdout-guarded command (``screen run``, ``screen bench``, ``parity``,
    ``inbox pull``). The hidden ``--now`` (tests) may only move the clock back: a later value
    would move the in-sample end into the holdout window, and a value without a timezone is
    ambiguous. Both raise ``ValueError`` (fail closed)."""
    real = datetime.now(UTC)
    if value is None:
        return real
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("--now must include a timezone, e.g. +00:00")
    if value > real:
        raise ValueError("--now is in the future: it would reach into the holdout window")
    return value


def _research_universe_select(args: argparse.Namespace, store: Any, cfg: Any) -> int:
    """``universe select`` under the store lock: exits 1 ("busy") while the research service
    or another command holds it."""
    from trading_system.research.data.store import StoreBusy

    try:
        with store.lock():
            return _research_universe_select_locked(args, store, cfg)
    except StoreBusy as exc:
        print(json.dumps({"error": str(exc), "published": False}))
        return 1


def _research_universe_select_locked(args: argparse.Namespace, store: Any, cfg: Any) -> int:
    from trading_system.research.universe import select as uni

    now = _aware(args.now, "--now") or datetime.now(UTC)
    current = uni.week_start(now)
    as_of = args.as_of or current  # parsed as Monday 00:00 UTC by argparse
    if as_of > now:
        print(json.dumps({"error": "--as-of is in the future"}))
        return 1
    live = uni.week_start(as_of) == current
    try:
        existing = uni.load_selection(store, uni.week_start(as_of).date())
        if existing is not None and live and _unpublished(store, existing):
            return _publish_stored_week(args, store, existing, now)
        if existing is not None:  # a stored week is never selected again
            print(
                json.dumps(
                    {
                        "week": existing.week.isoformat(),
                        "sha256": existing.sha256,
                        "status": "already selected",
                    }
                )
            )
            return 0
        stragglers: list[str] = []
        if live:
            status = uni.archive_ready(store, as_of, now)
            if not status.ready:
                print(
                    json.dumps(
                        {
                            "error": f"archive not ready: {len(status.missing)} of "
                            f"{status.candidates} candidate pairs have no ingested archive file "
                            f"for {status.day}; run research data sync and retry",
                            "missing": status.missing,
                            "published": False,
                        }
                    )
                )
                return 1
            stragglers = status.missing
    except uni.UniverseError as exc:
        print(json.dumps({"error": str(exc), "published": False}))
        return 1
    if not live:  # a past week is research data only: no ledger, nothing published
        return _select_week(args, store, cfg, as_of, now, live=False, ledger=None)
    opened = _ledger_from_settings()  # a live selection is ledgered before it is published
    if opened is None:
        print(
            json.dumps(
                {"error": "ledger unavailable: a live selection needs it", "published": False}
            )
        )
        return 1
    ledger, engine = opened
    try:
        return _select_week(
            args, store, cfg, as_of, now, live=True, ledger=ledger, stragglers=stragglers
        )
    finally:
        engine.dispose()


def _unpublished(store: Any, sel: Any) -> bool:
    from trading_system.research.service import published

    return bool(published(store) != (sel.week.isoformat(), sel.sha256))


def _publish_stored_week(args: argparse.Namespace, store: Any, sel: Any, now: datetime) -> int:
    """The current week is stored but ``current.json`` does not hold it (a run stopped between
    saving and publishing): finish it (report, ledger, publish) without selecting again."""
    from trading_system.research.service import finish_live_week
    from trading_system.research.universe import select as uni

    opened = _ledger_from_settings()
    if opened is None:
        print(json.dumps({"error": "ledger unavailable: a live week needs it", "published": False}))
        return 1
    ledger, engine = opened
    try:
        finish_live_week(store, sel, ledger, args.out, now)
    except uni.UniverseError as exc:
        print(json.dumps({"error": str(exc), "published": False}))
        return 1
    finally:
        engine.dispose()
    print(
        json.dumps(
            {
                "week": sel.week.isoformat(),
                "sha256": sel.sha256,
                "status": "already selected",
                "published": True,
            }
        )
    )
    return 0


def _select_week(
    args: argparse.Namespace,
    store: Any,
    cfg: Any,
    as_of: datetime,
    now: datetime,
    *,
    live: bool,
    ledger: Ledger | None,
    stragglers: list[str] | None = None,
) -> int:
    from trading_system.research.universe import select as uni
    from trading_system.research.universe.report import render_markdown, report

    inputs = None
    try:
        if live:
            inputs = uni.fetch_live_inputs(
                _archive_fetch(),
                _announcements_fetch(),
                uni.candidates(store, as_of),
                now,
                timedelta(days=cfg.notice_lookback_days),
            )
        sel = uni.select_universe(store, as_of, cfg, _universe_stops(), inputs)
        uni.save_selection(store, sel)  # refuses an empty live selection
    except uni.UniverseError as exc:
        print(json.dumps({"error": str(exc), "published": False}))
        return 1
    previous = uni.load_selection(store, sel.week - timedelta(days=7))
    r = report(sel, previous, stragglers or [])
    args.out.mkdir(parents=True, exist_ok=True)
    md, js = args.out / f"{sel.week}.md", args.out / f"{sel.week}.json"
    js.write_text(json.dumps(r, indent=2))
    md.write_text(render_markdown(r))
    if ledger is not None:
        uni.record_selection(ledger, sel, now)
        uni.publish_current(store, sel)
    print(
        json.dumps(
            {
                "week": sel.week.isoformat(),
                "live": live,
                "selected": len(sel.selected),
                "sha256": sel.sha256,
                "published": live,
                "report": [str(md), str(js)],
                "archive_stragglers": r["archive_stragglers"],
            }
        )
    )
    return 0


def _research_universe(args: argparse.Namespace, store: Any, config_dir: Path) -> int:
    from trading_system.research.config import load_research_data_config
    from trading_system.research.data.store import StoreBusy
    from trading_system.research.universe import select as uni

    cfg = load_research_data_config(config_dir / "research" / "data.yaml").universe
    try:
        if args.universe_command == "select":
            return _research_universe_select(args, store, cfg)
        now = _aware(args.now, "--now") or datetime.now(UTC)
        start: date = args.since or cfg.history_from
        last_past = (uni.week_start(now) - timedelta(days=7)).date()
        end = min(args.to or last_past, last_past)  # the current week is selected live only
        if args.verify:
            bad = uni.verify(store, cfg, _universe_stops(), start, end)
            out: dict[str, Any] = {
                "verified": len(uni.stored_weeks(store, start, end)),
                "mismatches": [
                    {
                        "week": m.week.isoformat(),
                        "stored_sha256": m.stored_sha256,
                        "recomputed_sha256": m.recomputed_sha256,
                    }
                    for m in bad
                ],
            }
            if not uni.weeks_in_range(start, end):
                out["warning"] = "no weeks in range"
            print(json.dumps(out))
            return 1 if bad else 0
        with store.lock():  # writes weeks: never beside a sync or another backfill
            sels = uni.backfill(store, cfg, _universe_stops(), start, end)
    except (ValueError, uni.UniverseError, StoreBusy) as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    result: dict[str, Any] = {
        "weeks": len(sels),
        "first": sels[0].week.isoformat() if sels else None,
        "last": sels[-1].week.isoformat() if sels else None,
        "sizes": {s.week.isoformat(): len(s.selected) for s in sels},
    }
    if not sels:
        result["warning"] = "no weeks in range"
    print(json.dumps(result))
    return 0


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return number


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = -1
    if number < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value!r}")
    return number


def _monday_utc(value: str) -> datetime:
    """``--as-of``: an ISO time that is a Monday 00:00 UTC (weeks start then)."""
    hint = "expected a Monday 00:00 UTC with a timezone, e.g. 2024-01-08T00:00:00+00:00"
    try:
        moment = datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{hint}; got {value!r}") from exc
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise argparse.ArgumentTypeError(f"{hint}; got {value!r} (no timezone)")
    utc = moment.astimezone(UTC)
    if utc.weekday() != 0 or (utc.hour, utc.minute, utc.second, utc.microsecond) != (0, 0, 0, 0):
        raise argparse.ArgumentTypeError(f"{hint}; got {value!r}")
    return utc


def _iso_date(value: str) -> Any:
    try:
        return datetime.fromisoformat(value).date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an ISO date, got {value!r}") from exc


def _research(args: argparse.Namespace) -> int:
    """Research data platform (Phase 9): public market data only, no keys, no orders."""
    if not _research_installed():
        print(
            json.dumps(
                {
                    "error": "research commands run in the research image: "
                    "docker compose exec research python -m trading_system research ..."
                }
            )
        )
        return 2
    from trading_system.integrations.freqtrade.launch import _config_dir
    from trading_system.ops.config import load_ops_config
    from trading_system.research.data.store import ResearchStore

    config_dir = _config_dir()
    if args.research_command == "run":
        return _research_run(config_dir)
    if args.research_command == "inbox" and args.inbox_command == "check":
        return _research_inbox_check(args, config_dir)
    if args.research_command in ("screen", "parity", "inbox", "governance", "models"):
        # (``inbox check`` returned above)
        try:  # before anything is read: a later --now would reach the holdout window
            args.now = _past_now(args.now)
        except ValueError as exc:
            key = "refused" if args.research_command in ("governance", "models") else "error"
            print(json.dumps({key: str(exc)}))
            return 1
    if args.root is None:  # the configured market-data root, as capture and ops health use
        args.root = load_ops_config(config_dir / "ops" / "ops.yaml").marketdata.root
    store = ResearchStore(args.root)
    if args.research_command == "universe":
        return _research_universe(args, store, config_dir)
    if args.research_command == "screen":
        return _research_screen(args, store, config_dir)
    if args.research_command == "governance":
        return _research_governance(args, store, config_dir)
    if args.research_command == "models":
        return _research_models(args, store, config_dir)
    if args.research_command == "parity":
        return _research_parity(args, store, config_dir)
    if args.research_command == "inbox":
        return _research_inbox_pull(args, store, config_dir)
    symbols = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        if (getattr(args, "symbols", None))
        else None
    )
    if args.data_command == "report":
        return _research_report(args, store, symbols)
    if args.data_command == "verify":
        return _research_verify(args, store, symbols)
    return _research_sync(args, store, symbols, config_dir)


def _research_inbox_check(args: argparse.Namespace, config_dir: Path) -> int:
    """``inbox check DIR``: the file checks and the hypothesis parser on a local folder, as the
    runner applies them. Exits 1 on any problem. Reads files as data; imports nothing."""
    from trading_system.research import inbox

    try:
        cfg = inbox.load_inbox_config(config_dir / "research" / "inbox.yaml")
        problems = inbox.check_tree(args.dir, cfg.max_file_bytes, cfg.max_files)
        ok, bad = inbox.read_hypotheses(args.dir)
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(
        json.dumps(
            {
                "problems": problems,
                "hypotheses": [h.path for h in ok],
                "rejected": [{"path": p, "reason": r} for p, r in bad],
            }
        )
    )
    return 1 if problems or bad else 0


def _research_inbox_pull(args: argparse.Namespace, store: Any, config_dir: Path) -> int:
    """``inbox pull``: one pass of the inbox runner (pull, record, screen, write results).
    Public data and a git repository only; nothing from the inbox is executed."""
    from sqlalchemy.exc import SQLAlchemyError

    from trading_system.research import inbox, inbox_results
    from trading_system.research.config import load_research_data_config
    from trading_system.research.data.store import StoreBusy

    try:
        cfg = inbox.load_inbox_config(config_dir / "research" / "inbox.yaml")
        if cfg.url is None:
            print(json.dumps({"status": "inbox not configured"}))
            return 0
        first = args.start or (
            load_research_data_config(config_dir / "research" / "data.yaml").universe.history_from
        )
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        now = args.now
        screener = inbox.build_screen_fn(
            ledger, store, config_dir, args.reports, first, jobs=args.jobs, clock=lambda: now
        )
        git = inbox.inbox_git(cfg)  # TokenMissing (an InboxRejected) when it is not set
        with store.lock():
            pulled = inbox.pull(cfg, git)
            report = inbox.process(ledger, pulled, cfg, screener, now, screener.preflight)
            # written also after a refusal: the folders judged before it are in the ledger
            written = inbox.write_results(report, ledger, args.reports / "research")
        push_error: str | None = None
        try:
            pushed = inbox_results.publish(cfg, ledger, args.reports / "research", now, git)
        except (inbox.GitFailed, inbox.InboxRejected, inbox_results.PushRefused, OSError) as exc:
            pushed, push_error = None, f"{type(exc).__name__}: {exc}"
    except (
        inbox.InboxRejected,
        inbox.GitFailed,
        StoreBusy,
        OSError,
        ValueError,
        SQLAlchemyError,
    ) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    finally:
        engine.dispose()
    print(
        json.dumps(
            {
                "commit": report.commit,
                "accepted": report.accepted,
                "rejected": report.rejected,
                "duplicates": report.duplicates,
                "screened": report.screened,
                "problems": report.problems,
                "refused": report.refused,
                "results": [str(p) for p in written],
                "results_pushed": None if pushed is None else pushed.commit,
                "push_error": push_error,
            }
        )
    )
    failed = report.problems or report.refused is not None or push_error is not None
    return 1 if failed else 0


def _research_screen(args: argparse.Namespace, store: Any, config_dir: Path) -> int:
    if args.screen_command == "run":
        return _research_screen_run(args, store, config_dir)
    return _research_screen_bench(args, store, config_dir)


def _best_variant(screened: list[Any]) -> dict[str, Any] | None:
    """The variant with the highest standalone expectancy (None without a variant that traded)."""
    rated = [v for v in screened if v.summary.get("expectancy_r") is not None]
    if not rated:
        return None
    best = max(rated, key=lambda v: float(v.summary["expectancy_r"]))
    return {
        "trial_id": str(best.trial.id),
        "params": best.trial.metrics["params"],
        "standalone": best.summary,
    }


def _research_screen_run(args: argparse.Namespace, store: Any, config_dir: Path) -> int:
    """``screen run``: screen the parameter grid of one grammar spec over the in-sample range
    and register every variant as a selecting trial, filed under the runner-assigned family.
    The range is refused (exit 1) before any data is read when no holdout anchor is recorded
    or it would reach the holdout window. Public market data only; no order, no key."""
    from sqlalchemy.exc import SQLAlchemyError

    from trading_system.intelligence.regime.rules import load_regime_config
    from trading_system.intelligence.settings import load_research_settings
    from trading_system.research.config import load_research_data_config
    from trading_system.research.screener.costs import research_costs
    from trading_system.research.screener.data import load_bases
    from trading_system.research.screener.run import param_grid
    from trading_system.research.screener.trials import (
        GRID_CAP,
        ScreenRefused,
        in_sample_end,
        screen,
    )
    from trading_system.research.universe.select import universe_members
    from trading_system.strategies.grammar.compile import compile_spec
    from trading_system.strategies.grammar.model import family_key, load_spec

    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        now = args.now
        end = in_sample_end(ledger, now)  # before any data is read
        cfg = load_research_data_config(config_dir / "research" / "data.yaml").universe
        first = args.start if args.start is not None else cfg.history_from
        start = datetime(first.year, first.month, first.day, tzinfo=UTC)
        if start >= end:
            raise ScreenRefused(f"start {start:%Y-%m-%d} is not before the in-sample end")
        doc = load_spec(args.spec)
        symbols = universe_members(store)
        if not symbols:
            raise ValueError("no universe members yet: run research universe first")
        settings = load_research_settings(config_dir / "intelligence" / "research.yaml")
        regime_cfg = load_regime_config(config_dir / "intelligence" / "regime.yaml")
        state = sorted(c for c in compile_spec(doc).features if c.startswith("st_"))
        bases = load_bases(store, symbols, start, end, end, regime_cfg, state)
        screened = screen(
            ledger,
            bases,
            doc,
            param_grid(doc, args.points, GRID_CAP),
            start=start,
            end=end,
            costs=research_costs(settings),
            settings=settings,
            regime_cfg=regime_cfg,
            reports_dir=args.out,
            runs_dir=args.out / "runs",
            now=now,
            jobs=args.jobs,
        )
    except (OSError, ValueError, SQLAlchemyError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    finally:
        engine.dispose()
    print(
        json.dumps(
            {
                "strategy": doc.key,
                "family": family_key(doc),
                "variants": len(screened),
                "reused": sum(1 for v in screened if v.reused),
                "trial_ids": [str(v.trial.id) for v in screened],
                "range": [start.isoformat(), end.isoformat()],
                "best": _best_variant(screened),
            }
        )
    )
    return 0


def _research_screen_bench(args: argparse.Namespace, store: Any, config_dir: Path) -> int:
    """``screen bench``: screener throughput over the universe members' in-sample candles
    (ending where the holdout window begins). Registers no trials: a benchmark selects
    nothing."""
    from trading_system.intelligence.regime.rules import load_regime_config
    from trading_system.intelligence.settings import load_research_settings
    from trading_system.research.screener.run import bench
    from trading_system.research.screener.trials import ScreenRefused, in_sample_end
    from trading_system.strategies.grammar.model import library, load_spec

    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        end = in_sample_end(ledger, args.now)
    except ScreenRefused as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    finally:
        engine.dispose()
    try:
        doc = load_spec(args.spec) if args.spec else library()["trend-pullback"]
        result = bench(
            store,
            doc,
            end,
            args.variants,
            args.jobs,
            regime_cfg=load_regime_config(config_dir / "intelligence" / "regime.yaml"),
            settings=load_research_settings(config_dir / "intelligence" / "research.yaml"),
        )
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps({**result, "in_sample_end": end.isoformat()}))
    return 0


def _yyyymmdd(value: str) -> datetime:
    try:
        return datetime.strptime(value, "%Y%m%d").replace(tzinfo=UTC)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected YYYYMMDD, got {value!r}") from exc


class _ParityTarget:
    """What ``research parity`` compares: the spec's identity and how each engine runs it."""

    def __init__(
        self,
        key: str,
        version: str,
        spec_hash: str,
        strategy: Any,
        params: dict[str, float],
        grammar: dict[str, Any] | None,
        confirmable: bool | None = None,
    ) -> None:
        self.key = key
        self.version = version
        self.spec_hash = spec_hash
        self.strategy = strategy
        self.params = params
        self.grammar = grammar
        # Fail closed: a strategy that does not say it is confirmable is not. Registry
        # modules are confirmable by construction and say so explicitly (they read no
        # research-only features).
        if confirmable is None:
            confirmable = getattr(strategy, "confirmable", False) is True
        self.confirmable = confirmable


def _registry_target(config_dir: Path, key: str) -> _ParityTarget:
    """The registry module of ``key``, hashed as ``validate`` reports it."""
    from trading_system.evidence.trials import spec_hash
    from trading_system.strategies.registry import load_registry

    registry = load_registry(config_dir / "strategies")
    if key not in registry:
        raise ValueError(f"unknown strategy {key!r}")
    item = registry[key]
    version = item.definition.version
    spec = spec_hash(key, version, item.config_version.config_hash, item.definition.code_hash)
    return _ParityTarget(key, version, spec, item.spec, dict(item.params), None, confirmable=True)


def _fundamentals_view(config_dir: Path, user_data_dir: Path) -> Any:
    """The fundamentals flags of a research run (fixed sources; unreadable ones raise)."""
    from trading_system.intelligence.fundamentals import FundamentalsView, file_loader, load_policy

    return FundamentalsView(
        file_loader(config_dir / "fundamentals", user_data_dir / "fundamentals"),
        load_policy(config_dir / "fundamentals" / "policy.yaml"),
        research=True,
    )


def _state_columns(strategy: Any) -> list[str]:
    features = getattr(strategy, "features", None) or ()
    return sorted(str(c) for c in features if str(c).startswith("st_"))


def _frame_bases(frames: dict[str, Any], regime_cfg: Any, strategy: Any) -> dict[str, Any]:
    """Screener bases of stored 1h frames, BTC as the reference when it is among them."""
    from trading_system.research.screener.data import bases_from_frames

    reference = "BTC/USDT" if "BTC/USDT" in frames else None
    return bases_from_frames(frames, regime_cfg, _state_columns(strategy), reference=reference)


def _parity_target(args: argparse.Namespace, config_dir: Path) -> _ParityTarget:
    """``--strategy``: the registry module, hashed as ``validate`` reports it. ``--spec``: the
    grammar spec at its default parameters, hashed as the screener registers that variant."""
    from trading_system.research.screener.trials import variant_identity
    from trading_system.strategies.grammar.compile import compile_spec
    from trading_system.strategies.grammar.model import load_spec

    if args.strategy is not None:
        return _registry_target(config_dir, args.strategy)
    doc = load_spec(args.spec)
    params = {k: float(p.default) for k, p in doc.params.items()}
    grammar = json.loads(doc.model_dump_json())
    strategy = compile_spec(doc)
    spec = variant_identity(doc, params)[2]
    return _ParityTarget(doc.key, doc.version, spec, strategy, params, grammar)


def _parity_pairs(args: argparse.Namespace, store: Any, config_dir: Path) -> list[str]:
    """Allowlist ∩ store (the guard accepts only allowlisted pairs), optionally narrowed by
    ``--pairs``; a requested pair outside that set is an error."""
    from trading_system.integrations.freqtrade.guard import load_allowlist

    stored = set(store.symbols("1h"))
    available = [
        p
        for p in load_allowlist(config_dir / "freqtrade" / "pairs.json")
        if p.replace("/", "") in stored
    ]
    if args.pairs:
        wanted = [p.strip().upper() for p in args.pairs.split(",") if p.strip()]
        outside = [p for p in wanted if p not in available]
        if outside:
            raise ValueError(f"pairs {outside} are not both allowlisted and stored")
        available = [p for p in available if p in wanted]
    if not available:
        raise ValueError("no allowlisted pair has 1h candles in the store")
    return available


def _parity_report(
    out_dir: Path, target: _ParityTarget, now: datetime, content: dict[str, Any]
) -> tuple[Path, str]:
    """Write the report (never over an existing one) and return its path and sha256."""
    import hashlib

    path = out_dir / "parity" / f"{target.key}-{target.version}-{now:%Y%m%dT%H%M%SZ}.json"
    path = path.resolve()
    data = (json.dumps(content, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fh:
        fh.write(data)
    return path, hashlib.sha256(data).hexdigest()


def _record_parity(
    ledger: Ledger,
    out_dir: Path,
    target: _ParityTarget,
    span: tuple[datetime, datetime],
    passed: bool,
    metrics: dict[str, Any],
    content: dict[str, Any],
    now: datetime,
) -> Any:
    """The report file first, then the ledger row; a failed record removes the file."""
    from trading_system.domain.research import ParityCheck

    path, digest = _parity_report(out_dir, target, now, content)
    check = ParityCheck(
        recorded_at=now,
        spec_hash=target.spec_hash,
        strategy_key=target.key,
        version=target.version,
        data_from=span[0],
        data_to=span[1],
        passed=passed,
        metrics=metrics,
        report_path=str(path),
        report_sha256=digest,
    )
    try:
        return ledger.record(check)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _missing_candles(frame: Any) -> int:
    dates = frame["date"]
    if len(dates) < 2:
        return 0
    span = int((dates.iloc[-1] - dates.iloc[0]) / timedelta(hours=1)) + 1
    return span - len(dates)


def _research_parity(args: argparse.Namespace, store: Any, config_dir: Path) -> int:
    """``research parity``: the screener's one-slot view and a Freqtrade research backtest on
    the same 1h candles from the store; records a ``ParityCheck`` (gate item 6). Refused
    (exit 1, nothing recorded) when no holdout anchor is recorded or the range ends after the
    in-sample end. A spec that reads research-only features is refused and recorded as a
    failed check. Exit 0 only when the check passed. No order, no key: the backtest is a
    dry-run research run on public data."""
    from sqlalchemy.exc import SQLAlchemyError

    from trading_system.research.screener.trials import ScreenRefused, in_sample_end

    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        now = args.now
        start, end = args.start, args.to
        if start >= end:
            raise ValueError(f"--from {start:%Y%m%d} must be before --to {end:%Y%m%d}")
        limit = in_sample_end(ledger, now)  # before any data is read
        if end > limit:
            raise ScreenRefused(
                f"range ends {end:%Y-%m-%d}, after the in-sample end {limit:%Y-%m-%d}: "
                "it would reach the holdout window"
            )
        from trading_system.evidence.gate import load_gate

        thresholds = load_gate(config_dir / "intelligence" / "gate.yaml").parity
        target = _parity_target(args, config_dir)
        if not target.confirmable:
            return _parity_refused(args, ledger, target, (start, end), now, thresholds)
        return _parity_run(args, store, config_dir, ledger, target, (start, end), now, thresholds)
    except (OSError, ValueError, RuntimeError, SQLAlchemyError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    finally:
        engine.dispose()


def _parity_thresholds(gate: ParityGate) -> dict[str, Any]:
    """The gate's ``parity`` section (config/intelligence/gate.yaml), as recorded."""
    return {
        "min_trade_match": str(gate.min_trade_match),
        "max_expectancy_diff_r": str(gate.max_expectancy_diff_r),
        "min_trades": gate.min_trades,
    }


def _parity_refused(
    args: argparse.Namespace,
    ledger: Ledger,
    target: _ParityTarget,
    span: tuple[datetime, datetime],
    now: datetime,
    gate: ParityGate,
) -> int:
    from trading_system.research.screener.trials import SCREENER_VERSION

    reason = "spec reads research-only features: it cannot run in Freqtrade (not confirmable)"
    metrics = {
        "reason": reason,
        "thresholds": _parity_thresholds(gate),
        "screener_version": SCREENER_VERSION,
    }
    content = {
        "strategy": target.key,
        "version": target.version,
        "spec_hash": target.spec_hash,
        "passed": False,
        "metrics": metrics,
    }
    check = _record_parity(ledger, args.out, target, span, False, metrics, content, now)
    print(json.dumps({"error": reason, "check_id": str(check.id), "passed": False}))
    return 1


def _parity_run(
    args: argparse.Namespace,
    store: Any,
    config_dir: Path,
    ledger: Ledger,
    target: _ParityTarget,
    span: tuple[datetime, datetime],
    now: datetime,
    gate: ParityGate,
) -> int:
    import contextlib
    import tempfile

    from trading_system.evidence import parity as ev
    from trading_system.integrations.freqtrade.parity import (
        freqtrade_parity_trades,
        freqtrade_version,
        write_datadir,
    )
    from trading_system.integrations.freqtrade.validation import base_config
    from trading_system.intelligence.regime.rules import load_regime_config
    from trading_system.intelligence.settings import load_research_settings
    from trading_system.research.screener.costs import PARITY_COSTS
    from trading_system.research.screener.data import WARMUP_CANDLES, load_frames
    from trading_system.research.screener.oneslot import one_slot
    from trading_system.research.screener.trials import SCREENER_VERSION

    start, end = span
    pairs = _parity_pairs(args, store, config_dir)
    frames = load_frames(store, pairs, start, end)
    first = start - WARMUP_CANDLES * timedelta(hours=1)
    short = [p for p in pairs if p not in frames or frames[p]["date"].iloc[0] > first]
    if short:  # Freqtrade drops 1,000 warm-up candles by count: both must see the same ones
        raise ValueError(f"pairs {short} have no candles from {first:%Y-%m-%d %H:%M} (warm-up)")
    regime_cfg = load_regime_config(config_dir / "intelligence" / "regime.yaml")
    settings = load_research_settings(config_dir / "intelligence" / "research.yaml")
    fundamentals = _fundamentals_view(config_dir, args.user_data_dir)
    bases = _frame_bases(frames, regime_cfg, target.strategy)
    sim = one_slot(
        bases,
        target.strategy,
        target.params,
        PARITY_COSTS,
        start,
        end,
        settings.half_spread,
        regime_cfg.min_quote_volume_24h,
        fundamentals,
    )
    screener = [ev.ParityTrade(t.pair, t.entry_at, t.exit_at, t.r) for t in sim]
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(sys.stderr):
        datadir = Path(tmp) / "binance"
        write_datadir(frames, datadir)
        cfg = base_config(datadir, args.user_data_dir, args.config)
        cfg["exchange"]["pair_whitelist"] = list(frames)
        freqtrade = freqtrade_parity_trades(
            cfg,
            target.key,
            f"{start:%Y%m%d}-{end:%Y%m%d}",
            grammar=target.grammar,
            params=target.params if target.grammar is not None else None,
        )
    result = ev.compare(screener, freqtrade)
    passed = ev.passes(
        result,
        min_trade_match=gate.min_trade_match,
        max_expectancy_diff_r=gate.max_expectancy_diff_r,
        min_trades=gate.min_trades,
    )
    metrics = ev.result_metrics(result) | {
        "thresholds": _parity_thresholds(gate),
        "pairs": list(frames),
        "missing_candles": {p: _missing_candles(f) for p, f in frames.items()},
        "screener_version": SCREENER_VERSION,
        "freqtrade_version": freqtrade_version(),
    }
    content = {
        "strategy": target.key,
        "version": target.version,
        "spec_hash": target.spec_hash,
        "range": [start.isoformat(), end.isoformat()],
        "passed": passed,
        "metrics": metrics,
        "screener_trades": [ev.trade_row(t) for t in screener],
        "freqtrade_trades": [ev.trade_row(t) for t in freqtrade],
        "unmatched_screener": [ev.trade_row(t) for t in result.unmatched_screener],
        "unmatched_freqtrade": [ev.trade_row(t) for t in result.unmatched_freqtrade],
    }
    check = _record_parity(ledger, args.out, target, span, passed, metrics, content, now)
    print(
        json.dumps(
            {
                "strategy": target.key,
                "version": target.version,
                "spec_hash": target.spec_hash,
                "passed": passed,
                "check_id": str(check.id),
                "report": check.report_path,
            }
            | ev.result_metrics(result)
        )
    )
    return 0 if passed else 1


def _research_governance(args: argparse.Namespace, store: Any, config_dir: Path) -> int:
    """``research governance reference | forward``: compute the trades the governance rules
    are judged on and record them as ``GovernanceEvidence``. Public market data only; no
    order, no key, no status change. Every refusal exits 1 before anything is recorded."""
    from sqlalchemy.exc import SQLAlchemyError

    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        run = _reference_run if args.research_governance_command == "reference" else _forward_run
        record = run(args, store, config_dir, ledger)
    except (OSError, ValueError, RuntimeError, SQLAlchemyError) as exc:
        from trading_system.research.governance import EvidenceRefused

        reason = str(exc) if isinstance(exc, EvidenceRefused) else f"{type(exc).__name__}: {exc}"
        print(json.dumps({"refused": reason}))
        return 1
    finally:
        engine.dispose()
    print(
        json.dumps(
            {
                "kind": record.kind,
                "spec_hash": record.spec_hash,
                "trades": len(record.trades),
                "evidence_id": str(record.id),
            }
        )
    )
    return 0


def _reference_run(args: argparse.Namespace, store: Any, config_dir: Path, ledger: Ledger) -> Any:
    """The one-slot reference on the allowlisted pairs, from ``--from`` to the in-sample end.
    Every allowlisted pair must be stored and no stored one may be stale."""
    from trading_system.integrations.freqtrade.guard import load_allowlist
    from trading_system.intelligence.regime.rules import load_regime_config
    from trading_system.intelligence.settings import load_research_settings
    from trading_system.research import governance as gov
    from trading_system.research.config import load_research_data_config
    from trading_system.research.screener.costs import research_costs
    from trading_system.research.screener.data import load_frames
    from trading_system.research.screener.trials import in_sample_end

    target = _registry_target(config_dir, args.strategy)
    gov.check_screenable(target.strategy)
    min_trades = _min_reference_trades(ledger, config_dir)
    if min_trades is None:  # fail closed: the length a reference needs is unknown
        raise gov.EvidenceRefused(
            "governance rules unusable: the one-slot reference length cannot be checked"
        )
    first = args.start
    if first is None:
        data = load_research_data_config(config_dir / "research" / "data.yaml")
        history = data.universe.history_from
        first = datetime(history.year, history.month, history.day, tzinfo=UTC)
    end = in_sample_end(ledger, args.now)
    gov.check_reference_range(ledger, first, end, args.now)  # before any data is read
    pairs = load_allowlist(config_dir / "freqtrade" / "pairs.json")
    stored = set(store.symbols("1h"))
    if "BTCUSDT" not in stored:
        gov.check_btc_coverage([], first, end)
    missing = [p for p in pairs if p.replace("/", "") not in stored]
    if missing:
        raise gov.EvidenceRefused(f"allowlisted pairs not in the store: {', '.join(missing)}")
    frames = load_frames(store, pairs, first, end)
    btc = frames.get("BTC/USDT")
    gov.check_btc_coverage([] if btc is None else btc["date"], first, end)
    last_opens = {pair: frame["date"].iloc[-1] for pair, frame in frames.items()}
    for pair in pairs:
        if pair not in frames:  # no candle near the range: listed later, or stopped long ago
            older = store.klines(
                "1h", [pair.replace("/", "")], datetime(1970, 1, 1, tzinfo=UTC), end, end
            )
            if len(older):
                last_opens[pair] = older["open_time"].max()
    gov.check_data_end(last_opens, end)
    regime_cfg = load_regime_config(config_dir / "intelligence" / "regime.yaml")
    settings = load_research_settings(config_dir / "intelligence" / "research.yaml")
    return gov.one_slot_reference(
        ledger,
        _frame_bases(frames, regime_cfg, target.strategy),
        target.key,
        target.version,
        target.spec_hash,
        target.strategy,
        target.params,
        start=first,
        end=end,
        costs=research_costs(settings),
        half_spread=settings.half_spread,
        min_quote_volume_24h=regime_cfg.min_quote_volume_24h,
        fundamentals=_fundamentals_view(config_dir, args.user_data_dir),
        now=args.now,
        min_trades=min_trades,
    )


def _current_members(store: Any, end: datetime) -> list[str]:
    """The symbols selected in the newest stored universe week that starts before ``end``."""
    from trading_system.research.universe.select import load_selection, stored_weeks

    last = (end - timedelta(microseconds=1)).date()
    weeks = stored_weeks(store, date(2017, 1, 1), last)
    selection = load_selection(store, weeks[-1]) if weeks else None
    return [] if selection is None else selection.selected


def _forward_run(args: argparse.Namespace, store: Any, config_dir: Path, ledger: Ledger) -> Any:
    """The forward test of a SUSPENDED strategy on the universe members' candles since its
    suspension, up to the last whole hour, at the gate's stressed costs."""
    from trading_system.evidence.gate import load_gate
    from trading_system.governance.states import identity
    from trading_system.intelligence.regime.rules import load_regime_config
    from trading_system.intelligence.settings import load_research_settings
    from trading_system.research import governance as gov
    from trading_system.research.screener.costs import research_costs
    from trading_system.research.screener.data import WARMUP_CANDLES, load_bases
    from trading_system.research.universe.select import universe_members

    target = _registry_target(config_dir, args.strategy)
    gov.check_screenable(target.strategy)
    row, suspended_at = gov.suspension_time(ledger, target.key)
    if identity(ledger, row) != target.spec_hash:
        raise gov.EvidenceRefused(
            f"the registry module of {target.key} is no longer the suspended spec"
        )
    end = args.now.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    if end <= suspended_at:
        raise gov.EvidenceRefused(f"no data after the suspension ({suspended_at.isoformat()}) yet")
    stress = load_gate(config_dir / "intelligence" / "gate.yaml").in_sample
    fee = float(stress.stress_fee_multiplier)
    slippage = float(stress.stress_slippage_multiplier)
    regime_cfg = load_regime_config(config_dir / "intelligence" / "regime.yaml")
    settings = load_research_settings(config_dir / "intelligence" / "research.yaml")
    symbols = universe_members(store)
    if not symbols:
        raise ValueError("no universe members yet: run research universe first")
    btc: Any = []
    if "BTCUSDT" in store.symbols("1h"):
        first = suspended_at - timedelta(hours=WARMUP_CANDLES)
        btc = store.klines("1h", ["BTCUSDT"], first, end, args.now)["open_time"]
    gov.check_btc_coverage(btc, suspended_at, end)
    bases = load_bases(
        store,
        symbols,
        suspended_at,
        end,
        args.now,
        regime_cfg,
        _state_columns(target.strategy),
    )
    # a former member may have stopped for good: only current members must be up to date
    gov.check_data_end(
        {
            s: bases[s].frame["date"].iloc[-1] if s in bases else datetime(1970, 1, 1, tzinfo=UTC)
            for s in _current_members(store, end)
        },
        end,
    )
    return gov.forward_test(
        ledger,
        bases,
        target.key,
        target.version,
        target.spec_hash,
        target.strategy,
        target.params,
        suspended_at=suspended_at,
        end=end,
        costs=research_costs(settings).stressed(fee, slippage),
        half_spread=settings.half_spread,
        fundamentals=_fundamentals_view(config_dir, args.user_data_dir),
        now=args.now,
        multipliers={"stress_fee_multiplier": fee, "stress_slippage_multiplier": slippage},
    )


def _research_models(args: argparse.Namespace, store: Any, config_dir: Path) -> int:
    """``research models train``: train one model ladder of a registry strategy over the
    in-sample range and record its artefacts and raw walk-forward evidence. Public market data
    only; no order, no key, no model status. Every refusal exits 1; the range and the window
    are checked before any data is read."""
    from sqlalchemy.exc import SQLAlchemyError

    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, engine = opened
    try:
        result, trades = _models_train(args, store, config_dir, ledger)
    except (OSError, ValueError, RuntimeError, SQLAlchemyError) as exc:
        from trading_system.research.ml.ladder import LadderRefused

        reason = str(exc) if isinstance(exc, LadderRefused) else f"{type(exc).__name__}: {exc}"
        print(json.dumps({"refused": reason}))
        return 1
    finally:
        engine.dispose()
    out = {
        "ladder_id": str(result.adoption.ladder_id),
        "trades": trades,
        "folds": len(result.adoption.folds),
        "models": {rung: f"{a.name}@{a.version}" for rung, a in result.artefacts.items()},
    }
    print(json.dumps(out))
    return 0


def _models_train(
    args: argparse.Namespace, store: Any, config_dir: Path, ledger: Ledger
) -> tuple[LadderResult, int]:
    """The ladder (and how many labelled trades it was given) over the point-in-time universe
    members, at the gate's stressed costs, over ``[--from or history_from, in_sample_end)``."""
    from trading_system.evidence.gate import load_gate
    from trading_system.governance.rules import load_rules
    from trading_system.intelligence.regime.rules import load_regime_config
    from trading_system.intelligence.settings import load_research_settings
    from trading_system.models.artefact import default_models_dir
    from trading_system.research import governance as gov
    from trading_system.research.config import load_research_data_config
    from trading_system.research.ml.config import load_model_training_config
    from trading_system.research.ml.dataset import labelled_trades
    from trading_system.research.ml.ladder import LadderRefused, check_window, train_ladder
    from trading_system.research.screener.costs import research_costs
    from trading_system.research.screener.data import load_bases
    from trading_system.research.screener.trials import ScreenRefused, in_sample_end
    from trading_system.research.universe.select import universe_members

    target = _registry_target(config_dir, args.strategy)
    gov.check_screenable(target.strategy)
    rule = load_rules(config_dir / "intelligence" / "governance.yaml").models
    if rule is None:
        raise LadderRefused("governance rules have no models section")
    cfg = load_model_training_config(config_dir / "research" / "models.yaml")
    try:
        end = in_sample_end(ledger, args.now)
    except ScreenRefused as exc:
        raise LadderRefused(str(exc)) from exc
    start = args.start
    if start is None:
        history = load_research_data_config(config_dir / "research" / "data.yaml")
        first = history.universe.history_from
        start = datetime(first.year, first.month, first.day, tzinfo=UTC)
    check_window(ledger, target.key, target.spec_hash, start, end, rule, args.now)
    stress = load_gate(config_dir / "intelligence" / "gate.yaml").in_sample
    costs = research_costs(
        load_research_settings(config_dir / "intelligence" / "research.yaml")
    ).stressed(float(stress.stress_fee_multiplier), float(stress.stress_slippage_multiplier))
    regime_cfg = load_regime_config(config_dir / "intelligence" / "regime.yaml")
    symbols = universe_members(store)
    if not symbols:
        raise ValueError("no universe members yet: run research universe first")
    bases = load_bases(store, symbols, start, end, end, regime_cfg, _state_columns(target.strategy))
    trades = labelled_trades(
        bases,
        target.strategy,
        target.params,
        costs,
        start,
        end,
        _fundamentals_view(config_dir, args.user_data_dir),
    )
    result = train_ladder(
        ledger,
        trades,
        key=target.key,
        version=target.version,
        spec=target.spec_hash,
        start=start,
        end=end,
        rule=rule,
        cfg=cfg,
        models_dir=default_models_dir(),
        now=args.now,
    )
    return result, len(trades)


def _models_evidence_job(config_dir: Path, ledger: Ledger, store: Any) -> Any:
    """The research service's model job: ``research models train`` for the registry strategies
    without a ladder for the current in-sample window."""
    from trading_system.research.service import models_job, under_store_lock
    from trading_system.strategies.registry import load_registry

    def train(key: str, now: datetime) -> LadderResult:
        _ledger_target(config_dir, ledger, key)
        options = argparse.Namespace(
            strategy=key, start=None, now=now, user_data_dir=Path("user_data")
        )
        return _models_train(options, store, config_dir, ledger)[0]

    def run(now: datetime) -> Any:
        keys = lambda: sorted(load_registry(config_dir / "strategies"))  # noqa: E731
        return models_job(ledger, keys, train)(now)

    return under_store_lock(store, run)


def _ledger_target(config_dir: Path, ledger: Ledger, key: str) -> _ParityTarget:
    """The registry module of ``key``, refused unless it is still the spec of the ledger row:
    its evidence would be recorded under another hash and computed again every day."""
    from trading_system.domain.intelligence import StrategyDefinition
    from trading_system.governance.states import identity
    from trading_system.research import governance as gov

    target = _registry_target(config_dir, key)
    row = ledger.latest(StrategyDefinition, strategy_key=key)
    if row is None or identity(ledger, row) != target.spec_hash:
        raise gov.EvidenceRefused(f"the registry module of {key} is no longer the ledger's spec")
    return target


FORWARD_EVERY_DAYS = 7
"""Used when ``governance.yaml`` cannot be read: producing evidence promotes nothing."""


def _governance_evidence_job(config_dir: Path, ledger: Ledger, store: Any) -> Any:
    """The research service's daily evidence job: ``research governance reference | forward``
    and ``research parity --strategy`` for the registry strategies that need them."""
    from trading_system.domain.governance import GovernanceEvidence
    from trading_system.domain.research import ParityCheck
    from trading_system.evidence.gate import load_gate
    from trading_system.governance.rules import load_rules
    from trading_system.integrations.freqtrade.guard import load_allowlist  # pure Python
    from trading_system.research.config import load_research_data_config
    from trading_system.research.screener.trials import in_sample_end
    from trading_system.research.service import governance_job, under_store_lock
    from trading_system.strategies.registry import load_registry

    def options(key: str, now: datetime) -> argparse.Namespace:
        """What the CLI commands would be given with every option at its default."""
        return argparse.Namespace(
            strategy=key,
            spec=None,
            start=None,
            now=now,
            pairs=None,
            user_data_dir=Path("user_data"),
            config=config_dir / "freqtrade" / "config.json",
            out=Path("reports"),
        )

    def reference(key: str, now: datetime) -> GovernanceEvidence:
        _ledger_target(config_dir, ledger, key)
        record: GovernanceEvidence = _reference_run(options(key, now), store, config_dir, ledger)
        return record

    def forward(key: str, now: datetime) -> GovernanceEvidence:
        record: GovernanceEvidence = _forward_run(options(key, now), store, config_dir, ledger)
        return record

    def parity(key: str, now: datetime) -> ParityCheck:
        target = _ledger_target(config_dir, ledger, key)
        data = load_research_data_config(config_dir / "research" / "data.yaml")
        first = data.universe.history_from
        start = datetime(first.year, first.month, first.day, tzinfo=UTC)
        span = (start, in_sample_end(ledger, now))
        thresholds = load_gate(config_dir / "intelligence" / "gate.yaml").parity
        _parity_run(
            options(key, now), store, config_dir, ledger, target, span, now, thresholds
        )  # its exit code only says whether the check passed; the record says it too
        check = ledger.latest(ParityCheck, spec_hash=target.spec_hash)
        if check is None or check.recorded_at != now:
            raise RuntimeError(f"parity of {key} recorded no check")
        return check

    def run(now: datetime) -> Any:
        try:  # read on every run, so an edit needs no restart
            rules = load_rules(config_dir / "intelligence" / "governance.yaml")
            every_days = rules.reinstatement.forward_every_days
        except (OSError, ValueError, yaml.YAMLError):
            every_days = FORWARD_EVERY_DAYS
        job = governance_job(
            ledger,
            lambda: sorted(load_registry(config_dir / "strategies")),
            reference,
            forward,
            parity,
            every_days,
            allowlist=lambda: load_allowlist(config_dir / "freqtrade" / "pairs.json"),
        )
        return job(now)

    return under_store_lock(store, run)


def _research_run(config_dir: Path) -> int:
    """The research service: weekly universe and archive update jobs (Phase 9), the hypothesis
    inbox, the governance evidence job and the model job. Public market data only; ledger as the
    app role; alerts to Telegram (send-only) or the log."""
    import os

    from trading_system.ops.alerts import Alerter, LogSink, TelegramSink
    from trading_system.ops.config import load_ops_config
    from trading_system.research import inbox
    from trading_system.research.config import load_research_data_config
    from trading_system.research.data.store import ResearchStore
    from trading_system.research.service import (
        build_research_scheduler,
        inbox_job,
        unusable_inbox_job,
    )

    cfg = load_research_data_config(config_dir / "research" / "data.yaml")
    ops_cfg = load_ops_config(config_dir / "ops" / "ops.yaml")
    opened = _ledger_from_settings()
    if opened is None:
        return 1
    ledger, _engine = opened
    store = ResearchStore(ops_cfg.marketdata.root)
    reports = Path("reports")
    inbox_path = config_dir / "research" / "inbox.yaml"
    run_inbox = unusable_inbox_job(inbox_path)  # a bad inbox.yaml stops only the inbox job
    if run_inbox is None:
        inbox_cfg = inbox.load_inbox_config(inbox_path)
        start = cfg.universe.history_from
        screener = inbox.build_screen_fn(ledger, store, config_dir, reports, start)

        def scheduled_inbox(now: datetime) -> Any:
            return inbox_job(
                inbox_cfg,
                store,
                ledger,
                screener,
                reports / "research",
                now,
                preflight=screener.preflight,
            )

        run_inbox = scheduled_inbox
    alerter = Alerter(TelegramSink.from_env(os.environ) or LogSink(), ops_cfg.alert_repeat)
    scheduler = build_research_scheduler(
        cfg,
        ops_cfg,
        store,
        ledger,
        _archive_fetch(),
        _announcements_fetch(),
        _universe_stops(),
        Path("reports/universe"),
        alerter.send,
        inbox=run_inbox,
        governance=_governance_evidence_job(config_dir, ledger, store),
        models=_models_evidence_job(config_dir, ledger, store),
    )
    _run_service(scheduler)
    return 0


def _run_service(scheduler: Any) -> None:  # pragma: no cover - the long-running service
    configure_logging("INFO", stream=sys.stderr)
    scheduler.run_forever()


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
    val.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="backtests to run side by side (CPU cores to use); results do not change",
    )
    replay = sub.add_parser(
        "replay", help="replay past prices and write the trades for the dashboard"
    )
    replay.add_argument(
        "--strategy", default="each", help="a strategy key, all (the whole bot) or each"
    )
    replay.add_argument("--datadir", required=True, help="downloaded Binance 1h data (feather)")
    replay.add_argument("--from", dest="start", type=_yyyymmdd, default=None, help="YYYYMMDD")
    replay.add_argument(
        "--to", dest="end", type=_yyyymmdd, default=None, help="YYYYMMDD (exclusive)"
    )
    replay.add_argument("--user-data-dir", default="user_data")
    replay.add_argument("--config", default="config/freqtrade/config.json")
    replay.add_argument("--reports", type=Path, default=Path("reports"))
    dash = sub.add_parser("dashboard", help="the local page with trades, profit and loss")
    dash_sub = dash.add_subparsers(dest="dashboard_command", required=True)
    dserve = dash_sub.add_parser("serve", help="serve the page (the dashboard service)")
    dserve.add_argument("--host", default="127.0.0.1")
    dserve.add_argument("--port", type=int, default=8090)
    dsnap = dash_sub.add_parser("snapshot", help="write the page with its data as one file")
    dsnap.add_argument("--out", type=Path, required=True)
    for cmd in (dserve, dsnap):
        cmd.add_argument("--reports", type=Path, default=Path("reports"))
        cmd.add_argument("--user-data-dir", type=Path, default=Path("user_data"))
    strat = sub.add_parser("strategy", help="strategy status changes (owner only)")
    strat_sub = strat.add_subparsers(dest="strategy_command", required=True)
    strat_sub.add_parser("status", help="each strategy's current status in the ledger")
    cmd = strat_sub.add_parser(
        "promote",
        help="CONFIRMED -> PAPER; refused unless the signed evidence gate passes and a "
        "one-slot reference exists",
    )
    cmd.add_argument("key")
    cmd.add_argument("--report", type=Path, required=True, help="the report's .json file")
    cmd.add_argument("--reason", required=True)
    for name, text in (
        ("suspend", "PAPER -> SUSPENDED"),
        ("retire", "any -> RETIRED"),
    ):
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
    db = sub.add_parser("db", help="database setup (owner)")
    db_sub = db.add_subparsers(dest="db_command", required=True)
    db_sub.add_parser(
        "setup", help="migrate as the owner, then give the app role add-and-read rights (D-24)"
    )
    ops = sub.add_parser("ops", help="continuous paper operation (Phase 7)")
    ops_sub = ops.add_subparsers(dest="ops_command", required=True)
    ops_sub.add_parser("run", help="run the scheduler (the ops service in docker compose)")
    st = ops_sub.add_parser("status", help="run every health check once")
    st.add_argument("--no-ping", action="store_true", help="skip the Freqtrade ping")
    rep = ops_sub.add_parser("report", help="write the daily report for one day")
    rep.add_argument("--date", required=True, help="YYYY-MM-DD (the owner's day)")
    for name, text in (
        ("capture", "run the book-capture sidecar (public market data, no keys, no database)"),
        ("capture-health", "capture health check (exit 1 if critical)"),
        ("capture-report", "capture uptime over the configured window"),
    ):
        cmd = ops_sub.add_parser(name, help=text)
        cmd.add_argument("--root", type=Path, default=None, help="default: ops.yaml marketdata")
        if name == "capture-report":
            cmd.add_argument(
                "--days",
                type=_positive_int,
                default=None,
                help="window in days (default: ops.yaml, 30)",
            )
    gov = sub.add_parser("governance", help="autonomous governance rules (Phase 11)")
    gov_sub = gov.add_subparsers(dest="governance_command", required=True)
    gov_sub.add_parser(
        "status", help="rules hash, signature and why promotion is frozen (changes nothing)"
    )
    greplay = gov_sub.add_parser(
        "replay", help="suspension and retirement on synthetic trades (changes nothing)"
    )
    greplay.add_argument("--out", type=Path, default=Path("reports/governance"))
    greplay.add_argument(
        "--runs", type=_positive_int, help="runs per replay; default: governance.yaml"
    )
    greplay.add_argument(
        "--seed",
        type=_non_negative_int,
        help="one replay of this seed (diagnosis); default: the averaged replay over "
        "REPLAY_RUNS seeds from governance.yaml's seed, as the rules are judged (D-82)",
    )
    gadopt = gov_sub.add_parser(
        "adoption-calibration",
        help="the model adoption test on synthetic trades (changes nothing)",
    )
    gadopt.add_argument("--out", type=Path, default=Path("reports/governance"))
    gbook = gov_sub.add_parser("rulebook", help="the rules in plain words with their test evidence")
    gbook.add_argument("--calibration", type=Path, help="evidence calibrate .json report")
    gbook.add_argument("--out", type=Path, default=Path("docs/GOVERNANCE_RULEBOOK.md"))
    gbook.add_argument("--check", action="store_true", help="exit 1 if --out is not current")
    gov_sub.add_parser("library", help="the strategy library as JSON (changes nothing)")
    gov_sub.add_parser("models", help="the models and their status as JSON (changes nothing)")
    gretire = gov_sub.add_parser("model-retire", help="owner only: retire one model")
    gretire.add_argument("--name", required=True)
    gretire.add_argument("--version", required=True)
    gretire.add_argument("--reason", required=True)
    gov_sub.add_parser(
        "run-once",
        help="one pass of the ops governance job: suspend and retire always, promote only "
        "when signed",
    )
    gkill = gov_sub.add_parser(
        "kill-switch", help="owner only: the emergency stop (same as risk emergency-stop)"
    )
    gkill.add_argument("state", choices=["on", "off"])
    gkill.add_argument("--reason", required=True)
    gdemote = gov_sub.add_parser("demote", help="owner only: force SUSPENDED or RETIRED")
    gdemote.add_argument("key")
    gdemote.add_argument("--to", required=True, choices=["SUSPENDED", "RETIRED"])
    gdemote.add_argument("--reason", required=True)
    grelease = gov_sub.add_parser(
        "release", help="owner only: hand an owner-forced suspension back to the rules"
    )
    grelease.add_argument("key")
    grelease.add_argument("--reason", required=True)
    gsign = gov_sub.add_parser("sign", help="owner only: sign the rules on passing evidence")
    gsign.add_argument("--rulebook", type=Path, required=True, help="the current rulebook")
    gsign.add_argument("--calibration", type=Path, help="evidence calibrate .json report")
    evid = sub.add_parser("evidence", help="evidence gate: calibration, signature, trials")
    evid_sub = evid.add_subparsers(dest="evidence_command", required=True)
    calib = evid_sub.add_parser(
        "calibrate", help="null and power tests of gate.yaml; sets calibration_sha256 on pass"
    )
    calib.add_argument("--runs", type=int, default=None, help="default: gate.yaml runs")
    calib.add_argument("--seed", type=int, default=0)
    calib.add_argument("--out", type=Path, required=True, help="report directory")
    sign = evid_sub.add_parser(
        "sign", help="owner only: approve gate.yaml after a passing calibration"
    )
    sign.add_argument("--result", type=Path, required=True, help="calibration .json report")
    trials = evid_sub.add_parser("trials", help="selecting trials in the registry (JSON)")
    trials.add_argument("--family", default=None)
    cells = evid_sub.add_parser(
        "cells", help="the regime cells of a validation report (changes nothing)"
    )
    cells.add_argument("--report", type=Path, required=True, help="the report's .json file")
    legacy = evid_sub.add_parser(
        "import-legacy", help="register pre-Phase-8 reports and holdout-log.jsonl"
    )
    legacy.add_argument("--reports", type=Path, required=True, help="e.g. reports/validation")
    research = sub.add_parser("research", help="research data platform (Phase 9)")
    research_sub = research.add_subparsers(dest="research_command", required=True)
    research_sub.add_parser(
        "run", help="run the research service: weekly universe and archive update jobs"
    )
    data = research_sub.add_parser("data", help="archive sync, verification and gap report")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    for name, text in (
        ("sync", "download and store archive klines (checksum-verified)"),
        ("verify", "re-download one file and compare it with the manifest"),
        ("report", "gap and quality report per symbol"),
    ):
        cmd = data_sub.add_parser(name, help=text)
        cmd.add_argument("--interval", required=True, choices=["1h", "1m"])
        cmd.add_argument("--root", type=Path, default=None, help="default: ops.yaml marketdata")
        cmd.add_argument("--symbols", default=None, help="comma separated, e.g. BTCUSDT,ETHUSDT")
        cmd.add_argument("--now", type=datetime.fromisoformat, default=None, help=argparse.SUPPRESS)
        if name == "sync":
            cmd.add_argument("--from", dest="since", type=_year_month, default=None, help="YYYY-MM")
            cmd.add_argument(
                "--universe-members",
                action="store_true",
                help="every symbol ever selected in the stored universe (for 1m)",
            )
        if name == "verify":
            cmd.add_argument("--period", required=True, help="YYYY-MM or YYYY-MM-DD")
        if name == "report":
            cmd.add_argument("--out", type=Path, default=Path("reports/data"))
    universe = research_sub.add_parser(
        "universe", help="weekly point-in-time universe (research data; never the allowlist)"
    )
    universe_sub = universe.add_subparsers(dest="universe_command", required=True)
    usel = universe_sub.add_parser(
        "select", help="select a week; the current week is live and publishes current.json"
    )
    usel.add_argument(
        "--as-of",
        type=_monday_utc,
        default=None,
        help="a Monday 00:00 UTC, e.g. 2024-01-08T00:00:00+00:00",
    )
    usel.add_argument("--out", type=Path, default=Path("reports/universe"))
    ubf = universe_sub.add_parser(
        "backfill", help="past weekly selections (stops before the current week)"
    )
    ubf.add_argument("--from", dest="since", type=_iso_date, default=None, help="YYYY-MM-DD")
    ubf.add_argument("--to", type=_iso_date, default=None, help="YYYY-MM-DD (inclusive)")
    ubf.add_argument(
        "--verify",
        action="store_true",
        help="recompute the stored weeks in range; exit 1 on any mismatch; rewrites nothing",
    )
    for cmd in (usel, ubf):
        cmd.add_argument("--root", type=Path, default=None, help="default: ops.yaml marketdata")
        cmd.add_argument("--now", type=datetime.fromisoformat, default=None, help=argparse.SUPPRESS)
    screen = research_sub.add_parser(
        "screen", help="vectorised screener (research data only; never an order)"
    )
    screen_sub = screen.add_subparsers(dest="screen_command", required=True)
    sbench = screen_sub.add_parser(
        "bench", help="screener throughput over the in-sample candles; registers no trials"
    )
    sbench.add_argument(
        "--spec", type=Path, default=None, help="default: config/strategies/grammar/trend-pullback"
    )
    sbench.add_argument("--variants", type=int, default=200)
    sbench.add_argument("--jobs", type=int, default=4)
    sbench.add_argument("--root", type=Path, default=None, help="default: ops.yaml marketdata")
    sbench.add_argument("--now", type=datetime.fromisoformat, default=None, help=argparse.SUPPRESS)
    srun = screen_sub.add_parser(
        "run", help="screen a spec's parameter grid; every variant is registered as a trial"
    )
    srun.add_argument("--spec", type=Path, required=True, help="grammar spec (JSON)")
    srun.add_argument(
        "--points", type=_positive_int, default=3, help="grid points per parameter (3)"
    )
    srun.add_argument(
        "--from", dest="start", type=_iso_date, default=None, help="default: universe history_from"
    )
    srun.add_argument("--jobs", type=_positive_int, default=1)
    srun.add_argument("--out", type=Path, default=Path("reports"), help="daily R files go below")
    srun.add_argument("--root", type=Path, default=None, help="default: ops.yaml marketdata")
    srun.add_argument("--now", type=datetime.fromisoformat, default=None, help=argparse.SUPPRESS)
    inbox_p = research_sub.add_parser(
        "inbox", help="data-only hypothesis inbox: pull, record and screen; or check a folder"
    )
    inbox_sub = inbox_p.add_subparsers(dest="inbox_command", required=True)
    ipull = inbox_sub.add_parser(
        "pull", help="one pass: pull the inbox repository, record and screen new hypotheses"
    )
    ipull.add_argument(
        "--from", dest="start", type=_iso_date, default=None, help="default: universe history_from"
    )
    ipull.add_argument("--jobs", type=_positive_int, default=1)
    ipull.add_argument(
        "--reports", type=Path, default=Path("reports"), help="results go to <reports>/research"
    )
    ipull.add_argument("--root", type=Path, default=None, help="default: ops.yaml marketdata")
    ipull.add_argument("--now", type=datetime.fromisoformat, default=None, help=argparse.SUPPRESS)
    icheck = inbox_sub.add_parser(
        "check", help="check a local folder as the runner would; exit 1 on any problem"
    )
    icheck.add_argument("dir", type=Path)
    rgov = research_sub.add_parser(
        "governance", help="evidence for the governance rules (changes no status)"
    )
    rgov_sub = rgov.add_subparsers(dest="research_governance_command", required=True)
    for name, text in (
        ("reference", "record the one-slot reference on the allowlisted pairs (in-sample)"),
        ("forward", "record the forward test of a SUSPENDED strategy since its suspension"),
    ):
        cmd = rgov_sub.add_parser(name, help=text)
        cmd.add_argument("--strategy", required=True, help="registry strategy key")
        if name == "reference":
            cmd.add_argument(
                "--from",
                dest="start",
                type=_yyyymmdd,
                default=None,
                help="YYYYMMDD (default: universe history_from)",
            )
        cmd.add_argument("--user-data-dir", type=Path, default=Path("user_data"))
        cmd.add_argument("--root", type=Path, default=None, help="default: ops.yaml marketdata")
        cmd.add_argument("--now", type=datetime.fromisoformat, default=None, help=argparse.SUPPRESS)
    rmod = research_sub.add_parser(
        "models", help="the ML model ladder (research only; writes no model status)"
    )
    rmod_sub = rmod.add_subparsers(dest="research_models_command", required=True)
    mtrain = rmod_sub.add_parser(
        "train", help="train and record one model ladder of a strategy (in-sample)"
    )
    mtrain.add_argument("--strategy", required=True, help="registry strategy key")
    mtrain.add_argument(
        "--from",
        dest="start",
        type=_yyyymmdd,
        default=None,
        help="YYYYMMDD (default: universe history_from)",
    )
    mtrain.add_argument("--user-data-dir", type=Path, default=Path("user_data"))
    mtrain.add_argument("--root", type=Path, default=None, help="default: ops.yaml marketdata")
    mtrain.add_argument("--now", type=datetime.fromisoformat, default=None, help=argparse.SUPPRESS)
    par = research_sub.add_parser(
        "parity",
        help="screener vs Freqtrade on the same candles; records a parity check (gate item 6)",
    )
    target = par.add_mutually_exclusive_group(required=True)
    target.add_argument("--strategy", default=None, help="registry strategy key")
    target.add_argument("--spec", type=Path, default=None, help="grammar spec (JSON)")
    par.add_argument("--from", dest="start", type=_yyyymmdd, required=True, help="YYYYMMDD")
    par.add_argument("--to", dest="to", type=_yyyymmdd, required=True, help="YYYYMMDD (exclusive)")
    par.add_argument("--pairs", default=None, help="comma separated, e.g. BTC/USDT,ETH/USDT")
    par.add_argument("--root", type=Path, default=None, help="default: ops.yaml marketdata")
    par.add_argument("--config", type=Path, default=Path("config/freqtrade/config.json"))
    par.add_argument("--user-data-dir", type=Path, default=Path("user_data"))
    par.add_argument("--out", type=Path, default=Path("reports"), help="parity/ reports go below")
    par.add_argument("--now", type=datetime.fromisoformat, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if getattr(args, "universe_members", False) and args.symbols:
        parser.error("--universe-members and --symbols are mutually exclusive")
    if args.command == "research":
        return _research(args)
    if args.command == "ops" and args.ops_command in CAPTURE_COMMANDS:
        return _capture(args)
    if args.command == "ops":
        return _ops(args)
    if args.command == "db":
        return _db_setup()
    if args.command == "validate":
        from trading_system.integrations.freqtrade import validation

        return validation.main(args)
    if args.command == "replay":
        from trading_system.integrations.freqtrade import replay as history_replay

        return history_replay.main(args)
    if args.command == "dashboard":
        return _dashboard(args)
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
    if args.command == "evidence":
        return _evidence(args)
    if args.command == "governance":
        if args.governance_command == "replay":
            return _governance_replay(args)
        if args.governance_command == "adoption-calibration":
            return _governance_adoption_calibration(args)
        if args.governance_command == "rulebook":
            return _governance_rulebook(args)
        if args.governance_command == "sign":
            return _governance_sign(args)
        if args.governance_command == "library":
            return _governance_library()
        if args.governance_command == "models":
            return _governance_models()
        if args.governance_command == "model-retire":
            return _governance_model_retire(args)
        if args.governance_command == "run-once":
            return _governance_run_once()
        if args.governance_command in ("kill-switch", "demote", "release"):
            return _governance_owner(args)
        return _governance(args)
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())

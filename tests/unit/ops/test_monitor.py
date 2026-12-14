"""Health checks: each input maps to ok / warning / critical, and a check that crashes is
reported as critical, never raised."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from trading_system.config.safety import load_safety_settings
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.ops.config import load_ops_config
from trading_system.ops.monitor import HealthMonitor, OpsPaths
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.risk import controls

ROOT = Path(__file__).resolve().parents[3]
CFG = load_ops_config(ROOT / "config/ops/ops.yaml")
NOW = datetime(2026, 12, 11, 12, tzinfo=UTC)


def snap(at: datetime, consistent: bool = True) -> PortfolioSnapshot:
    v: dict[str, Any] = {k: "100" for k in ("cash", "equity", "available_cash", "peak_equity")}
    v |= {k: "100" for k in ("day_start_equity", "week_start_equity")}
    v |= {k: "0" for k in ("positions_value", "realised_pnl", "unrealised_pnl", "fees_paid")}
    return PortfolioSnapshot(
        recorded_at=at, as_of=at, open_positions=0, state_consistent=consistent, **v
    )


def source(path: Path, reviewed: datetime, until: datetime | None = None, **kw: Any) -> None:
    doc = {
        "source": kw.get("name", "x"),
        "category": kw.get("category", "exchange_events"),
        "reviewed_at": reviewed.isoformat(),
        "covers_from": "2026-01-01T00:00:00+00:00",
        "observations": [],
    }
    if until:
        doc["covers_until"] = until.isoformat()
    path.write_text(json.dumps(doc))


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Any]:
    url = f"sqlite:///{tmp_path / 'l.db'}"
    run_migrations(url)
    fund = tmp_path / "fund"
    fund.mkdir()
    backups = tmp_path / "backups"
    backups.mkdir()
    cache = tmp_path / "announcements.json"
    source(cache, NOW - timedelta(hours=2), name="binance-announcements")
    source(
        fund / "token-unlocks.yaml",
        NOW - timedelta(days=1),
        name="token-unlocks",
        category="token_unlocks",
    )
    source(
        fund / "macro.yaml",
        NOW,
        until=NOW + timedelta(days=300),
        name="macro-calendar",
        category="macro",
    )
    for name in ("ledger-20261211T010000Z.dump", "freqtrade-20261211T010000Z.sqlite"):
        f = backups / name
        f.write_bytes(b"x")
        t = (NOW - timedelta(hours=11)).timestamp()
        os.utime(f, (t, t))
    capture = tmp_path / "marketdata" / "capture"
    capture.mkdir(parents=True)
    (capture / "status.json").write_text(
        json.dumps(
            {
                "last_complete_minute": (NOW - timedelta(minutes=2)).isoformat(),
                "pairs": ["BTC/USDT"],
                "universe_source": "universe",
                "daily_complete_minutes": {"2026-12-11": 12 * 60},
                "over_budget": False,
                "started_at": "2026-12-11T00:00:00+00:00",
            }
        )
    )
    ledger = Ledger(make_engine(url))
    ledger.record(snap(NOW - timedelta(minutes=30)))
    pings = {"ok": True}
    mon = HealthMonitor(
        CFG,
        make_engine(url),
        ledger,
        OpsPaths(fund, cache, backups, tmp_path / "marketdata"),
        load_safety_settings({}),
        ping=lambda url: pings["ok"],
    )
    return {
        "mon": mon,
        "ledger": ledger,
        "pings": pings,
        "fund": fund,
        "cache": cache,
        "backups": backups,
    }


def levels(mon: HealthMonitor, now: datetime = NOW) -> dict[str, str]:
    return {k: v.level for k, v in mon.check(now).items()}


def test_all_ok(env: dict[str, Any]) -> None:
    got = levels(env["mon"])
    assert set(got) == {
        "health.database",
        "health.schema",
        "health.db_role",
        "health.bot",
        "health.decisions",
        "health.state",
        "health.announcements",
        "health.unlocks",
        "health.macro",
        "health.emergency_stop",
        "health.breaker",
        "health.backups",
        "health.disk",
        "health.capture",
    }
    assert set(got.values()) == {"ok"}, got


def test_disk_over_budget_is_critical(env: dict[str, Any], tmp_path: Path) -> None:
    md = tmp_path / "md"
    md.mkdir()
    (md / "f").write_bytes(b"x" * 10)
    env["mon"]._paths = OpsPaths(env["fund"], env["cache"], env["backups"], marketdata_dir=md)
    env["mon"]._cfg = CFG.model_copy(
        update={"marketdata": CFG.marketdata.model_copy(update={"budget_bytes": 5})}
    )
    assert levels(env["mon"])["health.disk"] == "critical"


def test_capture_not_started_or_stale(env: dict[str, Any], tmp_path: Path) -> None:
    assert levels(env["mon"], NOW + timedelta(minutes=10))["health.capture"] == "critical"
    (tmp_path / "marketdata/capture/status.json").unlink()
    got = env["mon"].check(NOW)["health.capture"]
    assert (got.level, got.detail) == ("warning", "capture not started")


def test_no_marketdata_yet_is_ok(env: dict[str, Any]) -> None:
    assert levels(env["mon"])["health.disk"] == "ok"


def test_bot_down_only_after_three_failed_pings(env: dict[str, Any]) -> None:
    env["pings"]["ok"] = False
    assert [levels(env["mon"])["health.bot"] for _ in range(3)] == ["ok", "ok", "critical"]
    env["pings"]["ok"] = True
    assert levels(env["mon"])["health.bot"] == "ok"


def test_no_recent_snapshot_means_the_bot_is_not_deciding(env: dict[str, Any]) -> None:
    assert levels(env["mon"], NOW + timedelta(hours=3))["health.decisions"] == "critical"


def test_inconsistent_state_is_critical(env: dict[str, Any]) -> None:
    env["ledger"].record(snap(NOW - timedelta(minutes=1), consistent=False))
    assert levels(env["mon"])["health.state"] == "critical"


def test_stale_or_missing_fundamentals(env: dict[str, Any]) -> None:
    got = levels(env["mon"], NOW + timedelta(days=8))
    assert got["health.announcements"] == "critical" and got["health.unlocks"] == "critical"
    env["cache"].unlink()
    assert levels(env["mon"])["health.announcements"] == "critical"


def test_macro_coverage_ending_warns_then_blocks(env: dict[str, Any]) -> None:
    assert levels(env["mon"], NOW + timedelta(days=280))["health.macro"] == "warning"
    assert levels(env["mon"], NOW + timedelta(days=301))["health.macro"] == "critical"


def test_owner_controls(env: dict[str, Any]) -> None:
    controls.set_emergency_stop(env["ledger"], True, "test", NOW)
    assert levels(env["mon"])["health.emergency_stop"] == "warning"


def test_backups_missing_or_old(env: dict[str, Any]) -> None:
    assert levels(env["mon"], NOW + timedelta(hours=20))["health.backups"] == "warning"
    for f in env["backups"].iterdir():
        f.unlink()
    assert levels(env["mon"])["health.backups"] == "warning"


def test_a_crashing_check_is_critical_not_raised(env: dict[str, Any]) -> None:
    def boom(url: str) -> bool:
        raise RuntimeError("bug")

    env["mon"]._ping = boom
    for _ in range(3):
        got = env["mon"].check(NOW)
    assert got["health.bot"].level == "critical"
    (env["fund"] / "token-unlocks.yaml").write_text("{not: valid")
    assert levels(env["mon"])["health.unlocks"] == "critical"


def test_database_down_is_critical(env: dict[str, Any], tmp_path: Path) -> None:
    env["mon"]._engine = make_engine(f"sqlite:///{tmp_path / 'missing' / 'x.db'}")
    got = levels(env["mon"])
    assert got["health.database"] == "critical"


def test_health_ages_match_the_fundamentals_policy() -> None:
    """Health must say 'entries blocked' exactly when the risk policy starts blocking."""
    from trading_system.intelligence.fundamentals import load_policy

    policy = load_policy(ROOT / "config/fundamentals/policy.yaml")
    assert CFG.health.announcements_max_age == policy.max_age["binance-announcements"]
    assert CFG.health.unlocks_max_age == policy.max_age["token-unlocks"]

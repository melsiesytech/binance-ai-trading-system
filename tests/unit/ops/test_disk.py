"""Disk budget, retention and the market-data config sections."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from trading_system.ops.config import load_ops_config, parse_schedule
from trading_system.ops.disk import (
    BudgetExceeded,
    disk_state,
    prune_dated,
    require_room,
    usage_bytes,
)

ROOT = Path(__file__).resolve().parents[3]
GB = 10**9


def test_usage_counts_files_not_symlinks(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f1").write_bytes(b"x" * 100)
    (tmp_path / "f2").write_bytes(b"y" * 50)
    big = tmp_path.parent / f"{tmp_path.name}-outside"
    big.write_bytes(b"z" * 1000)
    (tmp_path / "link").symlink_to(big)
    (tmp_path / "dirlink").symlink_to(tmp_path / "a", target_is_directory=True)
    assert usage_bytes(tmp_path) == 150
    assert usage_bytes(tmp_path / "missing") == 0


def test_require_room_refuses_over_budget(tmp_path: Path) -> None:
    (tmp_path / "f").write_bytes(b"x" * 900)
    with pytest.raises(BudgetExceeded):
        require_room(tmp_path, 1000, 200)
    require_room(tmp_path, 1000, 100)


def test_disk_state_levels() -> None:
    warn = Decimal("0.8")
    assert disk_state(790, 1000, warn).level == "ok"
    assert disk_state(800, 1000, warn).level == "warning"
    assert disk_state(1010, 1000, warn).level == "critical"
    state = disk_state(40 * GB, 50 * GB, warn)
    assert state.level == "warning" and "40.0 GB" in state.detail and "50.0 GB" in state.detail


def test_prune_only_old_dated_dirs(tmp_path: Path) -> None:
    now = datetime(2026, 12, 14, 12, tzinfo=UTC)
    today = now.date()
    old = tmp_path / f"date={today - timedelta(days=366)}"
    edge = tmp_path / f"date={today - timedelta(days=365)}"
    other = tmp_path / "notes"
    odd = tmp_path / "date=garbage"
    for d in (old, edge, other, odd):
        d.mkdir()
        (d / "f").write_bytes(b"x")
    removed = prune_dated(tmp_path, timedelta(days=365), now)
    assert removed == [old]
    assert not old.exists() and edge.exists() and other.exists() and odd.exists()
    assert prune_dated(tmp_path / "missing", timedelta(days=1), now) == []


def test_marketdata_and_capture_sections_load() -> None:
    cfg = load_ops_config(ROOT / "config/ops/ops.yaml")
    assert cfg.marketdata.root == Path("user_data/marketdata")
    assert cfg.marketdata.budget_bytes == 50 * GB
    assert cfg.marketdata.warn_fraction == Decimal("0.8")
    assert cfg.marketdata.depth_retention == timedelta(days=365)
    assert cfg.capture.max_age == timedelta(minutes=5)
    assert cfg.capture.uptime_target == Decimal("0.99")
    assert cfg.capture.uptime_window == timedelta(days=30)
    assert cfg.capture.flush_every == timedelta(minutes=15)
    assert parse_schedule({"every_minutes": 5}).due(datetime.now(UTC), None)


def test_budget_must_be_positive(tmp_path: Path) -> None:
    data = yaml.safe_load((ROOT / "config/ops/ops.yaml").read_text())
    data["marketdata"]["budget_gb"] = 0
    p = tmp_path / "ops.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_ops_config(p)


def test_disk_budget_walks_once_then_keeps_a_running_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trading_system.ops import disk

    (tmp_path / "f").write_bytes(b"x" * 600)
    walks: list[Path] = []
    real = disk.usage_bytes

    def counting(root: Path) -> int:
        walks.append(root)
        return real(root)

    monkeypatch.setattr(disk, "usage_bytes", counting)
    budget = disk.DiskBudget(tmp_path, 1000)
    budget.require(300)
    budget.add(300)
    assert budget.used == 900
    with pytest.raises(BudgetExceeded):
        budget.require(200)
    budget.add(-150)  # a rewrite that shrank a file
    budget.require(200)
    assert walks == [tmp_path]  # one walk for the whole run

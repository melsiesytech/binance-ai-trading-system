"""Ops configuration (``config/ops/ops.yaml``): strict, validated, provisional values."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta, tzinfo
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from trading_system.domain.versions import SemVer


@dataclass(frozen=True)
class Daily:
    """Once a day at ``at`` (HH:MM) in ``tz``."""

    at: str
    tz: tzinfo

    def last_slot(self, now: datetime) -> datetime:
        hh, mm = (int(x) for x in self.at.split(":"))
        local = now.astimezone(self.tz)
        slot = datetime.combine(local.date(), time(hh, mm), tzinfo=self.tz)
        if slot > local:
            slot -= timedelta(days=1)
        return slot

    def due(self, now: datetime, last: datetime | None) -> bool:
        return last is None or last < self.last_slot(now)


@dataclass(frozen=True)
class Every:
    interval: timedelta

    def due(self, now: datetime, last: datetime | None) -> bool:
        return last is None or now - last >= self.interval


Schedule = Daily | Every


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)


class HealthConfig(_Strict):
    freqtrade_ping_url: str = Field(pattern=r"^http://[a-z0-9.-]+(:\d+)?/")
    bot_down_after_failed_pings: int = Field(ge=1)
    snapshot_max_age: timedelta
    announcements_max_age: timedelta
    unlocks_max_age: timedelta
    macro_coverage_warn: timedelta
    backup_max_age: timedelta


class DriftConfig(_Strict):
    min_trades: int = Field(ge=2)
    z: Decimal = Field(gt=0)
    drawdown_multiple: Decimal = Field(gt=0)


class MarketDataConfig(_Strict):
    root: Path
    budget_bytes: int = Field(gt=0)
    warn_fraction: Decimal = Field(gt=0, le=1)
    depth_retention: timedelta


class CaptureConfig(_Strict):
    max_age: timedelta
    uptime_target: Decimal = Field(gt=0, le=1)
    uptime_window: timedelta
    flush_every: timedelta


class OpsConfig(_Strict):
    version: SemVer
    timezone: ZoneInfo
    tick: timedelta
    alert_repeat: timedelta
    schedules: dict[str, Schedule]
    backup_keep: int = Field(ge=1)
    health: HealthConfig
    drift: DriftConfig
    marketdata: MarketDataConfig
    capture: CaptureConfig

    @field_validator("schedules")
    @classmethod
    def _known(cls, v: dict[str, Schedule]) -> dict[str, Schedule]:
        need = {"health", "fundamentals_refresh", "backup", "daily_report", "drift"}
        if set(v) != need:
            raise ValueError(f"schedules must be exactly {sorted(need)}")
        return v


def _schedule(raw: dict[str, Any]) -> Schedule:
    if set(raw) == {"every_minutes"}:
        minutes = int(raw["every_minutes"])
        if minutes < 1:
            raise ValueError("every_minutes must be at least 1")
        return Every(timedelta(minutes=minutes))
    if set(raw) == {"at", "tz"}:
        hh, mm = (int(x) for x in str(raw["at"]).split(":"))
        if not (0 <= hh < 24 and 0 <= mm < 60):
            raise ValueError(f"bad time {raw['at']}")
        tz = ZoneInfo(str(raw["tz"]))
        return Daily(f"{hh:02d}:{mm:02d}", tz)
    raise ValueError(f"a schedule is {{every_minutes}} or {{at, tz}}, got {sorted(raw)}")


parse_schedule = _schedule


def load_ops_config(path: Path) -> OpsConfig:
    data = yaml.safe_load(path.read_text())
    h = data.pop("health")
    hours = timedelta(hours=1)
    md = data.pop("marketdata")
    cap = data.pop("capture")
    return OpsConfig.model_validate(
        {
            "version": data.pop("version"),
            "timezone": ZoneInfo(data.pop("timezone")),
            "tick": timedelta(seconds=int(data.pop("tick_seconds"))),
            "alert_repeat": int(data.pop("alert_repeat_hours")) * hours,
            "schedules": {k: _schedule(v) for k, v in data.pop("schedules").items()},
            "backup_keep": data.pop("backup_keep"),
            "drift": data.pop("drift"),
            "health": {
                "freqtrade_ping_url": h["freqtrade_ping_url"],
                "bot_down_after_failed_pings": h["bot_down_after_failed_pings"],
                "snapshot_max_age": timedelta(minutes=int(h["snapshot_max_age_minutes"])),
                "announcements_max_age": int(h["announcements_max_age_hours"]) * hours,
                "unlocks_max_age": int(h["unlocks_max_age_hours"]) * hours,
                "macro_coverage_warn": timedelta(days=int(h["macro_coverage_warn_days"])),
                "backup_max_age": int(h["backup_max_age_hours"]) * hours,
            },
            "marketdata": {
                "root": Path(md["root"]),
                "budget_bytes": int(Decimal(str(md["budget_gb"])) * 10**9),
                "warn_fraction": md["warn_fraction"],
                "depth_retention": timedelta(days=int(md["depth_retention_days"])),
            },
            "capture": {
                "max_age": timedelta(minutes=int(cap["max_age_minutes"])),
                "uptime_target": cap["uptime_target"],
                "uptime_window": timedelta(days=int(cap["uptime_window_days"])),
                "flush_every": timedelta(minutes=int(cap["flush_minutes"])),
            },
            **data,  # anything left over is rejected by extra="forbid"
        }
    )

"""Research records: the trial registry and holdout access log (Phase 8 evidence gate).

Both are append-only ledger rows. A trial is one evaluated strategy specification; the
registry is what the multiple-testing correction counts. A holdout access row is written
for every request to look at the untouched holdout window, granted or refused.
"""

from __future__ import annotations

from typing import Any, Literal

from trading_system.domain.types import Record, UtcDatetime
from trading_system.domain.versions import SemVer, Sha256Hex, Slug


class ResearchTrial(Record):
    spec_hash: Sha256Hex
    strategy_key: Slug
    version: SemVer
    config_hash: Sha256Hex
    family: str
    data_from: UtcDatetime
    data_to: UtcDatetime
    engine: Literal["freqtrade", "screener", "imported"]
    selecting: bool
    metrics: dict[str, Any]
    daily_r_path: str | None = None
    daily_r_sha256: Sha256Hex | None = None


class HoldoutAccess(Record):
    spec_hash: Sha256Hex
    window_start: UtcDatetime
    window_end: UtcDatetime
    granted: bool
    reason: str

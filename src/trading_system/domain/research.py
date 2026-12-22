"""Research records: the trial registry and holdout access log (Phase 8 evidence gate) and
the screener-vs-Freqtrade parity checks (Phase 10).

All are append-only ledger rows. A trial is one evaluated strategy specification; the
registry is what the multiple-testing correction counts. A holdout access row is written
for every request to look at the untouched holdout window, granted or refused. A parity
check is one comparison of the screener with Freqtrade for one spec hash, passed or not
(gate item 6 reads it). A hypothesis record is the runner's verdict on one folder of one
inbox commit (accepted, rejected or duplicate); the hypothesis log is what the weekly
research session reads back.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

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


class ParityCheck(Record):
    """``metrics``: the counts, match share, expectancies and their difference, the thresholds
    used, the pairs, ``screener_version`` and ``freqtrade_version`` (or ``reason`` for a check
    refused before it ran). The trade lists live in ``report_path``."""

    spec_hash: Sha256Hex
    strategy_key: Slug
    version: SemVer
    data_from: UtcDatetime
    data_to: UtcDatetime
    passed: bool
    metrics: dict[str, Any]
    report_path: str
    report_sha256: Sha256Hex


class HypothesisRecord(Record):
    """One inbox folder (``path``; ``"*"`` for a whole commit rejected by the file checks) as
    judged by the runner at ``commit``. ``spec_hash`` is the sha256 of the canonical spec JSON;
    the descriptive fields are filled whenever the spec parsed, even when it was then rejected
    (for example because it needs a feature the store lacks). ``content_hash`` is the sha256
    of the folder's files (names and bytes): a folder whose content was judged before is not
    judged again."""

    commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    path: str
    status: Literal["accepted", "rejected", "duplicate"]
    reasons: list[str] = Field(default_factory=list)
    spec_hash: Sha256Hex | None = None
    key: str | None = None
    family: str | None = None
    evidence_label: str | None = None
    mechanism: str | None = None
    market_state: dict[str, Any] | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    content_hash: Sha256Hex | None = None

"""Block-only rules (AI_INTELLIGENCE_SPECIFICATION.md, fundamentals rules 1 and 4)."""

from __future__ import annotations

from datetime import datetime, timedelta

from trading_system.domain.fundamentals import (
    CATEGORIES,
    Category,
    FundamentalAssessment,
    SourceRef,
)
from trading_system.domain.risk_inputs import FundamentalFlag
from trading_system.intelligence.fundamentals.sources import Observation, Policy, SourceFile

VALIDITY = timedelta(hours=1)
"""An assessment is for one 1h decision."""


def _applies(o: Observation, asset: str) -> bool:
    return o.asset is None or o.asset == asset


def _blocking(category: str, o: Observation, at: datetime, asset: str, policy: Policy) -> bool:
    if o.known_at > at or not _applies(o, asset):
        return False
    if category == "macro":
        return o.starts_at - policy.macro_before <= at <= o.starts_at + policy.macro_after
    if category == "token_unlocks":
        assert o.unlock_pct is not None  # noqa: S101 - SourceFile validates it
        return o.unlock_pct >= policy.unlock_min_pct and at <= o.starts_at <= at + (
            policy.unlock_horizon
        )
    # exchange_events: from the moment the notice is public until it ends (if ever)
    return o.ends_at is None or at <= o.ends_at


def _gap(
    category: Category, at: datetime, files: list[SourceFile], policy: Policy, research: bool
) -> str | None:
    """Why a category cannot be trusted at ``at``, or None."""
    by_name = {f.source: f for f in files}
    if research:
        uncovered = [f.source for f in files if not f.covers(at)] or (
            [] if files else ["no source"]
        )
        return f"not covered: {', '.join(uncovered)}" if uncovered else None
    problems = []
    for name in policy.required[category]:
        f = by_name.get(name)
        if f is None:
            problems.append(f"{name} missing")
        elif (limit := policy.max_age[name]) is not None and at - f.reviewed_at > limit:
            problems.append(f"{name} stale (reviewed {f.reviewed_at.isoformat()})")
        elif not f.covers(at):
            problems.append(f"{name} does not cover {at.isoformat()}")
    return "; ".join(problems) or None


def assess(
    pair: str,
    at: datetime,
    sources: list[SourceFile],
    policy: Policy,
    *,
    research: bool,
) -> FundamentalAssessment:
    """Pure. In dry-run, a missing, stale or uncovering source makes its category UNKNOWN
    (which blocks unless the policy allows it). In a backtest, staleness does not apply
    and a category without coverage is CLEAR with the reason "not covered"."""
    asset = pair.split("/")[0]
    flags: dict[Category, FundamentalFlag] = {}
    reasons: dict[Category, str] = {}
    for category in CATEGORIES:
        cat: Category = category  # type: ignore[assignment]
        files = [f for f in sources if f.category == cat]
        hits = [
            f"{o.detail} ({o.starts_at.isoformat()}, {o.source})"
            for f in files
            for o in f.observations
            if _blocking(cat, o, at, asset, policy)
        ]
        gap = _gap(cat, at, files, policy, research)
        if hits:
            flags[cat], reasons[cat] = "BLOCK", "; ".join(hits)
        elif gap is not None and not research:
            blocks = policy.unknown_blocks[cat]
            flags[cat] = "UNKNOWN" if blocks else "CLEAR"
            reasons[cat] = f"unknown: {gap}" + ("" if blocks else " (policy allows)")
        else:
            flags[cat] = "CLEAR"
            if gap is not None:
                reasons[cat] = gap
    return FundamentalAssessment(
        recorded_at=at,
        pair=pair,
        as_of=at,
        flags=flags,
        reasons=reasons,
        sources=[
            SourceRef(category=f.category, name=f.source, fetched_at=f.reviewed_at, sha256=f.sha256)
            for f in sources
        ],
        valid_until=at + VALIDITY,
        version=policy.version,
    )


def coverage(sources: list[SourceFile], start: datetime, end: datetime) -> dict[str, str]:
    """For a research report: does each category's data cover the whole backtest range?"""
    out: dict[str, str] = {}
    for category in CATEGORIES:
        files = [f for f in sources if f.category == category]
        if not files:
            out[category] = "not covered (no source)"
            continue
        froms = [f.covers_from for f in files if f.covers_from is not None]
        untils = [f.covers_until for f in files if f.covers_until is not None]
        first = min(froms) if len(froms) == len(files) else None
        last = max(untils) if len(untils) == len(files) else None
        if (first is None or first <= start) and (last is None or last >= end):
            out[category] = "covered"
        elif (first is not None and first >= end) or (last is not None and last <= start):
            out[category] = "not covered"
        else:
            span = f"{first.date() if first else '…'} to {last.date() if last else '…'}"
            out[category] = f"partly covered ({span})"
    return out

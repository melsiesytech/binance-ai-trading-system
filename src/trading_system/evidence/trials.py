"""Trial registry: every evaluated strategy specification is one append-only ledger row,
so the multiple-testing correction knows how many trials the best result was picked from."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trading_system.domain.research import ResearchTrial
from trading_system.persistence.ledger import Ledger
from trading_system.strategies.grammar.model import family_key, library

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_REPORT_NAME = re.compile(r"^(?P<key>[a-z0-9][a-z0-9_-]*)-(?P<ver>\d+\.\d+\.\d+)-\d{8}\.json$")
_IN_SAMPLE = re.compile(r"^(\d{8})-(\d{8})$")


def spec_hash(strategy_key: str, version: str, config_hash: str, code_hash: str) -> str:
    """Identity of one strategy specification: sha256 of the four values joined by newlines."""
    joined = "\n".join((strategy_key, version, config_hash, code_hash))
    return hashlib.sha256(joined.encode()).hexdigest()


def family_of(strategy_key: str) -> str:
    """The family a strategy's trials are filed under: the grammar family (same entry-trigger
    block type and filter block types) for a strategy with a library spec, else the key.
    Trials recorded earlier keep the key as their family."""
    doc = library().get(strategy_key)
    return strategy_key if doc is None else family_key(doc)


def register_trial(ledger: Ledger, trial: ResearchTrial) -> ResearchTrial:
    return ledger.record(trial)


def selecting_trials(ledger: Ledger, family: str | None = None) -> list[ResearchTrial]:
    """Trials that count towards multiple-testing deflation (selecting=True), oldest first,
    optionally limited to one family."""
    filters: dict[str, Any] = {"selecting": True}
    if family is not None:
        filters["family"] = family
    return list(reversed(ledger.recorded_since(ResearchTrial, _EPOCH, **filters)))


def _day(text: str) -> datetime:
    return datetime.strptime(text, "%Y%m%d").replace(tzinfo=UTC)


def _trial_from_report(path: Path, now: datetime) -> ResearchTrial | None:
    m = _REPORT_NAME.match(path.name)
    if m is None:
        return None
    try:
        data = json.loads(path.read_text())
        if "schema" in data:
            return None  # Phase 8 report: validate registered its trials when it ran
        window = _IN_SAMPLE.match(str(data["in_sample"]))
        if window is None:
            return None
        base = data.get("base") or {}
        metrics: dict[str, Any] = {"report": path.name, "trades": base.get("trades")}
        if base.get("expectancy_r") is not None:
            metrics["expectancy_r"] = base["expectancy_r"]
        key = str(data["strategy"])
        return ResearchTrial(
            recorded_at=now,
            spec_hash=spec_hash(key, str(data["version"]), data["config_hash"], data["code_hash"]),
            strategy_key=key,
            version=str(data["version"]),
            config_hash=data["config_hash"],
            family=key,
            data_from=_day(window.group(1)),
            data_to=_day(window.group(2)),
            engine="imported",
            selecting=True,
            metrics=metrics,
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return None  # not a validate report


def import_legacy_reports(ledger: Ledger, report_dir: Path, now: datetime) -> int:
    """Register one imported, selecting trial per pre-Phase-8 validate report (named
    ``<key>-<version>-YYYYmmdd.json``, no ``schema`` field); Phase 8 reports are skipped,
    their trials are already in the ledger. Idempotent:
    a report already registered (same spec hash and file name) is skipped. Returns the
    number of trials added."""
    known = {
        (t.spec_hash, t.metrics.get("report"))
        for t in ledger.recorded_since(ResearchTrial, _EPOCH, engine="imported")
    }
    added = 0
    for path in sorted(report_dir.glob("*.json")):
        trial = _trial_from_report(path, now)
        if trial is None or (trial.spec_hash, path.name) in known:
            continue
        ledger.record(trial)
        known.add((trial.spec_hash, path.name))
        added += 1
    return added

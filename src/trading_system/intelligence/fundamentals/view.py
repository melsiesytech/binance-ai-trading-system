"""Where the pipeline gets fundamentals: research loads once (an invalid source stops the
run); dry-run re-reads the files for every assessment, so a refreshed cache is seen, and a
read failure makes every category UNKNOWN (fail closed)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from trading_system.domain.fundamentals import CATEGORIES, Category, FundamentalAssessment
from trading_system.intelligence.fundamentals.rules import VALIDITY, assess
from trading_system.intelligence.fundamentals.sources import Policy, SourceFile, load_sources

Loader = Callable[[], list[SourceFile]]

CACHE_NAME = "announcements.json"


def source_paths(config_dir: Path, cache_dir: Path) -> list[Path]:
    """Curated files in ``config/fundamentals`` (except the policy) plus the announcements
    cache in ``user_data/fundamentals`` when it exists."""
    files = sorted(p for p in config_dir.glob("*.yaml") if p.name != "policy.yaml")
    cache = cache_dir / CACHE_NAME
    return [*files, cache] if cache.is_file() else files


def file_loader(config_dir: Path, cache_dir: Path) -> Loader:
    return lambda: load_sources(source_paths(config_dir, cache_dir))


class FundamentalsView:
    def __init__(self, load: Loader, policy: Policy, *, research: bool) -> None:
        self._load = load
        self._policy = policy
        self._research = research
        self._fixed = load() if research else None  # research: raise now, never mid-run

    @property
    def research(self) -> bool:
        return self._research

    def sources(self) -> list[SourceFile]:
        return self._fixed if self._fixed is not None else self._load()

    def assess(self, pair: str, at: datetime) -> FundamentalAssessment:
        try:
            sources = self.sources()
        except Exception as exc:  # dry-run only: fixed sources never raise here
            reason = f"unknown: sources unreadable ({type(exc).__name__}: {exc})"[:500]
            flags: dict[Category, str] = dict.fromkeys(CATEGORIES, "UNKNOWN")  # type: ignore[arg-type]
            return FundamentalAssessment(
                recorded_at=at,
                pair=pair,
                as_of=at,
                flags=flags,  # type: ignore[arg-type]
                reasons=dict.fromkeys(CATEGORIES, reason),  # type: ignore[arg-type]
                valid_until=at + VALIDITY,
                version=self._policy.version,
            )
        return assess(pair, at, sources, self._policy, research=self._research)

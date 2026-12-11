"""Fundamental and context analysis: block-only flags with point-in-time sources."""

from trading_system.intelligence.fundamentals.rules import VALIDITY, assess, coverage
from trading_system.intelligence.fundamentals.sources import (
    FundamentalsError,
    Observation,
    Policy,
    SourceFile,
    load_policy,
    load_sources,
)
from trading_system.intelligence.fundamentals.view import (
    FundamentalsView,
    file_loader,
    source_paths,
)

__all__ = [
    "VALIDITY",
    "FundamentalsError",
    "FundamentalsView",
    "Observation",
    "Policy",
    "SourceFile",
    "assess",
    "coverage",
    "file_loader",
    "load_policy",
    "load_sources",
    "source_paths",
]

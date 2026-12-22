"""Run inside the trading image (``python - < scripts/check_trading_image.py``): it must hold
no research code, no duckdb, no model training library and no LLM SDK, and every module it
does hold must import.
Prints one ``FAIL: ...`` line per problem and exits 1. Standard library only."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import pkgutil
import re
import site
import sys
from pathlib import Path

PACKAGE = "trading_system"
RESEARCH = f"{PACKAGE}.research"
# No LLM SDK in any image (owner decision); ``langchain*`` is matched by prefix.
LLM_SDKS = frozenset(
    {"anthropic", "openai", "litellm", "google-generativeai", "mistralai", "cohere", "ollama"}
)
# Model training runs only in the research image (Phase 12, D-93); the trading image only
# evaluates JSON artefacts.
TRAINING_LIBS = frozenset({"lightgbm", "xgboost", "catboost", "torch"})


def _import_all() -> list[str]:
    """Import every module of the package; a module that fails to import is a problem
    (walk_packages would otherwise skip a broken subpackage silently)."""
    problems: list[str] = []

    def failed(name: str) -> None:
        exc = sys.exc_info()[1]
        problems.append(f"import {name}: {type(exc).__name__}: {exc}")

    def load(name: str) -> None:
        try:
            importlib.import_module(name)
        except Exception:
            failed(name)

    package = importlib.import_module(PACKAGE)
    for info in pkgutil.walk_packages(package.__path__, f"{PACKAGE}.", onerror=lambda _n: None):
        if info.name.rsplit(".", 1)[-1] != "__main__":
            load(info.name)
    return problems


def _research_problems() -> list[str]:
    problems: list[str] = []
    if importlib.util.find_spec(RESEARCH) is not None:
        problems.append(f"{RESEARCH} is importable")
    loaded = sorted(
        name
        for name, module in sys.modules.items()
        if module is not None and (name == RESEARCH or name.startswith(f"{RESEARCH}."))
    )
    if loaded:
        problems.append(f"{RESEARCH} was imported: {', '.join(loaded)}")
    if importlib.util.find_spec("duckdb") is not None:
        problems.append("duckdb is importable")
    for root in [*site.getsitepackages(), site.getusersitepackages()]:
        path = Path(root) / PACKAGE / "research"
        if path.is_dir():
            problems.append(f"research code installed at {path}")
    return problems


def _training_problems() -> list[str]:
    return [
        f"training library importable: {name}"
        for name in sorted(TRAINING_LIBS)
        if importlib.util.find_spec(name) is not None
    ]


def _llm_problems() -> list[str]:
    found = set()
    for dist in importlib.metadata.distributions():
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"] or "").lower()
        if name in LLM_SDKS or name.startswith("langchain"):
            found.add(name)
    return [f"LLM SDK installed: {name}" for name in sorted(found)]


def main() -> int:
    problems = [*_import_all(), *_research_problems(), *_training_problems(), *_llm_problems()]
    for problem in problems:
        print(f"FAIL: {problem}")
    if not problems:
        print("OK: no research code, duckdb, training library or LLM SDK; every module imports")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

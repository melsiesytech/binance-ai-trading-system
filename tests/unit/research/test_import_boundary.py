"""``trading_system.research`` never imports Freqtrade or its integration (only
``__main__`` wires both)."""

from __future__ import annotations

import ast
from pathlib import Path

import trading_system.research as research

FORBIDDEN = ("freqtrade", "trading_system.integrations.freqtrade")


def _forbidden(name: str) -> bool:
    return any(name == f or name.startswith(f + ".") for f in FORBIDDEN)


def _violations(path: Path, package: str) -> list[str]:
    bad: list[str] = []
    for node in ast.walk(ast.parse(path.read_text())):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - node.level + 1]
                module = ".".join([*base, *([node.module] if node.module else [])])
            else:
                module = node.module or ""
            names = [module, *(f"{module}.{a.name}" for a in node.names)]
        bad += [n for n in names if _forbidden(n)]
    return bad


def test_research_does_not_import_freqtrade() -> None:
    root = Path(research.__file__).parent
    files = sorted(root.rglob("*.py"))
    assert files
    found: dict[str, list[str]] = {}
    for f in files:
        parts = list(f.relative_to(root.parent).with_suffix("").parts)
        package = parts[:-1]  # drop the module name, or "__init__" for a package
        if bad := _violations(f, ".".join(["trading_system", *package])):
            found[str(f)] = bad
    assert not found

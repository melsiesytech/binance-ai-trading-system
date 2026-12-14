import ast
from pathlib import Path

import trading_system

SRC = Path(__file__).resolve().parents[2] / "src" / "trading_system"
FORBIDDEN = {"freqtrade", "ccxt"}


def test_version() -> None:
    assert trading_system.__version__ == "0.1.0"


def test_no_freqtrade_import() -> None:
    offenders = []
    for path in SRC.rglob("*.py"):
        if (SRC / "integrations" / "freqtrade") in path.parents:
            continue  # the only package allowed to import freqtrade (ADR-0001)
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders += [f"{path}:{n}" for n in names if n.split(".")[0] in FORBIDDEN]
    assert offenders == []


def test_domain_is_pure() -> None:
    """trading_system.domain holds records and rules only: no database, no Freqtrade."""
    offenders = []
    for path in (SRC / "domain").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders += [
                f"{path}:{n}"
                for n in names
                if n.split(".")[0] in FORBIDDEN | {"sqlalchemy", "alembic"}
                or n.startswith("trading_system.persistence")
            ]
    assert (SRC / "domain").is_dir()
    assert offenders == []


def _imports(path: Path) -> list[str]:
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def _absolute_imports(source: str, package: str) -> list[str]:
    """Every module an import statement can reach, relative imports resolved against package.

    ``from a import b`` yields both ``a`` and ``a.b`` since ``b`` may be a submodule.
    """
    names: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".") if package else []
                parts = parts[: len(parts) - (node.level - 1)]
                base = ".".join([*parts, *([node.module] if node.module else [])])
            names.append(base)
            names += [f"{base}.{a.name}" for a in node.names]
    return names


def _reaches_research(source: str, package: str) -> bool:
    return any(
        n == "trading_system.research" or n.startswith("trading_system.research.")
        for n in _absolute_imports(source, package)
    )


def _package_of(path: Path) -> str:
    rel = path.relative_to(SRC.parent).with_suffix("")
    parts = list(rel.parts)
    return ".".join(parts[:-1])  # a module's package; for __init__.py, its own directory


def test_trading_path_never_imports_research() -> None:
    """Only research/ itself and __main__.py may import trading_system.research."""
    research = SRC / "research"
    strategies = SRC.parents[1] / "user_data" / "strategies"
    paths = [
        p
        for p in [*SRC.rglob("*.py"), *(strategies.rglob("*.py") if strategies.is_dir() else [])]
        if research not in p.parents and p.name != "__main__.py"
    ]
    assert paths
    offenders = [
        str(p)
        for p in paths
        if _reaches_research(p.read_text(), _package_of(p) if SRC in p.parents else "")
    ]
    assert offenders == []


def test_research_import_checker_flags_bypass_forms() -> None:
    pkg = "trading_system.ops"
    for source in (
        "import trading_system.research",
        "import trading_system.research.data.archive",
        "from trading_system.research.data import archive",
        "from trading_system import research",
        "from .. import research",
        "from ..research import x",
        "from ..research.data.archive import y",
    ):
        assert _reaches_research(source, pkg), source
    assert _reaches_research("from . import research", "trading_system"), "package-level"


def test_research_import_checker_allows_normal_imports() -> None:
    pkg = "trading_system.ops"
    for source in (
        "import os",
        "from trading_system import ops",
        "from trading_system.ops import config",
        "from . import config",
        "from ..domain import x",
        "from .research_notes import x",
    ):
        assert not _reaches_research(source, pkg), source


def test_research_never_imports_freqtrade() -> None:
    """research/ files are never exempt from the freqtrade-import walk and import neither."""
    files = list((SRC / "research").rglob("*.py"))
    assert files
    assert [n for p in files for n in _imports(p) if n.split(".")[0] in FORBIDDEN] == []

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
        f"{p}:{n}"
        for p in paths
        for n in _imports(p)
        if n == "trading_system.research" or n.startswith("trading_system.research.")
    ]
    assert offenders == []


def test_research_never_imports_freqtrade() -> None:
    """research/ is inside the scanned set of test_no_freqtrade_import."""
    research = SRC / "research"
    files = list(research.rglob("*.py"))
    assert files
    assert all((SRC / "integrations" / "freqtrade") not in p.parents for p in files), (
        "research must be scanned by the freqtrade-import walk"
    )
    assert [n for p in files for n in _imports(p) if n.split(".")[0] in FORBIDDEN] == []

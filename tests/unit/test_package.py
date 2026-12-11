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

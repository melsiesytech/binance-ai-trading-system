import ast
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import trading_system

SRC = Path(__file__).resolve().parents[2] / "src" / "trading_system"
FORBIDDEN = {"freqtrade", "ccxt"}
ROOT = SRC.parents[1]
CHECK_SCRIPT = ROOT / "scripts" / "check_trading_image.py"
LLM_SDKS = (
    "anthropic",
    "openai",
    "litellm",
    "google-generativeai",
    "mistralai",
    "cohere",
    "ollama",
)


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


GOVERNANCE_AND_OPS = {
    "governance/__init__.py",
    "governance/adoption.py",
    "governance/decisions.py",
    "governance/library.py",
    "governance/models.py",
    "governance/owner.py",
    "governance/provenance.py",
    "governance/replay.py",
    "governance/rulebook.py",
    "governance/rules.py",
    "governance/signing.py",
    "governance/states.py",
    "ops/__init__.py",
    "ops/alerts.py",
    "ops/backup.py",
    "ops/capture.py",
    "ops/config.py",
    "ops/disk.py",
    "ops/governance.py",
    "ops/monitor.py",
    "ops/report.py",
    "ops/scheduler.py",
    "ops/service.py",
}


def test_governance_and_ops_never_import_research() -> None:
    """Every module under governance/ and ops/, listed by name so a new one is looked at."""
    found = {
        p.relative_to(SRC).as_posix()
        for d in ("governance", "ops")
        for p in (SRC / d).rglob("*.py")
    }
    assert found == GOVERNANCE_AND_OPS
    offenders = [
        name
        for name in sorted(GOVERNANCE_AND_OPS)
        if _reaches_research((SRC / name).read_text(), _package_of(SRC / name))
    ]
    assert offenders == []
    assert not (SRC / "ops" / "drift.py").exists()  # replaced by ops/governance.py


def test_governance_never_imports_ops() -> None:
    """ops/ drives governance/, never the other way round."""
    files = list((SRC / "governance").rglob("*.py"))
    assert files
    offenders = [
        f"{path}:{n}"
        for path in files
        for n in _absolute_imports(path.read_text(), _package_of(path))
        if n == "trading_system.ops" or n.startswith("trading_system.ops.")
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


def _is_llm_sdk(requirement: str) -> bool:
    name = re.split(r"[^A-Za-z0-9._-]", requirement.strip(), maxsplit=1)[0]
    name = re.sub(r"[-_.]+", "-", name).lower()
    return name in LLM_SDKS or name.startswith("langchain")


def test_no_llm_sdk_dependencies() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = list(project["project"]["dependencies"])
    for extra in project["project"]["optional-dependencies"].values():
        declared += extra
    for group in project["dependency-groups"].values():
        declared += [r for r in group if isinstance(r, str)]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = [p["name"] for p in lock["package"]]
    assert declared and locked
    assert [n for n in [*declared, *locked] if _is_llm_sdk(n)] == []


def test_duckdb_and_lightgbm_are_research_extras_only() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert not [d for d in project["dependencies"] if d.startswith(("duckdb", "lightgbm"))]
    assert project["optional-dependencies"]["research"] == ["duckdb>=1.4,<2", "lightgbm>=4.6,<5"]


def test_research_never_imports_freqtrade_integration() -> None:
    offenders = []
    for path in (SRC / "research").rglob("*.py"):
        offenders += [
            f"{path}:{n}"
            for n in _absolute_imports(path.read_text(), _package_of(path))
            if n == "trading_system.integrations.freqtrade"
            or n.startswith("trading_system.integrations.freqtrade.")
        ]
    assert offenders == []


# --- the trading image, simulated: no research package, no duckdb ------------------------


def _run_check(
    src: Path, hidden: tuple[str, ...] = ("duckdb", "lightgbm")
) -> subprocess.CompletedProcess[str]:
    """Run scripts/check_trading_image.py against the trading_system under ``src``, with
    the research-only libraries (duckdb, lightgbm) unimportable, as in the trading image."""
    hide = "".join(f"sys.modules[{name!r}] = None; " for name in hidden)
    code = f"import runpy, sys; {hide}runpy.run_path({str(CHECK_SCRIPT)!r}, run_name='__main__')"
    env = {
        **os.environ,
        "PYTHONPATH": str(src),
        "TRADING_SYSTEM_CONFIG_DIR": str(ROOT / "config"),
    }
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False
    )


def _problems(result: subprocess.CompletedProcess[str]) -> list[str]:
    """The reported problems, minus freqtrade imports where freqtrade is not installed."""
    lines = [x for x in result.stdout.splitlines() if x.startswith("FAIL: ")]
    return [x for x in lines if "No module named 'freqtrade" not in x]


def _without_research(tmp_path: Path) -> Path:
    """A copy of the package as the trading Dockerfile installs it."""
    shutil.copytree(
        SRC,
        tmp_path / "trading_system",
        ignore=shutil.ignore_patterns("research", "__pycache__"),
    )
    # the research config package is data under config/, not this code package
    assert not (tmp_path / "trading_system" / "research").exists()
    return tmp_path


def test_every_module_imports_without_the_research_package(tmp_path: Path) -> None:
    result = _run_check(_without_research(tmp_path))
    assert _problems(result) == [], result.stdout + result.stderr
    assert "Traceback" not in result.stderr


def test_image_check_reports_a_module_that_needs_research(tmp_path: Path) -> None:
    src = _without_research(tmp_path)
    (src / "trading_system" / "ops" / "leak.py").write_text("import trading_system.research\n")
    result = _run_check(src)
    assert result.returncode == 1
    assert any("trading_system.ops.leak" in p for p in _problems(result))


def test_image_check_rejects_the_research_package_and_llm_sdk(tmp_path: Path) -> None:
    src = _without_research(tmp_path)
    (src / "trading_system" / "research").mkdir()
    (src / "trading_system" / "research" / "__init__.py").write_text("")
    dist = src / "langchain_core-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: langchain-core\nVersion: 1.0\n")
    result = _run_check(src)
    assert result.returncode == 1
    problems = "\n".join(_problems(result))
    assert "trading_system.research is importable" in problems
    assert "trading_system.research was imported" in problems
    assert "langchain-core" in problems


def test_image_check_flags_training_library(tmp_path: Path) -> None:
    src = _without_research(tmp_path)
    (src / "catboost").mkdir()
    (src / "catboost" / "__init__.py").write_text("")
    result = _run_check(src)
    assert result.returncode == 1
    assert "FAIL: training library importable: catboost" in result.stdout.splitlines()
    assert not any("lightgbm" in p for p in _problems(result))  # hidden, as in the image


# --- models (Phase 12): read-only loading on the trading path, training only in research ---

TRAINING_LIBRARIES = {"lightgbm", "sklearn"}
MODELS_MAY_IMPORT = (
    "numpy",
    "pydantic",
    "trading_system.domain",
    "trading_system.models",
    "trading_system.persistence",
)


def test_models_package_imports_no_training_or_research() -> None:
    """Stdlib, numpy, pydantic and our domain and ledger only: an allow list, so no training
    library, research code or LLM SDK can come in."""
    files = list((SRC / "models").rglob("*.py"))
    assert files
    offenders = []
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"{path}: relative import"
                names = [node.module or ""]
            else:
                continue
            offenders += [
                f"{path}:{n}"
                for n in names
                if n.split(".")[0] not in sys.stdlib_module_names
                and not any(n == ok or n.startswith(f"{ok}.") for ok in MODELS_MAY_IMPORT)
            ]
    assert offenders == []


def test_training_libraries_only_in_research_ml() -> None:
    ml = SRC / "research" / "ml"
    offenders = [
        f"{path}:{n}"
        for path in SRC.rglob("*.py")
        if ml not in path.parents
        for n in _imports(path)
        if n.split(".")[0] in TRAINING_LIBRARIES
    ]
    assert offenders == []


def test_only_research_and_main_import_research_ml() -> None:
    """The training code is reached only from research itself and the CLI wiring."""
    research = SRC / "research"
    offenders = [
        str(path)
        for path in SRC.rglob("*.py")
        if research not in path.parents and path.name != "__main__.py"
        for n in _absolute_imports(path.read_text(), _package_of(path))
        if n == "trading_system.research.ml" or n.startswith("trading_system.research.ml.")
    ]
    assert offenders == []


def test_lightgbm_never_parses_a_model_or_computes_shap() -> None:
    """LightGBM is only trained and dumped (``dump_model``): no LightGBM model file or string
    is ever parsed and no feature contribution (SHAP) is computed, the code paths of
    CVE-2026-92786 (no fixed release yet). Artefacts are our own JSON, evaluated by
    ``trading_system.models``."""
    risky = re.compile(r"\b(model_file|model_str|pred_contrib|model_from_string|load_model)\b")
    offenders = [
        f"{path}:{match}" for path in SRC.rglob("*.py") for match in risky.findall(path.read_text())
    ]
    assert offenders == []

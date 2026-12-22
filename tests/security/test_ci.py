"""CI must build and smoke-test the real Docker image on both architectures, and test
the Python version the runtime image actually uses."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
# Python inside freqtradeorg/freqtrade:2026.11 (PYTHON_VERSION=3.14.10, amd64 and arm64),
# verified from the image config on 2026-12-11. Update together with the Dockerfile tag.
RUNTIME_PYTHON = "3.14"


def _ci() -> dict[str, dict[str, dict[str, object]]]:
    data = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert isinstance(data, dict)
    return data


def test_python_matrix_covers_minimum_and_runtime() -> None:
    matrix = _ci()["jobs"]["test"]["strategy"]["matrix"]  # type: ignore[index]
    versions = matrix["python-version"]  # type: ignore[index]
    assert "3.12" in versions  # requires-python floor
    assert RUNTIME_PYTHON in versions


def test_python_version_file_matches_runtime() -> None:
    assert (ROOT / ".python-version").read_text().strip() == RUNTIME_PYTHON


def test_docker_job_builds_both_images_on_both_architectures() -> None:
    job = _ci()["jobs"]["docker"]
    matrix = job["strategy"]["matrix"]  # type: ignore[index]
    assert set(matrix["platform"]) == {"linux/amd64", "linux/arm64"}  # type: ignore[index]
    assert set(matrix["image"]) == {"trading", "research"}  # type: ignore[index]
    assert "exclude" not in matrix  # type: ignore[operator]
    steps = job["steps"]
    steps_text = yaml.safe_dump(steps)
    assert "docker/setup-qemu-action" in steps_text
    build = next(s for s in steps if "build-push-action" in str(s.get("uses", "")))  # type: ignore[union-attr]
    assert build["with"]["file"] == (
        "${{ matrix.image == 'research' && 'Dockerfile.research' || 'Dockerfile' }}"
    )
    smokes = {str(s["run"]).split()[0]: s.get("if") for s in steps if "run" in s}  # type: ignore[union-attr]
    assert smokes == {
        "scripts/docker_smoke.sh": "matrix.image == 'trading'",
        "scripts/docker_smoke_research.sh": "matrix.image == 'research'",
    }


@pytest.mark.parametrize("name", ["test", "contract", "postgres"])
def test_ci_installs_research_extra(name: str) -> None:
    runs = [str(s.get("run", "")) for s in _ci()["jobs"][name]["steps"]]  # type: ignore[union-attr]
    syncs = [r for r in runs if r.startswith("uv sync")]
    assert syncs and all("--locked" in r and "--extra research" in r for r in syncs)


def test_smoke_script_checks_runtime_python() -> None:
    text = (ROOT / "scripts" / "docker_smoke.sh").read_text()
    assert f'"Python {RUNTIME_PYTHON}."*' in text


def test_contract_job_runs_against_pinned_freqtrade() -> None:
    job = _ci()["jobs"]["contract"]
    text = yaml.safe_dump(job)
    assert RUNTIME_PYTHON in text
    assert "--group freqtrade" in text
    assert "-m contract" in text


def test_unit_job_does_not_silently_skip_contract_tests() -> None:
    # contract tests skip without freqtrade; the contract job must fail if they are skipped
    text = yaml.safe_dump(_ci()["jobs"]["contract"])
    assert "--strict-markers" in text or "-p no:cacheprovider" in text or "skipped" in text


def test_smoke_script_checks_strategy_and_dry_run() -> None:
    text = (ROOT / "scripts" / "docker_smoke.sh").read_text()
    assert "list-strategies" in text
    assert '"dry_run": true' in text


def test_postgres_job_runs_ledger_tests_on_postgres() -> None:
    job = _ci()["jobs"]["postgres"]
    text = yaml.safe_dump(job)
    assert job["services"]["postgres"]["image"] == "postgres:17"
    assert "TEST_DATABASE_URL" in text
    assert "-m postgres" in text
    assert "skipped" in text  # fails if the PostgreSQL tests were skipped


@pytest.mark.parametrize("name", ["contract", "postgres"])
def test_piped_pytest_failures_are_not_masked(name: str) -> None:
    # GitHub's default `bash -e` has no pipefail, so `pytest | tee` would hide failures.
    text = yaml.safe_dump(_ci()["jobs"][name])
    assert "set -o pipefail" in text


def test_risk_package_needs_full_branch_coverage() -> None:
    """RISK_MANAGEMENT_SPECIFICATION.md: every branch of the risk engine is tested."""
    runs = [str(s.get("run", "")) for s in _ci()["jobs"]["test"]["steps"]]  # type: ignore[union-attr]
    gate = [r for r in runs if "--cov=trading_system.risk" in r]
    assert gate, "no coverage step for trading_system.risk"
    assert "--cov-branch" in gate[0]
    assert "--cov-fail-under=100" in gate[0]
    assert "tests/unit" in gate[0] and "tests/integration" in gate[0]


def test_research_modules_need_95_percent_branch_coverage() -> None:
    steps = _ci()["jobs"]["test"]["steps"]
    runs = [str(s.get("run", "")) for s in steps if "--cov-fail-under=95" in str(s.get("run", ""))]  # type: ignore[union-attr]
    assert runs, "no 95% coverage step for the Phase 5 research modules"
    for module in (
        "trading_system.features",
        "trading_system.intelligence",
        "trading_system.strategies",
        "trading_system.portfolio",
        "trading_system.integrations.freqtrade.pipeline",
        "trading_system.research",
    ):
        assert f"--cov={module}" in runs[0], module
    assert "--cov-branch" in runs[0]


def _script(name: str) -> str:
    path = ROOT / "scripts" / name
    assert path.stat().st_mode & 0o111, f"{name} is not executable"
    return path.read_text()


def test_trading_smoke_proves_no_research_code() -> None:
    text = _script("docker_smoke.sh")
    assert "check_trading_image.py" in text
    assert "import duckdb" not in text
    assert "trading_system.research" not in text
    assert "research data report" not in text
    imports = next(line for line in text.splitlines() if "import psycopg" in line)
    assert "websockets" in imports  # the capture sidecar runs from the trading image


def test_research_smoke_checks_runtime_and_deps() -> None:
    text = _script("docker_smoke_research.sh")
    assert f'"Python {RUNTIME_PYTHON}."*' in text
    assert "freqtrade 2026.11" in text
    assert "pip check" in text
    imports = next(line for line in text.splitlines() if "import duckdb" in line)
    for module in ("duckdb", "websockets", "trading_system.research"):
        assert module in imports, module
    assert "duckdb.__version__" in imports and "websockets.__version__" in imports
    assert "git --version" in text
    assert "research data report --interval 1h --root /tmp/md --out /tmp/r" in text
    assert "research screen bench --help" in text
    # no LLM SDK: the trading image check's own list and function, fed in on stdin
    llm = next(line for line in text.splitlines() if "_llm_problems()" in line)
    assert "sys.exit(1 if p" in llm
    assert '< "$(dirname "$0")/check_trading_image.py"' in text

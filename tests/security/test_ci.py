"""CI must build and smoke-test the real Docker image on both architectures, and test
the Python version the runtime image actually uses."""

from pathlib import Path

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


def test_docker_job_builds_and_smokes_both_architectures() -> None:
    job = _ci()["jobs"]["docker"]
    platforms = job["strategy"]["matrix"]["platform"]  # type: ignore[index]
    assert set(platforms) == {"linux/amd64", "linux/arm64"}
    steps_text = yaml.safe_dump(job["steps"])
    assert "docker/setup-qemu-action" in steps_text
    assert "scripts/docker_smoke.sh" in steps_text
    assert "file: Dockerfile" in steps_text or "docker build" in steps_text


def test_smoke_script_checks_runtime_python() -> None:
    text = (ROOT / "scripts" / "docker_smoke.sh").read_text()
    assert f'"Python {RUNTIME_PYTHON}."*' in text

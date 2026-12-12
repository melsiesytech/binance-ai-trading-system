"""`evidence` command group: calibrate, sign, trials, import-legacy."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from trading_system.__main__ import main
from trading_system.evidence.gate import load_gate
from trading_system.integrations.freqtrade import launch

ROOT = Path(__file__).resolve().parents[2]
H = "a" * 64


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the repo's gate and risk config, so the CLI never writes the real files."""
    cfg = tmp_path / "config"
    (cfg / "intelligence").mkdir(parents=True)
    (cfg / "risk").mkdir()
    shutil.copy(ROOT / "config/intelligence/gate.yaml", cfg / "intelligence/gate.yaml")
    shutil.copy(ROOT / "config/risk/provisional.yaml", cfg / "risk/provisional.yaml")
    monkeypatch.setattr(launch, "CONFIG_DIR", cfg)
    return cfg


def _cheap(gate: Path, *, runs: int, max_null: int, min_power: int) -> None:
    """Fewer bootstrap samples and run targets (tests only); comments stay."""
    text = gate.read_text().replace("samples: 10000", "samples: 200")
    text = text.replace("  runs: 100", f"  runs: {runs}")
    text = text.replace("max_null_passes: 5", f"max_null_passes: {max_null}")
    text = text.replace("min_power_passes: 80", f"min_power_passes: {min_power}")
    gate.write_text(text)


def _only(directory: Path, suffix: str) -> Path:
    files = sorted(directory.glob(f"*{suffix}"))
    assert len(files) == 1, files
    return files[0]


def test_cli_calibrate_writes_report(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gate = config_dir / "intelligence/gate.yaml"
    _cheap(gate, runs=2, max_null=5, min_power=2)  # 2 of 2 planted-edge passes: unreachable
    before = gate.read_text()
    out = tmp_path / "cal"
    assert main(["evidence", "calibrate", "--out", str(out), "--seed", "3"]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["passed"] is False and "power" in " ".join(printed["failed"])
    report = json.loads(_only(out, ".json").read_text())
    assert report["runs"] == 2 and report["seed"] == 3 and report["passed"] is False
    assert report["thresholds_sha256"] == load_gate(gate).thresholds_sha256()
    for key in ("null_single_pass", "null_best_of_50_pass", "power_pass", "targets", "date"):
        assert key in report
    md = _only(out, ".md").read_text()
    assert "FAIL" in md and report["thresholds_sha256"] in md
    assert gate.read_text() == before  # calibration_sha256 left null on fail


def test_cli_calibrate_pass_then_sign(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gate = config_dir / "intelligence/gate.yaml"
    _cheap(gate, runs=2, max_null=2, min_power=0)  # always passes: exercises the write path
    out = tmp_path / "cal"
    assert main(["evidence", "calibrate", "--out", str(out)]) == 0
    capsys.readouterr()
    cfg = load_gate(gate)
    assert cfg.calibrated and cfg.approved_sha256 is None
    assert "# Evidence gate thresholds" in gate.read_text()  # comments kept
    result = _only(out, ".json")
    assert main(["evidence", "sign", "--result", str(result)]) == 0
    captured = capsys.readouterr()
    assert "autonomous promotion" in captured.err
    assert json.loads(captured.out) == {"approved_sha256": cfg.thresholds_sha256()}
    assert load_gate(gate).owner_approved


def test_cli_sign_refused_without_calibration(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gate = config_dir / "intelligence/gate.yaml"
    result = tmp_path / "result.json"
    sha = load_gate(gate).thresholds_sha256()
    result.write_text(json.dumps({"passed": True, "thresholds_sha256": sha}))
    assert main(["evidence", "sign", "--result", str(result)]) == 1
    assert "calibration_sha256" in json.loads(capsys.readouterr().out)["refused"]
    assert load_gate(gate).approved_sha256 is None


def _report(d: Path, key: str, ver: str, day: str) -> None:
    body = {
        "strategy": key,
        "version": ver,
        "config_hash": H,
        "code_hash": "b" * 64,
        "in_sample": "20240101-20251231",
        "base": {"trades": 42, "expectancy_r": 0.1},
    }
    (d / f"{key}-{ver}-{day}.json").write_text(json.dumps(body))


def test_cli_import_legacy_and_trials(
    ledger_url: str,
    config_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    _report(reports, "alpha", "1.0.0", "20261201")
    _report(reports, "beta", "2.0.0", "20261202")
    entry = {"strategy": "alpha", "version": "1.0.0", "config_hash": H, "at": "2026-12-01T09:00Z"}
    (reports / "holdout-log.jsonl").write_text(json.dumps(entry) + "\n")
    monkeypatch.setenv("DATABASE_URL", ledger_url)
    monkeypatch.chdir(tmp_path)
    assert main(["evidence", "import-legacy", "--reports", str(reports)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "trials_added": 2,
        "holdout_accesses_added": 1,
    }
    assert main(["evidence", "import-legacy", "--reports", str(reports)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "trials_added": 0,
        "holdout_accesses_added": 0,
    }
    assert main(["evidence", "trials"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert sorted(r["strategy_key"] for r in rows) == ["alpha", "beta"]
    assert main(["evidence", "trials", "--family", "beta"]) == 0
    assert [r["strategy_key"] for r in json.loads(capsys.readouterr().out)] == ["beta"]


def test_cli_trials_without_database(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    assert main(["evidence", "trials"]) == 1
    assert "configuration" in json.loads(capsys.readouterr().out)["error"]

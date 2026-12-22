"""`governance status`: it reads and reports; it changes nothing."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from trading_system.__main__ import main
from trading_system.domain.events import SystemEvent
from trading_system.governance import rules as gr
from trading_system.integrations.freqtrade import launch
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.risk import controls

ROOT = Path(__file__).resolve().parents[2]
FILES = ("intelligence/governance.yaml", "intelligence/gate.yaml", "risk/provisional.yaml")


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg = tmp_path / "config"
    (cfg / "intelligence").mkdir(parents=True)
    (cfg / "risk").mkdir()
    for name in FILES:
        shutil.copy(ROOT / "config" / name, cfg / name)
    monkeypatch.setattr(launch, "CONFIG_DIR", cfg)
    return cfg


@pytest.fixture
def url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.chdir(tmp_path)  # no .env
    return url


def test_governance_status_reports_frozen(
    config_dir: Path, url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {name: (config_dir / name).read_text() for name in FILES}
    assert main(["governance", "status"]) == 0
    out = json.loads(capsys.readouterr().out)
    keys = {"rules_sha256", "signed", "snapshot_unusable", "frozen", "kill_switch", "gate_signed"}
    assert set(out) == keys
    assert out["snapshot_unusable"] is False
    assert len(out["rules_sha256"]) == 64
    assert (out["signed"], out["kill_switch"], out["gate_signed"]) == (False, False, False)
    assert len(out["frozen"]) == 3
    assert {name: (config_dir / name).read_text() for name in FILES} == before

    engine = make_engine(url)
    controls.set_emergency_stop(Ledger(engine), True, "test", datetime.now(UTC))
    engine.dispose()
    assert main(["governance", "status"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kill_switch"] is True and out["frozen"][-1] == "kill switch is on"


def test_governance_status_unusable_rules_is_a_freeze_reason(
    config_dir: Path, url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (config_dir / "intelligence/governance.yaml").unlink()
    assert main(["governance", "status"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rules_sha256"] is None
    assert out["frozen"][0].startswith("governance rules unusable: ")


def test_governance_status_shows_unusable_snapshot(
    config_dir: Path, url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = make_engine(url)
    Ledger(engine).record(
        SystemEvent(recorded_at=datetime.now(UTC), kind=gr.SIGNED, payload={"rules": {}})
    )
    engine.dispose()
    assert main(["governance", "status"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["snapshot_unusable"] is True and out["signed"] is False
    assert gr.UNUSABLE_SNAPSHOT in out["frozen"]


@pytest.mark.parametrize("name", ["intelligence/gate.yaml", "risk/provisional.yaml"])
def test_governance_status_configuration_error(
    config_dir: Path, url: str, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (config_dir / name).unlink()
    assert main(["governance", "status"]) == 1
    assert "error" in json.loads(capsys.readouterr().out)


def test_governance_status_unreadable_ledger(
    config_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'empty.db'}")  # no schema
    monkeypatch.chdir(tmp_path)
    assert main(["governance", "status"]) == 1
    assert "error" in json.loads(capsys.readouterr().out)


def test_replay_cli_writes_reports(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "reports"
    code = main(["governance", "replay", "--out", str(out_dir)])
    out = json.loads(capsys.readouterr().out)
    # whether the shipped rules meet their targets is the unit tests' question
    assert code == (0 if out["passed"] else 1)
    assert (out["runs"], out["seed"], out["trades_per_run"]) == (100, 0, 312)
    stem = f"replay-{out['rules_sha256'][:8]}"
    assert json.loads((out_dir / f"{stem}.json").read_text()) == out
    assert (out_dir / f"{stem}.md").is_file()


def test_replay_cli_exits_zero_on_pass(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = config_dir / "intelligence/governance.yaml"  # the tmp copy: an easy target
    text = path.read_text()
    assert "min_detections: 80" in text and "max_false_suspensions: 10" in text
    text = text.replace("min_detections: 80", "min_detections: 1")
    path.write_text(text.replace("max_false_suspensions: 10", "max_false_suspensions: 100"))
    assert main(["governance", "replay", "--out", str(tmp_path / "r")]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_replay_cli_reduced_runs_and_failure(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 5 runs can never reach the 80 detections of the shipped targets
    args = ["governance", "replay", "--out", str(tmp_path / "r"), "--runs", "5", "--seed", "2"]
    assert main(args) == 1
    out = json.loads(capsys.readouterr().out)
    assert (out["runs"], out["seed"], out["passed"]) == (5, 2, False)


def test_replay_cli_unusable_rules(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (config_dir / "intelligence/governance.yaml").write_text("screen: {}\n")
    assert main(["governance", "replay", "--out", str(tmp_path / "r")]) == 1
    assert "error" in json.loads(capsys.readouterr().out)
    assert not (tmp_path / "r").exists()


def test_replay_cli_unwritable_out(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "file"
    out.write_text("not a directory")
    assert main(["governance", "replay", "--out", str(out), "--runs", "1"]) == 1
    assert "FileExistsError" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("seed", ["x", "1.5", "-1"])
def test_replay_cli_bad_seed(seed: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["governance", "replay", "--out", "unused", f"--seed={seed}"])
    assert f"expected a non-negative integer, got '{seed}'" in capsys.readouterr().err

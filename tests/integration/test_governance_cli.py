"""`governance` commands: `status`, `replay` and `rulebook` change no status; `kill-switch`,
`demote` and `release` are the owner's risk commands (as is `strategy suspend|retire`)."""

from __future__ import annotations

import json
import re
import shutil
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from test_promotion_flow import seed
from unsigned import strip_signatures

from trading_system.__main__ import main
from trading_system.domain.enums import StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.governance import StrategyTransition
from trading_system.domain.intelligence import StrategyDefinition, transition
from trading_system.governance import rulebook as rb
from trading_system.governance import rules as gr
from trading_system.governance import signing
from trading_system.governance.replay import AveragedReplay, averaged_replay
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
    strip_signatures(cfg)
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


def test_adoption_cli_writes_reports(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "reports"
    args = ["governance", "adoption-calibration", "--out", str(out_dir)]
    code = main(args)
    out = json.loads(capsys.readouterr().out)
    # the shipped values pass (tests/unit/governance/test_adoption.py)
    assert (code, out["passed"], out["runs"], out["seed"]) == (0, True, 100, 0)
    stem = f"adoption-{out['rules_sha256'][:8]}"
    assert json.loads((out_dir / f"{stem}.json").read_text()) == out
    assert "- Result: PASS" in (out_dir / f"{stem}.md").read_text()

    path = config_dir / "intelligence/governance.yaml"  # the tmp copy: an impossible target
    text = path.read_text()
    assert "min_power_adoptions: 80" in text
    path.write_text(text.replace("min_power_adoptions: 80", "min_power_adoptions: 101"))
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["passed"] is False


def test_adoption_cli_unusable_rules(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = config_dir / "intelligence/governance.yaml"
    path.write_text(path.read_text().split("\nmodels:")[0])  # no models section
    args = ["governance", "adoption-calibration", "--out", str(tmp_path / "r")]
    assert main(args) == 1
    assert "models section" in json.loads(capsys.readouterr().out)["error"]
    assert not (tmp_path / "r").exists()


def test_replay_cli_writes_reports(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "reports"
    code = main(["governance", "replay", "--out", str(out_dir)])
    out = json.loads(capsys.readouterr().out)
    # whether the shipped rules meet their targets is the unit tests' question
    assert code == (0 if out["passed"] else 1)
    # without --seed: the averaged replay the rules are judged on (D-82)
    assert (out["replays"], out["first_seed"], out["runs"]) == (100, 0, 100)
    assert out["trades_per_run"] == 312 and len(out["per_seed"]) == 100
    stem = f"replay-{out['rules_sha256'][:8]}"
    assert json.loads((out_dir / f"{stem}.json").read_text()) == out
    assert (out_dir / f"{stem}.md").is_file()


def test_replay_cli_one_seed(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--seed`` runs one replay of that seed, for diagnosis."""
    out_dir = tmp_path / "reports"
    code = main(["governance", "replay", "--out", str(out_dir), "--seed", "0"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and (out["runs"], out["seed"]) == (100, 0)
    assert (out["detections"], out["false_suspensions"]) == (82, 10)
    stem = f"replay-{out['rules_sha256'][:8]}-seed0"
    assert json.loads((out_dir / f"{stem}.json").read_text()) == out


def test_replay_cli_exits_zero_on_pass(
    config_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = config_dir / "intelligence/governance.yaml"  # the tmp copy: an impossible target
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


@pytest.fixture
def cached_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real replay, run once per rule set for this module."""

    def once(rules: gr.GovernanceRules) -> AveragedReplay:
        return _replayed(rules.model_dump_json())

    monkeypatch.setattr(rb, "averaged_replay", once)


@cache
def _replayed(rules: str) -> AveragedReplay:
    return averaged_replay(gr.GovernanceRules.model_validate_json(rules))


def test_committed_rulebook_current(
    cached_replay: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The rulebook the owner signed, with the calibration result it names (the reports folder
    is not in the repo, so the signed-off result is kept in docs/evidence)."""
    monkeypatch.chdir(ROOT)
    text = (ROOT / "docs/GOVERNANCE_RULEBOOK.md").read_text()
    named = re.search(r"^calibration_file: (calibration-\S+\.json)$", text, re.M)
    assert named is not None
    calibration = f"docs/evidence/{named[1]}"
    assert main(["governance", "rulebook", "--check", "--calibration", calibration]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["current"] is True and out["evidence_complete"] is True
    assert out["evidence"] == {
        "gate_calibration": "passing",
        "governance_replay": "passing",  # D-82: mean 81.46 / 9.42 over 100 replays
        "model_adoption_calibration": "passing",
    }


def test_rulebook_cli_writes_and_checks(
    config_dir: Path, cached_replay: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "docs" / "RULEBOOK.md"
    args = ["governance", "rulebook", "--out", str(out)]
    assert main([*args, "--check"]) == 1  # no file yet
    assert json.loads(capsys.readouterr().out)["current"] is False
    assert not out.exists()

    assert main(args) == 0  # incomplete evidence is shown, not an error
    printed = json.loads(capsys.readouterr().out)
    assert set(printed) == {"out", "rules_sha256", "evidence_complete", "evidence"}
    assert printed["out"] == str(out) and printed["evidence_complete"] is False
    text = out.read_text(encoding="utf-8")
    assert f"rules_sha256: {printed['rules_sha256']}" in text
    assert "gate thresholds as they stand at signing (`gate_thresholds_sha256`" in text
    assert "`suspend.parity` uses the current gate.yaml parity values" in text
    assert main([*args, "--check"]) == 0
    capsys.readouterr()
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert main([*args, "--check", "--calibration", str(bad)]) == 1


def test_rules_edit_makes_rulebook_stale(
    config_dir: Path, cached_replay: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "RULEBOOK.md"
    args = ["governance", "rulebook", "--out", str(out)]
    assert main(args) == 0
    before = out.read_text(encoding="utf-8")
    path = config_dir / "intelligence/governance.yaml"
    path.write_text(path.read_text().replace("min_trades: 30", "min_trades: 31"))
    assert main([*args, "--check"]) == 1
    assert out.read_text(encoding="utf-8") == before  # --check writes nothing


@pytest.mark.parametrize(
    "name", ["intelligence/governance.yaml", "intelligence/gate.yaml", "risk/provisional.yaml"]
)
def test_rulebook_cli_unusable_config(
    config_dir: Path, tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (config_dir / name).unlink()
    out = tmp_path / "RULEBOOK.md"
    assert main(["governance", "rulebook", "--out", str(out)]) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error.startswith("rulebook config unreadable: FileNotFoundError: ")
    assert not out.exists()


def test_rulebook_cli_build_error(
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def broken(rules: gr.GovernanceRules) -> AveragedReplay:
        raise RuntimeError("boom")

    monkeypatch.setattr(rb, "averaged_replay", broken)
    out = tmp_path / "RULEBOOK.md"
    assert main(["governance", "rulebook", "--out", str(out)]) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error == "rulebook could not be built: RuntimeError: boom"
    assert not out.exists()


def test_rulebook_cli_unwritable_out(
    config_dir: Path, cached_replay: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "file").write_text("not a directory")
    assert main(["governance", "rulebook", "--out", str(tmp_path / "file" / "r.md")]) == 1
    assert "error" in json.loads(capsys.readouterr().out)


WARNING = (
    "WARNING (owner only): signing authorises autonomous promotion, suspension and "
    "retirement of strategies under these rules. It never authorises live trading."
)


def test_sign_cli_warns_on_stderr(
    config_dir: Path,
    url: str,
    cached_replay: None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = (config_dir / "intelligence/governance.yaml").read_bytes()
    book = tmp_path / "RULEBOOK.md"
    assert main(["governance", "rulebook", "--out", str(book)]) == 0
    capsys.readouterr()
    assert main(["governance", "sign", "--rulebook", str(book)]) == 1
    out = capsys.readouterr()
    assert out.err.startswith(WARNING + "\n")
    assert set(json.loads(out.out)) == {"refused"}
    assert (config_dir / "intelligence/governance.yaml").read_bytes() == before


def test_sign_cli_prints_the_hash(
    config_dir: Path,
    url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[tuple[Path, Path, Path | None]] = []

    def signed(
        config: Path, book: Path, calibration: Path | None, ledger: Ledger, now: datetime
    ) -> str:
        seen.append((config, book, calibration))
        return "a" * 64

    monkeypatch.setattr(signing, "sign_rules", signed)
    args = ["governance", "sign", "--rulebook", "book.md", "--calibration", "cal.json"]
    assert main(args) == 0
    out = capsys.readouterr()
    assert json.loads(out.out) == {"approved_sha256": "a" * 64}
    assert WARNING in out.err
    assert seen == [(config_dir, Path("book.md"), Path("cal.json"))]


def test_sign_cli_needs_a_rulebook(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["governance", "sign"])
    assert "--rulebook" in capsys.readouterr().err


# --- owner commands ------------------------------------------------------------------------

RETIRE_WARNING = "RETIRED is permanent for this spec: it can never be promoted again."


def _paper(url: str) -> None:
    engine = make_engine(url)
    ledger = Ledger(engine)
    row = seed(ledger)
    at = row.recorded_at + timedelta(seconds=1)
    ledger.record(transition(row, StrategyStatus.PAPER, at))
    engine.dispose()


def _run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, dict[str, Any], str]:
    code = main(list(args))
    out = capsys.readouterr()
    return code, json.loads(out.out), out.err


def test_kill_switch_cli_sets_the_emergency_stop(
    url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    for state, kind in (("on", controls.STOP_SET), ("off", controls.STOP_CLEARED)):
        code, out, _ = _run(capsys, "governance", "kill-switch", state, "--reason", "x")
        assert code == 0 and set(out) == {"event", "at"} and out["event"] == kind
        engine = make_engine(url)
        assert controls.emergency_stop_active(Ledger(engine)) is (state == "on")
        engine.dispose()
    code, out, _ = _run(capsys, "governance", "kill-switch", "on", "--reason", " ")
    assert code == 1 and "error" in out
    # `risk emergency-stop` sets the same state
    assert _run(capsys, "risk", "emergency-stop", "on", "--reason", "x")[0] == 0
    engine = make_engine(url)
    assert controls.emergency_stop_active(Ledger(engine))
    engine.dispose()


def test_demote_and_release_cli(
    config_dir: Path, url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _paper(url)
    args = ("governance", "demote", "trend-pullback", "--reason", "x", "--to")
    code, out, err = _run(capsys, *args, "SUSPENDED")
    assert (code, out["status"], err) == (0, "SUSPENDED", "")
    code, out, _ = _run(capsys, *args, "SUSPENDED")  # again: recorded as forced, no new row
    assert (code, out["status"]) == (0, "SUSPENDED")
    release = ("governance", "release", "trend-pullback", "--reason", "x")
    code, out, _ = _run(capsys, *release)
    assert (code, out["event"]) == (0, "governance.released")
    code, out, _ = _run(capsys, *release)
    assert code == 1 and "owner-forced" in out["refused"][0]
    code, out, err = _run(capsys, *args, "RETIRED")
    assert (code, out["status"]) == (0, "RETIRED")
    assert err == RETIRE_WARNING + "\n"
    code, out, _ = _run(capsys, *args, "RETIRED")
    assert code == 1 and out["refused"]


def test_demote_cli_bad_target(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["governance", "demote", "trend-pullback", "--to", "PAPER", "--reason", "x"])


@pytest.mark.parametrize(
    "args",
    [
        ("kill-switch", "on"),
        ("demote", "trend-pullback", "--to", "RETIRED"),
        ("release", "trend-pullback"),
    ],
)
def test_owner_commands_unreadable_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: tuple[str, ...],
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'empty.db'}")  # no schema
    monkeypatch.chdir(tmp_path)
    code, out, _ = _run(capsys, "governance", *args, "--reason", "x")
    assert code == 1 and "error" in out


def test_strategy_suspend_alias_writes_owner_transition(
    config_dir: Path, url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _paper(url)
    code, out, _ = _run(capsys, "strategy", "suspend", "trend-pullback", "--reason", "x")
    assert (code, out["status"]) == (0, "SUSPENDED")
    engine = make_engine(url)
    ledger = Ledger(engine)
    change = ledger.latest(StrategyTransition, strategy_key="trend-pullback")
    row = ledger.latest(StrategyDefinition, strategy_key="trend-pullback")
    engine.dispose()
    assert change is not None and row is not None
    assert (change.trigger, change.rule, change.definition_id) == (
        "owner",
        "owner.suspended",
        row.id,
    )


@pytest.mark.parametrize("command", ["suspend", "retire"])
def test_strategy_suspend_retire_errors_are_json(
    config_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    """Final review F7: like `governance demote`, an error prints JSON with the type name only
    (never the database URL)."""
    url = f"sqlite:///{tmp_path / 'empty.db'}"  # no schema
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.chdir(tmp_path)
    code, out, _ = _run(capsys, "strategy", command, "trend-pullback", "--reason", "x")
    assert code == 1 and out == {"error": "not written: OperationalError"}
    assert str(tmp_path) not in json.dumps(out)


def test_demote_cli_shows_a_force_on_an_already_suspended_strategy(
    config_dir: Path, url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Final review F10: forcing a strategy the rules already suspended writes no new row; the
    CLI says the owner's hold was recorded."""
    _paper(url)
    engine = make_engine(url)
    ledger = Ledger(engine)
    row = ledger.latest(StrategyDefinition, strategy_key="trend-pullback")
    assert row is not None
    ledger.record(transition(row, StrategyStatus.SUSPENDED, row.recorded_at + timedelta(seconds=1)))
    engine.dispose()
    args = ("governance", "demote", "trend-pullback", "--reason", "x", "--to", "SUSPENDED")
    code, out, _ = _run(capsys, *args)
    assert (code, out["status"], out["held"]) == (0, "SUSPENDED", "governance.forced")
    code, out, _ = _run(capsys, "strategy", "suspend", "trend-pullback", "--reason", "x")
    assert (code, out["held"]) == (0, "governance.forced")


def test_governance_models_cli(
    config_dir: Path, url: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`governance models` lists every model and changes nothing; `model-retire` is the
    owner's: it retires any model that is not RETIRED yet, signed or not."""
    from models.modelkit import anchor, ladder

    engine = make_engine(url)
    ledger = Ledger(engine)
    anchor(ledger)
    built = ladder(ledger, tmp_path / "models")
    engine.dispose()
    code = main(["governance", "models"])
    rows = json.loads(capsys.readouterr().out)
    assert code == 0 and [r["name"] for r in rows] == [
        "linear-filter-trend-pullback",
        "gbt-filter-trend-pullback",
    ]
    first = rows[0]
    assert set(first) == {
        "name",
        "version",
        "rung",
        "strategy",
        "spec8",
        "status",
        "adopted",
        "raised_folds",
    }
    assert first["version"] == "1.0.0" and first["rung"] == "linear"
    assert first["strategy"] == "trend-pullback" and first["spec8"] == built.adoption.spec_hash[:8]
    assert (first["status"], first["adopted"], first["raised_folds"]) == ("RESEARCH", True, 4)
    assert (rows[1]["adopted"], rows[1]["raised_folds"]) == (False, 0)

    args = ("governance", "model-retire", "--name", "linear-filter-trend-pullback")
    code, out, _ = _run(capsys, *args, "--version", "1.0.0", "--reason", "not wanted")
    assert (code, out) == (0, {"retired": "linear-filter-trend-pullback@1.0.0"})
    code, out, _ = _run(capsys, *args, "--version", "1.0.0", "--reason", "again")
    assert code == 1 and out["refused"]
    code, out, _ = _run(capsys, *args, "--version", "2.0.0", "--reason", "x")
    assert code == 1 and "unknown model" in out["refused"][0]
    code = main(["governance", "models"])
    rows = json.loads(capsys.readouterr().out)
    assert [r["status"] for r in rows] == ["RETIRED", "RESEARCH"]
    engine = make_engine(url)
    events = Ledger(engine).recorded_since(SystemEvent, datetime(1970, 1, 1, tzinfo=UTC))
    engine.dispose()
    assert [e.kind for e in events if e.kind.startswith("model.")] == ["model.retired"]


def test_governance_models_cli_unreadable_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'empty.db'}")  # no schema
    monkeypatch.chdir(tmp_path)
    assert main(["governance", "models"]) == 1
    assert "error" in json.loads(capsys.readouterr().out)
    code, out, _ = _run(
        capsys, "governance", "model-retire", "--name", "x", "--version", "1.0.0", "--reason", "x"
    )
    assert code == 1 and "error" in out

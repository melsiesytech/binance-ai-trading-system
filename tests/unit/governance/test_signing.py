"""The owner's signature: only a current rulebook with passing evidence can be signed.

Every test signs a copy of the config in tmp_path, never the repository's files."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path

import pytest
import yaml

from trading_system.config.risk import load_risk_config
from trading_system.domain.events import SystemEvent
from trading_system.evidence import calibration as cal
from trading_system.evidence.gate import load_gate
from trading_system.governance import adoption as ad
from trading_system.governance import rulebook as rb
from trading_system.governance import rules as gr
from trading_system.governance.replay import AveragedReplay, averaged_replay
from trading_system.governance.signing import SignRefused, sign_rules
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.strategies import promotion

ROOT = Path(__file__).resolve().parents[3]
FILES = ("intelligence/governance.yaml", "intelligence/gate.yaml", "risk/provisional.yaml")
RISK = load_risk_config(ROOT / "config/risk/provisional.yaml")
T0 = datetime(2026, 12, 22, 12, tzinfo=UTC)
STALE = "rulebook is not current: regenerate it with governance rulebook"
EVIDENCE = "rulebook evidence is incomplete or failing: "
NOT_SIGNED = "governance rules not signed (approved_sha256 does not match the current rules)"


@cache
def _replayed(rules: str) -> AveragedReplay:
    return averaged_replay(gr.GovernanceRules.model_validate_json(rules))


def _real(rules: gr.GovernanceRules) -> AveragedReplay:
    return _replayed(rules.model_dump_json())


def _passing(rules: gr.GovernanceRules) -> AveragedReplay:
    return replace(_real(rules), passed=True, failed=[])


@cache
def _calibrated(rules: str) -> ad.AdoptionCalibration:
    return ad.calibrate_adoption(gr.GovernanceRules.model_validate_json(rules))


def _real_adoption(rules: gr.GovernanceRules) -> ad.AdoptionCalibration:
    return _calibrated(rules.model_dump_json())


def _passing_adoption(rules: gr.GovernanceRules) -> ad.AdoptionCalibration:
    return ad.AdoptionCalibration(rules.rules_sha256(), 100, 0, 0, 100, True, [])


@pytest.fixture(autouse=True)
def cached_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rb, "averaged_replay", _real)
    monkeypatch.setattr(rb, "calibrate_adoption", _real_adoption)


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    cfg = tmp_path / "config"
    (cfg / "intelligence").mkdir(parents=True)
    (cfg / "risk").mkdir()
    for name in FILES:
        shutil.copy(ROOT / "config" / name, cfg / name)
    return cfg


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    yield Ledger(engine)
    engine.dispose()


def _calibrate(config_dir: Path, out: Path) -> Path:
    """Record a passing calibration in the tmp gate.yaml and return its report."""
    path = config_dir / "intelligence/gate.yaml"
    gate = load_gate(path)
    result = cal.CalibrationResult(
        null_single_pass=0,
        null_best_of_50_pass=0,
        null_clustered_pass=0,
        power_pass=90,
        runs=100,
        thresholds_sha256=gate.thresholds_sha256(),
        risk_max_drawdown=str(RISK.max_drawdown),
        risk_per_trade=str(RISK.risk_per_trade),
        calibration_sha256=gate.calibration_key(RISK.max_drawdown, RISK.risk_per_trade),
        passed=True,
    )
    cal.record_calibration(path, result)
    return cal.write_reports(load_gate(path), result, 0, out, T0)[0]


def _book(config_dir: Path, calibration: Path | None, out: Path) -> Path:
    out.write_bytes(rb.generate(config_dir, calibration)[0].encode())
    return out


@pytest.fixture
def passing(config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A current rulebook with passing evidence, and its calibration report."""
    monkeypatch.setattr(rb, "averaged_replay", _passing)
    monkeypatch.setattr(rb, "calibrate_adoption", _passing_adoption)
    calibration = _calibrate(config_dir, tmp_path / "reports")
    return _book(config_dir, calibration, tmp_path / "RULEBOOK.md"), calibration


def _rules_bytes(config_dir: Path) -> bytes:
    return (config_dir / "intelligence/governance.yaml").read_bytes()


def _refused(config_dir: Path, book: Path, calibration: Path | None, ledger: Ledger) -> list[str]:
    before = _rules_bytes(config_dir)
    with pytest.raises(SignRefused) as info:
        sign_rules(config_dir, book, calibration, ledger, T0)
    assert _rules_bytes(config_dir) == before
    assert ledger.latest_event([gr.SIGNED]) is None
    return info.value.reasons


def test_sign_refused_today(config_dir: Path, ledger: Ledger, tmp_path: Path) -> None:
    book = _book(config_dir, None, tmp_path / "RULEBOOK.md")
    assert _refused(config_dir, book, None, ledger) == [  # the averaged replay passes (D-82)
        EVIDENCE + "gate_calibration: missing",
        EVIDENCE + "model_adoption_calibration: failing",
    ]


def test_sign_refused_when_rulebook_stale(
    config_dir: Path, ledger: Ledger, passing: tuple[Path, Path], tmp_path: Path
) -> None:
    book, calibration = passing
    assert _refused(config_dir, tmp_path / "absent.md", calibration, ledger) == [STALE]
    book.write_bytes(book.read_bytes() + b"\n")
    assert _refused(config_dir, book, calibration, ledger) == [STALE]


def test_sign_lists_every_reason(config_dir: Path, ledger: Ledger, tmp_path: Path) -> None:
    reasons = _refused(config_dir, tmp_path / "absent.md", None, ledger)
    assert reasons[0] == STALE and len(reasons) == 3


def _failing(rules: gr.GovernanceRules) -> AveragedReplay:
    return replace(
        _real(rules),
        mean_detections=79.5,
        passed=False,
        failed=["mean detections 79.50 < 80 over 100 replays"],
    )


def test_sign_refused_when_replay_fails(
    config_dir: Path, ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rb, "averaged_replay", _failing)
    calibration = _calibrate(config_dir, tmp_path / "reports")
    book = _book(config_dir, calibration, tmp_path / "RULEBOOK.md")
    assert _refused(config_dir, book, calibration, ledger) == [
        EVIDENCE + "governance_replay: failing",
        EVIDENCE + "model_adoption_calibration: failing",
    ]


@pytest.mark.parametrize("section", ["regime_cells", "models"])
def test_sign_refused_without_new_section(
    config_dir: Path,
    ledger: Ledger,
    passing: tuple[Path, Path],
    tmp_path: Path,
    section: str,
) -> None:
    _, calibration = passing
    path = config_dir / "intelligence/governance.yaml"
    data = yaml.safe_load(path.read_text())
    del data[section]
    path.write_text(yaml.safe_dump(data))
    book = _book(config_dir, calibration, tmp_path / "RULEBOOK.md")  # current again
    reasons = _refused(config_dir, book, calibration, ledger)
    assert gr.SECTIONS_MISSING in reasons
    if section == "regime_cells":  # no evidence item covers it: the only reason
        assert reasons == [gr.SECTIONS_MISSING]


@pytest.mark.parametrize("name", FILES)
def test_sign_refused_when_config_unusable(
    config_dir: Path, ledger: Ledger, passing: tuple[Path, Path], name: str
) -> None:
    book, calibration = passing
    (config_dir / name).write_text("screen: [")
    with pytest.raises(SignRefused) as info:
        sign_rules(config_dir, book, calibration, ledger, T0)
    assert len(info.value.reasons) == 1 and "unusable" in info.value.reasons[0]
    assert ledger.latest_event([gr.SIGNED]) is None


def test_sign_succeeds_with_passing_evidence(
    config_dir: Path, ledger: Ledger, passing: tuple[Path, Path]
) -> None:
    book, calibration = passing
    path = config_dir / "intelligence/governance.yaml"
    before = path.read_text()
    signed = sign_rules(config_dir, book, calibration, ledger, T0)

    rules = gr.load_rules(path)
    assert signed == rules.rules_sha256() == rules.approved_sha256
    assert path.read_text() == before.replace("approved_sha256: null", f"approved_sha256: {signed}")
    state = gr.rule_state(path, ledger)
    assert state.signed is True and not state.snapshot_unusable
    event = ledger.latest_event([gr.SIGNED])
    assert event is not None and event.recorded_at == T0
    gate = load_gate(config_dir / "intelligence/gate.yaml")
    assert event.payload == gr.signed_payload(rules) | {
        "rulebook_sha256": hashlib.sha256(book.read_bytes()).hexdigest(),
        "calibration_file_sha256": hashlib.sha256(calibration.read_bytes()).hexdigest(),
        "replay_rules_sha256": signed,
        "gate_thresholds_sha256": gate.thresholds_sha256(),
        "adoption_calibration_sha256": _adoption_sha(rules),
    }
    reasons = gr.freeze_reasons(state, gate, RISK.max_drawdown, RISK.risk_per_trade, False)
    assert reasons == [promotion.UNSIGNED]  # only the gate still freezes


def _adoption_sha(rules: gr.GovernanceRules) -> str | None:
    return rb.adoption_evidence(_passing_adoption(rules), rules).sha256


def test_sign_records_adoption_sha(
    config_dir: Path, ledger: Ledger, passing: tuple[Path, Path]
) -> None:
    book, calibration = passing
    sign_rules(config_dir, book, calibration, ledger, T0)
    event = ledger.latest_event([gr.SIGNED])
    assert event is not None
    recorded = event.payload["adoption_calibration_sha256"]
    assert "\n### model_adoption_calibration: passing\n" in book.read_text()
    assert len(recorded) == 64
    assert recorded == _adoption_sha(gr.load_rules(config_dir / "intelligence/governance.yaml"))


def test_sign_again_after_newer_event_still_takes_effect(
    config_dir: Path, ledger: Ledger, passing: tuple[Path, Path]
) -> None:
    """The newest event counts, so a signature is never recorded behind an older one."""
    book, calibration = passing
    later = T0 + timedelta(days=1)
    ledger.record(SystemEvent(recorded_at=later, kind=gr.SIGNED, payload={}))
    sign_rules(config_dir, book, calibration, ledger, T0)
    assert gr.rule_state(config_dir / "intelligence/governance.yaml", ledger).signed


def test_any_edit_after_signing_voids_and_freezes(
    config_dir: Path, ledger: Ledger, passing: tuple[Path, Path]
) -> None:
    book, calibration = passing
    sign_rules(config_dir, book, calibration, ledger, T0)
    path = config_dir / "intelligence/governance.yaml"
    path.write_text(path.read_text().replace("min_trades: 30", "min_trades: 31"))
    state = gr.rule_state(path, ledger)
    assert state.signed is False
    gate = load_gate(config_dir / "intelligence/gate.yaml")
    reasons = gr.freeze_reasons(state, gate, RISK.max_drawdown, RISK.risk_per_trade, False)
    assert NOT_SIGNED in reasons


class _ReadOnlyLedger(Ledger):
    def record(self, item):  # type: ignore[no-untyped-def]
        raise OSError("ledger down")


def test_sign_rolls_back_file_when_ledger_fails(
    config_dir: Path, ledger: Ledger, passing: tuple[Path, Path]
) -> None:
    book, calibration = passing
    broken = _ReadOnlyLedger(ledger._engine)
    reasons = _refused(config_dir, book, calibration, broken)
    assert reasons == ["signature not recorded, governance.yaml restored: OSError"]


def test_sign_reports_a_failed_rollback(
    config_dir: Path,
    ledger: Ledger,
    passing: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    book, calibration = passing

    def fail(self: Path, data: bytes) -> int:
        raise PermissionError("read only")

    monkeypatch.setattr(Path, "write_bytes", fail)
    with pytest.raises(SignRefused) as info:
        sign_rules(config_dir, book, calibration, _ReadOnlyLedger(ledger._engine), T0)
    (reason,) = info.value.reasons
    assert "could not be restored (PermissionError)" in reason
    # the hash line stays, but without an event it signs nothing
    assert not gr.rule_state(config_dir / "intelligence/governance.yaml", ledger).signed

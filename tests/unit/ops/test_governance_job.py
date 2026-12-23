"""Governance job pieces that need no ledger: finding the promotion report and the job's
summary."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from trading_system.evidence.trials import spec_hash
from trading_system.ops import governance as gov
from trading_system.ops.alerts import Alert, Alerter, CheckState

SPEC = spec_hash("trend-pullback", "1.0.0", "a" * 64, "b" * 64)
NOW = datetime(2026, 12, 22, 12, tzinfo=UTC)


def _report(**over: Any) -> dict[str, Any]:
    return {
        "schema": 3,
        "strategy": "trend-pullback",
        "version": "1.0.0",
        "config_hash": "a" * 64,
        "code_hash": "b" * 64,
        "holdout": {"label": "holdout (first use)"},
    } | over


def _write(directory: Path, name: str, content: Any) -> Path:
    path = directory / name
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return path


def test_find_promotion_report_newest_first_use(tmp_path: Path) -> None:
    assert gov.find_promotion_report(tmp_path / "missing", SPEC) is None
    _write(tmp_path, "trend-pullback-1.0.0-20261201.json", _report())
    newest_valid = _write(tmp_path, "trend-pullback-1.0.0-20261210.json", _report())
    _write(tmp_path, "trend-pullback-1.0.0-20261211.json", _report(holdout={"label": "reuse"}))
    _write(tmp_path, "trend-pullback-1.0.0-20261212.json", "{not json")
    _write(tmp_path, "trend-pullback-1.0.0-20261213.json", _report(version="1.1.0"))
    _write(tmp_path, "trend-pullback-1.0.0-20261214.json", _report(schema=2))
    _write(tmp_path, "trend-pullback-1.0.0-20261215.json", [1, 2])
    _write(tmp_path, "trend-pullback-1.0.0-20261216.json", {"schema": 3})
    _write(tmp_path, "trend-pullback-1.0.0-20261217.json", _report(holdout=None))
    (tmp_path / "trend-pullback-1.0.0-20261218.json").mkdir()
    _write(tmp_path, "trend-pullback-1.0.0-20261219.md", _report())
    assert gov.find_promotion_report(tmp_path, SPEC) == newest_valid
    assert gov.find_promotion_report(tmp_path, "0" * 64) is None


def test_job_summary_lists_freeze_reasons_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alert = Alert("critical", "governance.x", "x")
    result = gov.GovernanceRun(
        transitions=[], frozen=["a", "b"], notes=["x: note"], alerts=[alert], failed=False
    )
    seen: list[Any] = []

    def fake(ledger: Any, keys: Any, paths: Any, now: datetime) -> gov.GovernanceRun:
        seen.append((list(keys()), paths, now))  # the registry, read by run_once
        return result

    monkeypatch.setattr(gov, "run_once", fake)
    paths = gov.GovernancePaths(tmp_path, tmp_path)
    job = gov.governance_job(object(), lambda: ["x"], paths)  # type: ignore[arg-type]
    out = job(NOW)
    assert seen == [(["x"], paths, NOW)]
    assert out.ok and list(out.alerts) == [alert]
    assert out.summary == "promotion frozen: a; b; x: note"


def test_job_reports_failed_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = gov.GovernanceRun(transitions=[], frozen=[], notes=[], alerts=[], failed=True)
    monkeypatch.setattr(gov, "run_once", lambda *a: result)
    job = gov.governance_job(object(), lambda: [], gov.GovernancePaths(tmp_path, tmp_path))  # type: ignore[arg-type]
    out = job(NOW)
    assert not out.ok and out.summary == "promotion open; nothing to do"


class _Sink:
    def __init__(self) -> None:
        self.sent: list[Alert] = []

    def send(self, alert: Alert) -> bool:
        self.sent.append(alert)
        return True


def test_persisting_conditions_go_through_the_alerter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = CheckState("critical", "rules unusable")
    result = gov.GovernanceRun(
        transitions=[],
        frozen=["x"],
        notes=[],
        alerts=[],
        conditions={"governance.rules": bad, "governance.check.k": CheckState("ok", "ok")},
    )
    monkeypatch.setattr(gov, "run_once", lambda *a: result)
    paths = gov.GovernancePaths(tmp_path, tmp_path)
    sink = _Sink()
    alerter = Alerter(sink, timedelta(hours=6))
    job = gov.governance_job(object(), lambda: ["k"], paths, observe=alerter.observe)  # type: ignore[arg-type]
    for hours in range(5):  # hourly runs: one alert, no repeat inside the window
        assert list(job(NOW + timedelta(hours=hours)).alerts) == []
    assert [(a.level, a.key) for a in sink.sent] == [("critical", "governance.rules")]
    # without an Alerter (the CLI), a condition that is not ok is an alert of the run
    plain = gov.governance_job(object(), lambda: ["k"], paths)  # type: ignore[arg-type]
    assert [(a.level, a.key) for a in plain(NOW).alerts] == [("critical", "governance.rules")]
    assert gov.condition_alerts(result) == [
        Alert("critical", "governance.rules", "governance.rules: rules unusable")
    ]

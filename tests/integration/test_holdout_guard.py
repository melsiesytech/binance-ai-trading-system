"""Holdout guard: the anchored, quarterly-rolling holdout window, one access per spec hash,
at most ``max_accesses_per_window`` granted accesses per window, every request recorded."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from trading_system.domain.events import SystemEvent
from trading_system.domain.research import HoldoutAccess, ResearchTrial
from trading_system.evidence.gate import GateConfig, load_gate
from trading_system.evidence.holdout import (
    HoldoutRefused,
    HoldoutWindow,
    anchor_end,
    current_window,
    import_holdout_log,
    refusal_reason,
    request_access,
)
from trading_system.evidence.trials import spec_hash
from trading_system.governance.models import _in_sample_end
from trading_system.integrations.freqtrade import validation as v
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger
from trading_system.research.screener.trials import in_sample_end
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[2]
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
NOW = datetime(2026, 12, 12, 15, 30, tzinfo=UTC)
DAY = datetime(2026, 12, 12, tzinfo=UTC)
H = "a" * 64
SPAN = timedelta(days=364)
ROLL = timedelta(days=91)


@pytest.fixture
def ledger(ledger_url: str) -> Iterator[Ledger]:
    eng = make_engine(ledger_url)
    yield Ledger(eng)
    eng.dispose()


@pytest.fixture
def gate() -> GateConfig:
    return load_gate(ROOT / "config" / "intelligence" / "gate.yaml")


def _spec(n: int) -> str:
    return spec_hash(f"s{n}", "1.0.0", H, H)


def _accesses(ledger: Ledger) -> list[HoldoutAccess]:
    return list(reversed(ledger.recorded_since(HoldoutAccess, EPOCH)))


def test_window_uses_gate_span_and_roll(gate: GateConfig) -> None:
    w = current_window(DAY, NOW)
    assert w == HoldoutWindow(start=DAY - SPAN, end=DAY)
    assert gate.holdout.span_days == 364 and gate.holdout.roll_days == 91
    w2 = current_window(DAY, NOW, timedelta(days=7), timedelta(days=3))
    assert w2 == HoldoutWindow(start=DAY - timedelta(days=7), end=DAY)


def test_window_rolls_quarterly(ledger: Ledger) -> None:
    window = current_window(DAY, NOW)
    assert current_window(DAY, DAY + timedelta(days=90)) == window
    later = current_window(DAY, DAY + timedelta(days=92))
    assert later.end == DAY + timedelta(days=91)
    assert later.start == later.end - SPAN
    assert current_window(DAY, DAY + timedelta(days=200)).end == DAY + timedelta(days=182)
    for n in range(10):
        request_access(ledger, _spec(n), window, NOW, max_per_window=10)
    with pytest.raises(HoldoutRefused):
        request_access(ledger, _spec(10), window, NOW, max_per_window=10)
    # a rolled window still overlaps the full one: the budget is shared
    with pytest.raises(HoldoutRefused):
        request_access(ledger, _spec(11), later, DAY + timedelta(days=92), max_per_window=10)
    # a window that no longer overlaps starts a fresh budget
    clear = current_window(DAY, DAY + timedelta(days=400))
    granted = request_access(ledger, _spec(12), clear, DAY + timedelta(days=400), max_per_window=10)
    assert granted.granted and granted.window_end == clear.end


def test_overlapping_window_shares_the_budget(ledger: Ledger) -> None:
    window = current_window(DAY, NOW)
    for n in range(10):
        request_access(ledger, _spec(n), window, NOW, max_per_window=10)
    wider = current_window(DAY, NOW, timedelta(days=365), ROLL)
    assert wider != window
    with pytest.raises(HoldoutRefused, match="window"):
        request_access(ledger, _spec(10), wider, NOW, max_per_window=10)


def test_anchor_is_fixed_on_first_use(ledger: Ledger) -> None:
    assert anchor_end(ledger, NOW) == DAY
    assert anchor_end(ledger, NOW + timedelta(days=400)) == DAY
    events = ledger.recorded_since(SystemEvent, EPOCH, kind="holdout.anchored")
    assert len(events) == 1
    assert events[0].payload == {"anchor_end": "2026-12-12"}


def test_first_access_granted_second_refused(ledger: Ledger) -> None:
    window = current_window(DAY, NOW)
    first = request_access(ledger, _spec(1), window, NOW, max_per_window=10)
    assert first.granted and first.window_start == window.start
    with pytest.raises(HoldoutRefused, match="already"):
        request_access(ledger, _spec(1), window, NOW + timedelta(minutes=1), max_per_window=10)
    # once per spec, ever: a later window does not reset it
    later = current_window(DAY, DAY + timedelta(days=100))
    with pytest.raises(HoldoutRefused):
        request_access(ledger, _spec(1), later, DAY + timedelta(days=100), max_per_window=10)
    rows = _accesses(ledger)
    assert [r.granted for r in rows] == [True, False, False]
    assert all(r.reason for r in rows)


def test_refusal_reason_reads_only(ledger: Ledger) -> None:
    window = current_window(DAY, NOW)
    assert refusal_reason(ledger, _spec(1), window, max_per_window=10) == ""
    assert _accesses(ledger) == []  # checking records nothing
    request_access(ledger, _spec(1), window, NOW, max_per_window=10)
    assert "already used" in refusal_reason(ledger, _spec(1), window, max_per_window=10)
    assert "window" in refusal_reason(ledger, _spec(2), window, max_per_window=1)
    assert len(_accesses(ledger)) == 1


def test_eleventh_access_in_window_refused(ledger: Ledger, gate: GateConfig) -> None:
    limit = gate.holdout.max_accesses_per_window
    window = current_window(DAY, NOW)
    for n in range(limit):
        assert request_access(ledger, _spec(n), window, NOW, max_per_window=limit).granted
    with pytest.raises(HoldoutRefused, match="window"):
        request_access(ledger, _spec(limit), window, NOW, max_per_window=limit)
    # refusals do not count towards the window budget, and are recorded
    with pytest.raises(HoldoutRefused):
        request_access(ledger, _spec(limit + 1), window, NOW, max_per_window=limit)
    rows = _accesses(ledger)
    assert sum(r.granted for r in rows) == limit
    assert sum(not r.granted for r in rows) == 2


def test_legacy_log_imported(ledger: Ledger, tmp_path: Path) -> None:
    log = tmp_path / "holdout-log.jsonl"
    lines = [
        {
            "strategy": "trend-pullback",
            "version": "1.0.0",
            "config_hash": H,
            "at": "2026-06-02T10:00:00+00:00",
        },
        {
            "strategy": "breakout",
            "version": "1.1.0",
            "config_hash": "b" * 64,
            "at": "2026-12-01T09:00:00+00:00",
        },
    ]
    log.write_text("".join(json.dumps(x) + "\n" for x in lines) + "\n")
    assert import_holdout_log(ledger, log, SPAN, ROLL) == 2
    assert import_holdout_log(ledger, log, SPAN, ROLL) == 0  # idempotent
    rows = _accesses(ledger)
    assert len(rows) == 2 and all(r.granted for r in rows)
    assert rows[0].spec_hash == spec_hash("trend-pullback", "1.0.0", H, "legacy")
    assert rows[0].reason == "imported from holdout-log.jsonl"
    # no anchor before: anchored at the earliest access, day-truncated
    anchor = datetime(2026, 6, 2, tzinfo=UTC)
    assert anchor_end(ledger, NOW) == anchor
    assert (rows[0].window_start, rows[0].window_end) == (anchor - SPAN, anchor)
    second = current_window(anchor, datetime(2026, 12, 1, 9, tzinfo=UTC))
    assert (rows[1].window_start, rows[1].window_end) == (second.start, second.end)
    # an imported spec cannot be granted again
    with pytest.raises(HoldoutRefused):
        request_access(ledger, rows[0].spec_hash, second, NOW, max_per_window=10)


def _used(spec: str, data_to: datetime, **changes: Any) -> ResearchTrial:
    fields: dict[str, Any] = {
        "recorded_at": NOW,
        "spec_hash": spec,
        "strategy_key": "s1",
        "version": "1.0.0",
        "config_hash": H,
        "family": "fam",
        "data_from": datetime(2023, 1, 1, tzinfo=UTC),
        "data_to": data_to,
        "engine": "freqtrade",
        "selecting": True,
        "metrics": {},
    }
    return ResearchTrial(**(fields | changes))


def test_spec_that_already_used_the_window_is_refused(ledger: Ledger) -> None:
    window = current_window(DAY, NOW)
    ledger.record(_used(_spec(1), window.start))  # up to the window: fine
    assert refusal_reason(ledger, _spec(1), window, 10) == ""
    ledger.record(_used(_spec(1), window.start + timedelta(days=1)))
    assert "already used data inside the holdout window" in refusal_reason(
        ledger, _spec(1), window, 10
    )
    with pytest.raises(HoldoutRefused, match="inside the holdout window"):
        request_access(ledger, _spec(1), window, NOW, max_per_window=10)
    # another version of the same strategy knows that data too; another strategy does not
    assert refusal_reason(ledger, _spec(2), window, 10, "s1") != ""
    assert refusal_reason(ledger, _spec(2), window, 10, "s2") == ""
    # the window rolls past it
    later = current_window(DAY, DAY + ROLL)
    assert refusal_reason(ledger, _spec(1), later, 10, "s1") == ""


def test_an_earlier_versions_holdout_run_counts(ledger: Ledger) -> None:
    """D-97: validate records its holdout runs as non-selecting trials."""
    window = current_window(DAY, NOW)
    ledger.record(_used(_spec(1), window.end, data_from=window.start, selecting=False))
    assert "already used data" in refusal_reason(ledger, _spec(2), window, 10, "s1")
    assert refusal_reason(ledger, _spec(2), window, 10, "s2") == ""


def test_one_look_per_strategy_even_if_the_run_crashed(ledger: Ledger) -> None:
    """The grant alone counts: a crashed run leaves no trials (D-97)."""
    window = current_window(DAY, NOW)
    assert request_access(ledger, _spec(1), window, NOW, 10, "s1").granted
    with pytest.raises(HoldoutRefused, match="another version of s1 already looked"):
        request_access(ledger, _spec(2), window, NOW, 10, "s1")
    assert request_access(ledger, _spec(3), window, NOW, 10, "s10").granted  # another strategy
    # refused while the windows overlap, free again once the window has rolled past
    for rolls, free in ((1, False), (3, False), (4, True)):
        later = current_window(DAY, NOW + rolls * ROLL)
        assert (refusal_reason(ledger, _spec(2), later, 10, "s1") == "") is free


def test_research_and_validate_share_the_holdout_start(ledger: Ledger, gate: GateConfig) -> None:
    anchor = anchor_end(ledger, NOW)
    span, roll = timedelta(days=gate.holdout.span_days), timedelta(days=gate.holdout.roll_days)
    for now in (NOW, NOW + timedelta(days=100)):
        start = current_window(anchor, now, span, roll).start
        assert in_sample_end(ledger, now) == _in_sample_end(ledger, now) == start


def test_missing_legacy_log_imports_nothing(ledger: Ledger, tmp_path: Path) -> None:
    assert import_holdout_log(ledger, tmp_path / "absent.jsonl", SPAN, ROLL) == 0


# --- validate integration --------------------------------------------------------------------


def _setup_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[dict[str, Any], dict[str, Any], list[tuple[str, str]]]:
    registry = load_registry(ROOT / "config" / "strategies")
    calls: list[tuple[str, str]] = []

    def fake_backtest(_cfg: dict[str, Any], key: str, timerange: str, **_: Any) -> v.RunOutput:
        calls.append((key, timerange))
        return v.RunOutput(trades=[], rejected=Counter(), ledger_url=None)

    monkeypatch.setattr(v, "run_backtest", fake_backtest)
    monkeypatch.setattr(v, "_first_date", lambda *_: datetime(2024, 1, 1, tzinfo=UTC))
    cfg = {
        "datadir": str(tmp_path / "data"),
        "user_data_dir": str(tmp_path / "user_data"),
        "exchange": {"pair_whitelist": ["BTC/USDT"]},
    }
    return cfg, registry, calls


def _spec_of(registry: dict[str, Any], key: str) -> str:
    item = registry[key]
    return spec_hash(
        key, item.definition.version, item.config_version.config_hash, item.definition.code_hash
    )


def test_refusal_recorded_before_backtest(
    ledger: Ledger, gate: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, registry, calls = _setup_validation(monkeypatch, tmp_path)
    spec = _spec_of(registry, "trend-pullback")
    anchor_end(ledger, NOW)
    earlier = NOW - timedelta(hours=1)
    request_access(ledger, spec, current_window(DAY, earlier), earlier, max_per_window=10)
    with pytest.raises(HoldoutRefused):
        v.run_validation(
            cfg,
            "trend-pullback",
            DAY,
            holdout=True,
            out_dir=tmp_path / "out",
            registry=registry,
            ledger=ledger,
            gate=gate,
            now=NOW,
        )
    assert calls == []  # no backtest ran
    rows = _accesses(ledger)
    assert [r.granted for r in rows] == [True, False]
    assert rows[1].spec_hash == spec
    assert not (tmp_path / "out").exists()


def test_validate_holdout_first_use(
    ledger: Ledger, gate: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, registry, calls = _setup_validation(monkeypatch, tmp_path)
    report = v.run_validation(
        cfg,
        "trend-pullback",
        DAY,
        holdout=True,
        out_dir=tmp_path / "out",
        registry=registry,
        ledger=ledger,
        gate=gate,
        now=NOW,
    )
    window = current_window(DAY, NOW)
    assert report["holdout"]["label"] == "holdout (first use)"
    assert report["in_sample"] == f"20240101-{window.start:%Y%m%d}"
    assert report["holdout"]["range"] == f"{window.start:%Y%m%d}-{window.end:%Y%m%d}"
    assert ("trend-pullback", report["holdout"]["range"]) in calls
    (row,) = _accesses(ledger)
    assert row.granted and row.spec_hash == _spec_of(registry, "trend-pullback")
    assert not (tmp_path / "out" / "holdout-log.jsonl").exists()


def test_validate_without_holdout_ends_in_sample_at_window_start(
    ledger: Ledger, gate: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, registry, calls = _setup_validation(monkeypatch, tmp_path)
    report = v.run_validation(
        cfg,
        "trend-pullback",
        DAY + timedelta(days=3),
        holdout=False,
        out_dir=tmp_path / "out",
        registry=registry,
        ledger=ledger,
        gate=gate,
        now=NOW,
    )
    window = current_window(DAY, NOW)
    assert report["in_sample"] == f"20240101-{window.start:%Y%m%d}"
    assert report["holdout"] is None
    assert all(tr.endswith(f"{window.start:%Y%m%d}") for _, tr in calls)
    assert _accesses(ledger) == []


def test_validate_refuses_data_ending_before_the_window(
    ledger: Ledger, gate: GateConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, registry, calls = _setup_validation(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="data ends before the holdout window ends"):
        v.run_validation(
            cfg,
            "trend-pullback",
            DAY - timedelta(days=1),
            holdout=True,
            out_dir=tmp_path / "out",
            registry=registry,
            ledger=ledger,
            gate=gate,
            now=NOW,
        )
    assert calls == [] and _accesses(ledger) == []

"""The strategy library view and the governance state in the daily report and CLI. All of
it is read-only; an unreadable item is None with a note."""

from __future__ import annotations

import json
import shutil
import uuid
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from models import modelkit
from sqlalchemy.exc import OperationalError

from trading_system.domain.enums import ModelStatus, StrategyStatus
from trading_system.domain.events import SystemEvent
from trading_system.domain.governance import (
    GovernanceEvidence,
    StrategyTransition,
    trades_digest,
)
from trading_system.domain.research import ParityCheck, ResearchTrial
from trading_system.evidence.gate import load_gate
from trading_system.evidence.inputs import SCHEMA
from trading_system.evidence.trials import family_of, spec_hash
from trading_system.governance import library as lib
from trading_system.governance import models as gm
from trading_system.governance import owner
from trading_system.governance import rules as gr
from trading_system.governance.states import RuleStamp, apply_transition
from trading_system.integrations.freqtrade.guard import load_allowlist
from trading_system.intelligence.evaluation.trades import TradeOutcome
from trading_system.ops.governance import GovernancePaths, library_rows
from trading_system.ops.report import daily_report, render_markdown, telegram_summary
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.risk import controls
from trading_system.strategies.registry import load_registry

ROOT = Path(__file__).resolve().parents[3]
KEY = "trend-pullback"
ITEM = load_registry(ROOT / "config/strategies")[KEY]
SPEC = spec_hash(
    KEY, ITEM.definition.version, ITEM.config_version.config_hash, ITEM.definition.code_hash
)
GATE = load_gate(ROOT / "config/intelligence/gate.yaml")
ALLOW = load_allowlist(ROOT / "config/freqtrade/pairs.json")
STAMP = RuleStamp(rules_sha256=None, rules_signed=False, gate_thresholds_sha256=None)
T0 = datetime(2026, 1, 1, 8, tzinfo=UTC)
H = timedelta(hours=1)
DAY = date(2026, 1, 1)


@pytest.fixture
def url(tmp_path: Path) -> str:
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    return url


@pytest.fixture
def ledger(url: str) -> Iterator[Ledger]:
    engine = make_engine(url)
    yield Ledger(engine)
    engine.dispose()


def strategy(ledger: Ledger, status: StrategyStatus = StrategyStatus.CONFIRMED) -> Any:
    ledger.record(ITEM.config_version)
    return ledger.record(ITEM.definition.model_copy(update={"status": status, "recorded_at": T0}))


def move(
    ledger: Ledger, d: Any, to: StrategyStatus, at: datetime, rule: str, trigger: str = "rules"
) -> Any:
    row, _ = apply_transition(
        ledger,
        d,
        to,
        trigger=trigger,  # type: ignore[arg-type]
        rule=rule,
        reason=f"because {rule}",
        evidence={},
        stamp=STAMP,
        event_kind="strategy.changed",
        now=at,
    )
    return row


def trial(ledger: Ledger, **changes: Any) -> ResearchTrial:
    fields: dict[str, Any] = {
        "recorded_at": T0,
        "spec_hash": SPEC,
        "strategy_key": KEY,
        "version": ITEM.definition.version,
        "config_hash": ITEM.config_version.config_hash,
        "family": family_of(KEY),
        "data_from": datetime(2023, 1, 1, tzinfo=UTC),
        "data_to": datetime(2025, 1, 1, tzinfo=UTC),
        "engine": "screener",
        "selecting": True,
        "metrics": {
            "standalone": {
                "trades": 40,
                "expectancy_r": 0.25,
                "lower_bound_r": 0.1,
                "by_regime": {"TREND_UP": {"trades": 30, "expectancy_r": 0.3}},
            }
        },
    }
    return ledger.record(ResearchTrial(**(fields | changes)))


def parity(ledger: Ledger, *, matched: int = 60, at: datetime = T0, pairs: Any = None) -> None:
    ledger.record(
        ParityCheck(
            recorded_at=at,
            spec_hash=SPEC,
            strategy_key=KEY,
            version=ITEM.definition.version,
            data_from=T0 - timedelta(days=90),
            data_to=T0,
            passed=True,  # never trusted
            metrics={
                "screener_trades": 60,
                "freqtrade_trades": 60,
                "matched": matched,
                "expectancy_screener_r": 0.2,
                "expectancy_freqtrade_r": 0.21,
                "expectancy_diff_r": 0.01,
                "pairs": list(ALLOW if pairs is None else pairs),
            },
            report_path="/nowhere/parity.json",
            report_sha256="e" * 64,
        )
    )


def reference(ledger: Ledger, n: int = 3) -> None:
    trades = [{"pair": "BTC/USDT", "closed": T0.isoformat(), "r": 1.0}] * n
    ledger.record(
        GovernanceEvidence(
            recorded_at=T0,
            kind="one_slot_reference",
            spec_hash=SPEC,
            strategy_key=KEY,
            version=ITEM.definition.version,
            data_from=T0 - timedelta(days=30),
            data_to=T0,
            costs={},
            pairs=["BTC/USDT"],
            trades=trades,
            trades_sha256=trades_digest(trades),
            engine_version="test",
        )
    )


def validation_report(directory: Path, stamp: str, verdict: str, **changes: Any) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": SCHEMA,
        "strategy": KEY,
        "version": ITEM.definition.version,
        "config_hash": ITEM.config_version.config_hash,
        "code_hash": ITEM.definition.code_hash,
        "gate_v2": {"verdict": verdict},
    } | changes
    path = directory / f"{KEY}-{ITEM.definition.version}-{stamp}.json"
    path.write_text(json.dumps(report))
    return path


def view(ledger: Ledger, directory: Path, keys: Any = (KEY,)) -> list[lib.LibraryRow]:
    return lib.library_view(
        ledger, keys, directory, allowlist=ALLOW, parity_gate=GATE.parity, model_rule=modelkit.RULE
    )


def test_library_row_from_ledger(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = strategy(ledger)
    d = move(ledger, d, StrategyStatus.PAPER, T0 + H, "promote.gate")
    live = d
    d = move(ledger, d, StrategyStatus.SUSPENDED, T0 + 5 * H, "suspend.parity")
    trial(ledger)
    parity(ledger)
    parity(ledger, matched=1, at=T0 + H, pairs=["BTC/USDT"])  # narrowed: ignored
    reference(ledger)
    validation_report(tmp_path, "20250101T000000", "FAIL")
    validation_report(tmp_path, "20250601T000000", "PASS")
    validation_report(tmp_path, "20260101T000000", "FAIL", code_hash="0" * 64)  # other spec

    def outcome(r: float, definition_id: uuid.UUID) -> TradeOutcome:
        return TradeOutcome(1.0, r, KEY, "TREND_UP", closed_at=T0, definition_id=definition_id)

    monkeypatch.setattr(
        lib,
        "trade_outcomes",
        lambda _: [outcome(2.0, live.id), outcome(-1.0, live.id), outcome(9.0, uuid.uuid4())],
    )
    [row] = view(ledger, tmp_path)
    assert (row.key, row.version, row.status) == (KEY, ITEM.definition.version, "SUSPENDED")
    assert (row.spec_hash, row.since) == (SPEC, d.recorded_at)
    assert (row.last_rule, row.suspensions, row.owner_forced) == ("suspend.parity", 1, False)
    assert (row.family, row.family_selecting_trials) == (family_of(KEY), 1)
    assert row.latest_trial == {
        "engine": "screener",
        "trades": 40,
        "expectancy_r": 0.25,
        "lower_bound_r": 0.1,
        "data_from": "2023-01-01",
        "data_to": "2025-01-01",
    }
    assert row.parity == {
        "passed": True,
        "match_share": 1.0,
        "expectancy_diff_r": 0.01,
        "at": T0.isoformat(),
    }
    assert (row.gate_verdict, row.reference_trades) == ("PASS", 3)
    assert row.by_market_state == {"TREND_UP": {"trades": 30, "expectancy_r": 0.3}}
    assert (row.dry_run_trades, row.dry_run_mean_r) == (2, 0.5)
    assert row.notes == []
    json.dumps(row.to_json())  # JSON-ready


def test_library_parity_recomputes_passed(ledger: Ledger, tmp_path: Path) -> None:
    strategy(ledger)
    parity(ledger, matched=30)  # stored passed=True
    [row] = view(ledger, tmp_path)
    assert row.parity is not None and row.parity["passed"] is False
    assert row.parity["match_share"] == 0.5


def test_library_shows_owner_forced(ledger: Ledger, tmp_path: Path) -> None:
    strategy(ledger, StrategyStatus.PAPER)
    owner.demote(ledger, KEY, "SUSPENDED", "mine", T0 + H, STAMP)
    [row] = view(ledger, tmp_path)
    assert row.owner_forced and row.last_rule == "owner.suspended"


def test_library_tolerates_unreadable_report(ledger: Ledger, tmp_path: Path) -> None:
    strategy(ledger)
    validation_report(tmp_path, "20250101T000000", "PASS")
    [row] = view(ledger, tmp_path)
    assert row.gate_verdict == "PASS"
    (tmp_path / f"{KEY}-{ITEM.definition.version}-20260101T000000.json").write_text("{not json")
    [row] = view(ledger, tmp_path)
    assert row.gate_verdict is None  # the newest may be the broken one
    assert any("unreadable" in n for n in row.notes)


def test_library_unusable_inputs_are_none_with_notes(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    strategy(ledger)
    parity(ledger)

    def boom(_: Any) -> Any:
        raise ValueError("broken")

    monkeypatch.setattr(lib, "trade_outcomes", boom)
    [row] = lib.library_view(
        ledger, [KEY, "nobody"], tmp_path, allowlist=None, parity_gate=None, model_rule=None
    )
    assert row.parity is None and row.dry_run_trades is None and row.dry_run_mean_r is None
    assert any("parity" in n for n in row.notes) and any("dry-run" in n for n in row.notes)


def test_library_unreadable_ledger_never_raises(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'empty.db'}")  # no tables
    [row] = view(Ledger(engine), tmp_path)
    engine.dispose()
    assert row.key == KEY and row.status is None and row.notes


def test_library_counts_family_trials_by_family_key(ledger: Ledger, tmp_path: Path) -> None:
    strategy(ledger)
    assert family_of(KEY) != KEY
    trial(ledger)
    trial(ledger, strategy_key="sibling", spec_hash="1" * 64)  # same family, another key
    trial(ledger, family=KEY, engine="imported", metrics={}, spec_hash="2" * 64)  # legacy
    trial(ledger, family="someone-else", spec_hash="3" * 64)
    trial(ledger, selecting=False, spec_hash="4" * 64)
    [row] = view(ledger, tmp_path)
    assert row.family_selecting_trials == 3


def test_library_ignores_non_selecting_runs(ledger: Ledger, tmp_path: Path) -> None:
    strategy(ledger)
    trial(ledger)
    trial(
        ledger,
        recorded_at=T0 + H,
        selecting=False,
        metrics={"standalone": {"trades": 1, "expectancy_r": -9.0}},
    )
    [row] = view(ledger, tmp_path)
    assert row.latest_trial is not None and row.latest_trial["trades"] == 40
    assert "TREND_UP" in row.by_market_state


def test_library_notes_collapse_whitespace_and_name_database_errors_only(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final review F8: a note is one line; a database error shows its type only (its text
    can hold the query and connection details)."""
    strategy(ledger)

    def multiline(_: Any) -> Any:
        raise ValueError("first line\n   second\tline  ")

    def database(*_: Any) -> Any:
        raise OperationalError("SELECT * FROM x", {}, Exception("postgresql://u:pw@db/ledger"))

    monkeypatch.setattr(lib, "selecting_trials", multiline)
    monkeypatch.setattr(lib, "_latest_trial", database)
    [row] = view(ledger, tmp_path)
    assert "family trials unreadable: ValueError: first line second line" in row.notes
    assert "latest trial unreadable: OperationalError" in row.notes
    assert not any("pw@" in n or "SELECT" in n or "\n" in n for n in row.notes)


def test_library_reads_selecting_trials_once(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    strategy(ledger)
    trial(ledger)
    calls: list[int] = []
    real = lib.selecting_trials

    def counted(led: Ledger) -> Any:
        calls.append(1)
        return real(led)

    monkeypatch.setattr(lib, "selecting_trials", counted)
    rows = view(ledger, tmp_path, keys=(KEY, KEY, "nobody"))
    assert [r.family_selecting_trials for r in rows] == [1, 1] and calls == [1]


def test_library_reports_of_a_longer_key_are_not_this_strategys(
    ledger: Ledger, tmp_path: Path
) -> None:
    """Final review F10: ``trend-pullback-*`` also matches ``trend-pullback-fast-...``; only
    ``<key>-<version>-<stamp>.json`` names are this strategy's reports."""
    strategy(ledger)
    validation_report(tmp_path, "20250101T000000", "PASS")
    other = tmp_path / f"{KEY}-fast-{ITEM.definition.version}-20270101T000000.json"
    other.write_text("{not json")
    [row] = view(ledger, tmp_path)
    assert row.gate_verdict == "PASS" and not any("unreadable" in n for n in row.notes)


# --- regime cells and models ---------------------------------------------------------------


def cell(trend: str, vol: str, bound: float | None, group: str = "pooled") -> dict[str, Any]:
    return {
        "trend": trend,
        "volatility": vol,
        "trades": 30,
        "mean_r": 0.2,
        "p_raw": None,
        "p_holm": None,
        "significant": group != "pooled",
        "group": group,
        "lower_bound_r": bound,
    }


CELLS = [
    cell("TREND_UP", "LOW_VOLATILITY", 0.12, "TREND_UP/LOW_VOLATILITY"),
    cell("TREND_UP", "HIGH_VOLATILITY", 0.05),
    cell("RANGE", "LOW_VOLATILITY", 0.05),
]


def promoted(ledger: Ledger, live: Any, cells: Any, at: datetime = T0 + H) -> None:
    payload = {"definition_id": str(live.id)} | ({} if cells is None else {"cells": cells})
    ledger.record(SystemEvent(recorded_at=at, kind="strategy.promoted", payload=payload))


def step(ledger: Ledger, built: Any, rung: str, *path: ModelStatus) -> None:
    for to in path:
        gm.apply_model_transition(
            ledger,
            built.versions[rung],
            built.artefacts[rung],
            to,
            trigger="rules",
            rule="model.test",
            reason="test",
            evidence={},
            stamp=STAMP,
            now=modelkit.NOW,
        )


def test_library_shows_cells_and_model(ledger: Ledger, tmp_path: Path) -> None:
    live = move(ledger, strategy(ledger), StrategyStatus.PAPER, T0 + H, "promote.gate")
    promoted(ledger, live, CELLS)
    # a suspended strategy keeps the cells of its spec's promotion
    move(ledger, live, StrategyStatus.SUSPENDED, T0 + 2 * H, "suspend.parity")
    built = modelkit.ladder(ledger, tmp_path / "models", "linear")
    [row] = view(ledger, tmp_path)
    assert row.cells == CELLS
    # one ladder, both rungs RESEARCH: the adopted rung is the one shown
    art = built.artefacts["linear"]
    assert row.model == {
        "name": art.name,
        "version": art.version,
        "rung": "linear",
        "status": "RESEARCH",
        "raised_folds": 4,
    }
    assert row.notes == []
    json.dumps(row.to_json())


def test_library_cells_none_without_promotion(ledger: Ledger, tmp_path: Path) -> None:
    live = move(ledger, strategy(ledger), StrategyStatus.PAPER, T0 + H, "promote.gate")
    [row] = view(ledger, tmp_path)
    assert row.cells is None and row.model is None and row.notes == []
    promoted(ledger, live, None)  # recorded before this phase: no cells
    [row] = view(ledger, tmp_path)
    assert row.cells is None and row.notes == []


def test_library_malformed_cells_are_a_note(ledger: Ledger, tmp_path: Path) -> None:
    live = move(ledger, strategy(ledger), StrategyStatus.PAPER, T0 + H, "promote.gate")
    promoted(ledger, live, [{"trend": "RANGE"}])
    [row] = view(ledger, tmp_path)
    assert row.cells is None and any(n.startswith("regime cells unreadable") for n in row.notes)


def test_library_model_shows_the_active_filter_over_a_newer_ladder(
    ledger: Ledger, tmp_path: Path
) -> None:
    """The Model column shows the ACTIVE filter (the one that vetoes entries), not the
    newest ladder; RETIRED models are never shown."""
    strategy(ledger)
    models = tmp_path / "models"
    first = modelkit.ladder(ledger, models, "linear", at=modelkit.NOW - 2 * H)
    step(ledger, first, "linear", ModelStatus.CANDIDATE, ModelStatus.VALIDATED, ModelStatus.ACTIVE)
    second = modelkit.ladder(ledger, models, "gbt", at=modelkit.NOW - H)
    old = first.artefacts["linear"]
    [row] = view(ledger, tmp_path)
    assert row.model is not None
    assert (row.model["name"], row.model["version"]) == (old.name, old.version)
    assert row.model["status"] == "ACTIVE" and row.notes == []
    step(ledger, first, "linear", ModelStatus.RETIRED)
    [row] = view(ledger, tmp_path)  # no ACTIVE one left: the newer ladder's adopted rung
    assert row.model is not None
    assert (row.model["version"], row.model["status"]) == (
        second.artefacts["gbt"].version,
        "RESEARCH",
    )
    for rung in ("linear", "gbt"):
        step(ledger, second, rung, ModelStatus.RETIRED)
    step(ledger, first, "gbt", ModelStatus.RETIRED)  # each ladder has both rungs
    [row] = view(ledger, tmp_path)
    assert row.model is None


def test_library_model_furthest_progressed_before_newest(ledger: Ledger, tmp_path: Path) -> None:
    """Without an ACTIVE filter: an older VALIDATED model is shown before a newer RESEARCH
    one."""
    strategy(ledger)
    models = tmp_path / "models"
    first = modelkit.ladder(ledger, models, "linear", at=modelkit.NOW - 2 * H)
    step(ledger, first, "linear", ModelStatus.CANDIDATE, ModelStatus.VALIDATED)
    modelkit.ladder(ledger, models, "gbt", at=modelkit.NOW - H)
    [row] = view(ledger, tmp_path)
    assert row.model is not None
    assert (row.model["version"], row.model["status"]) == (
        first.artefacts["linear"].version,
        "VALIDATED",
    )


def test_library_model_of_another_spec_is_not_shown(ledger: Ledger, tmp_path: Path) -> None:
    strategy(ledger)
    modelkit.ladder(ledger, tmp_path / "models", spec="e" * 64)
    [row] = view(ledger, tmp_path)
    assert row.model is None


def test_library_raised_folds_unknown_without_models_section(
    ledger: Ledger, tmp_path: Path
) -> None:
    strategy(ledger)
    modelkit.ladder(ledger, tmp_path / "models")
    cfg = tmp_path / "config"
    shutil.copytree(ROOT / "config", cfg)
    paths = GovernancePaths(cfg, tmp_path)
    [row] = library_rows(ledger, [KEY], paths)
    assert row.model is not None and row.model["raised_folds"] == 4
    rules = cfg / "intelligence" / "governance.yaml"
    data = yaml.safe_load(rules.read_text())
    del data["models"]
    rules.write_text(yaml.safe_dump(data))
    for _ in range(2):
        [row] = library_rows(ledger, [KEY], paths)
        assert row.model is not None and row.model["raised_folds"] is None
        assert any("raised folds unknown" in n for n in row.notes)
        rules.write_text("{not yaml")


# --- the daily report ---------------------------------------------------------------------


def report(ledger: Ledger, tmp_path: Path, frozen: list[str], kill: bool = False) -> Any:
    state = gr.rule_state(ROOT / "config/intelligence/governance.yaml", ledger)
    return daily_report(
        ledger,
        DAY,
        UTC,
        strategy_keys=[KEY],
        health={},
        library=view(ledger, tmp_path),
        governance=lib.governance_header(state, frozen, kill),
        now=T0 + 12 * H,
    )


def test_report_has_governance_and_library_sections(ledger: Ledger, tmp_path: Path) -> None:
    strategy(ledger)
    trial(ledger)
    r = report(ledger, tmp_path, ["gate not signed", "kill switch is on"], kill=True)
    md = render_markdown(r)
    for text in (
        "## Governance",
        "Promotion: FROZEN",
        "  - gate not signed",
        "Kill switch: ON",
        "## Strategy changes today",
        "## Strategy library",
        f"| {KEY} |",
        "### Results by market state",
        "TREND_UP: 30 trades",
        "| Cells | Model |",
        "## Models today",
    ):
        assert text in md
    assert r.governance["signed"] is False and len(r.governance["rules_sha256"]) == 64
    assert json.loads(json.dumps(r.to_json(), default=str))["library"][0]["key"] == KEY
    open_md = render_markdown(report(ledger, tmp_path, []))
    assert "Promotion: open" in open_md and "Kill switch: off" in open_md
    assert "Governance: signed." in telegram_summary(report(ledger, tmp_path, []))


def test_report_lists_todays_transitions(ledger: Ledger, tmp_path: Path) -> None:
    d = strategy(ledger)
    d = move(ledger, d, StrategyStatus.PAPER, T0 + H, "promote.gate")
    move(ledger, d, StrategyStatus.SUSPENDED, T0 + 2 * H, "suspend.data")
    r = report(ledger, tmp_path, [])
    assert [t["to"] for t in r.transitions] == ["PAPER", "SUSPENDED"]
    md = render_markdown(r)
    line = f"- 10:00 {KEY}: PAPER → SUSPENDED (suspend.data): because suspend.data"
    assert line in md
    state = gr.rule_state(ROOT / "config/intelligence/governance.yaml", ledger)
    other = daily_report(
        ledger,
        DAY + timedelta(days=1),
        UTC,
        strategy_keys=[],
        health={},
        library=[],
        governance=lib.governance_header(state, [], False),
        now=T0 + timedelta(days=2),
    )
    assert other.transitions == [] and "- None" in render_markdown(other)
    assert len(ledger.recorded_since(StrategyTransition, T0)) == 2  # read-only


def test_telegram_mentions_frozen_and_suspension(ledger: Ledger, tmp_path: Path) -> None:
    d = strategy(ledger, StrategyStatus.PAPER)
    move(ledger, d, StrategyStatus.SUSPENDED, T0 + H, "suspend.parity")
    text = telegram_summary(report(ledger, tmp_path, ["a", "b"]))
    assert "Governance: frozen (2 reasons)" in text
    assert f"{KEY} PAPER → SUSPENDED (suspend.parity)" in text
    assert "drift" not in text and len(text) <= 1000


def test_telegram_keeps_suspensions_and_retirements_before_the_cut(
    ledger: Ledger, tmp_path: Path
) -> None:
    """Final review F10: with more than three changes, every suspension and retirement is
    named first; the cut drops forward steps."""
    strategy(ledger)
    base = report(ledger, tmp_path, [])

    def change(key: str, frm: str, to: str, rule: str) -> dict[str, str]:
        return {"strategy": key, "from": frm, "to": to, "rule": rule}

    changes = [
        change("a", "PAPER", "SUSPENDED", "suspend.data"),
        change("b", "DRAFT", "SCREENED", "screen.trial"),
        change("c", "SCREENED", "CONFIRMED", "confirm.parity"),
        change("d", "BACKTESTED", "SCREENED", "screen.trial"),
        change("e", "SUSPENDED", "RETIRED", "retire.count"),
    ]
    text = telegram_summary(replace(base, transitions=changes))
    assert "a PAPER → SUSPENDED (suspend.data)" in text
    assert "e SUSPENDED → RETIRED (retire.count)" in text
    assert "2 more" in text
    assert text.index("a PAPER") < text.index("e SUSPENDED") < text.index("b DRAFT")


# --- CLI ---------------------------------------------------------------------------------


def test_governance_library_cli(
    url: str,
    ledger: Ledger,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from trading_system.__main__ import main
    from trading_system.integrations.freqtrade import launch

    cfg = tmp_path / "config"
    shutil.copytree(ROOT / "config", cfg)
    monkeypatch.setattr(launch, "CONFIG_DIR", cfg)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.chdir(tmp_path)
    strategy(ledger)
    parity(ledger)
    controls.set_emergency_stop(ledger, True, "test", T0)
    validation_report(tmp_path / "reports" / "validation", "20250101T000000", "FAIL")
    assert main(["governance", "library"]) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row["key"] == KEY and row["gate_verdict"] == "FAIL" and row["parity"]["passed"] is True

    assert main(["ops", "report", "--date", "2026-01-01"]) == 0
    md = (tmp_path / "reports" / "daily" / "2026-01-01.md").read_text()
    assert "Kill switch: ON" in md and f"| {KEY} |" in md

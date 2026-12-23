"""``in_sample_end``: the start of the holdout window in force, from the recorded anchor
(never recording one); no anchor means the screen is refused."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from features.statekit import synthetic_1h

from research import screenkit as sk
from trading_system.domain.events import SystemEvent
from trading_system.domain.research import ResearchTrial
from trading_system.evidence.gate import load_gate
from trading_system.evidence.holdout import SPAN, anchor_end, recorded_anchor
from trading_system.evidence.inputs import perturbations, read_daily
from trading_system.evidence.stats import daily_r
from trading_system.evidence.trials import spec_hash
from trading_system.intelligence.regime.rules import load_regime_config
from trading_system.intelligence.settings import ResearchSettings
from trading_system.persistence.db import make_engine, run_migrations
from trading_system.persistence.ledger import Ledger
from trading_system.research.screener.data import PairBase, bases_from_frames
from trading_system.research.screener.summary import trades_r
from trading_system.research.screener.trials import (
    SCREENER_VERSION,
    ScreenRefused,
    engine_code_hash,
    in_sample_end,
    robustness,
    screen,
    variant_identity,
)
from trading_system.strategies.blocks import BLOCKS_CODE_HASH
from trading_system.strategies.grammar.compile import compile_spec
from trading_system.strategies.grammar.model import (
    GrammarSpec,
    canonical_json,
    family_key,
    library,
)

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
ANCHOR = datetime(2026, 6, 1, tzinfo=UTC)


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    url = f"sqlite:///{tmp_path / 'l.db'}"
    run_migrations(url)
    return Ledger(make_engine(url))


def test_screen_refuses_without_holdout_anchor(ledger: Ledger) -> None:
    with pytest.raises(ScreenRefused, match="no holdout anchor recorded yet"):
        in_sample_end(ledger, ANCHOR)
    assert ledger.recorded_since(SystemEvent, EPOCH, kind="holdout.anchored") == []  # not recorded


def test_in_sample_end_is_the_holdout_window_start(ledger: Ledger) -> None:
    anchor_end(ledger, ANCHOR + timedelta(hours=5))
    assert in_sample_end(ledger, ANCHOR) == ANCHOR - SPAN
    # after a quarter the window rolls forward and so does the in-sample end
    assert in_sample_end(ledger, ANCHOR + timedelta(days=92)) == ANCHOR + timedelta(days=91) - SPAN


def test_screen_refused_is_a_value_error() -> None:
    assert issubclass(ScreenRefused, ValueError)


# --- screen / robustness ---

ROOT = Path(__file__).resolve().parents[3]
REGIME = load_regime_config(ROOT / "config" / "intelligence" / "regime.yaml").model_copy(
    update={"min_quote_volume_24h": 0.0}
)
SETTINGS = ResearchSettings(half_spread=0.0002, est_slippage=0.0005)
NOW = datetime(2026, 7, 1, tzinfo=UTC)
START = datetime(2024, 1, 1, tzinfo=UTC)
END = datetime(2024, 4, 1, tzinfo=UTC)
DOC = library()["vol-breakout"]
GATE = load_gate(ROOT / "config" / "intelligence" / "gate.yaml")


@pytest.fixture(scope="module")
def bases() -> dict[str, PairBase]:
    state = [c for c in compile_spec(DOC).features if c.startswith("st_")]
    frames = {"ETH/USDT": synthetic_1h(3000, 41, taker=False)}
    return bases_from_frames(frames, REGIME, state, reference=None)


def _defaults(doc: GrammarSpec = DOC) -> dict[str, float]:
    return {k: float(p.default) for k, p in doc.params.items()}


def _screen(
    ledger: Ledger,
    bases: dict[str, PairBase],
    variants: list[dict[str, float]] | None = None,
    *,
    tmp: Path,
    start: datetime = START,
    end: datetime = END,
    doc: GrammarSpec = DOC,
    selecting: bool = True,
) -> list[Any]:
    return screen(
        ledger,
        bases,
        doc,
        variants if variants is not None else [_defaults(doc)],
        start=start,
        end=end,
        costs=sk.COSTS,
        settings=SETTINGS,
        regime_cfg=REGIME,
        reports_dir=tmp,
        now=NOW,
        selecting=selecting,
    )


@pytest.fixture
def anchored(ledger: Ledger) -> Ledger:
    anchor_end(ledger, NOW)  # in-sample ends 364 days earlier: 2025-07-02 is well after END
    return ledger


def _trials(ledger: Ledger) -> list[ResearchTrial]:
    return ledger.recorded_since(ResearchTrial, EPOCH)


def test_recorded_anchor_never_records(ledger: Ledger) -> None:
    assert recorded_anchor(ledger) is None
    assert recorded_anchor(ledger) is None
    assert ledger.recorded_since(SystemEvent, EPOCH, kind="holdout.anchored") == []
    anchor_end(ledger, NOW)
    assert recorded_anchor(ledger) == datetime(2026, 7, 1, tzinfo=UTC)
    assert len(ledger.recorded_since(SystemEvent, EPOCH, kind="holdout.anchored")) == 1


def test_engine_code_hash_and_identity() -> None:
    from trading_system.features.pipeline import FEATURE_SET_VERSION
    from trading_system.features.state.registry import STATE_FEATURE_SET_VERSION

    joined = "\n".join(
        (BLOCKS_CODE_HASH, SCREENER_VERSION, STATE_FEATURE_SET_VERSION, FEATURE_SET_VERSION)
    )
    assert SCREENER_VERSION == "10.1"  # 10.1: the Task 11 parity alignments
    assert engine_code_hash() == hashlib.sha256(joined.encode()).hexdigest()
    params = _defaults()
    config, code, spec = variant_identity(DOC, params)
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":")).encode()
    assert config == hashlib.sha256(canonical_json(DOC) + canonical).hexdigest()
    assert code == engine_code_hash()
    assert spec == spec_hash(DOC.key, DOC.version, config, code)
    other = variant_identity(DOC, {**params, "donchian": 21.0})
    assert other[0] != config and other[2] != spec


def test_screen_refuses_range_into_holdout(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    limit = in_sample_end(anchored, NOW)
    with pytest.raises(ScreenRefused, match="holdout"):
        _screen(anchored, bases, tmp=tmp_path, end=limit + timedelta(days=1))
    assert _trials(anchored) == [] and not list(tmp_path.rglob("*.csv"))
    # a range ending exactly where the holdout begins is fine to ask for (no data read here)
    _screen(anchored, bases, tmp=tmp_path, end=END)


def test_screen_refuses_before_reading_data_without_anchor(
    ledger: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    with pytest.raises(ScreenRefused, match="no holdout anchor recorded yet"):
        _screen(ledger, bases, tmp=tmp_path)
    assert recorded_anchor(ledger) is None and _trials(ledger) == []


def test_trial_row_shape_and_daily_file(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    [one] = _screen(anchored, bases, tmp=tmp_path)
    t = one.trial
    assert one.reused is False and t.engine == "screener" and t.selecting is True
    assert (t.strategy_key, t.version, t.family) == (DOC.key, DOC.version, family_key(DOC))
    assert (t.data_from, t.data_to) == (START, END)
    config, _code, spec = variant_identity(DOC, _defaults())
    assert (t.config_hash, t.spec_hash) == (config, spec)
    m = t.metrics
    assert m["params"] == _defaults() and m["screener_version"] == SCREENER_VERSION
    assert m["pairs"] == ["ETH/USDT"]
    assert m["costs"] == {"fee_per_side": 0.001, "half_spread": 0.0002, "slippage_per_side": 0.0005}
    assert m["standalone"]["trades"] == len(one.result.standalone) == one.summary["trades"]
    assert m["one_slot"]["trades"] == len(one.result.one_slot)
    assert t.daily_r_path == str(tmp_path / "trials" / "screener" / f"{t.id}.csv")
    assert _trials(anchored) == [t]


def test_daily_r_file_hash_recorded(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    [one] = _screen(anchored, bases, tmp=tmp_path)
    t = one.trial
    series = read_daily(t.daily_r_path, t.daily_r_sha256)
    assert series is not None
    expected = daily_r(trades_r(one.result.standalone), START, END)
    assert list(series.index) == list(expected.index)
    assert series.to_numpy() == pytest.approx(expected.to_numpy())
    assert len(series) == (END - START).days  # zero-filled over the whole range


def test_trial_recorded_before_results_returned(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(item: object) -> object:
        raise RuntimeError("ledger down")

    monkeypatch.setattr(anchored, "record", boom)
    with pytest.raises(RuntimeError, match="ledger down"):
        _screen(anchored, bases, tmp=tmp_path)
    assert _trials(anchored) == []
    assert not list(tmp_path.rglob("*.csv"))


def test_range_ending_at_in_sample_end_is_accepted(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    limit = in_sample_end(anchored, NOW)
    [got] = _screen(anchored, bases, tmp=tmp_path, start=limit - timedelta(days=30), end=limit)
    assert got.trial.data_to == limit


def test_pair_set_change_is_a_new_trial(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    [a] = _screen(anchored, bases, tmp=tmp_path)
    [b] = _screen(anchored, bases, tmp=tmp_path)
    assert b.reused is True and b.trial.id == a.trial.id
    other = {**bases, "BTC/USDT": next(iter(bases.values()))}
    [c] = _screen(anchored, other, tmp=tmp_path)
    assert c.reused is False and c.trial.id != a.trial.id
    assert c.trial.metrics["pairs"] == ["BTC/USDT", "ETH/USDT"]
    assert len(_trials(anchored)) == 2


def test_duplicate_variants_in_one_call_share_one_fresh_trial(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    d = _defaults()
    got = _screen(anchored, bases, [d, dict(d)], tmp=tmp_path)
    assert [g.reused for g in got] == [False, False]
    assert got[0].trial.id == got[1].trial.id
    assert len(_trials(anchored)) == 1


def test_same_variant_same_range_reused(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    [first] = _screen(anchored, bases, tmp=tmp_path)
    [again] = _screen(anchored, bases, tmp=tmp_path)
    assert again.reused is True and again.trial.id == first.trial.id
    assert again.summary["trades"] == first.summary["trades"]
    assert len(_trials(anchored)) == 1


def test_different_range_new_trial(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    [a] = _screen(anchored, bases, tmp=tmp_path)
    [b] = _screen(anchored, bases, tmp=tmp_path, end=END - timedelta(days=7))
    assert b.reused is False and b.trial.id != a.trial.id
    assert b.trial.spec_hash == a.trial.spec_hash
    assert len(_trials(anchored)) == 2


def test_screen_mixes_new_and_reused_in_order(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    d = _defaults()
    [first] = _screen(anchored, bases, [d], tmp=tmp_path)
    got = _screen(anchored, bases, [{**d, "donchian": 25.0}, d], tmp=tmp_path)
    assert [g.reused for g in got] == [False, True]
    assert got[1].trial.id == first.trial.id and got[0].trial.metrics["params"]["donchian"] == 25.0
    assert len(_trials(anchored)) == 2


def test_family_assigned_by_runner(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    got = _screen(anchored, bases, [_defaults(), {**_defaults(), "donchian": 25.0}], tmp=tmp_path)
    assert {g.trial.family for g in got} == {family_key(DOC)}
    assert family_key(DOC) != DOC.key


def test_unknown_or_out_of_bounds_param_refused_before_any_trial(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="unknown parameters"):
        _screen(anchored, bases, [{**_defaults(), "nope": 1.0}], tmp=tmp_path)
    with pytest.raises(ValueError, match="outside the bounds"):
        _screen(anchored, bases, [{**_defaults(), "donchian": 10_000.0}], tmp=tmp_path)
    assert _trials(anchored) == []


def test_missing_feature_error_surfaces_before_any_trial(
    anchored: Ledger,
    bases: dict[str, PairBase],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trading_system.research.screener import run as run_mod
    from trading_system.strategies.grammar.compile import MissingFeatureError

    real = run_mod._evaluate
    bad_value = 31.0

    def evaluate(job: Any, params: Any) -> Any:
        if params["donchian"] == bad_value:  # only the second variant cannot be evaluated
            raise MissingFeatureError("st_ret_168")
        return real(job, params)

    monkeypatch.setattr(run_mod, "_evaluate", evaluate)
    good, bad = _defaults(), {**_defaults(), "donchian": bad_value}
    assert good["donchian"] != bad_value
    with pytest.raises(MissingFeatureError):
        _screen(anchored, bases, [good, bad], tmp=tmp_path)
    assert _trials(anchored) == [] and not list(tmp_path.rglob("*.csv"))  # the good one too
    [ok] = _screen(anchored, bases, [good], tmp=tmp_path)  # and it runs once the error is gone
    assert ok.reused is False


def test_robustness_runs_non_selecting(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    params = {**_defaults(), "donchian": 40.0}  # at the range maximum: +20% leaves it
    got = robustness(
        anchored,
        bases,
        DOC,
        params,
        start=START,
        end=END,
        costs=sk.COSTS,
        gate=GATE,
        settings=SETTINGS,
        regime_cfg=REGIME,
        reports_dir=tmp_path,
        now=NOW,
    )
    assert len(got) == len(perturbations(params, 0.2)) + 1
    assert all(g.trial.selecting is False for g in got)
    assert len(_trials(anchored)) == len(got)
    # perturbations may leave the ParamRange (ArgSpec bounds still apply)
    assert any(g.trial.metrics["params"]["donchian"] == pytest.approx(48.0) for g in got)
    stress = got[-1]
    assert stress.trial.metrics["params"] == params
    # every run (perturbations and the cost-stress run) is at the gate's stressed costs
    fee_x = float(GATE.in_sample.stress_fee_multiplier)
    slip_x = float(GATE.in_sample.stress_slippage_multiplier)
    for g in got:
        assert g.trial.metrics["costs"]["fee_per_side"] == pytest.approx(
            sk.COSTS.fee_per_side * fee_x
        )
        assert g.trial.metrics["costs"]["slippage_per_side"] == pytest.approx(
            sk.COSTS.slippage_per_side * slip_x
        )
    # every row carries the full parameter set, not just the perturbed name
    assert all(set(g.trial.metrics["params"]) == set(params) for g in got)


def test_robustness_stress_run_not_mistaken_for_a_reused_base_trial(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    [base] = _screen(anchored, bases, tmp=tmp_path)  # same params, normal costs, selecting
    got = robustness(
        anchored, bases, DOC, _defaults(), start=START, end=END, costs=sk.COSTS,
        gate=GATE, settings=SETTINGS, regime_cfg=REGIME, reports_dir=tmp_path, now=NOW,
    )  # fmt: skip
    stress = got[-1]
    assert stress.reused is False and stress.trial.id != base.trial.id
    assert stress.trial.selecting is False and base.trial.selecting is True


def test_selecting_request_not_satisfied_by_non_selecting_trial(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    [quiet] = _screen(anchored, bases, tmp=tmp_path, selecting=False)
    [loud] = _screen(anchored, bases, tmp=tmp_path, selecting=True)
    assert quiet.trial.selecting is False and loud.reused is False
    assert loud.trial.selecting is True and len(_trials(anchored)) == 2


def test_runs_dir_gets_one_display_run_per_fresh_variant(
    anchored: Ledger, bases: dict[str, PairBase], tmp_path: Path
) -> None:
    from trading_system.dashboard.runs import RunStore

    kw: dict[str, Any] = {
        "start": START,
        "end": END,
        "costs": sk.COSTS,
        "settings": SETTINGS,
        "regime_cfg": REGIME,
        "reports_dir": tmp_path,
        "runs_dir": tmp_path / "runs",
        "now": NOW,
    }
    (first,) = screen(anchored, bases, DOC, [_defaults()], **kw)
    (head,), bad = RunStore(tmp_path / "runs").heads()
    assert bad == 0 and head["summary"]["trades"] == len(first.result.one_slot)
    screen(anchored, bases, DOC, [_defaults()], **kw)  # reused: no second file
    assert len(list((tmp_path / "runs").glob("*.json"))) == 1

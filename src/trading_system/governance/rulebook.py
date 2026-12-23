"""The governance rulebook (spec 6.5): every rule in plain words, with its rationale and the
test evidence for it, generated from the rule files.

The text is a pure function of governance.yaml, gate.yaml, the risk values, an optional
calibration result, the replay and the model adoption calibration: no clock and no absolute
paths, so a committed rulebook can be checked against a fresh generation. Evidence is
recomputed here, never taken on the word of a stored ``passed``. Nothing here changes a status,
a signature or a config file."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

from trading_system.config.risk import load_risk_config
from trading_system.evidence.calibration import SignRefused, failed_targets, stored_result
from trading_system.evidence.gate import GATE_CODE_VERSION, GateConfig, load_gate
from trading_system.governance.adoption import (
    AdoptionCalibration,
    calibrate_adoption,
    missed_targets,
)
from trading_system.governance.replay import REPLAY_RUNS, AveragedReplay, averaged_replay
from trading_system.governance.rules import GOVERNANCE_CODE_VERSION, GovernanceRules, load_rules

RULEBOOK_VERSION = "1"


@dataclass(frozen=True)
class RuleText:
    """One value of a rule file: ``path`` is its dotted YAML path, ``words`` a plain-words
    template with ``{value}``."""

    source: Literal["governance", "gate"]
    path: str
    words: str
    rationale: str


@dataclass(frozen=True)
class EvidenceItem:
    name: Literal["gate_calibration", "governance_replay", "model_adoption_calibration"]
    status: Literal["passing", "failing", "missing"]
    lines: list[str]
    sha256: str | None


def _g(path: str, words: str, rationale: str) -> RuleText:
    return RuleText("governance", path, words, rationale)


def _e(path: str, words: str, rationale: str) -> RuleText:
    return RuleText("gate", path, words, rationale)


RULES: tuple[RuleText, ...] = (
    _g(
        "screen.min_trades",
        "the screening trial has at least {value} trades",
        "recommendation (D-74), not in the spec: a spec is not worth a parity run on a handful "
        "of trades",
    ),
    _g(
        "screen.min_expectancy_r",
        "the trial's expectancy is above {value} R",
        "recommendation (D-74), not in the spec: a spec that loses on average in screening goes "
        "no further",
    ),
    _e(
        "parity.min_trade_match",
        "at least this share of trades ({value}) match between screener and Freqtrade on "
        "entry and exit candle",
        "6.3: screener results count only if Freqtrade trades the same way",
    ),
    _e(
        "parity.max_expectancy_diff_r",
        "the two expectancies differ by less than {value} R",
        "6.3: matching candles with different results is not parity",
    ),
    _e(
        "parity.min_trades",
        "parity is measured on at least {value} Freqtrade trades",
        "D-62, the plan's choice, not in the spec: a match share over a few trades proves nothing",
    ),
    _e(
        "sample.min_in_sample_trades",
        "at least {value} in-sample trades, otherwise the verdict is INSUFFICIENT",
        "owner decision D-42 (2026-12-22): a 0.2 R edge cannot be told from luck on fewer",
    ),
    _e(
        "sample.min_holdout_trades",
        "at least {value} holdout trades, otherwise INSUFFICIENT",
        "6.4 item 1: the holdout must be large enough to disagree",
    ),
    _e(
        "sample.max_missing_r_share",
        "at most a share of {value} of the trades may lack R, otherwise INSUFFICIENT",
        "6.4 item 1: trades without R would silently drop out of every statistic",
    ),
    _e(
        "bootstrap.samples",
        "every gate lower bound uses {value} bootstrap samples of whole calendar weeks",
        "6.4 item 2: trades taken together on correlated pairs stay together",
    ),
    _e(
        "bootstrap.seed",
        "the gate's bootstrap seed is {value}",
        "6.4: the same report gives the same verdict",
    ),
    _e(
        "in_sample.stress_fee_multiplier",
        "stressed costs take fees times {value}",
        "6.4 item 2: the edge must survive worse costs than expected",
    ),
    _e(
        "in_sample.stress_slippage_multiplier",
        "stressed costs take slippage times {value}",
        "6.4 item 2: slippage is the least certain cost",
    ),
    _e(
        "in_sample.lower_bound_confidence",
        "the in-sample expectancy lower bound is one-sided at confidence {value}, at stressed "
        "costs",
        "6.4 item 2: a point estimate is not evidence",
    ),
    _e(
        "in_sample.min_lower_bound_r",
        "that bound is above {value} R",
        "6.4 item 2: the edge after costs must be positive",
    ),
    _e(
        "deflation.min_dsr_probability",
        "the Deflated Sharpe Ratio probability is at least {value}",
        "6.4 item 3: the best of many trials looks good by luck",
    ),
    _e(
        "deflation.min_dsr_probability_small_family",
        "for a small family the Deflated Sharpe Ratio probability is at least {value}",
        "6.4 item 3: without a usable PBO the DSR is stricter",
    ),
    _e(
        "deflation.small_family_below",
        "a family is small with fewer than {value} variants; PBO then does not apply",
        "6.4 item 3: PBO needs enough variants to rank",
    ),
    _e(
        "deflation.max_pbo",
        "the Probability of Backtest Overfitting within the family is at most {value}",
        "6.4 item 3: picking the in-sample winner must not be picking noise",
    ),
    _e(
        "deflation.cscv_splits",
        "PBO is computed by CSCV over {value} splits",
        "6.4 item 3: fixed so that PBO cannot be tuned per candidate",
    ),
    _e(
        "deflation.cluster_cut",
        "trials are counted as effectively distinct by clustering their returns with a cut "
        "at {value}",
        "6.3: near-copies must not count as independent trials",
    ),
    _e(
        "holdout.min_expectancy_r",
        "the holdout mean at stressed costs is above {value} R",
        "owner decision D-42 (2026-12-22): unseen data must agree in sign; a lower bound on so "
        "few trades refused most real edges",
    ),
    _e(
        "holdout.max_accesses_per_spec",
        "each spec may look at the holdout {value} time",
        "6.4 item 4: a second look turns the holdout into training data",
    ),
    _e(
        "holdout.max_accesses_per_window",
        "at most {value} holdout looks per window across all families",
        "6.4 item 4: the window cannot be mined",
    ),
    _e(
        "holdout.span_days",
        "the holdout is the most recent {value} days",
        "6.4 item 4: recent data is the closest to what paper trading will see",
    ),
    _e(
        "holdout.roll_days",
        "the holdout window rolls forward every {value} days",
        "6.4 item 4: data that leaves the holdout becomes in-sample data",
    ),
    _e(
        "robustness.window_months",
        "walk-forward windows are {value} months long; a leftover shorter than that joins the "
        "window before it",
        "6.4 item 5: the edge is checked period by period",
    ),
    _e(
        "robustness.min_positive_window_share",
        "at least a share of {value} of the windows is positive",
        "6.4 item 5: one lucky period must not carry the result",
    ),
    _e(
        "robustness.perturbation",
        "each parameter, and each pair of parameters, is moved by plus and minus {value} "
        "(relative)",
        "6.4 item 5: an edge that needs exact parameters is fitted",
    ),
    _e(
        "robustness.min_perturbed_lower_bound_r",
        "every perturbed run keeps a lower bound of at least {value} R",
        "6.4 item 5: neighbouring parameters must not lose",
    ),
    _e(
        "robustness.max_trade_share",
        "no single trade is more than a share of {value} of net in-sample R",
        "6.4 item 5: one outlier is not an edge",
    ),
    _e(
        "robustness.best_pair_out_confidence",
        "without the pair that earned the most, the in-sample lower bound at stressed costs is "
        "one-sided at confidence {value}",
        "owner decision D-42 (2026-12-22): one pair's history is not an edge",
    ),
    _e(
        "robustness.min_best_pair_out_bound_r",
        "that bound is above {value} R; a strategy that trades one pair fails",
        "owner decision D-42 (2026-12-22): the other pairs must earn on their own",
    ),
    _e(
        "one_slot.max_drawdown_share_of_risk_limit",
        "in the one-slot system run, the drawdown of a typical 12 months (median of the rolling "
        "12-month windows) is at most {value} times the risk drawdown limit",
        "owner decision D-42 (2026-12-22): the system needs margin to its drawdown breaker; the "
        "drawdown of a whole history grows with its length",
    ),
    _e(
        "one_slot.lower_bound_confidence",
        "the one-slot expectancy lower bound is one-sided at confidence {value}",
        "6.4 item 7: what would actually be traded must show the edge",
    ),
    _e(
        "one_slot.min_lower_bound_r",
        "that bound is above {value} R",
        "6.4 item 7: one trade at a time, the edge must still be positive",
    ),
    _e(
        "calibration.runs",
        "the gate itself is calibrated with {value} simulated runs per scenario",
        "6.4: thresholds are signed only after they are tested",
    ),
    _e(
        "calibration.max_null_passes",
        "a zero-edge strategy, alone or best of many, passes at most {value} times",
        "6.4: the gate must refuse luck",
    ),
    _e(
        "calibration.max_null_clustered_passes",
        "a zero-edge strategy with bursty, dependent trades passes at most {value} times",
        "6.4: crypto trades cluster, and clusters look like skill",
    ),
    _e(
        "calibration.null_best_of",
        "the best-of scenario picks the best of {value} zero-edge variants",
        "6.4: research tries many variants",
    ),
    _e(
        "calibration.power_edge_r",
        "the power scenario plants a true edge of {value} R",
        "6.4: the gate must also accept a real edge",
    ),
    _e(
        "calibration.power_trades",
        "every calibration scenario has {value} in-sample trades",
        "6.4: the power claim holds for this sample size",
    ),
    _e(
        "calibration.trades_per_year",
        "the simulated strategies close {value} trades a year, in-sample and in the holdout",
        "owner decision D-42 (2026-12-22): the rate sets the length of the history and the "
        "size of the holdout; a slower strategy needs a longer history",
    ),
    _e(
        "calibration.min_power_passes",
        "the planted edge passes at least {value} times",
        "6.4: a gate that refuses everything proves nothing",
    ),
    _g(
        "suspension.min_dry_run_trades",
        "expectancy is judged once there are at least {value} dry-run trades",
        "6.5: fewer trades are too noisy to judge",
    ),
    _g(
        "suspension.method",
        "the expectancy rule is a {value} shortfall tally: after every dry-run trade since the "
        "strategy entered PAPER, the tally adds the bar minus the trade's R and never goes "
        "below zero, so wins before a decay are not banked against the losses after it; the "
        "highest tally since the minimum dry-run trades is judged, so a crossing suspends even "
        "if later wins bring the tally down before the job runs",
        "owner decision D-82 (2026-12-22, redesign): replaces the spec 6.5 percentile rule, "
        "which missed both replay targets; a cumulative mean dilutes a decay with the good "
        "trades before it",
    ),
    _g(
        "suspension.bar_r",
        "each dry-run trade is scored against {value} R",
        "recommendation (D-82): break-even lies between a healthy and a decayed edge whatever "
        "the reference's luck; a decay to about 0 R is rarely caught",
    ),
    _g(
        "suspension.threshold_sd",
        "suspend when the tally is above {value} x the standard deviation of the one-slot "
        "simulation's trade R (equal does not suspend)",
        "recommendation (D-82): the strategy's own simulation sets the scale; tuned on the "
        "replay, where it meets both targets on average over 100 replays (mean 81.46 "
        "detections, 9.42 false suspensions; 43 of 100 seeds pass on their own)",
    ),
    _g(
        "suspension.min_reference_trades",
        "a one-slot reference with fewer than {value} trades, or a trade R standard deviation "
        "that is not above 0, counts as no usable reference and suspends",
        "recommendation (D-82): fail closed; a short reference gives no stable scale",
    ),
    _g(
        "reinstatement.min_forward_trades",
        "at least {value} standalone trades on data that arrived after the suspension",
        "6.5: only forward evidence counts, never the old holdout",
    ),
    _g(
        "reinstatement.lower_bound_confidence",
        "their expectancy lower bound, at stressed costs, is one-sided at confidence {value}",
        "6.5: the forward sample is small, so the confidence is lower than in-sample",
    ),
    _g(
        "reinstatement.min_lower_bound_r",
        "that bound is above {value} R",
        "6.5: coming back requires a positive edge after stressed costs",
    ),
    _g(
        "reinstatement.bootstrap_samples",
        "the forward bound uses {value} bootstrap samples of whole calendar weeks",
        "6.5: the same method as the gate's bounds",
    ),
    _g(
        "reinstatement.seed",
        "the forward bootstrap seed is {value}",
        "6.5: the same trades give the same decision",
    ),
    _g(
        "reinstatement.forward_every_days",
        "the forward test is repeated every {value} days",
        "6.5: new data arrives slowly",
    ),
    _g(
        "retirement.max_suspensions",
        "a strategy is retired when it has been suspended {value} times",
        "6.5: a repeated failure is not bad luck to wait out",
    ),
    _g(
        "retirement.max_suspended_days",
        "a strategy is retired after {value} days suspended",
        "6.5: a suspension does not stay open forever",
    ),
    _g(
        "replay.runs",
        "each replay has {value} decaying and {value} stable runs",
        "6.5: the rules are tested before they are signed",
    ),
    _g(
        "replay.seed",
        f"the {REPLAY_RUNS} replays use seed {{value}} and the {REPLAY_RUNS - 1} seeds after it",
        "6.5: the replay is reproducible",
    ),
    _g("replay.years", "each run covers {value} years", "assumption: long enough to show a decay"),
    _g(
        "replay.trades_per_week",
        "each run has {value} trades per week",
        "assumption: the trading frequency of one slot",
    ),
    _g("replay.win_r", "a winning trade is {value} R", "assumption: a fixed win size"),
    _g("replay.loss_r", "a losing trade is {value} R", "assumption: a fixed stop loss"),
    _g(
        "replay.reference_edge_r",
        "a stable strategy, and the reference, has a true edge of {value} R",
        "6.4: the edge the gate is calibrated to find",
    ),
    _g(
        "replay.decayed_edge_r",
        "a decayed strategy has a true edge of {value} R",
        "assumption: a decay worth catching",
    ),
    _g(
        "replay.decay_after_trades",
        "the decay starts after {value} trades",
        "assumption: the strategy works for a while first",
    ),
    _g(
        "replay.max_trades_to_suspend",
        "a decay is detected if suspension follows within {value} trades",
        "6.5: late detection costs money",
    ),
    _g(
        "replay.min_detections",
        "on average over the replays, at least {value} decaying runs are detected",
        "6.5: the suspension rule must catch decay",
    ),
    _g(
        "replay.max_false_suspensions",
        "on average over the replays, at most {value} stable runs are suspended",
        "6.5: the suspension rule must not stop strategies that work",
    ),
    _g(
        "regime_cells.confidence",
        "a regime cell keeps its own expectancy only if it differs from the other cells at "
        "confidence {value}, Holm-corrected across the strategy's cells; otherwise it is merged",
        "6.6: a regime distinction must be shown, not assumed",
    ),
    _g(
        "regime_cells.min_cell_trades",
        "a cell is tested only with at least {value} in-sample trades in it and in the other cells",
        "6.6, recommendation: a few trades cannot show a difference",
    ),
    _g(
        "models.folds",
        "a model ladder is judged on {value} walk-forward folds",
        "6.6: the model is tested period by period, out of sample",
    ),
    _g(
        "models.min_folds_improved",
        "a model is adopted only if it raises the out-of-sample expectancy lower bound in at "
        "least {value} folds",
        "6.6: provisional, one good period is not evidence",
    ),
    _g(
        "models.embargo_hours",
        "{value} hours are left out between each training range and its test fold",
        "6.6: purged and embargoed splits, so that training does not see the test",
    ),
    _g(
        "models.min_fold_trades",
        "a fold counts only if the model keeps at least {value} trades in it",
        "6.6, recommendation: a model that keeps almost nothing is not judged on the rest",
    ),
    _g(
        "models.lower_bound_confidence",
        "the out-of-sample lower bound of a fold is one-sided at confidence {value}",
        "6.6: a fold is a small sample, so the claim per fold is modest",
    ),
    _g(
        "models.pooled_confidence",
        "over all folds together, the kept trades also beat the trades they are compared with "
        "at one-sided confidence {value}",
        "6.6, owner decision D-92: folds alone adopted 20 of 100 models without skill",
    ),
    _g(
        "models.bootstrap_samples",
        "each bound uses {value} bootstrap samples of whole calendar weeks",
        "6.6: the same method as the gate's bounds",
    ),
    _g(
        "models.seed",
        "the adoption bootstrap seed is {value}",
        "6.6: the same trades give the same decision",
    ),
    _g(
        "models.max_ladders_per_window",
        "at most {value} model ladder per strategy and in-sample window counts",
        "6.6, recommendation: training again until a fold looks better is mining",
    ),
    _g(
        "models.calibration.runs",
        "the adoption test itself (the whole ladder, one independent model per rung) is "
        "calibrated with {value} simulated runs per scenario",
        "6.6: the same calibration rule as the gate",
    ),
    _g(
        "models.calibration.seed",
        "the adoption calibration seed is {value}",
        "6.6: the calibration is reproducible",
    ),
    _g(
        "models.calibration.trades_per_fold",
        "each simulated fold has {value} trades",
        "6.6, assumption: the sample the claim holds for",
    ),
    _g(
        "models.calibration.weeks_per_fold",
        "each simulated fold covers {value} weeks",
        "6.6, assumption: about a quarter",
    ),
    _g(
        "models.calibration.win_r",
        "a simulated winning trade is {value} R",
        "6.6, assumption: a fixed win size",
    ),
    _g(
        "models.calibration.loss_r",
        "a simulated losing trade is {value} R",
        "6.6, assumption: a fixed stop loss",
    ),
    _g(
        "models.calibration.planted_edge_r",
        "in the power scenario half the trades have a true edge of plus {value} R and half of "
        "minus it",
        "6.6, assumption: a difference a filter could find",
    ),
    _g(
        "models.calibration.planted_accuracy",
        "the power scenario's model keeps a good trade with probability {value} and a bad one "
        "with one minus it",
        "6.6, assumption: a model with real but imperfect skill",
    ),
    _g(
        "models.calibration.keep_share",
        "the null scenario's model keeps each trade at random with probability {value}",
        "6.6, assumption: a model with no skill",
    ),
    _g(
        "models.calibration.max_null_adoptions",
        "a model without skill is adopted at most {value} times",
        "6.6: the adoption test must refuse luck",
    ),
    _g(
        "models.calibration.min_power_adoptions",
        "a model that finds the planted edge is adopted at least {value} times",
        "6.6: a test that refuses everything proves nothing",
    ),
)

# Spec 6.5 order: (heading, what happens, the rule paths of the section, further rules that
# have no value of their own).
_SECTIONS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "DRAFT to SCREENED",
        "Automatic once the rules are signed, on the spec's screening trial.",
        ("governance.screen.",),
        (),
    ),
    (
        "SCREENED to CONFIRMED",
        "Automatic on a parity check, recomputed from its counts.",
        ("gate.parity.",),
        (),
    ),
    (
        "CONFIRMED to PAPER",
        "Automatic when the evidence gate passes, recomputed from raw trades. All must hold.",
        (
            "gate.sample.",
            "gate.bootstrap.",
            "gate.in_sample.",
            "gate.deflation.",
            "gate.holdout.",
            "gate.robustness.",
            "gate.one_slot.",
            "gate.calibration.",
        ),
        (
            "Every promotion into PAPER, automatic or the owner's explicit `strategy promote`, "
            "also needs: signed governance rules, a signed gate calibrated for the current "
            "risk values, and the kill switch off.",
            "The gate's parity item judges the newest parity check over exactly the full pair "
            "allowlist; a check over fewer pairs never counts.",
            "The one-slot reference must be computed by the current research engine over "
            "exactly the current pair allowlist; any other counts as missing.",
            "The system comparison of spec 6.4 item 7 is not built (D-44): while any strategy "
            "is PAPER or VALIDATED, no further one is promoted.",
            "A retired spec is never promoted again; a changed spec is a new hash and a new trial.",
        ),
    ),
    (
        "PAPER to SUSPENDED",
        "Automatic. Any one reason is enough.",
        ("governance.suspension.",),
        (
            "Also suspended: on a data failure, on a parity check that fails after entry (same "
            "parity values as above), and without a usable one-slot reference (none, "
            "non-finite R, too few trades, or no spread).",
            "Suspension compares with the newest one-slot reference, whatever engine or pair "
            "set computed it.",
            "Every live or SUSPENDED strategy in the ledger is judged, also when it left the "
            "strategy registry or the registry cannot be read; only registry strategies move "
            "forward.",
        ),
    ),
    (
        "SUSPENDED to PAPER",
        "Automatic on forward evidence only.",
        ("governance.reinstatement.",),
        (
            "Stressed costs are the gate's fee and slippage multipliers above; a forward test "
            "made with other multipliers is not used.",
            "The one-slot reference must be of the current engine over the current pair "
            "allowlist, as for promotion.",
            "The forward test must pass the current rules and the last signed rules.",
            "A suspension the owner forced is never reinstated automatically; the write into "
            "PAPER checks this again.",
        ),
    ),
    (
        "To RETIRED",
        "Automatic on either limit. It is final for that spec.",
        ("governance.retirement.",),
        (),
    ),
    (
        "Test targets for suspension and retirement",
        "What the replay of synthetic trades must show before the rules can be signed.",
        ("governance.replay.",),
        (
            f"Owner decision D-82 (2026-12-22): the rules are judged on the mean over "
            f"{REPLAY_RUNS} independent replays (code constant REPLAY_RUNS, part of the "
            "governance code version), not on one seed; the mean detections must reach the "
            "detection target and the mean false suspensions stay within the false target, "
            "and every retirement check must pass.",
        ),
    ),
    (
        "Regime cells (6.6)",
        "Which regimes (trend and volatility) a strategy's expectancy is kept apart for, from "
        "in-sample trades at stressed costs.",
        ("governance.regime_cells.",),
        (
            "Merged cells share one expectancy. Ranking uses the lower bound of the cell's "
            "group, never the point estimate.",
        ),
    ),
    (
        "Models (6.6)",
        "A model is a trade filter. It moves RESEARCH -> CANDIDATE -> VALIDATED -> ACTIVE on "
        "the adoption test, recomputed from raw trades.",
        ("governance.models.",),
        (
            "A model can only veto a candidate: it never adds one and never changes a stop, "
            "size or score. Without an ACTIVE model the rules alone decide.",
            "Forward model steps need signed rules and open promotion. Retiring a model "
            "reduces risk and needs no signature.",
        ),
    ),
)

_UNSIGNED = (
    "These reduce risk, so they need no signature.",
    "",
    "- Suspension and retirement run with the current governance.yaml and the last signed "
    "rules, and act if either fires: an unsigned edit cannot weaken the suspension and "
    "retirement values of governance.yaml.",
    "- The parity suspension `suspend.parity` uses the current gate.yaml parity values. They "
    "are protected only by the gate's own approval: an unapproved gate freezes promotion, but "
    "suspension keeps using the edited values.",
    "- Without usable rules, a PAPER strategy is suspended (fail closed). Retirement does "
    "not fire while the rules are unusable: a SUSPENDED strategy stays SUSPENDED (it opens no "
    "trades) until the rules are fixed.",
    "- Kill switch: `python -m trading_system governance kill-switch on --reason ...` (the "
    "same as `risk emergency-stop on`) stops all new entries within one candle.",
    "- Forced demotion: the owner can suspend (`governance demote --to SUSPENDED` or "
    "`strategy suspend`, PAPER -> SUSPENDED) or retire (`governance demote --to RETIRED` or "
    "`strategy retire`) a strategy at any time. Forcing an already SUSPENDED strategy records "
    "an owner hold: it is never reinstated automatically.",
    "- Release: `governance release` hands an owner-forced suspension back to the rules, "
    "which still need forward evidence and open promotion to reinstate it.",
    "- An owner-forced suspension still retires by the retirement rules (for example after "
    "`retirement.max_suspended_days` days suspended).",
)

_SIGNING = (
    "- Autonomous promotion of strategies up to PAPER, under the governance values "
    "(`rules_sha256`) and the gate thresholds as they stand at signing "
    "(`gate_thresholds_sha256`, both shown in the header). A change of a governance value, "
    "of the governance code version, or of the gate thresholds freezes promotion until the "
    "owner signs again.",
    "- Model status changes under these rules; a model can only veto a candidate.",
    "- Never LIVE: live trading needs a separate owner authorisation.",
    "- Nothing about risk limits: no limit is set, changed or approved by this signature.",
)


def calibration_evidence(
    path: Path | None, gate: GateConfig, risk_max_drawdown: Decimal, risk_per_trade: Decimal
) -> EvidenceItem:
    """The stored gate calibration, judged again against the current thresholds, risk values
    and targets. Every reason it does not count is one line."""

    def item(
        status: Literal["passing", "failing", "missing"], lines: list[str], sha: str | None
    ) -> EvidenceItem:
        return EvidenceItem("gate_calibration", status, lines, sha)

    if path is None:
        return item("missing", ["no calibration result file given"], None)
    try:
        data = path.read_bytes()
    except OSError as exc:  # the name only: the text must not depend on the machine
        return item("missing", [f"cannot read {path.name}: {type(exc).__name__}"], None)
    sha = hashlib.sha256(data).hexdigest()
    try:
        result = stored_result(json.loads(data))
    except SignRefused as exc:
        return item("failing", [str(exc)], sha)
    except ValueError:
        return item("failing", ["the calibration result is not valid JSON"], sha)
    key = gate.calibration_key(risk_max_drawdown, risk_per_trade)
    lines = []
    if not result.passed:
        lines.append("the calibration result did not pass")
    lines += failed_targets(gate, result)
    if result.thresholds_sha256 != gate.thresholds_sha256():
        lines.append("the calibration result was made for other thresholds")
    elif result.calibration_sha256 != key:
        lines.append("the calibration result was made for other risk values")
    if gate.calibration_sha256 != key:
        lines.append(
            "gate.yaml calibration_sha256 does not match the current thresholds and risk values"
        )
    if lines:
        return item("failing", lines, sha)
    passes = (
        f"zero edge passed {result.null_single_pass} (single), "
        f"{result.null_best_of_50_pass} (best of), {result.null_clustered_pass} (clustered) "
        f"of {result.runs}",
        f"planted edge passed {result.power_pass} of {result.runs}",
    )
    return item("passing", list(passes), sha)


def replay_evidence(result: AveragedReplay, rules: GovernanceRules) -> EvidenceItem:
    """Passing only for a full, passed averaged replay of exactly these rules (D-82)."""
    lines = [
        f"replays: {result.replays} (seeds {result.first_seed} to "
        f"{result.first_seed + result.replays - 1}) of {result.runs} runs each",
        f"mean decaying runs suspended in time: {result.mean_detections:.2f} of {result.runs}",
        f"mean stable runs suspended: {result.mean_false_suspensions:.2f} of {result.runs}",
        f"mean decaying runs suspended before the decay: {result.mean_early_suspensions:.2f}",
        f"replays passing on their own: {result.seeds_passing} of {result.replays}",
    ]
    lines += [
        f"retirement check {name}: {'pass' if ok else 'FAIL'}"
        for name, ok in result.retirement_checks.items()
    ]
    problems = list(result.failed)
    if not result.passed and not problems:
        problems.append("the replay did not pass")
    if result.rules_sha256 != rules.rules_sha256():
        problems.append("the replay was run for other rules")
    if result.runs != rules.replay.runs:
        problems.append(f"the replay ran {result.runs} runs, the rules require {rules.replay.runs}")
    if result.replays != REPLAY_RUNS:
        problems.append(f"the replay was averaged over {result.replays} replays, not {REPLAY_RUNS}")
    if result.first_seed != rules.replay.seed:
        problems.append(
            f"the replays started at seed {result.first_seed}, the rules say {rules.replay.seed}"
        )
    sha = hashlib.sha256(json.dumps(result.to_json(), sort_keys=True).encode()).hexdigest()
    return EvidenceItem(
        "governance_replay", "failing" if problems else "passing", lines + problems, sha
    )


def adoption_evidence(result: AdoptionCalibration, rules: GovernanceRules) -> EvidenceItem:
    """Passing only for a full, passed calibration of exactly these rules. The targets are
    judged again from the counts."""
    lines = [
        f"models without skill adopted: {result.null_adoptions} of {result.runs}",
        f"models that find the planted edge adopted: {result.power_adoptions} of {result.runs}",
    ]
    problems: list[str] = []
    if rules.models is None:
        problems.append("the rules have no models section")
    else:
        target = rules.models.calibration
        problems += missed_targets(target, result.null_adoptions, result.power_adoptions)
        if result.runs != target.runs:
            problems.append(
                f"the adoption calibration ran {result.runs} runs, the rules require {target.runs}"
            )
    if not result.passed and not problems:
        problems.append("the adoption calibration did not pass")
    if result.rules_sha256 != rules.rules_sha256():
        problems.append("the adoption calibration was run for other rules")
    sha = hashlib.sha256(json.dumps(result.to_json(), sort_keys=True).encode()).hexdigest()
    status: Literal["passing", "failing"] = "failing" if problems else "passing"
    return EvidenceItem("model_adoption_calibration", status, lines + problems, sha)


def _adoption_item(rules: GovernanceRules) -> EvidenceItem:
    if rules.models is None:
        lines = ["the rules have no models section"]
        return EvidenceItem("model_adoption_calibration", "missing", lines, None)
    return adoption_evidence(calibrate_adoption(rules), rules)


def _complete(evidence: Sequence[EvidenceItem]) -> bool:
    passing = {item.name for item in evidence if item.status == "passing"}
    needed = {"gate_calibration", "governance_replay", "model_adoption_calibration"}
    return passing == needed and all(item.status == "passing" for item in evidence)


def render(
    rules: GovernanceRules,
    gate: GateConfig,
    risk_max_drawdown: Decimal,
    risk_per_trade: Decimal,
    evidence: Sequence[EvidenceItem],
    calibration_name: str | None,
) -> str:
    """The rulebook as Markdown; the same inputs give the same bytes."""
    values = {"governance": rules.model_dump(mode="json"), "gate": gate.model_dump(mode="json")}
    calibration_sha = next(
        (i.sha256 for i in evidence if i.name == "gate_calibration" and i.sha256), "none"
    )
    header = (
        ("rulebook_version", RULEBOOK_VERSION),
        ("governance_code_version", GOVERNANCE_CODE_VERSION),
        ("rules_sha256", rules.rules_sha256()),
        ("gate_thresholds_sha256", gate.thresholds_sha256()),
        ("gate_code_version", GATE_CODE_VERSION),
        ("calibration_file", calibration_name or "none"),
        ("calibration_sha256_of_file", calibration_sha),
        ("evidence_complete", "true" if _complete(evidence) else "false"),
    )
    lines = [
        "# Governance rulebook",
        "",
        "Generated by `python -m trading_system governance rulebook`; do not edit. The rule "
        "files are `config/intelligence/governance.yaml` and `config/intelligence/gate.yaml`.",
        "",
        "The state machine is an owner decision (spec 6.5). Every value is a recommendation, "
        "provisional until the owner signs it. Evidence results are verified facts about "
        "synthetic data, not about any strategy. Sections cited as 6.x are those of "
        "`docs/superpowers/specs/2026-12-12-autonomous-research-design.md`.",
        "",
        "```",
        *(f"{key}: {value}" for key, value in header),
        "```",
    ]
    for heading, intro, prefixes, extra in _SECTIONS:
        lines += ["", f"## {heading}", "", intro, ""]
        for rule in RULES:
            label = f"{rule.source}.{rule.path}"
            if not label.startswith(prefixes):
                continue
            node = values[rule.source]
            for part in rule.path.split("."):
                node = None if node is None else node[part]
            if node is None:  # a section the rules lack: sign_rules refuses such a file
                continue
            words = rule.words.format(value=node)
            lines.append(f"- {node} — {words} — {rule.rationale} (`{label}`)")
        lines += [f"- {text}" for text in extra]
    lines += ["", "## What always works unsigned", "", *_UNSIGNED, "", "## Evidence", ""]
    lines.append(
        f"A calibration counts only for risk max_drawdown {risk_max_drawdown} and "
        f"risk_per_trade {risk_per_trade}."
    )
    for item in evidence:
        lines += ["", f"### {item.name}: {item.status}", ""]
        lines += [f"- {line}" for line in item.lines]
    lines += ["", "## What signing authorises", "", *_SIGNING]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Rulebook:
    """A generated rulebook with what it was generated from."""

    text: str
    rules_sha256: str
    evidence: list[EvidenceItem]
    complete: bool


def build(config_dir: Path, calibration: Path | None) -> Rulebook:
    """The rulebook of the files in ``config_dir``. Runs the replay and the adoption
    calibration. Unusable rule or risk files raise."""
    rules = load_rules(config_dir / "intelligence" / "governance.yaml")
    gate = load_gate(config_dir / "intelligence" / "gate.yaml")
    risk = load_risk_config(config_dir / "risk" / "provisional.yaml")
    evidence = [
        calibration_evidence(calibration, gate, risk.max_drawdown, risk.risk_per_trade),
        replay_evidence(averaged_replay(rules), rules),
        _adoption_item(rules),
    ]
    name = None if calibration is None else calibration.name
    text = render(rules, gate, risk.max_drawdown, risk.risk_per_trade, evidence, name)
    return Rulebook(text, rules.rules_sha256(), evidence, _complete(evidence))


def generate(config_dir: Path, calibration: Path | None) -> tuple[str, bool]:
    """The rulebook text, and whether its evidence is complete and passing."""
    book = build(config_dir, calibration)
    return book.text, book.complete

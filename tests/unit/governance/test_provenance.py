"""Provenance of research-computed governance evidence (final review F3)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from trading_system.domain.governance import REFERENCE_ENGINE, GovernanceEvidence, trades_digest
from trading_system.evidence.gate import load_gate
from trading_system.governance.provenance import forward_mismatch, reference_mismatch

ROOT = Path(__file__).resolve().parents[3]
STRESS = load_gate(ROOT / "config/intelligence/gate.yaml").in_sample  # fee 2, slippage 3
T0 = datetime(2026, 1, 1, tzinfo=UTC)
ALLOW = ["BTC/USDT", "ETH/USDT"]


def evidence(**over: Any) -> GovernanceEvidence:
    fields: dict[str, Any] = {
        "recorded_at": T0,
        "kind": "one_slot_reference",
        "spec_hash": "a" * 64,
        "strategy_key": "trend-pullback",
        "version": "1.0.0",
        "data_from": T0 - timedelta(days=30),
        "data_to": T0,
        "costs": {},
        "pairs": ["ETH/USDT", "BTC/USDT"],
        "trades": [],
        "trades_sha256": trades_digest([]),
        "engine_version": REFERENCE_ENGINE,
    }
    return GovernanceEvidence(**(fields | over))


def test_reference_of_the_current_engine_over_the_allowlist_is_usable() -> None:
    assert reference_mismatch(evidence(), ALLOW) is None  # order does not matter
    why = reference_mismatch(evidence(engine_version="screener 9.0/governance 11.0"), ALLOW)
    assert why is not None and "screener 9.0" in why
    assert reference_mismatch(evidence(pairs=["BTC/USDT"]), ALLOW) is not None
    assert reference_mismatch(evidence(), [*ALLOW, "SOL/USDT"]) is not None


@pytest.mark.parametrize(
    ("costs", "usable"),
    [
        ({"stress_fee_multiplier": 2.0, "stress_slippage_multiplier": 3.0}, True),
        ({"stress_fee_multiplier": 2, "stress_slippage_multiplier": 3}, True),
        ({"stress_fee_multiplier": 1.5, "stress_slippage_multiplier": 3.0}, False),
        ({"stress_fee_multiplier": 2.0}, False),
        ({}, False),
        ({"stress_fee_multiplier": "2", "stress_slippage_multiplier": "3"}, False),
        ({"stress_fee_multiplier": True, "stress_slippage_multiplier": 3.0}, False),
        ({"stress_fee_multiplier": float("nan"), "stress_slippage_multiplier": 3.0}, False),
    ],
)
def test_forward_test_must_use_the_current_stress(costs: dict[str, Any], usable: bool) -> None:
    forward = evidence(kind="forward_test", costs=costs)
    assert (forward_mismatch(forward, STRESS) is None) is usable

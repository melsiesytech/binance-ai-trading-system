"""Whether research-computed governance evidence was made the way the current settings would
make it (final review F3). Pure functions; nothing here reads a file or the ledger.

- A one-slot reference serves promotion and reinstatement only when the current engine
  (``REFERENCE_ENGINE``) computed it over exactly the current pair allowlist. Suspension still
  uses the newest reference whatever its provenance: a mismatch never removes a floor.
- A forward test serves reinstatement only when its recorded stress multipliers are the
  current ``gate.yaml`` ``in_sample`` ones."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

from trading_system.domain.governance import REFERENCE_ENGINE, GovernanceEvidence
from trading_system.evidence.gate import InSampleGate

STRESS_FIELDS = ("stress_fee_multiplier", "stress_slippage_multiplier")


def reference_mismatch(ref: GovernanceEvidence, allowlist: Sequence[str]) -> str | None:
    """Why ``ref`` may not serve promotion or reinstatement; None when it may."""
    if ref.engine_version != REFERENCE_ENGINE:
        return f"computed by {ref.engine_version!r}, not the current {REFERENCE_ENGINE!r}"
    if sorted(ref.pairs) != sorted(allowlist):
        return "computed over another pair set than the current allowlist"
    return None


def forward_mismatch(forward: GovernanceEvidence, stress: InSampleGate) -> str | None:
    """Why ``forward`` may not serve reinstatement; None when its recorded stress multipliers
    are exactly gate.yaml's current ones."""
    for name in STRESS_FIELDS:
        recorded = forward.costs.get(name)
        expected: Decimal = getattr(stress, name)
        try:
            same = (
                isinstance(recorded, int | float)
                and not isinstance(recorded, bool)
                and Decimal(str(recorded)) == expected
            )
        except InvalidOperation:
            same = False
        if not same:
            return f"its {name} {recorded!r} is not gate.yaml's current {expected}"
    return None

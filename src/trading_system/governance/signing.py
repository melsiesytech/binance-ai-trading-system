"""The owner's signature on the governance rules (``governance sign``).

The rules are signed only when the committed rulebook is a byte-for-byte fresh generation
of the current files and every piece of its evidence passes. The signature is the hash line
in governance.yaml plus a ``governance.signed`` ledger event; if the event cannot be
recorded the file is put back. Nothing here changes a strategy, a limit or the gate, and
only the CLI calls it."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from pathlib import Path

from trading_system.domain.events import SystemEvent
from trading_system.evidence.calibration import set_hash_line
from trading_system.evidence.gate import load_gate
from trading_system.governance import rulebook as rb
from trading_system.governance.rules import (
    SECTIONS_MISSING,
    SIGNED,
    GovernanceRules,
    load_rules,
    signed_payload,
)
from trading_system.persistence.ledger import Ledger

STALE = "rulebook is not current: regenerate it with governance rulebook"


class SignRefused(ValueError):
    """The rules may not be signed; governance.yaml is left as it was."""

    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def sign_rules(
    config_dir: Path,
    rulebook: Path,
    calibration: Path | None,
    ledger: Ledger,
    now: datetime,
) -> str:
    """Write ``approved_sha256`` and record the signed event; returns the rules hash.
    Raises ``SignRefused`` with every reason when anything is not in order."""
    path = config_dir / "intelligence" / "governance.yaml"
    try:
        rules = load_rules(path)
    except Exception as exc:  # rule files hold no secrets
        raise SignRefused([f"governance rules unusable: {type(exc).__name__}: {exc}"]) from exc
    try:
        book = rb.build(config_dir, calibration)
        gate = load_gate(config_dir / "intelligence" / "gate.yaml")
    except Exception as exc:
        raise SignRefused(
            [f"rulebook config unusable, cannot build it: {type(exc).__name__}: {exc}"]
        ) from exc

    data = book.text.encode()
    try:
        current = rulebook.read_bytes() == data
    except OSError:
        current = False
    reasons = [] if current else [STALE]
    if not book.complete:
        failing = [
            f"rulebook evidence is incomplete or failing: {item.name}: {item.status}"
            for item in book.evidence
            if item.status != "passing"
        ]
        reasons += failing or ["rulebook evidence is incomplete or failing"]
    if rules.regime_cells is None or rules.models is None:
        reasons.append(SECTIONS_MISSING)
    # what is signed must be what the rulebook describes, also if a file changed meanwhile
    gate_sha = gate.thresholds_sha256()
    if (
        book.rules_sha256 != rules.rules_sha256()
        or f"\ngate_thresholds_sha256: {gate_sha}\n" not in book.text
    ):
        reasons.append("a rule file changed while signing: run the command again")
    if reasons:
        raise SignRefused(reasons)

    shas = {item.name: item.sha256 for item in book.evidence}
    payload = signed_payload(rules) | {
        "rulebook_sha256": hashlib.sha256(data).hexdigest(),
        "calibration_file_sha256": shas["gate_calibration"],
        # a passing replay item means the replay ran for exactly these rules
        "replay_rules_sha256": book.rules_sha256,
        "gate_thresholds_sha256": gate_sha,
        "adoption_calibration_sha256": shas["model_adoption_calibration"],
    }
    _write_signature(path, rules, payload, ledger, now)
    return rules.rules_sha256()


def _write_signature(
    path: Path,
    rules: GovernanceRules,
    payload: dict[str, object],
    ledger: Ledger,
    now: datetime,
) -> None:
    """The hash line, then the event; the file's old bytes come back if either fails."""
    digest = rules.rules_sha256()
    try:
        newest = ledger.latest_event([SIGNED])
        before = path.read_bytes()
    except Exception as exc:  # type name only: never the database URL
        raise SignRefused([f"nothing signed: {type(exc).__name__}"]) from exc
    # rule_state reads the newest event, so this one must sort after the last
    at = now
    if newest is not None and newest.recorded_at >= now:
        at = newest.recorded_at + timedelta(microseconds=1)
    try:
        set_hash_line(path, "approved_sha256", digest, fields=("approved_sha256",))
        written = load_rules(path)
        if not written.approved_sha256 == written.rules_sha256() == digest:
            raise ValueError("approved_sha256 did not take effect")
        ledger.record(SystemEvent(recorded_at=at, kind=SIGNED, payload=payload))
    except Exception as exc:
        reason = f"signature not recorded, governance.yaml restored: {type(exc).__name__}"
        try:
            path.write_bytes(before)
        except OSError as failed:  # still unsigned: there is no event for the new line
            reason = (
                f"signature not recorded ({type(exc).__name__}) and governance.yaml could not "
                f"be restored ({type(failed).__name__}): set approved_sha256 back by hand"
            )
        raise SignRefused([reason]) from exc

"""``research parity`` fails closed on a strategy that does not say it is confirmable, and
reads its thresholds from gate.yaml."""

from __future__ import annotations

from argparse import Namespace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from trading_system import __main__ as cli

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config"
NOW = datetime(2026, 4, 1, tzinfo=UTC)


class _Silent:
    """A strategy object with no ``confirmable`` attribute."""

    features = ("close",)


def _target(strategy: Any, confirmable: bool | None = None) -> Any:
    if confirmable is None:
        return cli._ParityTarget("k", "1.0.0", "a" * 64, strategy, {}, None)
    return cli._ParityTarget("k", "1.0.0", "a" * 64, strategy, {}, None, confirmable=confirmable)


def test_strategy_without_confirmable_flag_is_not_confirmable() -> None:
    assert _target(_Silent()).confirmable is False


def test_grammar_strategy_flag_is_read_as_is() -> None:
    class Flagged:
        confirmable = True

    class Unflagged:
        confirmable = False

    assert _target(Flagged()).confirmable is True
    assert _target(Unflagged()).confirmable is False


def test_registry_target_is_explicitly_confirmable() -> None:
    args = Namespace(strategy="trend-pullback", spec=None)
    target = cli._parity_target(args, CONFIG)
    assert target.confirmable is True and target.grammar is None


@pytest.mark.parametrize("flag", [None, False])
def test_parity_refuses_when_not_confirmable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: bool | None
) -> None:
    from trading_system.research.screener import trials

    calls: list[str] = []
    monkeypatch.setattr(
        trials, "in_sample_end", lambda ledger, now: datetime(2026, 5, 1, tzinfo=UTC)
    )
    monkeypatch.setattr(cli, "_parity_target", lambda args, config_dir: _target(_Silent(), flag))
    monkeypatch.setattr(cli, "_parity_refused", lambda *a, **k: calls.append("refused") or 1)
    monkeypatch.setattr(cli, "_parity_run", lambda *a, **k: calls.append("run") or 0)

    class _Engine:
        def dispose(self) -> None:
            pass

    monkeypatch.setattr(cli, "_ledger_from_settings", lambda: (object(), _Engine()))
    args = Namespace(
        start=datetime(2026, 1, 1, tzinfo=UTC), to=datetime(2026, 3, 1, tzinfo=UTC), now=NOW
    )
    assert cli._research_parity(args, object(), CONFIG) == 1
    assert calls == ["refused"]


def test_parity_thresholds_come_from_the_gate() -> None:
    from trading_system.evidence.gate import load_gate

    cfg = load_gate(CONFIG / "intelligence" / "gate.yaml")
    assert cli._parity_thresholds(cfg.parity) == {
        "min_trade_match": "0.95",
        "max_expectancy_diff_r": "0.05",
        "min_trades": 30,
    }
    edited = cfg.parity.model_copy(update={"min_trades": 50})
    assert cli._parity_thresholds(edited)["min_trades"] == 50

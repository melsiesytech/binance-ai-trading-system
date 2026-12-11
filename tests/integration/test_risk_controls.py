import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine

from trading_system.__main__ import main
from trading_system.domain.events import SystemEvent
from trading_system.domain.portfolio import PortfolioSnapshot
from trading_system.persistence.db import make_engine
from trading_system.persistence.ledger import Ledger
from trading_system.risk import controls

T0 = datetime(2026, 12, 1, 12, tzinfo=UTC)
_ENGINES: list[Engine] = []


@pytest.fixture(autouse=True)
def _dispose_engines() -> Iterator[None]:
    yield
    while _ENGINES:
        _ENGINES.pop().dispose()


def _ledger(url: str) -> Ledger:
    engine = make_engine(url)
    _ENGINES.append(engine)
    return Ledger(engine)


def test_default_clear(ledger_url: str) -> None:
    ledger = _ledger(ledger_url)
    assert controls.emergency_stop_active(ledger) is False
    assert controls.breaker_latched(ledger) is False


def test_emergency_stop_survives_restart(ledger_url: str) -> None:
    controls.set_emergency_stop(_ledger(ledger_url), True, "manual test", T0)
    assert controls.emergency_stop_active(_ledger(ledger_url)) is True  # new instance
    controls.set_emergency_stop(_ledger(ledger_url), False, "all clear", T0 + timedelta(minutes=1))
    assert controls.emergency_stop_active(_ledger(ledger_url)) is False


def test_newest_event_wins_even_at_same_time(ledger_url: str) -> None:
    ledger = _ledger(ledger_url)
    controls.set_emergency_stop(ledger, True, "a", T0)
    ev = controls.set_emergency_stop(ledger, False, "b", T0)  # same clock reading
    assert ev.recorded_at > T0
    assert controls.emergency_stop_active(ledger) is False


@pytest.mark.parametrize("reason", ["", "   "])
def test_reason_required(ledger_url: str, reason: str) -> None:
    ledger = _ledger(ledger_url)
    with pytest.raises(controls.ControlError):
        controls.set_emergency_stop(ledger, True, reason, T0)
    controls.trip_breaker(ledger, "drawdown 6%", T0, {"drawdown": "0.06"})
    with pytest.raises(controls.ControlError):
        controls.reset_breaker(ledger, reason, T0)


def _snapshot(ledger: Ledger, at: datetime, equity: str) -> PortfolioSnapshot:
    return ledger.record(
        PortfolioSnapshot(
            recorded_at=at,
            as_of=at,
            cash=equity,
            positions_value="0",
            equity=equity,
            available_cash=equity,
            realised_pnl="0",
            unrealised_pnl="0",
            fees_paid="0",
            peak_equity="100",
            day_start_equity="100",
            week_start_equity="100",
            open_positions=0,
            state_consistent=True,
        )
    )


def test_breaker_trip_and_reset(ledger_url: str) -> None:
    ledger = _ledger(ledger_url)
    _snapshot(ledger, T0 - timedelta(hours=2), "95")
    _snapshot(ledger, T0 - timedelta(hours=1), "94.5")
    ev = controls.trip_breaker(ledger, "drawdown 6%", T0, {"drawdown": "0.06"})
    assert ev.kind == "risk.breaker.tripped"
    assert ev.payload["drawdown"] == "0.06"
    assert controls.breaker_latched(_ledger(ledger_url)) is True
    reset = controls.reset_breaker(ledger, "reviewed losses", T0 + timedelta(hours=1))
    assert reset.payload["reason"] == "reviewed losses"
    assert reset.payload["peak_baseline"] == "94.5"  # D-27: newest snapshot's equity
    assert controls.breaker_latched(ledger) is False
    assert controls.peak_baseline_after(ledger, None) == Decimal("94.5")
    assert controls.peak_baseline_after(ledger, T0) == Decimal("94.5")
    assert controls.peak_baseline_after(ledger, T0 + timedelta(hours=1)) is None


def test_reset_without_snapshot_refused(ledger_url: str) -> None:
    ledger = _ledger(ledger_url)
    controls.trip_breaker(ledger, "drawdown 6%", T0, {"drawdown": "0.06"})
    with pytest.raises(controls.ControlError, match="snapshot"):
        controls.reset_breaker(ledger, "reviewed", T0 + timedelta(hours=1))
    assert controls.breaker_latched(ledger) is True


def test_no_reset_means_no_baseline(ledger_url: str) -> None:
    ledger = _ledger(ledger_url)
    assert controls.peak_baseline_after(ledger, None) is None
    ledger.record(
        SystemEvent(recorded_at=T0, kind=controls.BREAKER_RESET, payload={"reason": "before D-27"})
    )
    assert controls.peak_baseline_after(ledger, None) is None


def test_baseline_is_canonical(ledger_url: str) -> None:
    ledger = _ledger(ledger_url)
    _snapshot(ledger, T0 - timedelta(hours=1), "100")
    controls.trip_breaker(ledger, "drawdown", T0, {"drawdown": "0.06"})
    assert (
        controls.reset_breaker(ledger, "ok", T0 + timedelta(seconds=1)).payload["peak_baseline"]
        == "100"
    )


def test_reset_without_trip_refused(ledger_url: str) -> None:
    with pytest.raises(controls.ControlError):
        controls.reset_breaker(_ledger(ledger_url), "nothing to reset", T0)


def test_unreadable_ledger_fails_closed(tmp_path: Path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'missing' / 'x.db'}")
    _ENGINES.append(engine)
    ledger = Ledger(engine)
    assert controls.emergency_stop_active(ledger) is True
    assert controls.breaker_latched(ledger) is True
    assert controls.status(ledger)["readable"] is False


def _cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, url: str, *argv: str) -> int:
    monkeypatch.chdir(tmp_path)  # no .env
    monkeypatch.setenv("DATABASE_URL", url)
    return main(["risk", *argv])


def test_cli(
    ledger_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _cli(monkeypatch, tmp_path, ledger_url, "status") == 0
    assert json.loads(capsys.readouterr().out) == {
        "readable": True,
        "emergency_stop": False,
        "breaker_latched": False,
    }
    assert _cli(monkeypatch, tmp_path, ledger_url, "emergency-stop", "on", "--reason", "test") == 0
    assert json.loads(capsys.readouterr().out)["event"] == "risk.emergency_stop.set"
    assert _cli(monkeypatch, tmp_path, ledger_url, "status") == 0
    assert json.loads(capsys.readouterr().out)["emergency_stop"] is True
    assert _cli(monkeypatch, tmp_path, ledger_url, "breaker-reset", "--reason", "x") == 1
    assert "error" in json.loads(capsys.readouterr().out)
    assert _cli(monkeypatch, tmp_path, ledger_url, "emergency-stop", "off", "--reason", " ") == 1
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        _cli(monkeypatch, tmp_path, ledger_url, "emergency-stop", "off")
    assert exc.value.code == 2


def test_cli_reset_reports_the_new_peak(
    ledger_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ledger = _ledger(ledger_url)
    controls.trip_breaker(ledger, "drawdown", T0, {"drawdown": "0.06"})
    assert _cli(monkeypatch, tmp_path, ledger_url, "breaker-reset", "--reason", "x") == 1
    assert "snapshot" in json.loads(capsys.readouterr().out)["error"]
    _snapshot(ledger, T0, "93.25")
    assert _cli(monkeypatch, tmp_path, ledger_url, "breaker-reset", "--reason", "x") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["event"] == "risk.breaker.reset" and out["peak_baseline"] == "93.25"


def test_cli_status_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    url = f"sqlite:///{tmp_path / 'missing' / 'x.db'}"
    assert _cli(monkeypatch, tmp_path, url, "status") == 1
    out = json.loads(capsys.readouterr().out)
    assert out["emergency_stop"] is True and out["breaker_latched"] is True

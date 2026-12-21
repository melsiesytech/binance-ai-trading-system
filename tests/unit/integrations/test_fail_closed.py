import io

import pytest
import structlog

from trading_system.core.logging import configure_logging
from trading_system.integrations.freqtrade.fail_closed import fail_closed


@fail_closed(False)
def _raises(exc: BaseException) -> bool:
    raise exc


@fail_closed(0.0)
def _ok(x: float) -> float:
    return x * 2


def test_returns_default_on_exception() -> None:
    assert _raises(RuntimeError("boom")) is False


@pytest.mark.parametrize("exc", [ValueError(), KeyError("k"), MemoryError(), RecursionError()])
def test_any_exception_subclass_fails_closed(exc: Exception) -> None:
    assert _raises(exc) is False


def test_returns_value_when_ok() -> None:
    assert _ok(1.5) == 3.0


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(0), GeneratorExit()])
def test_shutdown_signals_propagate(exc: BaseException) -> None:
    with pytest.raises(type(exc)):
        _raises(exc)


def test_logs_event_without_secret_values() -> None:
    s = io.StringIO()
    configure_logging("INFO", stream=s)
    assert _raises(RuntimeError("token=abc123 failed")) is False
    out = s.getvalue()
    assert "fail_closed_triggered" in out
    assert "_raises" in out
    assert "RuntimeError" in out
    assert "abc123" not in out
    structlog.reset_defaults()


def test_counts_each_caught_error() -> None:
    from trading_system.integrations.freqtrade import fail_closed as fc

    name = _raises.__qualname__
    before = fc.triggered().get(name, 0)
    _raises(ValueError("x"))
    _raises(ValueError("y"))
    _ok(1.0)
    assert fc.triggered()[name] == before + 2
    assert _ok.__qualname__ not in fc.triggered()

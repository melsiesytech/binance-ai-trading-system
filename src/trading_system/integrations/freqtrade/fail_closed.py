"""Fail-closed wrapper for Freqtrade strategy callbacks.

Freqtrade's own callback wrapper fails OPEN (an exception in confirm_trade_entry means
"enter"; in custom_stake_amount it means "use the proposed stake"). Every call from the
adapter into our decision code goes through this decorator instead, so an error means
"no trade". Only ``Exception`` is caught: shutdown signals (KeyboardInterrupt,
SystemExit, GeneratorExit, CancelledError) propagate so Freqtrade can stop cleanly —
which also means no order is placed. See ADR-0001.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import structlog

_log = structlog.get_logger(__name__)


def fail_closed[**P, T](default: T) -> Callable[[Callable[P, T]], Callable[P, T]]:
    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                _log.error(
                    "fail_closed_triggered",
                    function=func.__qualname__,
                    error_type=type(exc).__name__,
                    error=str(exc),
                    returned=repr(default),
                )
                return default

        return wrapper

    return decorator

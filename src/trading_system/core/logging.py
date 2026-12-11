"""Structured JSON logging with secret redaction.

Redaction runs after exception formatting and before rendering, so secrets in
event text, nested values, URLs and tracebacks are masked before anything is written.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import MutableMapping
from typing import Any, TextIO

import structlog

MASK = "***"
_WORDS = r"(?:key|secret|token|password|passphrase|signature|authorization)"
SENSITIVE_KEY_PATTERN = re.compile(_WORDS, re.I)
# scheme://[user]:password@host — password may contain '@' (greedy up to the last '@' before '/')
_URL_USERINFO = re.compile(r"(\b[a-zA-Z][\w+.-]*://[^:/@\s]*:)([^/\s]+)(@)")
# key=value, key: value, "key": "value", 'key': 'value', Authorization: Bearer value
_KEY_VALUE = re.compile(
    rf"(?i)([\w-]*{_WORDS}[\w-]*[\"']?)(\s*[=:]\s*)((?:bearer|basic|token)\s+)?([\"']?)([^\s,;&\"'}}]+)"
)
_PRIMITIVES = (int, float, bool, type(None))


def _redact_text(text: str) -> str:
    text = _URL_USERINFO.sub(rf"\g<1>{MASK}\g<3>", text)
    return _KEY_VALUE.sub(rf"\g<1>\g<2>\g<3>\g<4>{MASK}", text)


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, dict):
        return {
            k: MASK if SENSITIVE_KEY_PATTERN.search(str(k)) else _redact_value(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [_redact_value(v) for v in value]
    if isinstance(value, _PRIMITIVES):
        return value
    # Anything else (exceptions, sets, arbitrary objects) is rendered to text here,
    # so the renderer never calls repr() on an unredacted object.
    return _redact_text(repr(value))


def redact(_: Any, __: str, event_dict: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    """structlog processor: mask sensitive keys and secrets embedded in strings."""
    for k in list(event_dict):
        if SENSITIVE_KEY_PATTERN.search(k):
            event_dict[k] = MASK
        else:
            event_dict[k] = _redact_value(event_dict[k])
    return event_dict


def configure_logging(level: str, stream: TextIO | None = None) -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            redact,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level)),
        logger_factory=structlog.PrintLoggerFactory(file=stream or sys.stdout),
        cache_logger_on_first_use=False,
    )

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
_URL_USERINFO = re.compile(r"(\b[a-zA-Z][\w+.-]*://[^:/@\s]+:)([^@\s]+)(@)")
_KEY_VALUE = re.compile(rf"(?i)\b([\w-]*{_WORDS}[\w-]*)(\s*[=:]\s*)([^\s,;&\"']+)")


def _redact_text(text: str) -> str:
    text = _URL_USERINFO.sub(rf"\g<1>{MASK}\g<3>", text)
    return _KEY_VALUE.sub(rf"\g<1>\g<2>{MASK}", text)


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, dict):
        return {
            k: MASK if SENSITIVE_KEY_PATTERN.search(str(k)) else _redact_value(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return type(value)(_redact_value(v) for v in value)
    return value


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

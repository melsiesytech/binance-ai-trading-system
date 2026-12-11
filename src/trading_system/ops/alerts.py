"""Alerts: what the owner is told, and how.

Telegram is send-only: the ops service calls ``sendMessage`` and never reads updates, so
nobody can command the bot through it. The token and chat id come from ``.env`` only and
are never logged. Without them, alerts go to the log. ``Alerter`` sends a health check
once when it changes state, a "resolved" note when it recovers, and repeats a check that
is still failing after ``repeat_after``."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol

import structlog

Level = Literal["info", "warning", "critical"]
CheckLevel = Literal["ok", "warning", "critical"]
TEXT_MAX = 3500
_ICON = {"info": "🟢 INFO", "warning": "🟠 WARNING", "critical": "🔴 CRITICAL"}
_log = structlog.get_logger("ops.alerts")


@dataclass(frozen=True)
class Alert:
    level: Level
    key: str
    """Stable identity for de-duplication, such as ``health.database``."""
    text: str


@dataclass(frozen=True)
class CheckState:
    level: CheckLevel
    detail: str


class AlertSink(Protocol):
    def send(self, alert: Alert) -> bool: ...


class LogSink:
    def send(self, alert: Alert) -> bool:
        _log.warning("alert", level=alert.level, key=alert.key, text=alert.text)
        return True


def _post_json(url: str, body: dict[str, Any]) -> int:  # pragma: no cover - network
    request = urllib.request.Request(  # noqa: S310 - fixed https URL
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=15) as resp:  # noqa: S310
        return int(resp.status)


class TelegramSink:
    def __init__(
        self,
        token: str,
        chat_id: str,
        post: Callable[[str, dict[str, Any]], int] = _post_json,
    ) -> None:
        self._token = token
        self._chat_id = chat_id
        self._post = post

    def __repr__(self) -> str:
        return "TelegramSink(token=***)"

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> TelegramSink | None:
        token, chat = env.get("TELEGRAM_BOT_TOKEN", ""), env.get("TELEGRAM_CHAT_ID", "")
        return cls(token, chat) if token and chat else None

    def send(self, alert: Alert) -> bool:
        body = {
            "chat_id": self._chat_id,
            "text": f"{_ICON[alert.level]} {alert.text}"[:4000],
            "disable_web_page_preview": True,
        }
        try:
            status = self._post(f"https://api.telegram.org/bot{self._token}/sendMessage", body)
        except Exception as exc:  # type name only: the URL holds the token
            _log.error("telegram_send_failed", error=type(exc).__name__, key=alert.key)
            return False
        if status != 200:
            _log.error("telegram_send_failed", status=status, key=alert.key)
            return False
        return True


class Alerter:
    def __init__(self, sink: AlertSink, repeat_after: timedelta) -> None:
        self._sink = sink
        self._repeat = repeat_after
        self._state: dict[str, CheckLevel] = {}
        self._sent_at: dict[str, datetime] = {}

    def send(self, alert: Alert) -> bool:
        bounded = Alert(alert.level, alert.key, alert.text[:TEXT_MAX])
        if self._sink.send(bounded):
            return True
        LogSink().send(bounded)  # never lost: at least in the log
        return False

    def observe(self, key: str, state: CheckState, now: datetime) -> None:
        before = self._state.get(key)
        if state.level == "ok":
            self._state[key] = "ok"
            if before not in (None, "ok"):
                self.send(Alert("info", key, f"Resolved: {key} is ok again."))
            self._sent_at.pop(key, None)
            return
        sent = self._sent_at.get(key)
        changed = before != state.level
        if changed or sent is None:
            text = f"{key}: {state.detail}"
        elif now - sent >= self._repeat:
            text = f"Still failing: {key}: {state.detail}"
        else:
            return
        self._state[key] = state.level
        if self.send(Alert(state.level, key, text)):
            self._sent_at[key] = now
        else:
            self._sent_at.pop(key, None)  # retried on the next observation

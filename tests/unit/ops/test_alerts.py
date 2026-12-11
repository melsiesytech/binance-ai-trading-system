"""Alerts: Telegram is send-only, never leaks its token, and the owner hears about a
failing check once, when it recovers, and again only if it is still failing later."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from structlog.testing import capture_logs

from trading_system.ops.alerts import Alert, Alerter, CheckState, LogSink, TelegramSink

T0 = datetime(2026, 12, 11, 12, tzinfo=UTC)
TOKEN = "123456:SECRET-token-value"


class Recorder:
    def __init__(self, ok: bool = True) -> None:
        self.sent: list[Alert] = []
        self.ok = ok

    def send(self, alert: Alert) -> bool:
        self.sent.append(alert)
        return self.ok


def test_telegram_posts_chat_id_and_text_only() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def post(url: str, body: dict[str, Any]) -> int:
        calls.append((url, body))
        return 200

    sink = TelegramSink(TOKEN, "42", post=post)
    assert sink.send(Alert("critical", "health.database", "Database unreachable"))
    ((url, body),) = calls
    assert url == f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    assert set(body) == {"chat_id", "text", "disable_web_page_preview"}
    assert body["chat_id"] == "42" and body["text"].startswith("🔴 CRITICAL")
    assert "Database unreachable" in body["text"] and len(body["text"]) <= 4000


def test_telegram_failure_is_logged_without_the_token() -> None:
    def post(url: str, body: dict[str, Any]) -> int:
        raise OSError(f"cannot reach {url}")

    sink = TelegramSink(TOKEN, "42", post=post)
    with capture_logs() as logs:
        assert sink.send(Alert("warning", "k", "x")) is False
    text = json.dumps(logs)
    assert TOKEN not in text and "SECRET" not in text
    assert "telegram" in text.lower()


def test_telegram_needs_both_settings() -> None:
    assert TelegramSink.from_env({}) is None
    assert TelegramSink.from_env({"TELEGRAM_BOT_TOKEN": TOKEN}) is None
    assert TelegramSink.from_env({"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "42"})
    assert "SECRET" not in repr(TelegramSink(TOKEN, "42"))


def test_log_sink_always_succeeds() -> None:
    with capture_logs() as logs:
        assert LogSink().send(Alert("info", "k", "hello"))
    assert "hello" in json.dumps(logs)


def test_state_changes_are_sent_once_and_recovery_is_announced() -> None:
    rec = Recorder()
    a = Alerter(rec, repeat_after=timedelta(hours=6))
    a.observe("health.database", CheckState("critical", "unreachable"), T0)
    a.observe("health.database", CheckState("critical", "unreachable"), T0 + timedelta(minutes=5))
    a.observe("health.database", CheckState("ok", ""), T0 + timedelta(minutes=10))
    a.observe("health.database", CheckState("ok", ""), T0 + timedelta(minutes=15))
    assert [(s.level, s.key) for s in rec.sent] == [
        ("critical", "health.database"),
        ("info", "health.database"),
    ]
    assert "resolved" in rec.sent[1].text.lower()


def test_still_failing_check_repeats_after_the_window() -> None:
    rec = Recorder()
    a = Alerter(rec, repeat_after=timedelta(hours=6))
    for minutes in range(0, 6 * 60 + 10, 5):
        a.observe("health.bot", CheckState("critical", "down"), T0 + timedelta(minutes=minutes))
    assert len(rec.sent) == 2 and "still" in rec.sent[1].text.lower()


def test_first_ok_is_silent_and_level_change_is_sent() -> None:
    rec = Recorder()
    a = Alerter(rec, repeat_after=timedelta(hours=6))
    a.observe("k", CheckState("ok", ""), T0)
    a.observe("k", CheckState("warning", "old"), T0)
    a.observe("k", CheckState("critical", "older"), T0)
    assert [s.level for s in rec.sent] == ["warning", "critical"]


def test_failed_send_falls_back_to_log_and_is_retried() -> None:
    rec = Recorder(ok=False)
    a = Alerter(rec, repeat_after=timedelta(hours=6))
    with capture_logs() as logs:
        a.observe("k", CheckState("critical", "down"), T0)
    assert "down" in json.dumps(logs)
    rec.ok = True
    a.observe("k", CheckState("critical", "down"), T0 + timedelta(minutes=5))
    assert len(rec.sent) == 2  # not marked as delivered, so sent again


def test_alert_text_is_bounded() -> None:
    rec = Recorder()
    Alerter(rec, repeat_after=timedelta(hours=1)).send(Alert("info", "k", "x" * 10_000))
    assert len(rec.sent[0].text) <= 3500
    assert json.dumps(rec.sent[0].text)  # plain text

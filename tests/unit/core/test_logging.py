import io
import json

import pytest
import structlog

from trading_system.core.logging import configure_logging


@pytest.fixture
def stream() -> io.StringIO:
    s = io.StringIO()
    configure_logging("INFO", stream=s)
    return s


def _lines(stream: io.StringIO) -> list[dict[str, object]]:
    return [json.loads(line) for line in stream.getvalue().splitlines() if line]


def test_output_is_json_with_utc_timestamp(stream: io.StringIO) -> None:
    structlog.get_logger().info("hello", n=1)
    (event,) = _lines(stream)
    assert event["event"] == "hello"
    assert event["level"] == "info"
    ts = str(event["timestamp"])
    assert ts.endswith("Z") or ts.endswith("+00:00")


def test_level_filtering() -> None:
    s = io.StringIO()
    configure_logging("WARNING", stream=s)
    structlog.get_logger().info("quiet")
    assert s.getvalue() == ""


def test_sensitive_keys_redacted(stream: io.StringIO) -> None:
    structlog.get_logger().info(
        "x", api_key="AKIA123", nested={"secret": "s3", "ok": [{"Token": "t0"}]}
    )
    out = stream.getvalue()
    assert "AKIA123" not in out and "s3" not in out and "t0" not in out
    assert "***" in out


def test_url_credentials_redacted(stream: io.StringIO) -> None:
    structlog.get_logger().info("db", url="postgresql+psycopg://u:hunter2@h:5432/db")
    out = stream.getvalue()
    assert "hunter2" not in out
    assert "postgresql+psycopg://u:***@h:5432/db" in out


def test_key_value_text_redacted(stream: io.StringIO) -> None:
    structlog.get_logger().info("msg api_secret=abc999 and password: pw777 ok")
    out = stream.getvalue()
    assert "abc999" not in out and "pw777" not in out


def test_exception_text_redacted(stream: io.StringIO) -> None:
    try:
        raise ValueError("token=abc123 failed")
    except ValueError:
        structlog.get_logger().exception("boom")
    out = stream.getvalue()
    assert "abc123" not in out
    assert "ValueError" in out


class _Obj:
    def __repr__(self) -> str:
        return "C(token=tok555)"


@pytest.mark.parametrize(
    "kwargs, secret",
    [
        ({"err": ValueError("postgresql://u:hunter2e@h/db")}, "hunter2e"),
        ({"o": _Obj()}, "tok555"),
        ({"s": {"password=setpw1"}}, "setpw1"),
        ({"t": 'password="hunter2a"'}, "hunter2a"),
        ({"t": str({"password": "dictpw2"})}, "dictpw2"),
        ({"t": '{"api_secret": "jsonpw3"}'}, "jsonpw3"),
        ({"t": "Authorization: Bearer hunter2i"}, "hunter2i"),
        ({"t": "redis://:hunter2d@host:6379"}, "hunter2d"),
        ({"t": "postgresql://u:p@ss3@host/db"}, "ss3"),
    ],
)
def test_secret_forms_redacted(stream: io.StringIO, kwargs: dict[str, object], secret: str) -> None:
    structlog.get_logger().info("x", **kwargs)
    assert secret not in stream.getvalue()


def test_namedtuple_does_not_crash(stream: io.StringIO) -> None:
    from collections import namedtuple

    Pair = namedtuple("Pair", "base quote")
    structlog.get_logger().info("x", pair=Pair("BTC", "USDT"))
    assert "BTC" in stream.getvalue()

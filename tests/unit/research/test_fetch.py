from __future__ import annotations

import http.client
import io
import urllib.error
from email.message import Message
from typing import Any

import pytest

from trading_system.research.data import fetch
from trading_system.research.data.fetch import FetchError, NotFound, http_fetch

URL = "https://data.example/x.zip"


class Server:
    """Answers ``urlopen`` calls from a list: an exception is raised, bytes are the body."""

    def __init__(self, *answers: BaseException | bytes) -> None:
        self.answers = list(answers)
        self.timeouts: list[float] = []

    def __call__(self, request: Any, timeout: float) -> io.BytesIO:
        self.timeouts.append(timeout)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return io.BytesIO(answer)


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(fetch.time, "sleep", slept.append)
    return slept


def _serve(monkeypatch: pytest.MonkeyPatch, *answers: BaseException | bytes) -> Server:
    server = Server(*answers)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", server)
    return server


def _status(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(URL, code, "x", Message(), None)


def test_stalled_connection_is_given_up_after_ten_seconds_and_tried_again(
    monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    server = _serve(monkeypatch, TimeoutError("timed out"), b"data")
    assert http_fetch(URL) == b"data"
    assert server.timeouts == [10.0, 10.0] and waits == [1]


def test_body_cut_short_is_tried_again(monkeypatch: pytest.MonkeyPatch, waits: list[float]) -> None:
    _serve(monkeypatch, http.client.IncompleteRead(b"da"), b"data")
    assert http_fetch(URL) == b"data"


def test_gives_up_after_six_attempts(monkeypatch: pytest.MonkeyPatch, waits: list[float]) -> None:
    server = _serve(monkeypatch, *[TimeoutError("timed out")] * 7)
    with pytest.raises(FetchError, match="timed out"):
        http_fetch(URL)
    assert len(server.timeouts) == 6 and waits == [1, 2, 4, 8, 16]


def test_not_found_is_not_tried_again(monkeypatch: pytest.MonkeyPatch, waits: list[float]) -> None:
    server = _serve(monkeypatch, _status(404), b"data")
    with pytest.raises(NotFound):
        http_fetch(URL)
    assert len(server.timeouts) == 1 and waits == []


def test_server_error_is_tried_again(monkeypatch: pytest.MonkeyPatch, waits: list[float]) -> None:
    _serve(monkeypatch, _status(503), b"data")
    assert http_fetch(URL) == b"data"


def test_plain_http_is_refused() -> None:
    with pytest.raises(FetchError, match="non-https"):
        http_fetch("http://data.example/x.zip")

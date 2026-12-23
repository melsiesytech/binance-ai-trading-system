from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pytest

from dashboard.test_runs import document, trade
from trading_system.dashboard.runs import write_run
from trading_system.dashboard.server import page, serve, snapshot_page
from trading_system.dashboard.state import Dashboard

DOC = document(trade(1, -2.0, strategy="</script><b>x"))


@pytest.fixture
def dash(tmp_path: Path) -> Dashboard:
    write_run(tmp_path / "runs", DOC)
    return Dashboard(tmp_path, tmp_path / "none.sqlite", 100.0)


@pytest.fixture
def port(dash: Dashboard) -> Iterator[int]:
    server = serve(dash, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def ask(port: int, path: str, method: str = "GET", host: str | None = None) -> tuple[int, Any, str]:
    con = HTTPConnection("127.0.0.1", port, timeout=5)
    con.request(method, path, headers={} if host is None else {"Host": host})
    res = con.getresponse()
    out = res.status, res.headers, res.read().decode()
    con.close()
    return out


def test_page_and_data(port: int) -> None:
    status, headers, body = ask(port, "/")
    assert status == 200 and body == page()
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert "Access-Control-Allow-Origin" not in headers
    state = json.loads(ask(port, "/api/state")[2])
    assert [r["id"] for r in state["runs"]] == [DOC["id"]] and state["problems"] == []
    assert json.loads(ask(port, f"/api/run?id={DOC['id']}")[2]) == DOC
    assert ask(port, "/healthz")[0] == 200


@pytest.mark.parametrize("path", ["/api/run", "/api/run?id=../../x", "/x", "/runs/", "/.env"])
def test_unknown_paths(port: int, path: str) -> None:
    assert ask(port, path)[0] == 404


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
def test_read_only(port: int, method: str) -> None:
    assert ask(port, "/api/state", method)[0] == 501


@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example", "", "192.168.1.5:8090"])
def test_other_host_names_are_refused(port: int, host: str) -> None:
    assert ask(port, "/api/state", host=host)[0] == 403


def test_localhost_is_accepted(port: int) -> None:
    assert ask(port, "/healthz", host="localhost:8090")[0] == 200


def test_snapshot_holds_its_data_and_cannot_be_broken_out_of(dash: Dashboard) -> None:
    html = snapshot_page(dash)
    assert html.count("</script>") == 1
    found = re.search(r"const SNAP=(\{.*\});\n", html)
    assert found is not None
    data = json.loads(found[1])
    assert data["runs"][DOC["id"]]["trades"][0]["strategy"] == "</script><b>x"


def test_page_loads_nothing_from_outside_and_builds_no_markup_from_data() -> None:
    text = page()
    assert not re.search(r"""(src|href)=["']?(https?:)?//""", text)
    assert "innerHTML" not in text and "insertAdjacentHTML" not in text

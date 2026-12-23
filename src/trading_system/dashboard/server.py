"""A small HTTP server for the page: GET only, no control over anything. Compose publishes it
on 127.0.0.1; the Host check also refuses a website that points its own name at this machine.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import parse_qs, urlsplit

import structlog

from trading_system.dashboard.state import Dashboard

_HOST = re.compile(r"^(127\.0\.0\.1|localhost)(:\d{1,5})?$")
_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
        "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    ),
}
_log = structlog.get_logger(__name__)
_SLOT = "/*SNAPSHOT*/null"


def page() -> str:
    return files("trading_system.dashboard").joinpath("page.html").read_text(encoding="utf-8")


def snapshot_page(dash: Dashboard) -> str:
    """The page with its data inside, as one file that opens without a server. It does not
    refresh, and says so."""
    state = dash.state()
    runs = {r["id"]: dash.runs.load(r["id"]) for r in state["runs"]}
    data = {"state": state, "runs": runs, "made": datetime.now(UTC).isoformat()}
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    # "<" cannot end the script element or open a comment inside it
    html = page()
    if html.count(_SLOT) != 1:
        raise RuntimeError("page.html has no snapshot slot")
    return html.replace(_SLOT, text.replace("<", "\\u003c"))


def make_handler(dash: Dashboard) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "dashboard"
        sys_version = ""
        timeout = 30

        def _send(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            for name, value in _HEADERS.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, value: Any) -> None:
            body = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
            self._send(status, "application/json", body)

        def do_GET(self) -> None:  # noqa: N802 - name set by http.server
            if not _HOST.fullmatch(self.headers.get("Host", "")):
                self._json(403, {"error": "this page is for this computer only"})
                return
            url = urlsplit(self.path)
            try:
                if url.path == "/":
                    self._send(200, "text/html", page().encode())
                elif url.path == "/healthz":
                    self._json(200, {"ok": True})
                elif url.path == "/api/state":
                    self._json(200, dash.state())
                elif url.path == "/api/run":
                    run = dash.runs.load(parse_qs(url.query).get("id", [""])[0])
                    self._json(200 if run else 404, run or {"error": "no such run"})
                else:
                    self._json(404, {"error": "not found"})
            except (BrokenPipeError, ConnectionResetError):  # the browser went away
                return
            except Exception as exc:
                _log.error("dashboard_request_failed", path=url.path, error=type(exc).__name__)
                self._json(500, {"error": type(exc).__name__})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # a request a minute is not worth a log line

    return Handler


def serve(dash: Dashboard, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(dash))
    server.daemon_threads = True
    return server

"""Thin HTTP fetcher; every network consumer takes a ``Fetch`` so tests stay offline."""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from collections.abc import Callable

Fetch = Callable[[str], bytes]


class FetchError(RuntimeError):
    """A fetch failed after retries."""


class NotFound(FetchError):
    """The server answered HTTP 404."""


def http_fetch(
    url: str, *, timeout: float = 60.0, attempts: int = 3
) -> bytes:  # pragma: no cover - network
    if not url.startswith("https://"):
        raise FetchError(f"refusing non-https URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "trading-system/1.0"})  # noqa: S310
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                return bytes(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise NotFound(url) from exc
            last = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
        if attempt + 1 < attempts:
            time.sleep(2**attempt)
    raise FetchError(f"{url}: {last}") from last

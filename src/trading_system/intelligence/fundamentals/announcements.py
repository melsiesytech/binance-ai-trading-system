"""Keyless cache of Binance delisting announcements (owner decision 2026-12-11).

Binance's official delist-schedule endpoint needs an API key, so it is not used. This reads
the public list behind binance.com's announcement pages instead. **Assumption:** that list
is public and keeps the shape parsed here; any change raises, and a stale cache makes the
exchange-events category UNKNOWN in dry-run (fail closed). Only titles are read."""

from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trading_system.intelligence.fundamentals.sources import (
    FundamentalsError,
    Observation,
    SourceFile,
    load_sources,
)

SOURCE = "binance-announcements"
URL = (
    "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query"
    "?type=1&catalogId=161&pageNo=1&pageSize=50"
)
CATALOG = 161
ARTICLE = "https://www.binance.com/en/support/announcement/"
_TRIGGERS = re.compile(r"\bdelist|\bmonitoring tag\b", re.IGNORECASE)
_OTHER_PRODUCTS = re.compile(
    r"\b(futures|margin|options|perpetual|earn|convert|loan|copy trading)\b", re.IGNORECASE
)


def _asset_named(asset: str, title: str) -> bool:
    """The coin itself (``XRP``) or its USDT pair; ``XRP/BNB`` and ``XRPUP`` do not count."""
    pattern = rf"(?<![A-Z0-9/]){re.escape(asset)}(?:/USDT)?(?![A-Z0-9/])"
    return re.search(pattern, title) is not None


def parse_announcements(payload: Mapping[str, Any], allowlist: Iterable[str]) -> list[Observation]:
    """Spot delisting and monitoring-tag notices that name an allowlisted coin. Raises
    ``FundamentalsError`` on any unexpected shape: a parse failure is never "no notices"."""
    try:
        if payload.get("success") is not True:
            raise ValueError(f"request not successful: {payload.get('code')}")
        catalogs = payload["data"]["catalogs"]
        if not catalogs or any(c.get("catalogId") != CATALOG for c in catalogs):
            raise ValueError(f"expected only catalog {CATALOG} (delistings)")
        articles = [a for c in catalogs for a in c["articles"]]
        if not articles:
            # The delisting catalog is a history of notices, never legitimately empty.
            raise ValueError("no articles in the delisting catalog")
        assets = sorted({p.split("/")[0] for p in allowlist})
        out = []
        for a in articles:
            title, code, ms = str(a["title"]), str(a["code"]), int(a["releaseDate"])
            if not _TRIGGERS.search(title) or _OTHER_PRODUCTS.search(title):
                continue
            at = datetime.fromtimestamp(ms / 1000, UTC)
            out += [
                Observation(
                    asset=asset,
                    known_at=at,
                    starts_at=at,
                    detail=title[:500],
                    source=ARTICLE + code,
                )
                for asset in assets
                if _asset_named(asset, title)
            ]
        return out
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise FundamentalsError(f"unexpected announcements payload: {exc}") from exc


def fetch_latest() -> Mapping[str, Any]:  # pragma: no cover - network; checked by the owner
    request = urllib.request.Request(URL, headers={"User-Agent": "trading-system/1.0"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=20) as resp:  # noqa: S310
        data: Mapping[str, Any] = json.loads(resp.read().decode("utf-8"))
        return data


def refresh(
    fetch: Callable[[], Mapping[str, Any]],
    out: Path,
    allowlist: Iterable[str],
    now: datetime,
) -> SourceFile:
    """Fetch, parse and merge into ``out`` atomically. Earlier notices are kept. On any
    failure the old cache is left as it was, so it ages into UNKNOWN in dry-run."""
    try:
        fresh = parse_announcements(fetch(), allowlist)
    except FundamentalsError:
        raise
    except Exception as exc:
        raise FundamentalsError(f"announcements fetch failed: {exc}") from exc
    old: list[Observation] = []
    covers_from = now
    if out.is_file():
        (prev,) = load_sources([out])
        old, covers_from = list(prev.observations), prev.covers_from or now
    merged = {(o.asset, o.source): o for o in [*old, *fresh]}
    doc = {
        "source": SOURCE,
        "category": "exchange_events",
        "reviewed_at": now.isoformat(),
        "covers_from": covers_from.isoformat(),
        "observations": [
            o.model_dump(mode="json", exclude_none=True)
            for o in sorted(merged.values(), key=lambda o: (o.known_at, o.asset or ""))
        ],
    }
    tmp: str | None = None
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=".announcements-")
        with os.fdopen(fd, "w") as fh:
            json.dump(doc, fh, indent=2)
        os.replace(tmp, out)
    except OSError as exc:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)
        raise FundamentalsError(f"cannot write {out}: {exc}") from exc
    (written,) = load_sources([out])
    return written

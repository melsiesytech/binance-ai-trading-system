"""Run files: the trades of one simulated run on past prices, as the dashboard shows them.

``validate``, ``replay`` and the screener each write one JSON file per run into
``<reports>/runs``; the dashboard only reads that folder. A run file is a display copy. No
gate, promotion or governance code reads it, so a missing or edited file can change what the
page shows but never what the system decides.

Standard library only: the dashboard process stays small.
"""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = 1
KINDS = ("replay", "validation", "screener")
WHOLE_BOT = "all"  # every registered strategy competing for the one open trade, as the bot runs
_NAME = re.compile(r"^[A-Za-z0-9._-]+\.json$")
_NUMBERS = ("entry", "exit", "amount", "stake", "profit", "fees", "slippage", "r")


def _number(value: Any) -> float | None:
    """A finite float, else None (JSON has no NaN)."""
    if value is None or isinstance(value, bool):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def summarise(trades: Sequence[Mapping[str, Any]], start_equity: float) -> dict[str, Any]:
    """Profit and loss of closed trades in the order they closed. ``max_drawdown`` is the
    largest fall from a peak of the closed-trade balance, as the validation report has it."""
    balance = peak = start_equity
    worst = fees = slippage = 0.0
    wins = 0
    for t in trades:
        balance += t["profit"]
        peak = max(peak, balance)
        worst = max(worst, (peak - balance) / peak)
        fees += t["fees"] or 0.0
        slippage += t["slippage"] or 0.0
        wins += t["profit"] > 0
    net = balance - start_equity
    return {
        "trades": len(trades),
        "wins": wins,
        "net": net,
        "net_return": net / start_equity,
        "end_equity": balance,
        "max_drawdown": worst,
        "fees": fees,
        "slippage": slippage,
    }


def run_document(
    *,
    kind: str,
    strategy: str,
    version: str | None,
    start: datetime,
    end: datetime,
    trades: Sequence[Mapping[str, Any]],
    start_equity: float,
    generated_at: datetime,
    params: Mapping[str, float] | None = None,
    refused: Mapping[str, int] | None = None,
    btc: Sequence[tuple[str, float]] = (),
    sizing: str = "risk engine",
) -> dict[str, Any]:
    """One run. ``profit`` of a trade is net of its fees and slippage, in USDT. ``btc`` holds
    (day, close) pairs over the range, for the buy-and-hold comparison. ``sizing`` says who
    chose the trade sizes."""
    if kind not in KINDS:
        raise ValueError(f"unknown run kind {kind!r}")
    rows = []
    for t in sorted(trades, key=lambda t: (t["closed"], t["opened"])):
        row = {
            "pair": str(t["pair"]),
            "strategy": str(t["strategy"]),
            "regime": str(t.get("regime") or "UNKNOWN"),
            "opened": t["opened"].astimezone(UTC).isoformat(),
            "closed": t["closed"].astimezone(UTC).isoformat(),
            "reason": str(t["reason"]),
        } | {k: _number(t.get(k)) for k in _NUMBERS}
        if row["profit"] is None:
            raise ValueError("a trade needs a finite profit")
        rows.append(row)
    return {
        "schema": SCHEMA,
        "id": f"{generated_at:%Y%m%dT%H%M%S}-{kind}-{strategy}-{uuid.uuid4().hex[:8]}",
        "mode": "historical",
        "kind": kind,
        "strategy": strategy,
        "version": version,
        "params": dict(params or {}),
        "start": start.astimezone(UTC).isoformat(),
        "end": end.astimezone(UTC).isoformat(),
        "generated_at": generated_at.astimezone(UTC).isoformat(),
        "start_equity": float(start_equity),
        "sizing": sizing,
        "summary": summarise(rows, float(start_equity)),
        "refused": dict(refused or {}),
        "btc": [[day, close] for day, close in btc],
        "trades": rows,
    }


def write_run(folder: Path, doc: Mapping[str, Any]) -> Path:
    """Write a run file under its id; it appears whole or not at all."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{doc['id']}.json"
    if not _NAME.fullmatch(path.name):
        raise ValueError(f"unsafe run id {doc['id']!r}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


class RunStore:
    """The run files of a folder. A parsed file is kept without its trades until it changes,
    so refreshing the page does not read every run again."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._heads: dict[str, tuple[tuple[int, int], dict[str, Any] | None]] = {}

    def _parse(self, path: Path) -> dict[str, Any]:
        doc = json.loads(path.read_bytes())
        if (
            not isinstance(doc, dict)
            or doc.get("schema") != SCHEMA
            or doc.get("mode") != "historical"
            or doc.get("id") != path.stem
        ):
            raise ValueError("not a run file")
        # recomputed, so the figures always belong to the trades that are listed
        return doc | {"summary": summarise(doc["trades"], doc["start_equity"])}

    def heads(self) -> tuple[list[dict[str, Any]], int]:
        """Every readable run without its trades, newest first, and how many files were
        unreadable."""
        found: dict[str, tuple[tuple[int, int], dict[str, Any] | None]] = {}
        for path in self.folder.glob("*.json"):
            try:
                stat = path.stat()
                key = (stat.st_mtime_ns, stat.st_size)
                known = self._heads.get(path.name)
                if known is not None and known[0] == key:
                    found[path.name] = known
                    continue
                doc = self._parse(path)
                head = {k: v for k, v in doc.items() if k not in ("trades", "btc")}
                found[path.name] = (key, head)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                found[path.name] = ((0, 0), None)
        self._heads = found
        good = [h for _, h in found.values() if h is not None]
        good.sort(key=lambda h: (h["generated_at"], h["id"]), reverse=True)
        return good, len(found) - len(good)

    def load(self, run_id: str) -> dict[str, Any] | None:
        """One whole run, or None. The id is matched against the folder's own file names, so
        it can never name a file outside it."""
        for path in self.folder.glob("*.json"):
            if path.stem == run_id:
                try:
                    return self._parse(path)
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    return None
        return None

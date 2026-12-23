from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from trading_system.dashboard.runs import RunStore, run_document, summarise, write_run

T0 = datetime(2025, 1, 1, tzinfo=UTC)


def trade(day: int, profit: float, **over: Any) -> dict[str, Any]:
    return {
        "pair": "BTC/USDT",
        "strategy": "s-one",
        "opened": T0 + timedelta(days=day),
        "closed": T0 + timedelta(days=day, hours=5),
        "entry": 100.0,
        "exit": 101.0,
        "amount": 0.1,
        "stake": 10.0,
        "profit": profit,
        "fees": 0.02,
        "slippage": 0.01,
        "r": 1.0,
        "reason": "target",
    } | over


def document(*trades: dict[str, Any], **over: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "kind": "replay",
        "strategy": "s-one",
        "version": "1.0.0",
        "start": T0,
        "end": T0 + timedelta(days=30),
        "trades": trades,
        "start_equity": 100.0,
        "generated_at": T0 + timedelta(days=40),
    }
    return run_document(**(kw | over))


def test_summary_by_hand() -> None:
    # 100 -> 110 -> 99 -> 104.5: the fall from the 110 peak to 99 is 10%
    s = document(trade(1, 10.0), trade(2, -11.0), trade(3, 5.5))["summary"]
    assert (s["trades"], s["wins"]) == (3, 2)
    assert s["net"] == pytest.approx(4.5) and s["end_equity"] == pytest.approx(104.5)
    assert s["net_return"] == pytest.approx(0.045)
    assert s["max_drawdown"] == pytest.approx(0.10)
    assert s["fees"] == pytest.approx(0.06) and s["slippage"] == pytest.approx(0.03)


def test_summary_without_trades() -> None:
    s = summarise([], 100.0)
    assert (s["trades"], s["net"], s["end_equity"], s["max_drawdown"]) == (0, 0.0, 100.0, 0.0)


def test_trades_are_in_closing_order_and_labelled_historical() -> None:
    doc = document(trade(5, 1.0), trade(1, 2.0))
    assert [t["profit"] for t in doc["trades"]] == [2.0, 1.0]
    assert doc["mode"] == "historical"


def test_a_trade_without_a_finite_profit_is_refused() -> None:
    with pytest.raises(ValueError, match="finite profit"):
        document(trade(1, float("nan")))


def test_unknown_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="kind"):
        document(kind="live")


def test_unknown_numbers_become_null(tmp_path: Path) -> None:
    path = write_run(tmp_path, document(trade(1, 1.0, r=float("inf"), slippage=None)))
    row = json.loads(path.read_text())["trades"][0]
    assert row["r"] is None and row["slippage"] is None


def test_round_trip_newest_first(tmp_path: Path) -> None:
    old = document(trade(1, 1.0), generated_at=T0)
    new = document(trade(1, -1.0))
    for doc in (old, new):
        write_run(tmp_path, doc)
    store = RunStore(tmp_path)
    heads, bad = store.heads()
    assert [h["id"] for h in heads] == [new["id"], old["id"]] and bad == 0
    assert "trades" not in heads[0]
    assert store.load(new["id"]) == new
    assert not list(tmp_path.glob("*.tmp"))


def test_unreadable_files_are_counted_not_fatal(tmp_path: Path) -> None:
    good = document(trade(1, 1.0))
    write_run(tmp_path, good)
    (tmp_path / "broken.json").write_text("{")
    (tmp_path / "other.json").write_text("[]")
    renamed = document(trade(1, 1.0))
    (tmp_path / "renamed.json").write_text(json.dumps(renamed))  # id and name differ
    (tmp_path / "paper.json").write_text(json.dumps(good | {"id": "paper", "mode": "live"}))
    store = RunStore(tmp_path)
    heads, bad = store.heads()
    assert [h["id"] for h in heads] == [good["id"]] and bad == 4
    assert store.load("broken") is None


def test_summary_is_recomputed_from_the_trades(tmp_path: Path) -> None:
    doc = document(trade(1, -3.0))
    doc["summary"]["net"] = 50.0
    write_run(tmp_path, doc)
    assert RunStore(tmp_path).heads()[0][0]["summary"]["net"] == pytest.approx(-3.0)


def test_changed_file_is_read_again(tmp_path: Path) -> None:
    doc = document(trade(1, 1.0))
    write_run(tmp_path, doc)
    store = RunStore(tmp_path)
    store.heads()
    doc["trades"].append(doc["trades"][0])
    write_run(tmp_path, doc)
    assert store.heads()[0][0]["summary"]["trades"] == 2


def test_load_never_leaves_the_folder(tmp_path: Path) -> None:
    folder = tmp_path / "runs"
    write_run(folder, document(trade(1, 1.0)))
    (tmp_path / "secret.json").write_text("{}")
    store = RunStore(folder)
    for name in ("../secret", "..%2Fsecret", str(tmp_path / "secret"), "", "*"):
        assert store.load(name) is None


def test_unsafe_run_id_is_not_written(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        write_run(tmp_path, document(trade(1, 1.0)) | {"id": "a b"})

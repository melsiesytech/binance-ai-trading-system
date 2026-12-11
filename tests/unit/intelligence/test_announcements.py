"""Binance announcements cache: keyless, point-in-time, never an empty "all clear" on error."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from trading_system.intelligence.fundamentals import FundamentalsError, load_sources
from trading_system.intelligence.fundamentals.announcements import (
    SOURCE,
    parse_announcements,
    refresh,
)

FIX = Path(__file__).resolve().parents[2] / "fixtures/announcements"
ALLOW = [
    "BTC/USDT",
    "ETH/USDT",
    "BNB/USDT",
    "SOL/USDT",
    "XRP/USDT",
    "ADA/USDT",
    "LINK/USDT",
    "AVAX/USDT",
]
NOW = datetime(2026, 12, 11, 12, tzinfo=UTC)


def payload(name: str = "list.json") -> dict[str, Any]:
    return json.loads((FIX / name).read_text())


def test_parse_picks_spot_delistings_and_monitoring_tags_for_allowlisted_coins() -> None:
    found = {o.asset: o for o in parse_announcements(payload(), ALLOW)}
    assert sorted(found) == ["ADA", "AVAX", "XRP"]
    xrp = found["XRP"]
    assert xrp.known_at == datetime.fromtimestamp(1765450800, UTC) == xrp.starts_at
    assert xrp.ends_at is None
    assert xrp.source.endswith("/a1") and "Delist XRP" in xrp.detail


def test_pair_removals_against_other_quotes_and_other_products_are_ignored() -> None:
    assets = {o.asset for o in parse_announcements(payload(), ALLOW)}
    assert not assets & {"BTC", "ETH", "SOL", "LINK", "BNB"}  # BTC/BNB, margin, futures, SOLV


@pytest.mark.parametrize("bad", ["drift.json", None])
def test_unexpected_payload_raises(bad: str | None) -> None:
    data = payload(bad) if bad else {"success": False, "code": "100001"}
    with pytest.raises(FundamentalsError):
        parse_announcements(data, ALLOW)


UNRELATED = {"title": "Binance Will Delist FOO on 2026-12-20", "code": "x1", "releaseDate": 1}


@pytest.mark.parametrize(
    "data",
    [
        {"catalogs": []},
        {"catalogs": [{"catalogId": 161, "articles": []}]},
        {"catalogs": [{"catalogId": 48, "articles": [UNRELATED]}]},
        {"catalogs": [{"articles": [UNRELATED]}]},
    ],
    ids=["no-catalog", "no-article", "wrong-catalog", "unnamed-catalog"],
)
def test_empty_or_wrong_catalog_is_never_an_all_clear(data: dict[str, Any], tmp_path: Path) -> None:
    body = {"code": "000000", "success": True, "data": data}
    with pytest.raises(FundamentalsError):
        parse_announcements(body, ALLOW)
    out = tmp_path / "announcements.json"
    with pytest.raises(FundamentalsError):
        refresh(lambda: body, out, ALLOW, NOW)
    assert not out.exists()


def test_unwritable_cache_raises_a_clean_error_and_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "fundamentals"
    folder.mkdir()

    def denied(*_: object) -> None:
        raise PermissionError("read-only volume")

    monkeypatch.setattr("trading_system.intelligence.fundamentals.announcements.os.replace", denied)
    with pytest.raises(FundamentalsError, match="cannot write"):
        refresh(lambda: payload(), folder / "announcements.json", ALLOW, NOW)
    assert list(folder.iterdir()) == []


def test_dockerfile_creates_the_fundamentals_volume_mount_point() -> None:
    root = Path(__file__).resolve().parents[3]
    assert "/freqtrade/user_data/fundamentals" in (root / "Dockerfile").read_text()


def test_refresh_writes_a_loadable_source_and_keeps_old_notices(tmp_path: Path) -> None:
    out = tmp_path / "announcements.json"
    refresh(lambda: payload(), out, ALLOW, NOW)
    (first,) = load_sources([out])
    assert first.source == SOURCE and first.category == "exchange_events"
    assert first.reviewed_at == NOW and first.covers_from == NOW
    assert len(first.observations) == 3
    unrelated = {
        "code": "000000",
        "data": {"catalogs": [{"catalogId": 161, "articles": [UNRELATED]}]},
        "success": True,
    }
    later = datetime(2026, 12, 12, tzinfo=UTC)
    refresh(lambda: unrelated, out, ALLOW, later)
    (second,) = load_sources([out])
    assert second.reviewed_at == later and second.covers_from == NOW
    assert second.observations == first.observations  # an old notice is never forgotten


def test_failed_refresh_leaves_the_cache_untouched(tmp_path: Path) -> None:
    out = tmp_path / "announcements.json"
    refresh(lambda: payload(), out, ALLOW, NOW)
    before = out.read_bytes()

    def boom() -> dict[str, Any]:
        raise OSError("network down")

    with pytest.raises(FundamentalsError, match="network down"):
        refresh(boom, out, ALLOW, datetime(2026, 12, 12, tzinfo=UTC))
    with pytest.raises(FundamentalsError):
        refresh(lambda: payload("drift.json"), out, ALLOW, datetime(2026, 12, 12, tzinfo=UTC))
    assert out.read_bytes() == before


def test_cli_refresh_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_system import __main__ as cli
    from trading_system.intelligence.fundamentals import announcements

    allow = tmp_path / "pairs.json"
    allow.write_text(json.dumps({"allowlist": ALLOW}))
    out = tmp_path / "a.json"
    monkeypatch.setattr(announcements, "fetch_latest", lambda: payload())
    assert cli.main(["fundamentals", "refresh", "--out", str(out), "--allowlist", str(allow)]) == 0
    assert out.is_file()
    monkeypatch.setattr(announcements, "fetch_latest", lambda: payload("drift.json"))
    assert cli.main(["fundamentals", "refresh", "--out", str(out), "--allowlist", str(allow)]) == 1

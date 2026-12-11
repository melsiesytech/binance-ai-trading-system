"""Fundamentals rules: block-only, point-in-time, fail closed in dry-run."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from trading_system.intelligence.fundamentals import (
    FundamentalsError,
    Observation,
    Policy,
    SourceFile,
    assess,
    coverage,
    load_policy,
    load_sources,
)

ROOT = Path(__file__).resolve().parents[3]
T = datetime(2026, 3, 11, 12, 30, tzinfo=UTC)  # a CPI release time
H = timedelta(hours=1)
POLICY = Policy(
    version="1.0.0",
    macro_before=timedelta(hours=2),
    macro_after=timedelta(hours=2),
    unlock_min_pct="1",
    unlock_horizon=timedelta(days=7),
    required={
        "macro": ["macro-calendar"],
        "token_unlocks": ["token-unlocks"],
        "exchange_events": ["binance-announcements"],
    },
    max_age={
        "macro-calendar": timedelta(days=90),
        "token-unlocks": timedelta(days=7),
        "binance-announcements": timedelta(hours=24),
    },
    unknown_blocks={"macro": True, "token_unlocks": True, "exchange_events": True},
)


def obs(**over: Any) -> Observation:
    data: dict[str, Any] = {
        "asset": None,
        "known_at": T - timedelta(days=300),
        "starts_at": T,
        "detail": "US CPI",
        "source": "https://www.bls.gov/schedule/news_release/cpi.htm",
    }
    return Observation.model_validate(data | over)


def src(name: str, category: str, observations: list[Observation], **over: Any) -> SourceFile:
    data: dict[str, Any] = {
        "source": name,
        "category": category,
        "reviewed_at": T - H,
        "covers_from": T - timedelta(days=400),
        "covers_until": T + timedelta(days=400),
        "observations": observations,
        "sha256": "d" * 64,
    }
    return SourceFile.model_validate(data | over)


def world(
    macro: list[Observation] | None = None,
    unlocks: list[Observation] | None = None,
    events: list[Observation] | None = None,
    **over: Any,
) -> list[SourceFile]:
    return [
        src("macro-calendar", "macro", macro or [], **over),
        src("token-unlocks", "token_unlocks", unlocks or [], **over),
        src("binance-announcements", "exchange_events", events or [], **over),
    ]


def flags(pair: str, at: datetime, sources: list[SourceFile], research: bool = False) -> dict:
    return dict(assess(pair, at, sources, POLICY, research=research).flags)


def test_clear_when_nothing_applies() -> None:
    assert set(flags("BTC/USDT", T, world()).values()) == {"CLEAR"}


@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        (timedelta(hours=-2), "BLOCK"),
        (timedelta(0), "BLOCK"),
        (timedelta(hours=2), "BLOCK"),
        (timedelta(hours=2, minutes=1), "CLEAR"),
        (timedelta(hours=-2, minutes=-1), "CLEAR"),
    ],
)
def test_macro_window_blocks_every_pair(offset: timedelta, expected: str) -> None:
    sources = world(macro=[obs()])
    for pair in ("BTC/USDT", "SOL/USDT"):
        assert flags(pair, T + offset, sources)["macro"] == expected


def test_large_unlock_blocks_only_its_pair() -> None:
    unlock = obs(asset="SOL", starts_at=T + timedelta(days=5), unlock_pct="1.2", detail="unlock")
    sources = world(unlocks=[unlock])
    assert flags("SOL/USDT", T, sources)["token_unlocks"] == "BLOCK"
    assert flags("BTC/USDT", T, sources)["token_unlocks"] == "CLEAR"


def test_small_or_distant_unlock_is_clear() -> None:
    small = obs(asset="SOL", starts_at=T + timedelta(days=5), unlock_pct="0.8")
    far = obs(asset="SOL", starts_at=T + timedelta(days=8), unlock_pct="5")
    past = obs(asset="SOL", starts_at=T - H, unlock_pct="5")
    assert flags("SOL/USDT", T, world(unlocks=[small, far, past]))["token_unlocks"] == "CLEAR"


def test_unlock_needs_a_size() -> None:
    with pytest.raises(ValueError, match="unlock_pct"):
        src("token-unlocks", "token_unlocks", [obs(asset="SOL")])


def test_delisting_notice_blocks_from_known_at() -> None:
    notice = obs(asset="XRP", known_at=T, starts_at=T + timedelta(days=10), detail="delist")
    sources = world(events=[notice])
    assert flags("XRP/USDT", T, sources)["exchange_events"] == "BLOCK"
    assert flags("XRP/USDT", T + timedelta(days=30), sources)["exchange_events"] == "BLOCK"
    assert flags("XRP/USDT", T - timedelta(seconds=1), sources)["exchange_events"] == "CLEAR"
    assert flags("ETH/USDT", T, sources)["exchange_events"] == "CLEAR"


def test_exchange_event_with_end_stops_blocking() -> None:
    halt = obs(asset="ADA", known_at=T - H, starts_at=T - H, ends_at=T + H, detail="suspension")
    sources = world(events=[halt])
    assert flags("ADA/USDT", T, sources)["exchange_events"] == "BLOCK"
    assert flags("ADA/USDT", T + 2 * H, sources)["exchange_events"] == "CLEAR"


def test_observation_published_after_decision_is_ignored() -> None:
    late = obs(known_at=T + H)  # the CPI date became known only after the decision
    assert flags("BTC/USDT", T, world(macro=[late]))["macro"] == "CLEAR"


def test_stale_source_is_unknown_in_dry_run_only() -> None:
    stale = world()
    stale[2] = src("binance-announcements", "exchange_events", [], reviewed_at=T - 25 * H)
    assert flags("BTC/USDT", T, stale)["exchange_events"] == "UNKNOWN"
    assert flags("BTC/USDT", T, stale, research=True)["exchange_events"] == "CLEAR"


def test_missing_required_source_is_unknown_in_dry_run() -> None:
    only_macro = world()[:1]
    f = flags("BTC/USDT", T, only_macro)
    assert f == {"macro": "CLEAR", "token_unlocks": "UNKNOWN", "exchange_events": "UNKNOWN"}
    research = assess("BTC/USDT", T, only_macro, POLICY, research=True)
    assert set(research.flags.values()) == {"CLEAR"}
    assert "not covered" in research.reasons["token_unlocks"]


def test_outside_coverage_is_unknown_in_dry_run_and_not_covered_in_research() -> None:
    sources = world(covers_until=T - H)
    assert set(flags("BTC/USDT", T, sources).values()) == {"UNKNOWN"}
    research = assess("BTC/USDT", T, sources, POLICY, research=True)
    assert set(research.flags.values()) == {"CLEAR"}
    assert all("not covered" in r for r in research.reasons.values())


def test_unknown_can_be_allowed_per_category() -> None:
    policy = POLICY.model_copy(update={"unknown_blocks": {**POLICY.unknown_blocks, "macro": False}})
    a = assess("BTC/USDT", T, world()[1:], policy, research=False)
    assert a.flags["macro"] == "CLEAR"
    assert "unknown" in a.reasons["macro"]


def test_assessment_records_sources_and_validity() -> None:
    a = assess("BTC/USDT", T, world(macro=[obs()]), POLICY, research=False)
    assert a.as_of == T and a.valid_until == T + H
    assert {s.name for s in a.sources} == {
        "macro-calendar",
        "token-unlocks",
        "binance-announcements",
    }
    assert "US CPI" in a.reasons["macro"]


def test_invalid_file_raises(tmp_path: Path) -> None:
    bad = tmp_path / "macro.yaml"
    bad.write_text("source: macro-calendar\ncategory: macro\nobservations: [1, 2]\n")
    with pytest.raises(FundamentalsError, match="macro.yaml"):
        load_sources([bad])
    bad.write_text("{unclosed")
    with pytest.raises(FundamentalsError):
        load_sources([bad])


def test_naive_datetime_refused(tmp_path: Path) -> None:
    f = tmp_path / "m.yaml"
    f.write_text(
        yaml.safe_dump(
            {
                "source": "macro-calendar",
                "category": "macro",
                "reviewed_at": "2026-01-01T00:00:00",
                "observations": [],
            }
        )
    )
    with pytest.raises(FundamentalsError):
        load_sources([f])


def test_load_sources_hashes_content(tmp_path: Path) -> None:
    f = tmp_path / "m.yaml"
    f.write_text(
        "source: macro-calendar\ncategory: macro\nreviewed_at: 2026-01-01T00:00:00Z\n"
        "observations: []\n"
    )
    (loaded,) = load_sources([f])
    assert len(loaded.sha256) == 64 and loaded.source == "macro-calendar"


def test_duplicate_source_names_refused(tmp_path: Path) -> None:
    body = "source: x\ncategory: macro\nreviewed_at: 2026-01-01T00:00:00Z\nobservations: []\n"
    (tmp_path / "a.yaml").write_text(body)
    (tmp_path / "b.yaml").write_text(body)
    with pytest.raises(FundamentalsError, match="duplicate"):
        load_sources(sorted(tmp_path.glob("*.yaml")))


def test_repository_policy_and_sources_load() -> None:
    policy = load_policy(ROOT / "config/fundamentals/policy.yaml")
    assert policy.unknown_blocks == {"macro": True, "token_unlocks": True, "exchange_events": True}
    files = sorted((ROOT / "config/fundamentals").glob("*.yaml"))
    sources = load_sources([f for f in files if f.name != "policy.yaml"])
    assert {s.source for s in sources} >= {"macro-calendar", "token-unlocks", "exchange-events"}


@settings(max_examples=60, deadline=None)
@given(
    later=st.timedeltas(min_value=timedelta(seconds=1), max_value=timedelta(days=60)),
    start=st.timedeltas(min_value=timedelta(days=-10), max_value=timedelta(days=10)),
    asset=st.sampled_from([None, "BTC", "SOL"]),
    category=st.sampled_from(["macro", "token_unlocks", "exchange_events"]),
)
def test_future_knowledge_never_changes_an_assessment(
    later: timedelta, start: timedelta, asset: str | None, category: str
) -> None:
    if category == "token_unlocks" and asset is None:
        asset = "SOL"  # an unlock always names its coin
    base = world()
    before = assess("SOL/USDT", T, base, POLICY, research=True)
    extra = obs(asset=asset, known_at=T + later, starts_at=T + start, unlock_pct="50")
    idx = {"macro": 0, "token_unlocks": 1, "exchange_events": 2}[category]
    changed = list(base)
    changed[idx] = src(base[idx].source, category, [extra])
    after = assess("SOL/USDT", T, changed, POLICY, research=True)
    assert after.flags == before.flags


def test_coverage_summary_for_reports() -> None:
    sources = world(covers_from=T, covers_until=T + timedelta(days=10))
    assert set(coverage(sources, T, T + timedelta(days=5)).values()) == {"covered"}
    assert set(coverage(sources, T - timedelta(days=50), T - H).values()) == {"not covered"}
    part = coverage(sources, T - timedelta(days=5), T + timedelta(days=5))
    assert part["macro"] == "partly covered (2026-03-11 to 2026-03-21)"
    assert coverage([], T, T + H)["macro"] == "not covered (no source)"


def test_invalid_shapes_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ends_at"):
        obs(ends_at=T - H)
    with pytest.raises(ValueError, match="covers_until"):
        src("x", "macro", [], covers_from=T, covers_until=T - H)
    with pytest.raises(ValueError, match="every category"):
        POLICY.model_validate(POLICY.model_dump() | {"required": {"macro": []}})
    with pytest.raises(ValueError, match="max_age missing"):
        POLICY.model_validate(POLICY.model_dump() | {"max_age": {}})
    top = tmp_path / "list.yaml"
    top.write_text("- 1\n- 2\n")
    with pytest.raises(FundamentalsError, match="mapping"):
        load_sources([top])
    with pytest.raises(FundamentalsError, match="mapping"):
        load_policy(top)
    partial = tmp_path / "policy.yaml"
    partial.write_text("version: 1.0.0\n")
    with pytest.raises(FundamentalsError, match="policy.yaml"):
        load_policy(partial)


def test_source_paths_include_the_cache_only_when_present(tmp_path: Path) -> None:
    from trading_system.intelligence.fundamentals import file_loader, source_paths

    cfg, cache = tmp_path / "cfg", tmp_path / "cache"
    cfg.mkdir()
    cache.mkdir()
    body = "category: macro\nreviewed_at: 2026-01-01T00:00:00Z\nobservations: []\n"
    (cfg / "policy.yaml").write_text("not a source")
    (cfg / "macro.yaml").write_text("source: macro-calendar\n" + body)
    assert [p.name for p in source_paths(cfg, cache)] == ["macro.yaml"]
    (cache / "announcements.json").write_text(
        '{"source": "binance-announcements", "category": "exchange_events",'
        ' "reviewed_at": "2026-01-01T00:00:00Z", "observations": []}'
    )
    assert [p.name for p in source_paths(cfg, cache)] == ["macro.yaml", "announcements.json"]
    assert {s.source for s in file_loader(cfg, cache)()} == {
        "macro-calendar",
        "binance-announcements",
    }

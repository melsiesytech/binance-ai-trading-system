"""Parity job contract (spec 6.4 item 6): the screener's one-slot view and the Freqtrade
research backtest take the same trades on the same fixed candles (``regime_market``)."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

pytest.importorskip("freqtrade")

from trading_system import __main__ as cli  # noqa: E402
from trading_system.domain.research import ParityCheck  # noqa: E402
from trading_system.evidence.holdout import anchor_end  # noqa: E402
from trading_system.evidence.parity import (  # noqa: E402
    ParityResult,
    ParityTrade,
    compare,
    passes,
)
from trading_system.evidence.trials import spec_hash  # noqa: E402
from trading_system.integrations.freqtrade.parity import (  # noqa: E402
    freqtrade_parity_trades,
    write_datadir,
)
from trading_system.intelligence.fundamentals import (  # noqa: E402
    FundamentalsView,
    file_loader,
    load_policy,
)
from trading_system.intelligence.regime.rules import load_regime_config  # noqa: E402
from trading_system.intelligence.settings import load_research_settings  # noqa: E402
from trading_system.persistence.db import make_engine, run_migrations  # noqa: E402
from trading_system.persistence.ledger import Ledger  # noqa: E402
from trading_system.research.data.store import ResearchStore  # noqa: E402
from trading_system.research.screener.costs import PARITY_COSTS  # noqa: E402
from trading_system.research.screener.data import bases_from_frames  # noqa: E402
from trading_system.research.screener.oneslot import one_slot  # noqa: E402
from trading_system.strategies.grammar.compile import compile_spec  # noqa: E402
from trading_system.strategies.grammar.model import library  # noqa: E402
from trading_system.strategies.registry import load_registry  # noqa: E402

from .conftest import PAIRS, ROOT  # noqa: E402
from .paritydata import regime_market  # noqa: E402

CONFIG = ROOT / "config"
START = datetime(2025, 2, 12, tzinfo=UTC)  # after the 1,000 warm-up candles
END = datetime(2025, 9, 7, tzinfo=UTC)
TIMERANGE = f"{START:%Y%m%d}-{END:%Y%m%d}"
LIBRARY = ("trend-pullback", "range-reversion", "vol-breakout")


@pytest.fixture(scope="module")
def market() -> dict[str, Any]:
    """The candles both engines read: Freqtrade's warm-up start up to ``END`` (exclusive)."""
    return {
        p: df[df["date"] < END].reset_index(drop=True) for p, df in regime_market(PAIRS).items()
    }


@pytest.fixture
def parity_config(
    offline_backtest_config: dict[str, Any], market: dict[str, Any]
) -> dict[str, Any]:
    cfg = copy.deepcopy(offline_backtest_config)
    write_datadir(market, Path(cfg["datadir"]))
    cfg["timerange"] = TIMERANGE
    return cfg


def _screener(
    market: dict[str, Any], key: str, user_data: Path, *, grammar: bool = False
) -> list[ParityTrade]:
    """The one-slot view at ``PARITY_COSTS``: the registry module, or (``grammar``) the
    compiled library spec at its defaults (the vectorised exit path)."""
    regime = load_regime_config(CONFIG / "intelligence" / "regime.yaml")
    settings = load_research_settings(CONFIG / "intelligence" / "research.yaml")
    if grammar:
        doc = library()[key]
        strategy: Any = compile_spec(doc)
        params = {k: float(p.default) for k, p in doc.params.items()}
    else:
        item = load_registry(CONFIG / "strategies")[key]
        strategy, params = item.spec, item.params
    bases = bases_from_frames(market, regime, [])
    fundamentals = FundamentalsView(
        file_loader(CONFIG / "fundamentals", Path(user_data) / "fundamentals"),
        load_policy(CONFIG / "fundamentals" / "policy.yaml"),
        research=True,
    )
    trades = one_slot(
        bases,
        strategy,
        params,
        PARITY_COSTS,
        START,
        END,
        settings.half_spread,
        regime.min_quote_volume_24h,
        fundamentals,
    )
    return [ParityTrade(t.pair, t.entry_at, t.exit_at, t.r) for t in trades]


def _explain(res: ParityResult) -> str:
    return (
        f"screener {res.screener_trades}, freqtrade {res.freqtrade_trades}, matched "
        f"{res.matched}, share {res.match_share:.4f}, expectancy screener "
        f"{res.expectancy_screener_r} freqtrade {res.expectancy_freqtrade_r}\n"
        f"unmatched screener: {res.unmatched_screener}\n"
        f"unmatched freqtrade: {res.unmatched_freqtrade}"
    )


@pytest.mark.contract
@pytest.mark.parametrize("key", LIBRARY)
def test_library_parity_on_fixed_data(
    parity_config: dict[str, Any], market: dict[str, Any], key: str
) -> None:
    freqtrade = freqtrade_parity_trades(parity_config, key, TIMERANGE)
    res = compare(_screener(market, key, parity_config["user_data_dir"]), freqtrade)
    print(f"{key}: {_explain(res)}")
    assert res.freqtrade_trades >= 20, _explain(res)
    assert res.match_share >= 0.95, _explain(res)
    assert res.expectancy_diff_r is not None and res.expectancy_diff_r < 0.05, _explain(res)
    assert passes(
        res,
        min_trade_match=Decimal("0.95"),
        max_expectancy_diff_r=Decimal("0.05"),
        min_trades=20,
    )


@pytest.mark.contract
def test_grammar_spec_parity_matches_module_run(
    parity_config: dict[str, Any], market: dict[str, Any]
) -> None:
    """The library spec as data (ConductorStrategy's grammar path) trades exactly like the
    module, and the screener's vectorised exit path matches it."""
    doc = library()["vol-breakout"]
    module = freqtrade_parity_trades(parity_config, doc.key, TIMERANGE)
    grammar = freqtrade_parity_trades(
        parity_config, doc.key, TIMERANGE, grammar=json.loads(doc.model_dump_json())
    )
    same = compare(grammar, module)
    assert same.matched == len(module) == len(grammar) >= 20, _explain(same)
    assert same.expectancy_diff_r is not None and same.expectancy_diff_r < 1e-9
    screener = _screener(market, doc.key, parity_config["user_data_dir"], grammar=True)
    res = compare(screener, grammar)
    print(f"grammar {doc.key}: {_explain(res)}")
    assert passes(
        res,
        min_trade_match=Decimal("0.95"),
        max_expectancy_diff_r=Decimal("0.05"),
        min_trades=20,
    ), _explain(res)


# --- the CLI: store -> both engines -> ledger --------------------------------------------------


def _store(root: Path, market: dict[str, Any]) -> ResearchStore:
    store = ResearchStore(root)
    for pair, frame in market.items():
        df = pd.DataFrame({"open_time": frame["date"].astype("datetime64[ns, UTC]")})
        df["close_time"] = df["open_time"] + pd.Timedelta(hours=1)
        df["known_at"] = df["close_time"]
        for column in ("open", "high", "low", "close", "volume"):
            df[column] = frame[column].to_numpy(dtype=float)
        df["quote_volume"] = df["volume"] * df["close"]
        df["trades"] = 100
        df["taker_buy_base"] = df["volume"] / 2
        df["taker_buy_quote"] = df["quote_volume"] / 2
        symbol = pair.replace("/", "")
        for month, part in df.groupby(df["open_time"].dt.strftime("%Y-%m")):
            store.write_klines("1h", symbol, str(month), part)
    return store


def _cli_world(
    tmp_path: Path,
    market: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    anchor: datetime,
) -> tuple[Path, str]:
    root = tmp_path / "md"
    _store(root, market)
    url = f"sqlite:///{tmp_path / 'ledger.db'}"
    run_migrations(url)
    engine = make_engine(url)
    anchor_end(Ledger(engine), anchor)
    engine.dispose()
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.chdir(tmp_path)
    return root, url


def _checks(url: str) -> list[ParityCheck]:
    engine = make_engine(url)
    try:
        return Ledger(engine).recorded_since(ParityCheck, datetime(1970, 1, 1, tzinfo=UTC))
    finally:
        engine.dispose()


@pytest.mark.contract
def test_parity_cli_records_check(
    offline_backtest_config: dict[str, Any],
    market: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    now = datetime(2026, 9, 30, 12, tzinfo=UTC)  # holdout from 2025-10-01: the range is in-sample
    root, url = _cli_world(tmp_path, market, monkeypatch, now)
    argv = [
        "research", "parity", "--strategy", "trend-pullback",
        "--from", f"{START:%Y%m%d}", "--to", f"{END:%Y%m%d}", "--pairs", "BTC/USDT,ETH/USDT",
        "--root", str(root), "--config", str(tmp_path / "config.json"),
        "--user-data-dir", str(offline_backtest_config["user_data_dir"]),
        "--out", str(tmp_path / "reports"), "--now", now.isoformat(),
    ]  # fmt: skip
    code = cli.main(argv)
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    checks = _checks(url)
    assert len(checks) == 1
    check = checks[0]
    item = load_registry(CONFIG / "strategies")["trend-pullback"]
    want = spec_hash(
        "trend-pullback",
        item.definition.version,
        item.config_version.config_hash,
        item.definition.code_hash,
    )
    assert check.spec_hash == want == out["spec_hash"]
    assert code == (0 if check.passed else 1) and out["passed"] is check.passed
    assert (check.data_from, check.data_to) == (START, END)
    m = check.metrics
    assert m["pairs"] == ["BTC/USDT", "ETH/USDT"]
    assert m["thresholds"] == {
        "min_trade_match": "0.95",
        "max_expectancy_diff_r": "0.05",
        "min_trades": 30,
    }
    assert m["freqtrade_version"] == "2026.11" and m["screener_version"]
    assert m["freqtrade_trades"] >= 30 and m["match_share"] >= 0.95  # the fixed data passes
    assert check.passed
    report = Path(check.report_path)
    assert report.parent == (tmp_path / "reports" / "parity").resolve()
    assert report.name == f"trend-pullback-{item.definition.version}-20260930T120000Z.json"
    assert hashlib.sha256(report.read_bytes()).hexdigest() == check.report_sha256
    body = json.loads(report.read_text())
    assert len(body["freqtrade_trades"]) == m["freqtrade_trades"]
    assert len(body["screener_trades"]) == m["screener_trades"]
    assert {"unmatched_screener", "unmatched_freqtrade"} <= set(body)


@pytest.mark.contract
def test_parity_refuses_range_into_holdout(
    market: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    now = datetime(2026, 7, 2, 12, tzinfo=UTC)  # holdout from 2025-07-03
    root, url = _cli_world(tmp_path, market, monkeypatch, now)
    code = cli.main(
        ["research", "parity", "--strategy", "trend-pullback",
         "--from", f"{START:%Y%m%d}", "--to", f"{END:%Y%m%d}", "--root", str(root),
         "--now", now.isoformat()]
    )  # fmt: skip
    assert code == 1
    assert "holdout" in json.loads(capsys.readouterr().out)["error"]
    assert _checks(url) == []
    assert not (tmp_path / "reports").exists()


@pytest.mark.contract
def test_parity_refuses_non_confirmable_spec_and_records_failure(
    market: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    now = datetime(2026, 9, 30, 12, tzinfo=UTC)
    root, url = _cli_world(tmp_path, market, monkeypatch, now)
    doc = library()["trend-pullback"]
    data = json.loads(doc.model_dump_json())
    data["key"] = "trend-pullback-flow"
    data["market_state"]["conditions"] = [
        {"feature": "st_taker_buy_share_24", "op": ">", "value": 0.5}
    ]
    spec = tmp_path / "flow.json"
    spec.write_text(json.dumps(data))
    code = cli.main(
        ["research", "parity", "--spec", str(spec), "--from", f"{START:%Y%m%d}",
         "--to", f"{END:%Y%m%d}", "--root", str(root), "--now", now.isoformat()]
    )  # fmt: skip
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 1 and "not confirmable" in out["error"]
    checks = _checks(url)
    assert len(checks) == 1 and not checks[0].passed
    assert "research-only" in checks[0].metrics["reason"]
    assert Path(checks[0].report_path).is_file()


@pytest.mark.contract
def test_parity_refuses_bad_pairs_and_short_warmup(
    market: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    now = datetime(2026, 9, 30, 12, tzinfo=UTC)
    root, url = _cli_world(tmp_path, market, monkeypatch, now)
    base = ["research", "parity", "--strategy", "trend-pullback", "--to", f"{END:%Y%m%d}",
            "--root", str(root), "--now", now.isoformat()]  # fmt: skip
    # SOL/USDT is allowlisted but not stored; DOGE/USDT is not allowlisted
    for pairs in ("BTC/USDT,SOL/USDT", "DOGE/USDT"):
        assert cli.main([*base, "--from", f"{START:%Y%m%d}", "--pairs", pairs]) == 1
        assert "not both allowlisted and stored" in json.loads(capsys.readouterr().out)["error"]
    # a day earlier: the store has no candles for the full 1,000-hour warm-up
    assert cli.main([*base, "--from", "20250211"]) == 1
    assert "warm-up" in json.loads(capsys.readouterr().out)["error"]
    assert _checks(url) == []


@pytest.mark.contract
def test_parity_reports_freqtrade_operational_errors(
    offline_backtest_config: dict[str, Any],
    market: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    from freqtrade.exceptions import OperationalException

    def refuse(*_a: Any, **_k: Any) -> Any:
        raise OperationalException("No data found. Terminating.")

    monkeypatch.setattr("trading_system.integrations.freqtrade.parity.run_backtest", refuse)
    now = datetime(2026, 9, 30, 12, tzinfo=UTC)
    root, url = _cli_world(tmp_path, market, monkeypatch, now)
    code = cli.main(
        ["research", "parity", "--strategy", "trend-pullback",
         "--from", f"{START:%Y%m%d}", "--to", f"{END:%Y%m%d}", "--pairs", "BTC/USDT,ETH/USDT",
         "--root", str(root), "--config", str(tmp_path / "config.json"),
         "--user-data-dir", str(offline_backtest_config["user_data_dir"]),
         "--out", str(tmp_path / "reports"), "--now", now.isoformat()]
    )  # fmt: skip
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 1
    assert out["error"].startswith("ResearchRunBroken: Freqtrade refused the backtest")
    assert "No data found" in out["error"]
    assert _checks(url) == [] and not (tmp_path / "reports").exists()

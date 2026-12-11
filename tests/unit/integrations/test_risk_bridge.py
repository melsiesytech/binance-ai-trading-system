import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from trading_system.domain.decisions import RiskCheckResult, RiskDecision
from trading_system.domain.enums import RiskOutcome
from trading_system.integrations.freqtrade.risk_bridge import NoProposals, RiskBridge

CANDLE = datetime(2025, 1, 12, 5, tzinfo=UTC)
ENTRY_TIME = CANDLE + timedelta(hours=1)  # Freqtrade enters at the next candle's open


def approved(notional: str = "10.8", min_notional: str | None = "5") -> RiskDecision:
    checks = [RiskCheckResult(code="MAX_POSITIONS", passed=True, measured="0", limit="1")]
    if min_notional is not None:
        checks.append(
            RiskCheckResult(code="MIN_NOTIONAL", passed=True, measured=notional, limit=min_notional)
        )
    return RiskDecision(
        recorded_at=CANDLE,
        proposal_id=uuid.uuid4(),
        config_version_id=uuid.uuid4(),
        engine_version="1.0.0",
        outcome=RiskOutcome.APPROVED,
        checks=checks,
        approved_notional=Decimal(notional),
        inputs={"entry_price": "60000", "slippage_limit": "0.001"},
    )


def rejected() -> RiskDecision:
    return RiskDecision(
        recorded_at=CANDLE,
        proposal_id=uuid.uuid4(),
        config_version_id=uuid.uuid4(),
        engine_version="1.0.0",
        outcome=RiskOutcome.REJECTED,
        checks=[RiskCheckResult(code="SPREAD", passed=False)],
    )


class Source:
    def __init__(self, decision: RiskDecision | None) -> None:
        self.decision = decision
        self.asked: list[tuple[str, datetime]] = []

    def decision_for(self, pair: str, candle_open: datetime, now: datetime) -> RiskDecision | None:
        self.asked.append((pair, candle_open))
        return self.decision if (pair, candle_open) == ("BTC/USDT", CANDLE) else None


def bridge(decision: RiskDecision | None) -> RiskBridge:
    return RiskBridge(Source(decision), "1h")


def test_no_proposals_source() -> None:
    assert NoProposals().decision_for("BTC/USDT", CANDLE, CANDLE) is None
    b = RiskBridge(NoProposals(), "1h")
    assert b.stake("BTC/USDT", ENTRY_TIME, 50.0, 5.0, 99.0) == 0.0
    assert b.confirm("BTC/USDT", 0.0001, 60000.0, ENTRY_TIME) is False


@pytest.mark.parametrize("now", [ENTRY_TIME, ENTRY_TIME + timedelta(minutes=59, seconds=59)])
def test_signal_candle_is_the_last_closed_one(now: datetime) -> None:
    src = Source(approved())
    RiskBridge(src, "1h").stake("BTC/USDT", now, 50.0, 5.0, 99.0)
    assert src.asked == [("BTC/USDT", CANDLE)]


def test_stake_is_the_approved_notional() -> None:
    assert bridge(approved()).stake("BTC/USDT", ENTRY_TIME, 50.0, 5.0, 99.0) == 10.8


def test_stake_zero_when_not_approved_or_other_candle() -> None:
    assert bridge(rejected()).stake("BTC/USDT", ENTRY_TIME, 50.0, 5.0, 99.0) == 0.0
    assert bridge(approved()).stake("ETH/USDT", ENTRY_TIME, 50.0, 5.0, 99.0) == 0.0
    later = ENTRY_TIME + timedelta(hours=1)
    assert bridge(approved()).stake("BTC/USDT", later, 50.0, 5.0, 99.0) == 0.0


def test_stake_zero_below_freqtrade_min_stake() -> None:
    # Freqtrade would bump it up to min_stake: never ask for that
    assert bridge(approved("10.8")).stake("BTC/USDT", ENTRY_TIME, 50.0, 12.0, 99.0) == 0.0
    assert bridge(approved("10.8")).stake("BTC/USDT", ENTRY_TIME, 50.0, None, 99.0) == 10.8


def test_stake_zero_above_max_stake() -> None:
    assert bridge(approved("10.8")).stake("BTC/USDT", ENTRY_TIME, 50.0, 5.0, 10.0) == 0.0


@pytest.mark.parametrize(
    ("amount", "rate", "ok"),
    [
        (0.00018, 60000.0, True),  # 10.8 exactly
        (0.00018, 60006.0, True),  # +0.01%: rounding tolerance
        (0.00018, 60007.0, False),  # just over the tolerance
        (0.00025, 60000.0, False),  # Freqtrade bumped the stake: 15 > 10.8
        (0.00008, 60000.0, False),  # 4.8 < min notional 5
    ],
)
def test_confirm_rechecks_final_amount(amount: float, rate: float, ok: bool) -> None:
    assert bridge(approved()).confirm("BTC/USDT", amount, rate, ENTRY_TIME) is ok


def test_confirm_false_when_not_approved() -> None:
    assert bridge(rejected()).confirm("BTC/USDT", 0.00018, 60000.0, ENTRY_TIME) is False
    assert bridge(None).confirm("BTC/USDT", 0.00018, 60000.0, ENTRY_TIME) is False


def test_confirm_false_without_min_notional_check() -> None:
    d = approved(min_notional=None)
    assert bridge(d).confirm("BTC/USDT", 0.00018, 60000.0, ENTRY_TIME) is False


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.0])
def test_confirm_refuses_non_finite_or_non_positive(bad: float) -> None:
    assert bridge(approved()).confirm("BTC/USDT", bad, 60000.0, ENTRY_TIME) is False
    assert bridge(approved()).confirm("BTC/USDT", 0.00018, bad, ENTRY_TIME) is False


def test_naive_time_raises() -> None:
    with pytest.raises(ValueError):
        bridge(approved()).stake("BTC/USDT", datetime(2025, 1, 12, 6), 50.0, 5.0, 99.0)


@pytest.mark.parametrize(
    ("amount", "rate", "ok"),
    [
        (0.00017, 60060.0, True),  # +0.1%: at the slippage limit
        (0.000175, 61500.0, False),  # value ≈ 10.76 fits, but the fill is 2.5% above entry
    ],
)
def test_confirm_refuses_fill_far_above_entry(amount: float, rate: float, ok: bool) -> None:
    assert bridge(approved()).confirm("BTC/USDT", amount, rate, ENTRY_TIME) is ok


@pytest.mark.parametrize("inputs", [{}, {"entry_price": "60000"}, {"slippage_limit": "0.001"}])
def test_confirm_false_without_entry_inputs(inputs: dict[str, str]) -> None:
    d = approved().model_copy(update={"inputs": inputs})
    assert bridge(d).confirm("BTC/USDT", 0.00018, 60000.0, ENTRY_TIME) is False

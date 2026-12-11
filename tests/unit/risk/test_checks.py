from trading_system.risk.checks import CHECKS, Severity

SPEC_CHECKS = {
    "TRADING_MODE": Severity.REJECT,
    "EMERGENCY_STOP": Severity.REJECT,
    "DATA_STATUS": Severity.DEFER,
    "DATA_FRESH": Severity.DEFER,
    "ALLOWLIST": Severity.REJECT,
    "STRATEGY_ELIGIBLE": Severity.REJECT,
    "FUNDAMENTAL_BLOCK": Severity.REJECT,
    "REGIME_CONFIDENT": Severity.REJECT,
    "DUPLICATE_PROPOSAL": Severity.REJECT,
    "PAIR_ALREADY_OPEN": Severity.REJECT,
    "MAX_POSITIONS": Severity.REJECT,
    "PER_ASSET_CAP": Severity.REJECT,
    "TOTAL_EXPOSURE": Severity.REJECT,
    "DAILY_LOSS": Severity.REJECT,
    "WEEKLY_LOSS": Severity.REJECT,
    "DRAWDOWN_BREAKER": Severity.REVIEW,
    "CONSECUTIVE_LOSS_COOLDOWN": Severity.REJECT,
    "SPREAD": Severity.REJECT,
    "SLIPPAGE": Severity.REJECT,
    "PRECISION": Severity.REJECT,
    "MIN_NOTIONAL": Severity.REJECT,
    "AVAILABLE_BALANCE": Severity.REJECT,
    "CORRELATED_EXPOSURE": Severity.REJECT,
    "STATE_CONSISTENT": Severity.REJECT,
    "RISK_ENGINE_FAULT": Severity.REJECT,
}


def test_catalogue_matches_spec() -> None:
    assert CHECKS == SPEC_CHECKS


def test_severity_order() -> None:
    assert Severity.REVIEW > Severity.REJECT > Severity.DEFER

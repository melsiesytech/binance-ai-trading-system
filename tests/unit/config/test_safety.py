from pathlib import Path

import pytest

from trading_system.config.safety import UnsafeConfigurationError, load_safety_settings

FLAGS = [
    "LIVE_TRADING_ENABLED",
    "LIVE_EXECUTION_IMPLEMENTED",
    "ALLOW_WITHDRAWALS",
    "ALLOW_MARGIN",
    "ALLOW_FUTURES",
]


def test_defaults_are_safe() -> None:
    s = load_safety_settings({})
    assert s.trading_mode == "paper"
    assert not any(
        [
            s.live_trading_enabled,
            s.live_execution_implemented,
            s.allow_withdrawals,
            s.allow_margin,
            s.allow_futures,
        ]
    )


def test_live_mode_refused() -> None:
    with pytest.raises(UnsafeConfigurationError, match="TRADING_MODE"):
        load_safety_settings({"TRADING_MODE": "live"})


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("value", ["true", "1", "yes", "True", "on"])
def test_unsafe_flag_refused(flag: str, value: str) -> None:
    with pytest.raises(UnsafeConfigurationError, match=flag):
        load_safety_settings({flag: value})


@pytest.mark.parametrize("value", ["false", "False", "FALSE", "0"])
def test_false_spellings_accepted(value: str) -> None:
    assert load_safety_settings({f: value for f in FLAGS}).allow_futures is False


@pytest.mark.parametrize("value", ["False ", "no", "", "maybe"])
def test_ambiguous_values_refused(value: str) -> None:
    with pytest.raises(UnsafeConfigurationError, match="ALLOW_MARGIN"):
        load_safety_settings({"ALLOW_MARGIN": value})


def test_env_file_unsafe_value_refused(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("ALLOW_FUTURES=true\n")
    with pytest.raises(UnsafeConfigurationError, match="ALLOW_FUTURES"):
        load_safety_settings({}, env_file=env_file)


def test_process_env_overrides_file_and_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("ALLOW_MARGIN=false\n")
    monkeypatch.setenv("ALLOW_MARGIN", "true")
    with pytest.raises(UnsafeConfigurationError, match="ALLOW_MARGIN"):
        load_safety_settings(env_file=env_file)


def test_lowercase_env_keys_are_checked() -> None:
    with pytest.raises(UnsafeConfigurationError, match="ALLOW_FUTURES"):
        load_safety_settings({"allow_futures": "true"})


def test_multiple_offenders_all_listed() -> None:
    with pytest.raises(UnsafeConfigurationError) as exc:
        load_safety_settings({"ALLOW_MARGIN": "true", "ALLOW_FUTURES": "1"})
    assert "ALLOW_MARGIN" in str(exc.value)
    assert "ALLOW_FUTURES" in str(exc.value)


@pytest.mark.parametrize("order", ["lower_first", "upper_first"])
def test_conflicting_case_spellings_refused(order: str) -> None:
    pairs = [("live_trading_enabled", "true"), ("LIVE_TRADING_ENABLED", "false")]
    if order == "upper_first":
        pairs.reverse()
    with pytest.raises(UnsafeConfigurationError, match="LIVE_TRADING_ENABLED"):
        load_safety_settings(dict(pairs))

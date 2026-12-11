import re
from pathlib import Path

import yaml
from dotenv import dotenv_values

from trading_system.config.safety import load_safety_settings
from trading_system.config.settings import load_app_settings

ROOT = Path(__file__).resolve().parents[2]


def _compose() -> dict[str, dict[str, dict[str, object]]]:
    data = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    assert isinstance(data, dict)
    return data


def test_all_ports_localhost() -> None:
    for name, svc in _compose()["services"].items():
        for port in svc.get("ports", []) or []:  # type: ignore[union-attr]
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port}"


def test_no_secrets_inline() -> None:
    for name, svc in _compose()["services"].items():
        env = svc.get("environment", {}) or {}
        items = env.items() if isinstance(env, dict) else (e.split("=", 1) for e in env)  # type: ignore[union-attr]
        for key, value in items:
            if re.search(r"PASSWORD|SECRET|KEY|TOKEN", str(key), re.I):
                assert str(value).startswith("${"), f"{name}.{key} must come from the environment"


def test_freqtrade_base_pinned() -> None:
    first_from = next(
        line for line in (ROOT / "Dockerfile").read_text().splitlines() if line.startswith("FROM")
    )
    assert first_from.split()[1] == "freqtradeorg/freqtrade:2026.11"


def test_env_example_is_safe() -> None:
    values = dotenv_values(ROOT / ".env.example")
    load_safety_settings(values)
    load_app_settings(values)


def test_env_file_never_in_image() -> None:
    ignored = (ROOT / ".dockerignore").read_text().split()
    assert ".env" in ignored
    assert ".git" in ignored


def test_constraints_exclude_editable_installs() -> None:
    # Freqtrade's image installs freqtrade editable; `-e` lines are invalid as constraints.
    assert "pip freeze --exclude-editable" in (ROOT / "Dockerfile").read_text()


def test_freqtrade_service_safe() -> None:
    svc = _compose()["services"]["freqtrade"]
    for port in svc.get("ports", []) or []:  # type: ignore[union-attr]
        assert str(port).startswith("127.0.0.1:")
    command = " ".join(str(c) for c in svc["command"])  # type: ignore[union-attr]
    assert "--strategy ConductorStrategy" in command
    assert "/freqtrade/config/freqtrade/config.json" in command
    for forbidden in ("--dry-run-wallet", "live", "--db-url sqlite:///tradesv3.sqlite"):
        assert forbidden not in command
    assert svc.get("env_file") == ".env"


def test_env_example_has_api_placeholders_only() -> None:
    values = dotenv_values(ROOT / ".env.example")
    for key in (
        "FREQTRADE__API_SERVER__USERNAME",
        "FREQTRADE__API_SERVER__PASSWORD",
        "FREQTRADE__API_SERVER__JWT_SECRET_KEY",
    ):
        assert key in values
    assert not any(k.startswith("FREQTRADE__EXCHANGE") for k in values)
    assert "FREQTRADE__DRY_RUN" not in values


def test_image_contains_strategy_and_config() -> None:
    text = (ROOT / "Dockerfile").read_text()
    assert "user_data/strategies" in text
    assert "config" in text.split("COPY")[-1] or "COPY --chown=ftuser:ftuser config" in text


def test_freqtrade_service_starts_through_guarded_launcher() -> None:
    # FreqtradeBot builds the exchange before it loads the strategy, so the merged
    # config must be validated before `freqtrade` itself starts.
    svc = _compose()["services"]["freqtrade"]
    assert svc["entrypoint"] == [  # type: ignore[index]
        "python",
        "-m",
        "trading_system.integrations.freqtrade.launch",
    ]
    assert svc["command"][0] == "trade"  # type: ignore[index]

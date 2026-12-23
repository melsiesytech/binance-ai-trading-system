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
                ok = str(value).startswith("${") or value == "" or "${" in str(value)
                assert ok, f"{name}.{key} must come from the environment"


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


def test_bot_waits_for_database_and_migrations() -> None:
    services = _compose()["services"]
    migrate = services["migrate"]
    assert migrate["command"] == ["db", "setup"]
    assert migrate["depends_on"] == {"db": {"condition": "service_healthy"}}
    assert migrate.get("restart", "no") == "no"
    assert services["freqtrade"]["depends_on"] == {
        "db": {"condition": "service_healthy"},
        "migrate": {"condition": "service_completed_successfully"},
    }


def test_owner_password_reaches_only_the_database_and_migrate() -> None:
    """D-24: the bot and ops run as the app role. The owner password is in .env (the db
    container needs it), so every other service blanks it over env_file."""
    services = _compose()["services"]
    env = services["migrate"]["environment"]
    assert env["MIGRATION_DATABASE_URL"] == (
        "postgresql+psycopg://trading:${POSTGRES_PASSWORD:?set POSTGRES_PASSWORD in .env}"
        "@db:5432/trading"
    )
    for name in ("freqtrade", "app", "ops", "research"):
        assert services[name]["environment"]["POSTGRES_PASSWORD"] == "", name
    example = dotenv_values(ROOT / ".env.example")
    assert "POSTGRES_APP_PASSWORD" in example  # scripts/init_env.* fill it


APP_URL = (
    "postgresql+psycopg://trading_app:${POSTGRES_APP_PASSWORD:?set POSTGRES_APP_PASSWORD "
    "in .env (run scripts/init_env.ps1)}@db:5432/trading"
)


def test_app_role_credentials_have_one_source() -> None:
    """migrate sets trading_app's password from POSTGRES_APP_PASSWORD; the bot, ops and
    health check get DATABASE_URL built from the same variable (overriding .env), and
    backup logs in with it. A stale DATABASE_URL in .env can no longer point them at a
    different database or password."""
    services = _compose()["services"]
    assert services["migrate"]["environment"]["POSTGRES_APP_PASSWORD"].startswith(
        "${POSTGRES_APP_PASSWORD:?"
    )
    for name in ("app", "freqtrade", "ops", "research"):
        assert services[name]["environment"]["DATABASE_URL"] == APP_URL, name
    assert services["backup"]["environment"]["PGPASSWORD"].startswith("${POSTGRES_APP_PASSWORD:?")


def test_backup_sidecar() -> None:
    svc = _compose()["services"]["backup"]
    assert svc["image"] == "postgres:17"  # pg_dump matches the server version
    assert svc["restart"] == "unless-stopped" and not svc.get("ports")
    env = svc["environment"]
    assert env["PGUSER"] == "trading_app"  # dumps as the add-and-read role
    assert env["PGPASSWORD"].startswith("${POSTGRES_APP_PASSWORD")
    assert "env_file" not in svc  # needs only its own variables
    assert "./backups:/backups" in svc["volumes"]
    assert "./deployment/backup/backup.sh:/backup.sh:ro" in svc["volumes"]


def test_ops_service() -> None:
    services = _compose()["services"]
    svc = services["ops"]
    assert svc["command"] == ["ops", "run"]
    assert svc["restart"] == "unless-stopped" and not svc.get("ports")
    assert svc["environment"]["POSTGRES_PASSWORD"] == ""  # app role only
    assert svc["depends_on"] == services["freqtrade"]["depends_on"]
    vols = svc["volumes"]
    assert "ftdb:/freqtrade/user_data/db:ro" in vols  # reads Freqtrade's DB, never writes
    assert "ftfund:/freqtrade/user_data/fundamentals" in vols
    assert "./config/fundamentals:/freqtrade/config/fundamentals:ro" in vols
    assert "./backups:/freqtrade/backups" in vols and "./reports:/freqtrade/reports" in vols


def test_ops_mounts_intelligence_config_read_only() -> None:
    """The governance job reads governance.yaml and gate.yaml; it never writes config."""
    vols = _compose()["services"]["ops"]["volumes"]
    assert "./config/intelligence:/freqtrade/config/intelligence:ro" in vols
    config_mounts = [v for v in vols if str(v).startswith("./config/")]
    assert config_mounts and all(str(v).endswith(":ro") for v in config_mounts)


def test_capture_service() -> None:
    """Public market data only: no .env, no database, no ports. Writes the marketdata volume;
    ops reads it (health.capture, health.disk) and never writes it."""
    services = _compose()["services"]
    svc = services["capture"]
    assert svc["command"] == ["ops", "capture"]
    assert svc["restart"] == "unless-stopped" and not svc.get("ports")
    assert "env_file" not in svc
    assert "DATABASE_URL" not in (svc.get("environment") or {})
    assert "depends_on" not in svc
    health = " ".join(str(c) for c in svc["healthcheck"]["test"])
    assert "python -m trading_system ops capture-health" in health
    assert svc["volumes"] == ["marketdata:/freqtrade/user_data/marketdata"]
    assert "marketdata:/freqtrade/user_data/marketdata:ro" in services["ops"]["volumes"]
    assert "marketdata" in _compose()["volumes"]
    # the volume mount point exists in the image, owned by ftuser (else root-owned, unwritable)
    assert "/freqtrade/user_data/marketdata" in (ROOT / "Dockerfile").read_text()


def test_research_service() -> None:
    """Weekly universe and archive jobs (Phase 9): public market data only, no API keys and
    no .env (it holds the Freqtrade API secrets). Ledger access as the app role; Telegram
    alerts are send-only and the only other secrets it gets."""
    services = _compose()["services"]
    svc = services["research"]
    assert svc["command"] == ["research", "run"]
    assert svc["restart"] == "unless-stopped" and not svc.get("ports")
    assert "env_file" not in svc
    env = svc["environment"]
    assert env["DATABASE_URL"] == APP_URL
    assert env["POSTGRES_PASSWORD"] == ""
    assert set(env) == {
        "DATABASE_URL",
        "POSTGRES_PASSWORD",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "INBOX_GITHUB_TOKEN",
    }
    assert env["INBOX_GITHUB_TOKEN"] == "${INBOX_GITHUB_TOKEN}"  # from .env, no default (D-66)
    assert env["TELEGRAM_BOT_TOKEN"] == "${TELEGRAM_BOT_TOKEN:-}"
    assert env["TELEGRAM_CHAT_ID"] == "${TELEGRAM_CHAT_ID:-}"
    assert not any(re.search(r"BINANCE|EXCHANGE|API_KEY|SECRET", str(k), re.I) for k in env)
    assert svc["depends_on"] == services["ops"]["depends_on"]
    vols = svc["volumes"]
    assert "marketdata:/freqtrade/user_data/marketdata" in vols  # read-write: it writes the store
    assert "./reports:/freqtrade/reports" in vols
    assert set(vols) == {
        "marketdata:/freqtrade/user_data/marketdata",
        "./reports:/freqtrade/reports",
        "models:/freqtrade/user_data/models",
    }


def test_inbox_token_reaches_only_the_research_service() -> None:
    """D-66: the GitHub token for the inbox repository is given to research alone. A service
    that reads .env (env_file) has it blanked, so .env cannot leak it there; any other
    service neither reads .env nor names it."""
    for name, svc in _compose()["services"].items():
        env = svc.get("environment", {}) or {}
        assert isinstance(env, dict), name
        if name == "research":
            assert env["INBOX_GITHUB_TOKEN"] == "${INBOX_GITHUB_TOKEN}"
            assert "env_file" not in svc
        elif "env_file" in svc:
            assert env.get("INBOX_GITHUB_TOKEN") == "", f"{name} reads .env: blank the token"
        else:
            assert "INBOX_GITHUB_TOKEN" not in env, name
        if name != "research":
            assert not any("INBOX_GITHUB_TOKEN" in str(v) for v in env.values()), name


def test_env_example_leaves_the_inbox_token_empty() -> None:
    values = dotenv_values(ROOT / ".env.example")
    assert values["INBOX_GITHUB_TOKEN"] == ""
    text = (ROOT / ".env.example").read_text()
    assert "melsiesytech/trading-research-inbox" in text and "Contents" in text


def test_every_long_running_service_restarts() -> None:
    for name, svc in _compose()["services"].items():
        if name not in ("migrate", "app"):
            assert svc.get("restart") == "unless-stopped", name


def test_research_service_uses_research_image() -> None:
    assert _compose()["services"]["research"]["build"] == {
        "context": ".",
        "dockerfile": "Dockerfile.research",
    }


def test_other_services_use_trading_image() -> None:
    services = _compose()["services"]
    built = {name for name, svc in services.items() if "build" in svc and name != "research"}
    assert built == {"migrate", "app", "freqtrade", "ops", "capture", "dashboard"}
    for name in built:
        assert services[name]["build"] == ".", name


def _instructions(name: str) -> str:
    """Dockerfile text with comments dropped and continued lines joined."""
    lines = (ROOT / name).read_text().splitlines()
    text = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    return text.replace("\\\n", " ")


def test_trading_dockerfile_removes_research_package() -> None:
    """Multi-stage: the source stage copies ``src`` and removes the research package; the
    final stage copies only that pruned tree, so no layer of the image holds research code."""
    text = _instructions("Dockerfile")
    stages = re.split(r"^FROM ", text, flags=re.M)[1:]
    assert len(stages) == 2
    source, final = stages
    assert source.startswith("freqtradeorg/freqtrade:2026.11 AS source")
    assert source.index("COPY src ./src") < source.index("RUN rm -rf src/trading_system/research")
    assert final.startswith("freqtradeorg/freqtrade:2026.11\n")
    copies = [line for line in final.splitlines() if line.startswith("COPY")]
    assert not any(re.search(r"\bsrc\b", line) and "--from=source" not in line for line in copies)
    assert "COPY --from=source --chown=ftuser:ftuser /src ./" in copies
    assert final.index("COPY --from=source") < final.index("pip install")
    assert "USER ftuser" in final
    assert "[research]" not in text and "apt-get" not in text


def test_research_dockerfile_installs_extra_and_git() -> None:
    text = _instructions("Dockerfile.research")
    lines = text.splitlines()
    assert [x for x in lines if x.startswith("FROM")] == ["FROM freqtradeorg/freqtrade:2026.11"]
    apt = next(line for line in lines if "apt-get install" in line)
    assert "apt-get install -y --no-install-recommends git" in apt
    assert "rm -rf /var/lib/apt/lists/*" in apt
    assert [x for x in lines if x.startswith("USER")] == ["USER root", "USER ftuser"]
    assert lines.index("USER root") < lines.index(apt) < lines.index("USER ftuser")
    assert "pip freeze --exclude-editable" in text
    assert '--constraint /tmp/freqtrade-constraints.txt ".[research]"' in text
    assert "COPY --chown=ftuser:ftuser user_data/strategies /freqtrade/user_data/strategies" in text
    assert "COPY --chown=ftuser:ftuser config /freqtrade/config" in text
    assert "/freqtrade/user_data/marketdata" in text  # volume mount point owned by ftuser
    assert 'ENTRYPOINT ["python", "-m", "trading_system"]' in lines
    assert 'CMD ["research", "run"]' in lines


MODELS_DIR = "/freqtrade/user_data/models"


def test_models_volume_read_only_for_trading() -> None:
    """Only research writes model artefacts; the trading side reads them read-only, and both
    images own the mount point so a fresh named volume is writable by research."""
    data = _compose()
    services = data["services"]
    assert "models" in data["volumes"]
    mounts = {
        name: [str(v) for v in svc.get("volumes", []) if "models" in str(v)]
        for name, svc in services.items()
    }
    assert {name: found for name, found in mounts.items() if found} == {
        "research": [f"models:{MODELS_DIR}"],
        "freqtrade": [f"models:{MODELS_DIR}:ro"],
        "ops": [f"models:{MODELS_DIR}:ro"],
    }
    for name in ("Dockerfile", "Dockerfile.research"):
        lines = _instructions(name).splitlines()
        mkdir = next(i for i, x in enumerate(lines) if x.startswith("RUN mkdir -p"))
        assert MODELS_DIR in lines[mkdir].split(), name
        users = [x for x in lines[:mkdir] if x.startswith("USER")]
        assert users[-1] == "USER ftuser", name  # created, so owned, by the runtime user


def test_dashboard_service_is_local_and_read_only() -> None:
    """No .env (it holds the Freqtrade API secrets), the app role only, every mount read-only
    and one port on this computer."""
    svc = _compose()["services"]["dashboard"]
    assert svc["command"] == ["dashboard", "serve", "--host", "0.0.0.0"]
    assert svc["ports"] == ["127.0.0.1:8090:8090"]
    assert "env_file" not in svc
    assert svc["environment"] == {"DATABASE_URL": APP_URL, "POSTGRES_PASSWORD": ""}
    assert svc["volumes"] and all(str(v).endswith(":ro") for v in svc["volumes"])
    assert svc["read_only"] is True and svc["cap_drop"] == ["ALL"]

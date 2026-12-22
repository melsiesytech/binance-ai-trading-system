"""Owner commands that read or change the bot's ledger must run where that ledger is
reachable: inside the ops container (DATABASE_URL points at db:5432, which the Windows
host cannot resolve). Running them on the host would fail or write to another ledger."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEDGER_COMMANDS = r"(risk |strategy |evaluate capital|ops |evidence )"


def test_ledger_commands_run_in_the_ops_container() -> None:
    text = (ROOT / "docs/OPERATIONS_RUNBOOK.md").read_text()
    host = re.findall(rf"^uv run python -m trading_system {LEDGER_COMMANDS}.*$", text, re.M)
    assert host == []
    assert "docker compose exec ops python -m trading_system risk emergency-stop on" in text
    assert (
        "docker compose exec ops python -m trading_system strategy promote trend-pullback "
        "--report /freqtrade/reports/validation/" in text
    )


def test_evidence_commands_run_in_the_ops_container() -> None:
    text = (ROOT / "docs/OPERATIONS_RUNBOOK.md").read_text()
    for command in (
        "evidence calibrate --out /freqtrade/reports/calibration",
        "evidence import-legacy --reports /freqtrade/reports/validation",
        "evidence sign --result /freqtrade/reports/calibration/",
        "evidence trials",
    ):
        assert f"docker compose exec ops python -m trading_system {command}" in text


def test_validate_runs_in_container_form_with_the_ledger_up() -> None:
    """validate opens the ledger (holdout guard, trial registry), so the runbook command must
    start its dependencies (no --no-deps) and write where the ops container can read."""
    text = (ROOT / "docs/OPERATIONS_RUNBOOK.md").read_text()
    lines = [ln.strip() for ln in text.splitlines() if "-m trading_system validate" in ln]
    assert lines, "the runbook has no validate command"
    for line in lines:
        assert line.startswith("docker compose run --rm "), line
        assert "--no-deps" not in line, line
        assert "--entrypoint python freqtrade -m trading_system validate" in line, line
        assert "--out /freqtrade/reports/validation" in line, line
        assert ":/freqtrade/reports" in line, line


def test_research_commands_run_in_their_containers() -> None:
    """Phase 9 commands run in the `research` container (the store lives on the `marketdata`
    volume, which the Windows host does not see); capture-report runs in `ops`."""
    text = (ROOT / "docs/OPERATIONS_RUNBOOK.md").read_text()
    prefix = "docker compose exec research python -m trading_system research"
    for command in (
        "data sync --interval 1h",
        "data verify --interval 1h --period",
        "data report --interval 1h --out /freqtrade/reports/data",
        "universe backfill --from 2023-01-02",
        "universe select",
        "data sync --interval 1m --universe-members",
    ):
        assert f"{prefix} {command}" in text, command
    assert "docker compose exec ops python -m trading_system ops capture-report --days 30" in text
    assert not re.findall(r"^uv run python -m trading_system research.*$", text, re.M)


def test_phase10_research_commands_run_in_the_research_container() -> None:
    """Phase 10 commands need the research image (the trading image has no research code);
    the one `app` command proves that and is expected to exit 2."""
    text = (ROOT / "docs/OPERATIONS_RUNBOOK.md").read_text()
    prefix = "docker compose exec research python -m trading_system research"
    for command in (
        "screen bench --variants 200 --jobs 4",
        "screen run --spec /freqtrade/config/strategies/grammar/trend-pullback.json",
        "parity --strategy trend-pullback --from",
        "inbox check",
        "inbox pull",
    ):
        assert f"{prefix} {command}" in text, command
    assert "docker compose run --rm --no-deps app research data report --interval 1h" in text
    # D-66 undecided: the research service mounts no local repository, so only https
    step = text[text.index("**7. The hypothesis inbox") :]
    assert "an absolute path" not in step and "`https://` address" in step
    elsewhere = re.findall(
        r"docker compose (?:exec|run)[^\n`]*?[ \t](?:ops|freqtrade)[ \t]+"
        r"(?:(?:python )?-m trading_system[ \t]+)?research\b.*",
        text,
    )
    assert elsewhere == []

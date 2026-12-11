"""Freqtrade launcher: validate the merged configuration, then hand over to Freqtrade.

``python -m trading_system.integrations.freqtrade.launch trade --config ...``

FreqtradeBot removes exchange credentials from its config and builds (and may
authenticate) the exchange *before* it loads the strategy, so the guard inside
ConductorStrategy cannot see credentials and runs too late for ``trade``. This launcher
builds the same merged configuration Freqtrade will use (files + FREQTRADE__* env vars
+ CLI flags), validates it, and only then replaces itself with ``freqtrade``. Any error
while building or validating the configuration stops the start (fail closed).

Other subcommands (download-data, backtesting, show-config, ...) place no orders and are
passed through; when they load ConductorStrategy its own guard still runs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from trading_system.config.risk import load_risk_config
from trading_system.config.safety import UnsafeConfigurationError
from trading_system.integrations.freqtrade.guard import load_allowlist, validate_freqtrade_config

GUARDED_COMMANDS = frozenset({"trade"})
CONFIG_DIR = Path(os.environ.get("TRADING_SYSTEM_CONFIG_DIR", "/freqtrade/config"))


def _config_dir() -> Path:
    if CONFIG_DIR.is_dir():
        return CONFIG_DIR
    return Path(__file__).resolve().parents[4] / "config"  # source checkout


def check(argv: list[str]) -> None:
    """Build Freqtrade's merged config for ``argv`` and validate it. Raises on any problem."""
    from freqtrade.commands import Arguments
    from freqtrade.configuration import Configuration

    args = Arguments(argv).get_parsed_arg()
    config = Configuration(args, None).get_config()
    cfg_dir = _config_dir()
    validate_freqtrade_config(
        config,
        load_risk_config(cfg_dir / "risk" / "provisional.yaml"),
        load_allowlist(cfg_dir / "freqtrade" / "pairs.json"),
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in GUARDED_COMMANDS:
        try:
            check(argv)
        except UnsafeConfigurationError as exc:  # message never contains secret values
            print(f"freqtrade start refused: {exc}", file=sys.stderr)
            return 1
        except (Exception, SystemExit) as exc:  # argparse exits; any error stops the start
            # Other errors (e.g. schema validation) may quote config values, so only the
            # type is shown. `freqtrade show-config` prints the config with secrets redacted.
            print(
                f"freqtrade start refused: could not build the configuration "
                f"({type(exc).__name__}); check it with `show-config`",
                file=sys.stderr,
            )
            return 1
    os.execvp("freqtrade", ["freqtrade", *argv])  # noqa: S606,S607 - fixed program name
    return 0  # only reached when execvp is replaced in tests


if __name__ == "__main__":
    sys.exit(main())

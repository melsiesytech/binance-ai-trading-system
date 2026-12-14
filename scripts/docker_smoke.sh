#!/usr/bin/env bash
# Smoke-test a built image: runtime Python, Freqtrade intact, no broken deps,
# our package importable, migrations + health check, unsafe config refused.
# Usage: scripts/docker_smoke.sh IMAGE [PLATFORM]
set -euo pipefail
IMAGE="${1:?usage: docker_smoke.sh IMAGE [PLATFORM]}"
PLATFORM="${2:-}"
run() { docker run --rm ${PLATFORM:+--platform "$PLATFORM"} --entrypoint sh "$IMAGE" -c "$1"; }

echo "== architecture"; run 'uname -m'
echo "== python";       PY="$(run 'python --version')"; echo "$PY"
[[ "$PY" == "Python 3.14."* ]] || { echo "FAIL: expected Python 3.14.x" >&2; exit 1; }
echo "== freqtrade";    run 'freqtrade --version' | grep -q "freqtrade 2026.11"
echo "== pip check";    run 'pip check'
echo "== imports";      run 'python -c "import psycopg, structlog, trading_system; print(trading_system.__version__)"'
echo "== research deps"; run 'python -c "import duckdb, websockets, trading_system.research; print(\"duckdb\", duckdb.__version__, \"websockets\", websockets.__version__)"'
echo "== research data report on an empty store (expect exit 0)"
run 'cd /tmp && python -m trading_system research data report --interval 1h --root /tmp/md --out /tmp/r && test -f /tmp/r/data-report-1h.json'
echo "== health on migrated sqlite (expect healthy, exit 0)"
run 'cd /tmp && python -c "from trading_system.persistence.db import run_migrations as r; r(\"sqlite:////tmp/t.db\")" && DATABASE_URL=sqlite:////tmp/t.db python -m trading_system health'
echo "== unsafe flag (expect refusal, exit 1)"
if run 'DATABASE_URL=sqlite:////tmp/t.db ALLOW_FUTURES=true python -m trading_system health'; then
  echo "FAIL: unsafe configuration was accepted" >&2; exit 1
fi
FTCFG=/freqtrade/config/freqtrade/config.json
FTENV='FREQTRADE__API_SERVER__USERNAME=smoke FREQTRADE__API_SERVER__PASSWORD=smoke-test-password-0001 FREQTRADE__API_SERVER__JWT_SECRET_KEY=smoke-smoke-smoke-smoke-smoke-smoke'
echo "== freqtrade config is dry-run"
run "$FTENV freqtrade show-config --config $FTCFG" | grep -q '"dry_run": true'
echo "== ConductorStrategy loads"
run "$FTENV freqtrade list-strategies --config $FTCFG" | grep -E "ConductorStrategy.*OK"
# list-strategies only imports the class; loading it through Freqtrade's resolver runs
# the constructor, which is where the guard lives.
LOAD="python -c \"from freqtrade.configuration import Configuration as C; from freqtrade.resolvers import StrategyResolver as R; R.load_strategy(C.from_files(['$FTCFG'])); print('STRATEGY_LOADED')\""
echo "== strategy constructor accepts the shipped config"
run "$FTENV $LOAD" | grep -q STRATEGY_LOADED
for override in FREQTRADE__DRY_RUN=false FREQTRADE__EXCHANGE__KEY=abc FREQTRADE__TRADING_MODE=futures; do
  echo "== $override must be refused"
  if run "$FTENV $override $LOAD" 2>&1 | grep -q STRATEGY_LOADED; then
    echo "FAIL: strategy loaded with $override" >&2; exit 1
  fi
done
# `freqtrade trade` builds the exchange before the strategy, so the launcher must refuse
# unsafe merged configs before Freqtrade starts at all.
LAUNCH="python -m trading_system.integrations.freqtrade.launch trade --config $FTCFG --strategy ConductorStrategy"
for override in FREQTRADE__DRY_RUN=false FREQTRADE__EXCHANGE__KEY=abc FREQTRADE__TRADING_MODE=futures FREQTRADE__API_SERVER__PASSWORD=change-me; do
  echo "== launcher refuses $override"
  OUT="$(run "$FTENV $override $LAUNCH 2>&1; echo EXIT=\$?" || true)"
  grep -q "freqtrade start refused" <<<"$OUT" && grep -q "EXIT=1" <<<"$OUT" \
    || { echo "FAIL: launcher did not refuse $override" >&2; echo "$OUT" >&2; exit 1; }
done
echo "== launcher passes other commands through"
run "python -m trading_system.integrations.freqtrade.launch --version" | grep -q "freqtrade 2026.11"
echo "== smoke OK: $IMAGE ${PLATFORM}"

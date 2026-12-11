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
echo "== health on migrated sqlite (expect healthy, exit 0)"
run 'cd /tmp && python -c "from trading_system.persistence.db import run_migrations as r; r(\"sqlite:////tmp/t.db\")" && DATABASE_URL=sqlite:////tmp/t.db python -m trading_system health'
echo "== unsafe flag (expect refusal, exit 1)"
if run 'DATABASE_URL=sqlite:////tmp/t.db ALLOW_FUTURES=true python -m trading_system health'; then
  echo "FAIL: unsafe configuration was accepted" >&2; exit 1
fi
echo "== smoke OK: $IMAGE ${PLATFORM}"

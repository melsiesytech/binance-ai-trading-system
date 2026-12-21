#!/usr/bin/env bash
# Smoke-test a built research image (Dockerfile.research): runtime Python, Freqtrade intact,
# no broken deps, the research package and its dependencies present, git for the inbox.
# Usage: scripts/docker_smoke_research.sh IMAGE [PLATFORM]
set -euo pipefail
IMAGE="${1:?usage: docker_smoke_research.sh IMAGE [PLATFORM]}"
PLATFORM="${2:-}"
run() { docker run --rm ${PLATFORM:+--platform "$PLATFORM"} --entrypoint sh "$IMAGE" -c "$1"; }

echo "== architecture"; run 'uname -m'
echo "== python";       PY="$(run 'python --version')"; echo "$PY"
[[ "$PY" == "Python 3.14."* ]] || { echo "FAIL: expected Python 3.14.x" >&2; exit 1; }
echo "== freqtrade";    run 'freqtrade --version' | grep -q "freqtrade 2026.11"
echo "== pip check";    run 'pip check'
echo "== research deps"; run 'python -c "import duckdb, websockets, trading_system.research; print(\"duckdb\", duckdb.__version__, \"websockets\", websockets.__version__)"'
echo "== git";          run 'git --version'
echo "== research data report on an empty store (expect exit 0)"
run 'cd /tmp && python -m trading_system research data report --interval 1h --root /tmp/md --out /tmp/r && test -f /tmp/r/data-report-1h.json'
echo "== screener command present"
run 'python -m trading_system research screen bench --help' >/dev/null
echo "== smoke OK: $IMAGE ${PLATFORM}"

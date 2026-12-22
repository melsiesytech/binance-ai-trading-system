#!/usr/bin/env bash
# Smoke-test a built research image (Dockerfile.research): runtime Python, Freqtrade intact,
# no broken deps, the research package and its dependencies present, git for the inbox,
# no LLM SDK.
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
echo "== no LLM SDK (the list and the check of scripts/check_trading_image.py)"
docker run --rm -i ${PLATFORM:+--platform "$PLATFORM"} --entrypoint python "$IMAGE" -c \
  'import sys, types; m = types.ModuleType("check_trading_image"); exec(sys.stdin.read(), m.__dict__); p = m._llm_problems(); [print(f"FAIL: {x}") for x in p]; sys.exit(1 if p else print("OK: no LLM SDK"))' \
  < "$(dirname "$0")/check_trading_image.py"
echo "== research data report on an empty store (expect exit 0)"
run 'cd /tmp && python -m trading_system research data report --interval 1h --root /tmp/md --out /tmp/r && test -f /tmp/r/data-report-1h.json'
echo "== screener command present"
run 'python -m trading_system research screen bench --help' >/dev/null
echo "== smoke OK: $IMAGE ${PLATFORM}"

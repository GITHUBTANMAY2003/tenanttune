set -euo pipefail

LOG_DIR="${LOG_DIR:-/kaggle/working}"
LOG="$LOG_DIR/gateway.log"
PID_FILE="$LOG_DIR/gateway.pid"
GATEWAY_URL="http://localhost:9000"
TIMEOUT=60

fail() {
  echo "$1, last lines of $LOG:"
  tail -n 40 "$LOG"
  kill "$pid" 2>/dev/null || true
  rm -f "$PID_FILE"
  exit 1
}

if [ -z "${ADMIN_TOKEN:-}" ]; then
  echo "environment variable ADMIN_TOKEN is not set"
  exit 1
fi
if curl -s -o /dev/null "$GATEWAY_URL/health"; then
  echo "port 9000 is already in use, stop that server first"
  exit 1
fi

cd "$(dirname "$0")/.."
nohup python -m tenanttune.gateway.app > "$LOG" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$PID_FILE"
echo "starting the gateway, log: $LOG"

SECONDS=0
until curl -sf -o /dev/null "$GATEWAY_URL/health"; do
  kill -0 "$pid" 2>/dev/null || fail "the gateway stopped while starting"
  [ "$SECONDS" -lt "$TIMEOUT" ] || fail "the gateway was not ready after $TIMEOUT seconds"
  sleep 1
done
echo "the gateway is ready after $SECONDS seconds"

result=$(printf 'X-Admin-Token: %s' "$ADMIN_TOKEN" | curl -sS --fail-with-body -X POST -H @- "$GATEWAY_URL/admin/sync") \
  || fail "sync failed: $result"
echo "sync: $result"

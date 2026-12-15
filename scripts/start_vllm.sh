set -euo pipefail

LOG_DIR="${LOG_DIR:-/kaggle/working}"
LOG="$LOG_DIR/vllm.log"
PID_FILE="$LOG_DIR/vllm.pid"
HEALTH_URL="http://127.0.0.1:8000/health"
TIMEOUT=900

fail() {
  echo "$1, last lines of $LOG:"
  tail -n 40 "$LOG"
  kill "$pid" 2>/dev/null || true
  rm -f "$PID_FILE"
  exit 1
}

if curl -s -o /dev/null "$HEALTH_URL"; then
  echo "port 8000 is already in use, stop that server first"
  exit 1
fi

VLLM_ALLOW_RUNTIME_LORA_UPDATING=True nohup vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --dtype float16 \
  --enable-lora \
  --max-lora-rank 16 \
  --max-loras 4 \
  --max-cpu-loras 64 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.85 \
  --host 127.0.0.1 \
  --port 8000 > "$LOG" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$PID_FILE"
echo "starting vLLM, log: $LOG"

SECONDS=0
until curl -sf -o /dev/null "$HEALTH_URL"; do
  kill -0 "$pid" 2>/dev/null || fail "vLLM stopped while starting"
  [ "$SECONDS" -lt "$TIMEOUT" ] || fail "vLLM was not ready after $TIMEOUT seconds"
  sleep 2
done
echo "vLLM is ready after $SECONDS seconds"

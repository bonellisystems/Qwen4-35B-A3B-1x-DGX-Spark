#!/usr/bin/env bash
# Start 1x NVIDIA DGX Spark Qwen4-35B-A3B (Basalt sm_121 + cubit_v2 + Q8_0-PLE + DFlash2)
# with full 1M lossless FP16 KV, 64 concurrent slots, and OpenAI gateway (d=1, -loop, -max).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SPARK_ENV:-$HOME/qwen4/spark_1x.env}"
# shellcheck source=/dev/null
[ -f "$ENV_FILE" ] && source "$ENV_FILE" || source "$SCRIPT_DIR/../configs/spark_1x.env.example"

# GB10 clock-latch safety warning (chrony rtcsync check)
if [ -f /etc/chrony/chrony.conf ] && grep -Eq '^[[:space:]]*rtcsync([[:space:]]|$)' /etc/chrony/chrony.conf; then
  echo "[WARN] /etc/chrony/chrony.conf has active 'rtcsync' — GB10 GPUs can latch at 611MHz/12.5W." >&2
  echo "       Fix: sudo sed -i 's/^[[:space:]]*rtcsync/# rtcsync/' /etc/chrony/chrony.conf && sudo systemctl restart chrony" >&2
fi

"$SCRIPT_DIR/stop_1x_spark.sh"
mkdir -p "$HOME/qwen4/state/traces" "$HOME/qwen4/logs"
cd "$(dirname "$(dirname "$BASALT_BIN")")"

setsid -f "$BASALT_BIN" serve "$MODEL_PACK" \
  --host 127.0.0.1 --port "$WORKER_PORT" \
  --max-context "$MAX_CONTEXT" --max-running "$MAX_RUNNING" \
  --kv "$KV_DTYPE" --ple-io ram --mmap-experts \
  --drafter dflash2 --vram-reserve-mib "$VRAM_RESERVE_MIB" \
  --prefill "$PREFILL_CHUNK" --vision dynamic \
  > "$HOME/qwen4/logs/basalt_1x.log" 2>&1 < /dev/null

for i in $(seq 1 60); do
  curl -sf "http://127.0.0.1:${WORKER_PORT}/health" >/dev/null && break
  sleep 1
done
curl -sf "http://127.0.0.1:${WORKER_PORT}/health" >/dev/null

setsid -f "$PYTHON_BIN" "$REPO_DIR/router/qwen4_router.py" \
  --host "$ROUTER_HOST" --port "$ROUTER_PORT" \
  --backends "http://127.0.0.1:${WORKER_PORT}" \
  --trace-dir "$HOME/qwen4/state/traces" \
  --dream-state-dir "$HOME/qwen4/state" \
  > "$HOME/qwen4/logs/router.log" 2>&1 < /dev/null

sleep 1
echo "1x DGX Spark Qwen4-35B-A3B READY at http://${ROUTER_HOST}:${ROUTER_PORT}"
echo "  d=1 (fast, zero-overhead)   : qwen4-35b-a3b"
echo "  d=2 (opt-in loop, 51/51)    : qwen4-35b-a3b-loop"
echo "  d=2 (max-IQ 102/102 = 100%) : qwen4-35b-a3b-max"

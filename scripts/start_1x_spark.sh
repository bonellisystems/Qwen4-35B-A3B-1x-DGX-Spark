#!/usr/bin/env bash
# Start 1x NVIDIA DGX Spark Qwen4-35B-A3B (Basalt sm_121 + cubit v6 + Q8_0-PLE + DFlash2)
# with full 1M lossless FP16 KV (or 2M INT8 KV), 112 concurrent slots, and OpenAI/Anthropic gateway.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="${SPARK_ENV:-$HOME/qwen4/spark_1x.env}"
# shellcheck source=/dev/null
[ -f "$ENV_FILE" ] && source "$ENV_FILE" || source "$SCRIPT_DIR/../configs/spark_1x.env.example"
REPO_DIR="${REPO_DIR:-$DEFAULT_REPO_DIR}"
[ -x "${PYTHON_BIN:-}" ] || PYTHON_BIN="$(command -v python3)"
ROUTER_ENGINE="${ROUTER_ENGINE:-cpp}"
ROUTER_SIDECAR_PORT="${ROUTER_SIDECAR_PORT:-8085}"

QWEN4_PACK="${QWEN4_PACK:-nvfp4}"
if [ -z "${MODEL_PACK:-}" ]; then
  if [ "$QWEN4_PACK" = "official-q8all" ]; then
    MODEL_PACK="${Q8ALL_MODEL_PACK:-$HOME/qwen4/models/official-q8all/Qwen4-35B-A3B-Official-Q8All-BF16HC-Spark.basalt}"
    MAX_CONTEXT="${MAX_CONTEXT:-524288}"
    MAX_RUNNING="${MAX_RUNNING:-32}"
  else
    MODEL_PACK="${NVFP4_MODEL_PACK:-$HOME/qwen4/models/spark-nvfp4-q8ple/Qwen4-35B-A3B-NVFP4-Q8PLE-Spark.basalt}"
    MAX_CONTEXT="${MAX_CONTEXT:-1048576}"
    MAX_RUNNING="${MAX_RUNNING:-112}"
  fi
fi
MAX_CONTEXT="${MAX_CONTEXT:-1048576}"
MAX_RUNNING="${MAX_RUNNING:-112}"
MAX_PER_BACKEND="${MAX_PER_BACKEND:-112}"
SPLIT_PE_PIN="${SPLIT_PE_PIN:-1}"
ANSWER_ROOM="${ANSWER_ROOM:-4096}"
REASONING_BUDGET_TOKENS="${REASONING_BUDGET_TOKENS:-65536}"
BACKEND_MODEL="${QWEN4_BACKEND_MODEL:-$(basename "$MODEL_PACK" .basalt)}"
LOOP_ARGS=()
if [ -n "${QWEN4_LOOP_ADAPTER:-}" ]; then
  LOOP_ARGS+=(--loop-adapter "$QWEN4_LOOP_ADAPTER" --loop-t "${QWEN4_LOOP_T:-3}")
  [ -n "${QWEN4_LOOP_CD_OMEGA:-}" ] && LOOP_ARGS+=(--loop-cd-omega "$QWEN4_LOOP_CD_OMEGA")
fi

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
  --answer-room "$ANSWER_ROOM" --reasoning-budget-tokens "$REASONING_BUDGET_TOKENS" \
  "${LOOP_ARGS[@]}" \
  > "$HOME/qwen4/logs/basalt_1x.log" 2>&1 < /dev/null

for i in $(seq 1 90); do
  curl -sf "http://127.0.0.1:${WORKER_PORT}/health" | grep -q '"loaded": true' && break
  sleep 1
done
curl -sf "http://127.0.0.1:${WORKER_PORT}/health" >/dev/null
if [ "$SPLIT_PE_PIN" = "1" ] && command -v taskset >/dev/null 2>&1 && [ "$(nproc)" -eq 20 ]; then
  PY_PID="$(pgrep -f "serve\.server.*${WORKER_PORT}" | head -n1 || true)"
  ENG_PID="${PY_PID:+$(pgrep -P "$PY_PID" | head -n1 || true)}"
  [ -n "${ENG_PID:-}" ] && taskset -apc 5-9,15-19 "$ENG_PID" >/dev/null 2>&1 || true
  [ -n "${PY_PID:-}" ] && taskset -apc 0-4,10-14 "$PY_PID" >/dev/null 2>&1 || true
fi

if [ "$ROUTER_ENGINE" = "cpp" ]; then
  CPP_BIN="$REPO_DIR/router-cpp/qwen4_router_cpp"
  [ -x "$CPP_BIN" ] || make -C "$REPO_DIR/router-cpp"
  # Start lightweight Python orchestrator sidecar for multi-pass -auto/-loop/-max/-best3/-r5 & opt-in compaction
  QWEN4_BACKEND_MODEL="$BACKEND_MODEL" setsid -f "$PYTHON_BIN" "$REPO_DIR/router/qwen4_router.py" \
    --host 127.0.0.1 --port "$ROUTER_SIDECAR_PORT" \
    --backends "http://127.0.0.1:${WORKER_PORT}" \
    --trace-dir "$HOME/qwen4/state/traces" \
    --dream-state-dir "$HOME/qwen4/state" \
    > "$HOME/qwen4/logs/router_sidecar.log" 2>&1 < /dev/null
  QWEN4_BACKEND_MODEL="$BACKEND_MODEL" setsid -f "$CPP_BIN" \
    --host "$ROUTER_HOST" --port "$ROUTER_PORT" \
    --backends "http://127.0.0.1:${WORKER_PORT}" \
    --fallback-py-url "http://127.0.0.1:${ROUTER_SIDECAR_PORT}" \
    --max-per-backend "$MAX_PER_BACKEND" --pool-size 512 --workers 8 \
    --dream-state-dir "$HOME/qwen4/state" \
    > "$HOME/qwen4/logs/router.log" 2>&1 < /dev/null
  sleep 0.5
  if [ "$SPLIT_PE_PIN" = "1" ] && command -v taskset >/dev/null 2>&1 && [ "$(nproc)" -eq 20 ]; then
    RTR_PID="$(pgrep -f "qwen4_router_cpp.*--port ${ROUTER_PORT}" | head -n1 || true)"
    [ -n "${RTR_PID:-}" ] && taskset -apc 0-4,10-14 "$RTR_PID" >/dev/null 2>&1 || true
  fi
else
  QWEN4_BACKEND_MODEL="$BACKEND_MODEL" setsid -f "$PYTHON_BIN" "$REPO_DIR/router/qwen4_router.py" \
    --host "$ROUTER_HOST" --port "$ROUTER_PORT" \
    --backends "http://127.0.0.1:${WORKER_PORT}" \
    --trace-dir "$HOME/qwen4/state/traces" \
    --dream-state-dir "$HOME/qwen4/state" \
    > "$HOME/qwen4/logs/router.log" 2>&1 < /dev/null
fi

sleep 1
echo "1x DGX Spark Qwen4-35B-A3B ($QWEN4_PACK) READY at http://${ROUTER_HOST}:${ROUTER_PORT}"
echo "  d=1 (fast, zero-overhead)     : qwen4-35b-a3b"
echo "  auto (task-adaptive effort)   : qwen4-35b-a3b-auto"
echo "  d=2 (opt-in loop, 51/51)      : qwen4-35b-a3b-loop"
echo "  d=2 (max-IQ 102/102 = 100%)   : qwen4-35b-a3b-max"
echo "  Best-of-3 parallel consensus  : qwen4-35b-a3b-best3"

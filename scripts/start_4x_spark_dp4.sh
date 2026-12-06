#!/usr/bin/env bash
# Start 4x DGX Spark DP=4 cluster (1,092 GB/s aggregate, 512 GB unified memory)
# over 200G ConnectX-7 + Prefix-Aware Router with opt-in d=2 looping.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SPARK_ENV:-$HOME/qwen4/spark_cluster.env}"
# shellcheck source=/dev/null
[ -f "$ENV_FILE" ] && source "$ENV_FILE" || source "$SCRIPT_DIR/../configs/spark_cluster.env.example"

"$SCRIPT_DIR/stop_cluster.sh"
mkdir -p "$HOME/qwen4/state/traces" "$HOME/qwen4/logs"

BACKENDS=()
for idx in "${!SPARK_HOSTS[@]}"; do
  host="${SPARK_HOSTS[$idx]}"
  bind="${SPARK_BIND_IPS[$idx]}"
  url="http://${bind}:${WORKER_PORT}"
  BACKENDS+=("$url")

  cmd="mkdir -p \$HOME/qwen4/logs && cd \"\$(dirname \"\$(dirname '${BASALT_BIN}')\")\" && \
    setsid -f '${BASALT_BIN}' serve '${MODEL_PACK}' \
      --host '${bind}' --port '${WORKER_PORT}' \
      --max-context '${MAX_CONTEXT}' --max-running '${MAX_RUNNING}' \
      --kv '${KV_DTYPE}' --ple-io ram --mmap-experts \
      --drafter dflash2 --vram-reserve-mib '${VRAM_RESERVE_MIB}' \
      --prefill '${PREFILL_CHUNK}' --vision dynamic --allowed-host '*' \
      > \$HOME/qwen4/logs/basalt_dp4.log 2>&1 < /dev/null"
  if [ "$idx" -eq 0 ]; then
    bash -c "$cmd"
  else
    ssh -n "$host" "$cmd"
  fi
  echo "Launched worker $host -> $url"
done

for u in "${BACKENDS[@]}"; do
  for i in $(seq 1 60); do
    curl -sf "${u}/health" >/dev/null && break
    sleep 1
  done
  curl -sf "${u}/health" >/dev/null
  echo "  READY: $u"
done

JOINED="$(IFS=,; echo "${BACKENDS[*]}")"
setsid -f "$PYTHON_BIN" "$REPO_DIR/router/qwen4_router.py" \
  --host "$ROUTER_HOST" --port "$ROUTER_PORT" \
  --backends "$JOINED" \
  --trace-dir "$HOME/qwen4/state/traces" \
  --dream-state-dir "$HOME/qwen4/state" \
  > "$HOME/qwen4/logs/router.log" 2>&1 < /dev/null

sleep 1
echo "4x DGX Spark DP=4 Cluster READY at http://${ROUTER_HOST}:${ROUTER_PORT}"
curl -sS "http://${ROUTER_HOST}:${ROUTER_PORT}/v1/cluster/status"
echo ""

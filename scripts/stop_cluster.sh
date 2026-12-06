#!/usr/bin/env bash
# Cleanly stop the router and all Basalt DP=4 workers across the DGX Spark cluster.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SPARK_ENV:-$HOME/qwen4/spark_cluster.env}"
# shellcheck source=/dev/null
[ -f "$ENV_FILE" ] && source "$ENV_FILE" || source "$SCRIPT_DIR/../configs/spark_cluster.env.example"

pkill -f '[q]wen4_router\.py' 2>/dev/null || true
for idx in "${!SPARK_HOSTS[@]}"; do
  host="${SPARK_HOSTS[$idx]}"
  if [ "$idx" -eq 0 ]; then
    pkill -x basalt.cubit_v2 2>/dev/null || true
    pkill -f 'serve/server\.py' 2>/dev/null || true
  else
    ssh -n "$host" "pkill -x basalt.cubit_v2 2>/dev/null || true; pkill -f 'serve/server\.py' 2>/dev/null || true"
  fi
done
sleep 0.5
echo "Stopped Qwen4-35B-A3B router and all Spark workers."

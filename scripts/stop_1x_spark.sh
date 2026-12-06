#!/usr/bin/env bash
# Cleanly stop the 1x DGX Spark Qwen4-35B-A3B router and Basalt server.
set -euo pipefail

pkill -f '[q]wen4_router\.py' 2>/dev/null || true
pkill -x basalt.cubit_v2 2>/dev/null || true
pkill -f 'serve/server\.py' 2>/dev/null || true
sleep 0.5
echo "Stopped 1x DGX Spark Qwen4-35B-A3B router and Basalt server."

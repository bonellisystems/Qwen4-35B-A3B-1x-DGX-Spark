#!/usr/bin/env bash
# Cleanly stop the 1x DGX Spark Qwen4-35B-A3B router and Basalt server.
set -euo pipefail

pkill -f '[q]wen4_router\.py' 2>/dev/null || true
pkill -f '[q]wen4_router_cpp' 2>/dev/null || true
pkill -f '[b]asalt\.spark_dp1_opt' 2>/dev/null || true
pkill -f '[b]asalt\.cubit_v2' 2>/dev/null || true
pkill -f 'serve[/.]server' 2>/dev/null || true
sleep 0.5
echo "Stopped 1x DGX Spark Qwen4-35B-A3B router and Basalt server."

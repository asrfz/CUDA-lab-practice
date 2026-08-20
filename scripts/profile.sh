#!/usr/bin/env bash
set -euo pipefail
N="${1:-2048}"
mkdir -p results
# Nsight Compute: memory throughput, occupancy, and roofline-style metrics.
ncu --set full --kernel-name regex:matmul_.* --export "results/matmul_n${N}" --force-overwrite ./matmul "$N" 10

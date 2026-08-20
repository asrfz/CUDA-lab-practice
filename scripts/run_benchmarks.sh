#!/usr/bin/env bash
set -euo pipefail
mkdir -p results
printf 'size,kernel,avg_ms,gflops,max_abs_error\n' > results/cuda.csv
for n in 256 512 1024 2048 4096; do
  ./matmul "$n" 50 | tail -n +2 >> results/cuda.csv
done
python3 python/benchmark_torch.py --out results/pytorch.csv

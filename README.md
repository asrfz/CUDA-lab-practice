# CUDA Matrix Multiplication: From Naive Kernel to GPU Optimization

A compact GPU-computing project for understanding **CUDA execution, memory hierarchy, parallel programming, profiling, and deep-learning performance**.

The project implements and compares:

1. a CPU matrix-multiplication baseline,
2. a naive CUDA kernel,
3. a tiled CUDA kernel using shared memory,
4. NVIDIA cuBLAS SGEMM,
5. PyTorch GPU matrix multiplication.

It is intentionally small enough to understand end-to-end, but it exercises the same ideas that matter in high-performance deep learning systems: **thread/block decomposition, global-memory traffic, shared-memory reuse, synchronization, arithmetic intensity, occupancy, profiling, and GPU-aware benchmarking**.

## Why the tiled kernel is faster

The naive kernel assigns one CUDA thread to each output element `C[row, col]`. Every thread repeatedly reads matrix values from global memory. Those redundant global-memory accesses are expensive.

The tiled kernel divides the matrices into `16 x 16` tiles. Threads cooperatively load tiles of `A` and `B` into low-latency **shared memory**, synchronize, and reuse those values for multiple multiply-accumulate operations. This raises arithmetic intensity and reduces repeated global-memory traffic.

Conceptually:

```text
CPU / Host
   |
   | cudaMemcpy
   v
GPU Global Memory: A, B
   |
   | cooperative loads
   v
Shared Memory Tile: As, Bs
   |
   | reuse inside thread block
   v
Registers / FP32 multiply-accumulate
   |
   v
GPU Global Memory: C
```

## Build

Requirements:

- NVIDIA GPU
- CUDA Toolkit / `nvcc`
- cuBLAS
- Linux recommended

```bash
make
```

If `-arch=native` is unsupported by your CUDA version, pass your GPU architecture explicitly, for example:

```bash
make CUDA_ARCH=sm_86
```

## Run one benchmark

```bash
./matmul 1024 50
```

Arguments are matrix dimension `N` and timed iterations.

Output is CSV-compatible:

```text
size,kernel,avg_ms,gflops,max_abs_error
1024,naive,...
1024,tiled,...
1024,cublas,...
```

No benchmark numbers are committed to this repository because GPU results depend strongly on architecture, clocks, CUDA version, and system load. Run the benchmark on the target GPU rather than presenting fabricated results.

## Run the full benchmark suite

```bash
pip install -r requirements.txt
make bench
```

This writes:

- `results/cuda.csv`
- `results/pytorch.csv`

The benchmark includes warm-up iterations and CUDA-event timing to avoid measuring asynchronous kernel launch incorrectly.

## Profile with Nsight Compute

```bash
./scripts/profile.sh 2048
```

Useful metrics to inspect:

- achieved occupancy,
- global-memory throughput,
- shared-memory utilization,
- SM utilization,
- warp execution efficiency,
- cache hit rates,
- compute vs. memory bottlenecks.

Questions worth answering from the profile:

- Does tiling reduce DRAM traffic?
- Is the kernel bandwidth-bound or compute-bound?
- Does changing tile size improve occupancy or hurt register/shared-memory pressure?
- How far is the custom kernel from cuBLAS performance?

## Architecture concepts demonstrated

### CUDA execution hierarchy

A kernel launches a **grid** of thread blocks. Each thread block contains threads that can synchronize and cooperate through shared memory. Blocks are scheduled across GPU streaming multiprocessors (SMs).

### Coalesced global-memory access

Adjacent threads should ideally access adjacent memory addresses so the hardware can combine accesses into efficient memory transactions.

### Shared memory

Shared memory is explicitly managed, on-chip memory shared by threads in a block. Tiling uses it as a programmer-controlled cache.

### Synchronization

`__syncthreads()` ensures all threads finish loading a tile before any thread consumes it, and ensures the current tile is no longer in use before shared memory is overwritten by the next tile.

### Arithmetic intensity

Matrix multiplication performs many floating-point operations per byte loaded. Tiling improves reuse, increasing arithmetic intensity and better utilizing GPU compute resources.

### Why cuBLAS still wins

cuBLAS kernels include hardware-specific optimizations far beyond this educational implementation: sophisticated tiling, vectorized memory operations, register blocking, pipelining, architecture-specific scheduling, and potentially Tensor Core paths depending on datatype and API.

## Experiments to extend the project

- benchmark tile sizes `8`, `16`, and `32`,
- add register blocking,
- use CUDA streams and asynchronous copies,
- implement FP16 / Tensor Core GEMM,
- compare pinned vs pageable host memory transfers,
- add rectangular `M x K` by `K x N` GEMM,
- benchmark end-to-end transfer + compute latency,
- use Nsight Systems to analyze host/device scheduling.

## Resume-ready description

After running and profiling it yourself, a truthful resume bullet could look like:

> Implemented and profiled CUDA matrix-multiplication kernels in C++, optimizing global-memory access through shared-memory tiling and benchmarking throughput against cuBLAS and PyTorch GPU baselines.

Add a measured speedup or throughput number only after reproducing it on hardware you actually ran.

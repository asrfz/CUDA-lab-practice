import argparse
import csv
import torch


def bench(n: int, iters: int, warmup: int):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-capable GPU not available to PyTorch")
    device = torch.device("cuda")
    torch.manual_seed(42)
    a = torch.randn((n, n), device=device, dtype=torch.float32)
    b = torch.randn((n, n), device=device, dtype=torch.float32)

    for _ in range(warmup):
        _ = a @ b
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        _ = a @ b
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    gflops = (2.0 * n**3) / (ms * 1e6)
    return ms, gflops


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096])
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--out", default="results/pytorch.csv")
    args = p.parse_args()

    rows = []
    for n in args.sizes:
        ms, gf = bench(n, args.iters, args.warmup)
        rows.append({"size": n, "kernel": "pytorch_matmul", "avg_ms": ms, "gflops": gf})
        print(f"N={n:5d}  {ms:9.4f} ms  {gf:10.2f} GFLOP/s")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    main()

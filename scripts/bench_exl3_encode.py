#!/usr/bin/env python3
"""
Micro-benchmark of the ExLlamaV3 EXL3 trellis encode kernel.

The encode step dominates conversion time, so its throughput on the target GPU
gives a usable estimate for the full job before committing to a multi-hour run.

Usage:
  .venv-exl3-cu/bin/python scripts/bench_exl3_encode.py [--values 56e9]
"""

from __future__ import annotations

import argparse
import time

import torch

from exllamav3.modules.quant.exl3_lib.quantize import quantize_tiles


def bench(tiles: int, K: int, iters: int) -> float:
    """quantize_tiles takes (num_tiles, 256) float32 tiles in the kernel's element order."""
    torch.manual_seed(0)
    w = torch.randn(tiles, 256, dtype=torch.float32, device="cuda")
    args = {"K": K, "mul1": True}
    quantize_tiles(w, args)                      # warmup
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        quantize_tiles(w, args)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    rate = w.numel() / dt
    print(f"  {tiles:7d} tiles ({tiles * 256 / 1e6:.1f}M weights) K={K}: {dt * 1000:8.1f} ms  "
          f"{rate / 1e6:7.1f} M weights/s")
    del w
    torch.cuda.empty_cache()
    return rate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", type=float, default=56e9,
                    help="total weights to encode (trunk + MTP + head + PLE table)")
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()

    print("device:", torch.cuda.get_device_name(0))
    print("torch :", torch.__version__, "cuda", torch.version.cuda)

    rates = []
    for tiles in (8192, 32768):
        for K in (4, 6):
            rates.append(bench(tiles, K, args.iters))

    rate = sum(rates) / len(rates)
    hours = args.values / rate / 3600
    print(f"\naverage encode rate: {rate / 1e6:.1f} M weights/s")
    print(f"estimated encode time for {args.values / 1e9:.1f}B values: {hours:.2f} h "
          f"(encode only; calibration passes and I/O add more)")


if __name__ == "__main__":
    main()

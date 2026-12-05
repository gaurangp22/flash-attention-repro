"""Shared helpers: environment capture, deterministic settings, result I/O."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
RESULTS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))


def configure():
    """Fix numerics-relevant global switches so every run uses the same GEMM paths."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def environment() -> dict:
    env = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update({
            "gpu": p.name,
            "gpu_mem_GiB": round(p.total_memory / 2**30, 2),
            "sm_count": p.multi_processor_count,
            "compute_capability": f"{p.major}.{p.minor}",
            "cuda_runtime": torch.version.cuda,
        })
        for attr in ("shared_memory_per_block_optin", "shared_memory_per_multiprocessor", "L2_cache_size"):
            if hasattr(p, attr):
                env[attr] = getattr(p, attr)
    try:
        import triton
        env["triton"] = triton.__version__
    except Exception:
        env["triton"] = None
    return env


def save(name: str, payload: dict):
    payload = {"environment": environment(), **payload}
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def cuda_time_ms(fn, warmup: int = 3, reps: int = 20, rounds: int = 3, warm_s: float = 0.3) -> dict:
    """GPU time of fn() with CUDA events.

    Protocol (fixed after observing that the laptop GPU's clock ramps up during
    the first few hundred ms of load, inflating early samples by ~25%):
    call fn repeatedly for at least `warm_s` seconds (and >= `warmup` calls),
    then take `rounds` rounds of `reps` timed calls. Reported: median over all
    samples, min/max sample, and the spread of the per-round medians.
    """
    t0 = time.perf_counter()
    n = 0
    while n < warmup or time.perf_counter() - t0 < warm_s:
        fn()
        torch.cuda.synchronize()
        n += 1
    ts, round_meds = [], []
    for _ in range(rounds):
        rt = []
        for _ in range(reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            rt.append(a.elapsed_time(b))
        rt.sort()
        round_meds.append(rt[len(rt) // 2])
        ts += rt
    ts.sort()
    return {"median_ms": ts[len(ts) // 2], "min_ms": ts[0], "max_ms": ts[-1],
            "round_median_spread_pct": 100 * (max(round_meds) - min(round_meds)) / min(round_meds),
            "samples": len(ts)}


def peak_mem_bytes(fn) -> int:
    """Peak *additional* CUDA memory allocated while running fn() (inputs excluded)."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    return int(peak)

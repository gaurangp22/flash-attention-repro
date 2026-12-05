"""Experiment 3 - memory and runtime on the available GPU (laptop RTX 3050, 4 GB).

(a) Machine balance: measured DRAM bandwidth and fp16 / fp32 GEMM throughput,
    so that runtimes can be interpreted as memory- or compute-bound.
(b) Forward runtime and peak extra memory vs N for
      - standard attention (fp16, materialises S and P)         [baseline]
      - our tiled PyTorch implementation (Python loop over K/V blocks)
      - our fused Triton kernel
      - PyTorch scaled_dot_product_attention, each backend that is available
(c) Training-style forward+backward peak memory: standard autograd (stores P)
    vs our FlashAttnFunction (stores O and logsumexp only, recomputes P).
(d) Block-size sweep of the Triton kernel (cf. paper Fig. 2 middle), with
    the shared-memory footprint of each configuration and configurations that
    fail to fit on chip.

Run: python experiments/exp3_gpu_benchmark.py
"""

from common import FIGS, configure, cuda_time_ms, peak_mem_bytes, save  # noqa: E402

import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from flashrepro import FlashAttnFunction, Precision, flash_attn_fwd, standard_attention
from flashrepro import iosim
from flashrepro.triton_fa import HAVE_TRITON, triton_flash_attn

configure()
assert torch.cuda.is_available(), "this experiment needs a CUDA GPU"
DEV = "cuda"
OOM = (torch.OutOfMemoryError,)


def machine_balance():
    x = torch.empty(256 * 2 ** 20, dtype=torch.uint8, device=DEV)          # 256 MiB
    y = torch.empty_like(x)
    t = cuda_time_ms(lambda: y.copy_(x), warmup=5, reps=30)["median_ms"]
    bw = 2 * x.numel() / (t * 1e-3) / 1e9                                  # read + write
    del x, y
    out = {"dram_copy_GBps": bw}
    for dt in (torch.float16, torch.float32):
        n = 4096
        a = torch.randn(n, n, device=DEV, dtype=dt)
        b = torch.randn(n, n, device=DEV, dtype=dt)
        t = cuda_time_ms(lambda: a @ b, warmup=3, reps=10)["median_ms"]
        out[f"gemm_{str(dt).split('.')[-1]}_TFLOPs"] = 2 * n ** 3 / (t * 1e-3) / 1e12
        del a, b
    out["ridge_point_flops_per_byte_fp16"] = out["gemm_float16_TFLOPs"] * 1e12 / (bw * 1e9)
    torch.cuda.empty_cache()
    return out


def sdpa_backends():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    cands = {"sdpa_flash": SDPBackend.FLASH_ATTENTION, "sdpa_efficient": SDPBackend.EFFICIENT_ATTENTION,
             "sdpa_math": SDPBackend.MATH}
    avail = {}
    q = torch.randn(1, 2, 256, 64, device=DEV, dtype=torch.float16)
    for name, be in cands.items():
        try:
            with sdpa_kernel(be):
                F.scaled_dot_product_attention(q, q, q)
            avail[name] = be
        except Exception as e:  # backend not compiled in / unsupported on this GPU
            print(f"{name} unavailable: {type(e).__name__}: {str(e)[:120]}")
    return avail


def run_or_oom(fn):
    try:
        return fn()
    except OOM:
        torch.cuda.empty_cache()
        return "OOM"


def forward_sweep(backends, B=1, H=8, d=64, Ns=None, causal=False):
    from torch.nn.attention import sdpa_kernel
    Ns = Ns or [2 ** p for p in range(9, 16)]
    rows = []
    for N in Ns:
        g = torch.Generator(device=DEV).manual_seed(N)
        q, k, v = (torch.randn(B, H, N, d, generator=g, device=DEV, dtype=torch.float16) for _ in range(3))
        methods = {
            "standard_fp16": lambda: standard_attention(q, k, v, causal=causal),
            "tiled_pytorch_fp16in_fp32acc": lambda: flash_attn_fwd(q, k, v, block_c=256, causal=causal,
                                                                    prec=Precision(torch.float16, torch.float32),
                                                                    normalize="deferred"),
        }
        if HAVE_TRITON:
            methods["triton_fused"] = lambda: triton_flash_attn(q, k, v, causal=causal)
        for name, be in backends.items():
            def f(be=be):
                with sdpa_kernel(be):
                    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
            methods[name] = f
        flops = 4 * B * H * N * N * d * (0.5 if causal else 1.0)
        for name, fn in methods.items():
            if name == "tiled_pytorch_fp16in_fp32acc" and N > 16384:
                continue                                                 # Python loop: slow, memory point made
            torch.cuda.empty_cache()
            free_before = torch.cuda.mem_get_info()[0]
            mem = run_or_oom(lambda: peak_mem_bytes(fn))
            t = run_or_oom(lambda: cuda_time_ms(fn, reps=5 if N >= 8192 else 20))
            row = {"N": N, "B": B, "H": H, "d": d, "causal": causal, "method": name,
                   "peak_extra_MiB": mem / 2 ** 20 if mem != "OOM" else "OOM",
                   "free_device_MiB_before": free_before / 2 ** 20,
                   # Windows (WDDM) lets allocations exceed physical VRAM by paging to system RAM;
                   # such runs "succeed" but their timings measure PCIe paging, not the GPU.
                   "exceeds_device_memory": mem != "OOM" and mem > free_before,
                   "time": t}
            if isinstance(t, dict):
                row["TFLOPs"] = flops / (t["median_ms"] * 1e-3) / 1e12
                if name == "standard_fp16":
                    # minimum HBM bytes implied by Algorithm 0 (fp16), and the bandwidth this implies
                    byt = B * H * iosim.standard_forward_formula(N, d) * 2
                    row["alg0_min_bytes_GB"] = byt / 1e9
                    row["implied_GBps"] = byt / (t["median_ms"] * 1e-3) / 1e9
            rows.append(row)
            print(N, name, row.get("peak_extra_MiB"), t if isinstance(t, str) else round(t["median_ms"], 3),
                  flush=True)
        del q, k, v
        torch.cuda.empty_cache()
    return rows


def training_memory(Ns=(512, 1024, 2048, 4096, 8192), B=1, H=8, d=64):
    rows = []
    for N in Ns:
        g = torch.Generator(device=DEV).manual_seed(N)
        base = [torch.randn(B, H, N, d, generator=g, device=DEV, dtype=torch.float32) for _ in range(3)]
        do = torch.randn(B, H, N, d, device=DEV)

        def std():
            q, k, v = (t.clone().requires_grad_() for t in base)
            standard_attention(q, k, v).backward(do)
            return q.grad

        def fa():
            q, k, v = (t.clone().requires_grad_() for t in base)
            FlashAttnFunction.apply(q, k, v, 256, False).backward(do)
            return q.grad

        for name, fn in (("standard_autograd_fp32", std), ("tiled_recompute_fp32", fa)):
            torch.cuda.empty_cache()
            free_before = torch.cuda.mem_get_info()[0]
            mem = run_or_oom(lambda: peak_mem_bytes(fn))
            t = run_or_oom(lambda: cuda_time_ms(fn, warmup=1, reps=3, warm_s=0.0))
            rows.append({"N": N, "method": name, "peak_extra_MiB": mem / 2 ** 20 if mem != "OOM" else "OOM",
                         "exceeds_device_memory": mem != "OOM" and mem > free_before, "time": t})
            print("train", N, name, rows[-1]["peak_extra_MiB"], flush=True)
        del base, do
        torch.cuda.empty_cache()
    return rows


def block_sweep(N=4096, B=1, H=8, d=64):
    import triton
    from flashrepro.triton_fa import _fa_fwd_kernel
    rows = []
    g = torch.Generator(device=DEV).manual_seed(0)
    q, k, v = (torch.randn(B, H, N, d, generator=g, device=DEV, dtype=torch.float16) for _ in range(3))
    o = torch.empty_like(q)
    lse = torch.empty(B * H, N, device=DEV)
    for bm in (16, 32, 64, 128, 256):
        for bn in (16, 32, 64, 128, 256):
            for warps in (4, 8):
                grid = (triton.cdiv(N, bm), B * H)

                def launch():
                    return _fa_fwd_kernel[grid](q, k, v, o, lse, d ** -0.5, N, N, N * d, d, N * d, d,
                                                HEAD_DIM=d, BLOCK_M=bm, BLOCK_N=bn, CAUSAL=False,
                                                num_warps=warps, num_stages=2)
                row = {"N": N, "BLOCK_M": bm, "BLOCK_N": bn, "num_warps": warps}
                try:
                    h = launch()
                    torch.cuda.synchronize()
                    md = getattr(h, "metadata", None)
                    row["shared_bytes"] = getattr(md, "shared", None) if md is not None else None
                    row["n_regs"] = getattr(h, "n_regs", None)
                    row["n_spills"] = getattr(h, "n_spills", None)
                    t = cuda_time_ms(launch, warmup=2, reps=20)
                    row["median_ms"] = t["median_ms"]
                    row["TFLOPs"] = 4 * B * H * N * N * d / (t["median_ms"] * 1e-3) / 1e12
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {str(e)[:160]}"
                rows.append(row)
                print(row, flush=True)
    return rows


def plot(fwd, train, blocks):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    methods = sorted({r["method"] for r in fwd})
    for i, m in enumerate(methods):
        rs = [r for r in fwd if r["method"] == m and isinstance(r["time"], dict) and not r["exceeds_device_memory"]]
        ax[0].loglog([r["N"] for r in rs], [r["time"]["median_ms"] for r in rs], "o-", label=m, base=2, color=f"C{i}")
        rx = [r for r in fwd if r["method"] == m and isinstance(r["time"], dict) and r["exceeds_device_memory"]]
        if rx:
            ax[0].loglog([r["N"] for r in rx], [r["time"]["median_ms"] for r in rx], "x", ms=9, base=2,
                         color=f"C{i}", label=f"{m} (exceeds VRAM, paged)")
        rs = [r for r in fwd if r["method"] == m and r["peak_extra_MiB"] != "OOM"]
        ax[1].loglog([r["N"] for r in rs], [max(r["peak_extra_MiB"], 1e-2) for r in rs], "o-", label=m, base=2)
    for a, t in zip(ax[:2], ("forward runtime (ms)", "peak extra memory (MiB)")):
        a.set_xlabel("N")
        a.set_ylabel(t)
        a.grid(True, which="both", alpha=0.3)
        a.legend(fontsize=7)
    ax[0].set_title("fp16 forward, B=1, H=8, d=64")
    ax[1].set_title("memory beyond inputs (OOM points omitted)")
    ok = [r for r in blocks if "median_ms" in r and r["num_warps"] == 4]
    for bm in sorted({r["BLOCK_M"] for r in ok}):
        rs = sorted([r for r in ok if r["BLOCK_M"] == bm], key=lambda r: r["BLOCK_N"])
        ax[2].plot([r["BLOCK_N"] for r in rs], [r["median_ms"] for r in rs], "o-", label=f"BLOCK_M={bm}")
    ax[2].set_xscale("log", base=2)
    ax[2].set_xlabel("BLOCK_N (= B_c)")
    ax[2].set_ylabel("runtime (ms)")
    ax[2].set_title("Triton kernel block sweep, N=4096 (num_warps=4)")
    ax[2].grid(True, which="both", alpha=0.3)
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "exp3_gpu.png", dpi=150)


if __name__ == "__main__":
    bal = machine_balance()
    print(bal)
    backends = sdpa_backends()
    fwd = forward_sweep(backends)
    fwd_causal = forward_sweep(backends, causal=True, Ns=[1024, 4096, 16384])
    train = training_memory()
    blocks = block_sweep() if HAVE_TRITON else []
    plot(fwd, train, blocks)
    save("exp3_gpu_benchmark", {"machine_balance": bal, "sdpa_backends": list(backends),
                                "forward": fwd, "forward_causal": fwd_causal,
                                "training_memory": train, "block_sweep": blocks})

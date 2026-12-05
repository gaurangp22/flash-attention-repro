"""Experiment 5 - the paper's central hardware claim: a *training step* (forward +
backward) is faster and lighter with IO-aware attention, even though the backward
pass recomputes S and P instead of reading them back.

Methods (fp16, B=1, H=8, d=64):
  standard_fp16   PyTorch autograd on S = QK^T/sqrt(d), P = softmax(S), O = PV.
                  Saves P (N x N) for the backward pass.
  triton_fused    this repo's fused forward + fused recomputation backward
                  (flashrepro/triton_fa.py). Saves only O and L.
  sdpa_efficient  PyTorch's memory-efficient SDPA kernel (forward + backward), as an
                  independent production reference. PyTorch's FlashAttention backend is
                  not built for Windows.

Parts:
  1. backward block-size sweep at N=4096 (records which configuration is the default);
  2. training-step time, interleaved protocol (as exp3b): each method once per round,
     rotated order, 5 rounds; plus forward-only and backward-only times of the fused kernel;
  3. peak extra memory of one training step.
Runs whose memory exceeds free device memory are flagged (Windows pages them to RAM)
and excluded from speed claims.

Run: python experiments/exp5_training_step.py
"""

from common import FIGS, configure, cuda_time_ms, peak_mem_bytes, save  # noqa: E402

import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

from flashrepro.triton_fa import triton_flash_attn, triton_flash_attn_bwd, triton_flash_attn_train  # noqa: E402

configure()
B, H, D = 1, 8, 64


def std_attn(q, k, v, causal):
    s = (q @ k.transpose(-1, -2)) * D ** -0.5
    if causal:
        n = q.shape[-2]
        s = s.masked_fill(torch.ones(n, n, device=q.device, dtype=torch.bool).triu(1), float("-inf"))
    return s.softmax(-1) @ v


def sdpa(q, k, v, causal):
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


METHODS = {"standard_fp16": std_attn, "triton_fused": triton_flash_attn_train, "sdpa_efficient": sdpa}


def make(N, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed + N)
    q, k, v, do = (torch.randn(B, H, N, D, generator=g, device="cuda", dtype=torch.float16) for _ in range(4))
    return [t.requires_grad_() for t in (q, k, v)], do


def step_fn(fn, leaves, do, causal):
    def step():
        for t in leaves:
            t.grad = None
        out = fn(*leaves, causal)
        out.backward(do)
        return out
    return step


def train_flops(N, causal):
    """Useful FLOPs of fwd+bwd: forward 2 GEMMs (4N^2d), backward 4 GEMMs (8N^2d). Halved if causal."""
    f = 12 * B * H * N * N * D
    return f / 2 if causal else f


def block_sweep(N=4096):
    (q, k, v), do = make(N)
    q, k, v = q.detach(), k.detach(), v.detach()
    o, lse = triton_flash_attn(q, k, v, return_lse=True)
    rows = []
    for bm, bn, w, s in [(32, 32, 4, 1), (64, 32, 4, 1), (32, 64, 4, 1), (64, 64, 4, 1), (64, 64, 8, 1),
                         (64, 64, 4, 2), (128, 64, 8, 1), (64, 128, 8, 1), (128, 128, 8, 1)]:
        try:
            t = cuda_time_ms(lambda: triton_flash_attn_bwd(q, k, v, o, lse, do, block_m=bm, block_n=bn,
                                                           num_warps=w, num_stages=s), reps=10, rounds=2)
            ms = t["median_ms"]
        except Exception as e:  # e.g. out of shared memory
            ms = f"FAIL {type(e).__name__}"
        rows.append({"block_m": bm, "block_n": bn, "num_warps": w, "num_stages": s, "median_ms": ms,
                     "default": (bm, bn, w, s) == (64, 64, 4, 1)})
        print("bwd sweep", bm, bn, w, s, ms, flush=True)
    return rows


def timing(Ns, causal, rounds=5):
    rows = []
    for N in Ns:
        leaves, do = make(N)
        free_before = torch.cuda.mem_get_info()[0]
        mem, fits = {}, {}
        for name, fn in METHODS.items():
            try:
                mem[name] = peak_mem_bytes(step_fn(fn, leaves, do, causal))
                fits[name] = mem[name] < free_before
            except torch.OutOfMemoryError:
                mem[name], fits[name] = "OOM", False
            torch.cuda.empty_cache()
        names = [n for n in METHODS if fits[n]]
        samples = {n: [] for n in names}
        for r in range(rounds):
            order = names[r % len(names):] + names[:r % len(names)] if names else []
            for n in order:
                samples[n].append(cuda_time_ms(step_fn(METHODS[n], leaves, do, causal),
                                               reps=5, rounds=1, warm_s=0.2)["median_ms"])
        # fused kernel split into forward / backward
        q, k, v = (t.detach() for t in leaves)
        fwd = cuda_time_ms(lambda: triton_flash_attn(q, k, v, causal=causal), reps=5, rounds=2)["median_ms"]
        o, lse = triton_flash_attn(q, k, v, causal=causal, return_lse=True)
        bwd = cuda_time_ms(lambda: triton_flash_attn_bwd(q, k, v, o, lse, do, causal=causal),
                           reps=5, rounds=2)["median_ms"]
        for n in METHODS:
            row = {"N": N, "causal": causal, "method": n,
                   "peak_extra_MiB": mem[n] if mem[n] == "OOM" else mem[n] / 2**20,
                   "exceeds_device_memory": mem[n] != "OOM" and not fits[n]}
            if n in samples:
                s = samples[n]
                row.update({"median_ms": statistics.median(s), "min_ms": min(s), "max_ms": max(s),
                            "TFLOPs_useful": train_flops(N, causal) / (statistics.median(s) * 1e-3) / 1e12,
                            "round_medians": s})
            rows.append(row)
            print(N, causal, n, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()
                                 if k not in ("round_medians",)}, flush=True)
        if "standard_fp16" in samples:
            for n in ("triton_fused", "sdpa_efficient"):
                ratio = [a / b for a, b in zip(samples["standard_fp16"], samples[n])]
                rows.append({"N": N, "causal": causal, "method": f"speedup_{n}_vs_standard",
                             "median": statistics.median(ratio), "min": min(ratio), "max": max(ratio)})
                print(N, causal, f"speedup {n}", round(statistics.median(ratio), 2), flush=True)
        rows.append({"N": N, "causal": causal, "method": "triton_split", "fwd_ms": fwd, "bwd_ms": bwd,
                     "bwd_over_fwd": bwd / fwd})
        print(N, causal, "triton fwd", round(fwd, 2), "bwd", round(bwd, 2), "ratio", round(bwd / fwd, 2), flush=True)
        del leaves, do, q, k, v, o, lse
        torch.cuda.empty_cache()
    return rows


def plot(rows):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for causal, ls in ((False, "-"), (True, "--")):
        for m, c in (("standard_fp16", "k"), ("triton_fused", "C1"), ("sdpa_efficient", "C4")):
            r = [x for x in rows if x["method"] == m and x["causal"] == causal]
            ok = [x for x in r if "median_ms" in x and not x["exceeds_device_memory"]]
            if ok:
                ax[0].plot([x["N"] for x in ok], [x["median_ms"] for x in ok], ls, color=c, marker="o",
                           label=f"{m}{' causal' if causal else ''}")
            mm = [x for x in r if x["peak_extra_MiB"] != "OOM"]
            if mm:
                ax[1].plot([x["N"] for x in mm], [x["peak_extra_MiB"] for x in mm], ls, color=c, marker="o",
                           label=f"{m}{' causal' if causal else ''}")
                bad = [x for x in mm if x["exceeds_device_memory"]]
                ax[1].scatter([x["N"] for x in bad], [x["peak_extra_MiB"] for x in bad], marker="x", s=80, color="r",
                              zorder=5)
    for a, t in ((ax[0], "training step (fwd+bwd) time, ms"), (ax[1], "peak extra memory of a step, MiB")):
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        a.set_xlabel("N")
        a.set_title(t, fontsize=10)
        a.grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=7)
    ax[1].text(0.02, 0.95, "x: exceeds 4 GB VRAM (paged by WDDM)", transform=ax[1].transAxes, fontsize=7, va="top")
    fig.tight_layout()
    fig.savefig(FIGS / "exp5_training_step.png", dpi=150)


def main():
    sweep = block_sweep()
    rows = timing([1024, 2048, 4096, 8192, 16384], causal=False)
    rows += timing([2048, 4096, 8192, 16384], causal=True)
    save("exp5_training_step", {"bwd_block_sweep": sweep, "rows": rows})
    plot(rows)


if __name__ == "__main__":
    main()

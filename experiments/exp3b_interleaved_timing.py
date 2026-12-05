"""Experiment 3b - interleaved re-measurement of forward runtimes.

Why this exists: in exp3 the same Triton configuration measured 4.9 ms inside the
N-sweep but 2.7 ms in the later block-size sweep. The laptop GPU's clock depends
on recent load and on other processes (another CPU-heavy job was running on the
machine), so methods measured back-to-back in a fixed order can be biased by
whatever ran just before them. Here every method is measured once per round, in
a rotated order, for 7 rounds; we report the median over rounds and the range.

Only the GPU-bound regime (N >= 2048) and methods that fit in device memory are
measured. Run: python experiments/exp3b_interleaved_timing.py
"""

from common import FIGS, configure, cuda_time_ms, save  # noqa: E402

import statistics

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from flashrepro import standard_attention
from flashrepro.triton_fa import triton_flash_attn

configure()


def main(B=1, H=8, d=64, Ns=(2048, 4096, 8192), rounds=7):
    rows = []
    for N in Ns:
        g = torch.Generator(device="cuda").manual_seed(N)
        q, k, v = (torch.randn(B, H, N, d, generator=g, device="cuda", dtype=torch.float16) for _ in range(3))

        def sdpa():
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v)
        methods = {"standard_fp16": lambda: standard_attention(q, k, v),
                   "triton_fused": lambda: triton_flash_attn(q, k, v),
                   "sdpa_efficient": sdpa}
        names = list(methods)
        samples = {n: [] for n in names}
        for r in range(rounds):
            order = names[r % len(names):] + names[:r % len(names)]
            for n in order:
                samples[n].append(cuda_time_ms(methods[n], reps=10, rounds=1, warm_s=0.2)["median_ms"])
        flops = 4 * B * H * N * N * d
        for n in names:
            s = samples[n]
            med = statistics.median(s)
            rows.append({"N": N, "method": n, "median_ms": med, "min_ms": min(s), "max_ms": max(s),
                         "TFLOPs": flops / (med * 1e-3) / 1e12, "round_medians": s})
            print(N, n, round(med, 3), round(min(s), 3), round(max(s), 3), flush=True)
        for n in ("triton_fused", "sdpa_efficient"):
            ratio = [a / b for a, b in zip(samples["standard_fp16"], samples[n])]
            rows.append({"N": N, "method": f"speedup_{n}_vs_standard", "median": statistics.median(ratio),
                         "min": min(ratio), "max": max(ratio)})
            print(N, f"speedup {n}", round(statistics.median(ratio), 2), flush=True)
        del q, k, v
        torch.cuda.empty_cache()
    save("exp3b_interleaved_timing", {"rows": rows})


if __name__ == "__main__":
    main()

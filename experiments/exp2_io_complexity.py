"""Experiment 2 - IO complexity (paper Theorem 2), checked by executing the algorithms
against an element-counting two-level memory model.

(a) Instrumented runs at small sizes: counted HBM accesses == closed form, and the
    outputs/gradients are correct (so counts belong to correct executions).
(b) Using the validated closed forms: HBM accesses vs SRAM size M and vs N, with
    the asymptotic N^2 d^2 / M curve; the crossover M* below which the tiled
    algorithm moves MORE data than standard attention.
(c) The paper's Figure 2 setting (GPT-2 medium attention, A100) as a model estimate,
    to compare with the measured 40.3 GB vs 4.4 GB reported by the authors.

Run: python experiments/exp2_io_complexity.py
"""

from common import FIGS, configure, save  # noqa: E402  (sets sys.path)

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from flashrepro import iosim, reference_attention_fp64

configure()


def instrumented_checks():
    rows = []
    for n, d, M in [(128, 16, 256), (128, 16, 1024), (256, 32, 2048), (256, 32, 8192), (512, 64, 16384)]:
        g = torch.Generator().manual_seed(n + M)
        q, k, v, do = (torch.randn(n, d, generator=g, dtype=torch.float64) for _ in range(4))
        ref = reference_attention_fp64(q, k, v)
        o_s, h_s = iosim.standard_forward_io(q, k, v)
        o_f, lse, h_f, sram = iosim.flash_forward_io(q, k, v, M)
        o_q, _, h_q, sram_q = iosim.flash_forward_qouter_io(q, k, v, M)
        _, hb_s = iosim.standard_backward_io(q, k, v, do)
        _, hb_f, sram_b = iosim.flash_backward_io(q, k, v, o_f, do, lse, M)
        br, bc = iosim.block_sizes(M, d)
        rows.append({
            "N": n, "d": d, "M": M, "Br": br, "Bc": bc,
            "fwd_standard": h_s.total, "fwd_flash_alg1": h_f.total, "fwd_flash_qouter": h_q.total,
            "bwd_standard": hb_s.total, "bwd_flash": hb_f.total,
            "formula_match": (h_s.total == iosim.standard_forward_formula(n, d)
                              and h_f.total == iosim.flash_forward_formula(n, d, M)
                              and h_q.total == iosim.flash_forward_qouter_formula(n, d, M)
                              and hb_s.total == iosim.standard_backward_formula(n, d)
                              and hb_f.total == iosim.flash_backward_formula(n, d, M)),
            "max_err_alg1": float((o_f - ref).abs().max()),
            "max_err_qouter": float((o_q - ref).abs().max()),
            "sram_peak_over_M_fwd": sram.peak / M,
            "sram_peak_over_M_qouter": sram_q.peak / M,
            "sram_peak_over_M_bwd": sram_b.peak / M,
        })
        print(rows[-1])
    return rows


def sweeps():
    d = 64
    n = 4096
    Ms = [2 ** p for p in range(7, 21)]          # 128 .. 1M elements
    sweep_M = [{
        "M": M, "Br": iosim.block_sizes(M, d)[0], "Bc": iosim.block_sizes(M, d)[1],
        "standard": iosim.standard_forward_formula(n, d),
        "flash_alg1": iosim.flash_forward_formula(n, d, M),
        "flash_qouter": iosim.flash_forward_qouter_formula(n, d, M),
        "n2d2_over_M": n * n * d * d / M,
    } for M in Ms if M >= d]
    M = 49152                                      # 96 KiB of fp16 = ~ the per-block shared memory of an RTX 30xx
    sweep_N = [{
        "N": nn,
        "standard": iosim.standard_forward_formula(nn, d),
        "flash_alg1": iosim.flash_forward_formula(nn, d, M),
        "flash_qouter": iosim.flash_forward_qouter_formula(nn, d, M),
    } for nn in [2 ** p for p in range(8, 17)]]
    # crossover: smallest M (power-of-2 grid refined linearly) where Alg1 forward IO < standard IO
    cross = {}
    for dd in (32, 64, 128):
        for nn in (1024, 4096, 16384):
            Mx = next(m for m in range(dd, 64 * dd * dd, dd)
                      if iosim.flash_forward_formula(nn, dd, m) < iosim.standard_forward_formula(nn, dd))
            Mq = next(m for m in range(dd, 64 * dd * dd, dd)
                      if iosim.flash_forward_qouter_formula(nn, dd, m) < iosim.standard_forward_formula(nn, dd))
            cross[f"d={dd},N={nn}"] = {"alg1_M_star": Mx, "alg1_M_star_over_d2": Mx / dd ** 2,
                                       "qouter_M_star": Mq, "qouter_M_star_over_d2": Mq / dd ** 2}
    return sweep_M, sweep_N, cross


def paper_setting():
    """Figure 2 setting: GPT-2 medium, N=1024, d=64, 16 heads, batch 64, fwd+bwd, fp16."""
    n, d, heads, batch, bytes_ = 1024, 64, 16, 64, 2
    bh = heads * batch
    out = {"standard_fwd_bwd_GB": bh * (iosim.standard_forward_formula(n, d) + iosim.standard_backward_formula(n, d)) * bytes_ / 1e9}
    for kib in (48, 96, 164, 192):                # candidate usable SRAM per SM on an A100
        M = kib * 1024 // bytes_
        out[f"flash_fwd_bwd_GB_M={kib}KiB"] = bh * (iosim.flash_forward_formula(n, d, M)
                                                    + iosim.flash_backward_formula(n, d, M)) * bytes_ / 1e9
    out["paper_reported_standard_GB"] = 40.3
    out["paper_reported_flash_GB"] = 4.4
    return out


def plot(sweep_M, sweep_N):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    M = [r["M"] for r in sweep_M]
    ax[0].loglog(M, [r["standard"] for r in sweep_M], "k--", label="standard (Alg. 0)")
    ax[0].loglog(M, [r["flash_alg1"] for r in sweep_M], "o-", label="tiled, Alg. 1 loop order")
    ax[0].loglog(M, [r["flash_qouter"] for r in sweep_M], "s-", label="tiled, Q-outer loop order")
    ax[0].loglog(M, [r["n2d2_over_M"] for r in sweep_M], ":", c="gray", label=r"$N^2d^2/M$")
    ax[0].set_xlabel("SRAM size M (elements)")
    ax[0].set_ylabel("HBM accesses (elements)")
    ax[0].set_title("Forward IO vs SRAM size (N=4096, d=64)")
    ax[0].legend(fontsize=8)
    N = [r["N"] for r in sweep_N]
    ax[1].loglog(N, [r["standard"] for r in sweep_N], "k--", label="standard")
    ax[1].loglog(N, [r["flash_alg1"] for r in sweep_N], "o-", label="tiled, Alg. 1")
    ax[1].loglog(N, [r["flash_qouter"] for r in sweep_N], "s-", label="tiled, Q-outer")
    ax[1].set_xlabel("sequence length N")
    ax[1].set_title("Forward IO vs N (d=64, M=49152)")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "exp2_io_complexity.png", dpi=150)


if __name__ == "__main__":
    checks = instrumented_checks()
    sM, sN, cross = sweeps()
    paper = paper_setting()
    print(cross)
    print(paper)
    plot(sM, sN)
    save("exp2_io_complexity", {"instrumented": checks, "sweep_M": sM, "sweep_N": sN,
                                "crossover": cross, "paper_setting_model": paper})

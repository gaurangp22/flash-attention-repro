"""Experiment 4 (extension) - finite-precision behaviour of the online softmax.

Research question
-----------------
FlashAttention is exact in real arithmetic (Theorem 1). In floating point, its
result depends on how the running statistics (m, l) and the running output O
are stored between tiles. We ask:

  How does the forward error of tiled online-softmax attention depend on
  (i)  the accumulator precision (fp32 vs fp16 vs bf16),
  (ii) the number of key blocks T_c = N / B_c,
  (iii) per-step normalisation (Algorithm 1 as printed) vs deferred
        normalisation (FlashAttention-2 formulation), and
  (iv) the key visiting order, which controls how often the running maximum
       is overtaken and the state must be rescaled?
  And how does it compare with standard attention run in the same precision?

Design
------
* Query rows are independent, so errors are measured on R sampled query rows
  attending to N keys (identical numerics to computing all N rows; cheap).
* Ground truth: float64 attention on the *same rounded* inputs, so input
  quantisation is excluded and only algorithmic rounding is measured.
* Sweep A varies N at fixed B_c (T_c and N change together).
  Sweep B fixes the problem (N = 16384) and varies only B_c: the exact answer
  is identical across B_c, so any trend is purely an effect of blocking.
* Sweep C: per-row key permutations - ascending true score (running max
  overtaken in every block), descending (never overtaken after block 1),
  random. Same exact answer for all three orders.
* Sweep D: overflow of the un-normalised accumulator (deferred, fp16) when V
  has a non-zero mean.
* 5 seeds per cell; we report median and min/max over seeds.

Run: python experiments/exp4_precision.py  [--quick]
"""

from common import FIGS, configure, save  # noqa: E402

import argparse
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from flashrepro import Precision, flash_attn_fwd, reference_attention_fp64
from flashrepro.triton_fa import HAVE_TRITON, triton_flash_attn

configure()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
F16, B16, F32 = torch.float16, torch.bfloat16, torch.float32
NAME = {F16: "fp16", B16: "bf16", F32: "fp32"}
PRECS = [Precision(F16, F32), Precision(F16, F16), Precision(B16, F32), Precision(B16, B16)]
U = {F16: 2.0 ** -11, B16: 2.0 ** -8, F32: 2.0 ** -24}       # unit roundoff (round to nearest)


def make_inputs(R, N, d, sigma, seed, v_mean=0.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(R, d, generator=g, device=DEV) * sigma          # scaled scores have std ~ sigma
    k = torch.randn(N, d, generator=g, device=DEV)
    v = torch.randn(N, d, generator=g, device=DEV) + v_mean
    return q, k, v


def errors(o, ref, out_dtype, lse=None, lse_ref=None):
    o64 = o.double()
    e = {
        "rel_fro": float((o64 - ref).norm() / ref.norm()),
        "max_abs": float((o64 - ref).abs().max()),
        "finite": bool(torch.isfinite(o64).all()),
    }
    oc = o.to(out_dtype).double()
    e["rel_fro_out"] = float((oc - ref).norm() / ref.norm())         # after rounding to output storage type
    if lse is not None:
        e["lse_max_abs"] = float((lse.double() - lse_ref).abs().max())
    return e


def ref_lse(q, k):
    d = q.shape[-1]
    return torch.logsumexp((q.double() @ k.double().T) * d ** -0.5, -1)


def standard_rows(q, k, v, dtype, chunk=256):
    """Standard attention in `dtype` (S and P rounded to dtype), row-chunked to fit memory."""
    d = q.shape[-1]
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    out = []
    for r0 in range(0, q.shape[0], chunk):
        s = (q[r0:r0 + chunk] @ k.T) * d ** -0.5
        out.append(torch.softmax(s, -1) @ v)
    return torch.cat(out)


# --------------------------------------------------------------------------- sweeps

def run_cell(q, k, v, prec, bc, normalize, ref, lref):
    qi, ki, vi = q.to(prec.inp), k.to(prec.inp), v.to(prec.inp)
    o, st = flash_attn_fwd(qi, ki, vi, block_c=bc, prec=prec, normalize=normalize, return_stats=True)
    e = errors(o, ref, prec.inp, st["lse"], lref)
    e["n_rescale_per_row"] = st["n_rescale"] / q.shape[0]
    return e


def baselines(q, k, v, inp, ref):
    qi, ki, vi = q.to(inp), k.to(inp), v.to(inp)
    out = {"standard_" + NAME[inp]: errors(standard_rows(qi, ki, vi, inp), ref, inp),
           "standard_fp32": errors(standard_rows(qi, ki, vi, F32), ref, inp)}
    if DEV == "cuda":
        o = F.scaled_dot_product_attention(qi[None, None], ki[None, None], vi[None, None])[0, 0]
        out["torch_sdpa_" + NAME[inp]] = errors(o, ref, inp)
        if HAVE_TRITON:
            o = triton_flash_attn(qi[None, None].contiguous(), ki[None, None].contiguous(),
                                  vi[None, None].contiguous())[0, 0]
            out["triton_fused_" + NAME[inp]] = errors(o, ref, inp)
    return out


def refs_for(q, k, v, inp):
    qi, ki, vi = (t.to(inp) for t in (q, k, v))
    return reference_attention_fp64(qi, ki, vi, row_chunk=128), ref_lse(qi, ki)


def sweep_A(seeds, R, d, Ns, sigmas, bc=64):
    rows = []
    for sigma in sigmas:
        for N in Ns:
            for seed in seeds:
                q, k, v = make_inputs(R, N, d, sigma, seed)
                for inp in (F16, B16):
                    ref, lref = refs_for(q, k, v, inp)
                    for name, e in baselines(q, k, v, inp, ref).items():
                        rows.append({"sweep": "A", "sigma": sigma, "N": N, "Bc": bc, "Tc": math.ceil(N / bc),
                                     "seed": seed, "method": name, "inp": NAME[inp], **e})
                    for prec in [p for p in PRECS if p.inp == inp]:
                        for norm in ("per_step", "deferred"):
                            e = run_cell(q, k, v, prec, bc, norm, ref, lref)
                            rows.append({"sweep": "A", "sigma": sigma, "N": N, "Bc": bc, "Tc": math.ceil(N / bc),
                                         "seed": seed, "method": f"tiled_{norm}", "inp": NAME[prec.inp],
                                         "acc": NAME[prec.acc], **e})
            print(f"[A] sigma={sigma} N={N} done  ({time.strftime('%H:%M:%S')})", flush=True)
    return rows


def sweep_B(seeds, R, d, N, sigmas, bcs):
    rows = []
    for sigma in sigmas:
        for seed in seeds:
            q, k, v = make_inputs(R, N, d, sigma, seed)
            for inp in (F16, B16):
                ref, lref = refs_for(q, k, v, inp)
                base = baselines(q, k, v, inp, ref)
                for name, e in base.items():
                    rows.append({"sweep": "B", "sigma": sigma, "N": N, "Bc": None, "Tc": None, "seed": seed,
                                 "method": name, "inp": NAME[inp], **e})
                for bc in bcs:
                    for prec in [p for p in PRECS if p.inp == inp]:
                        for norm in ("per_step", "deferred"):
                            e = run_cell(q, k, v, prec, bc, norm, ref, lref)
                            rows.append({"sweep": "B", "sigma": sigma, "N": N, "Bc": bc, "Tc": math.ceil(N / bc),
                                         "seed": seed, "method": f"tiled_{norm}", "inp": NAME[prec.inp],
                                         "acc": NAME[prec.acc], **e})
            print(f"[B] sigma={sigma} seed={seed} done ({time.strftime('%H:%M:%S')})", flush=True)
    return rows


def sweep_C(seeds, R, d, Ns, sigmas, bc=64):
    """Per-row key orderings. Each query row r gets its own permuted copy of K, V."""
    rows = []
    for sigma in sigmas:
        for N in Ns:
            for seed in seeds:
                q, k, v = make_inputs(R, N, d, sigma, seed)
                for inp in (F16, B16):
                    qi, ki, vi = (t.to(inp) for t in (q, k, v))
                    ref, lref = refs_for(q, k, v, inp)         # order-invariant ground truth
                    scores = (qi.float() @ ki.float().T)       # (R, N), used only to choose orders
                    g = torch.Generator(device=DEV).manual_seed(10_000 + seed)
                    orders = {"ascending": scores.argsort(-1),
                              "descending": scores.argsort(-1, descending=True),
                              "random": torch.stack([torch.randperm(N, generator=g, device=DEV) for _ in range(R)])}
                    for oname, perm in orders.items():
                        kp, vp = ki[perm], vi[perm]            # (R, N, d)
                        for prec0 in [p for p in PRECS if p.inp == inp]:
                          for p_cast in (True, False):         # False isolates the accumulator from P~ rounding
                            prec = Precision(prec0.inp, prec0.acc, p_cast=p_cast)
                            for norm in ("per_step", "deferred"):
                                o, st = flash_attn_fwd(qi[:, None, :], kp, vp, block_c=bc, prec=prec,
                                                       normalize=norm, return_stats=True)
                                e = errors(o[:, 0], ref, inp, st["lse"][:, 0], lref)
                                e["n_rescale_per_row"] = st["n_rescale"] / R
                                rows.append({"sweep": "C", "sigma": sigma, "N": N, "Bc": bc,
                                             "Tc": math.ceil(N / bc), "seed": seed, "order": oname,
                                             "p_cast": p_cast, "method": f"tiled_{norm}", "inp": NAME[inp],
                                             "acc": NAME[prec.acc], **e})
                    del kp, vp
                print(f"[C] sigma={sigma} N={N} seed={seed} done ({time.strftime('%H:%M:%S')})", flush=True)
    return rows


def sweep_E(seeds, R, d, N, sigmas, bcs):
    """Mechanism check for the P~-rounding effect with fp32 accumulators.

    Hypothesis (formed after the pilot run): the tile maximum gives P~ = 1, which
    is exact in any format; when keys are in random order the dominant keys are
    likely to be the maximum of their own tile, so their weights carry no
    rounding error. Predictions: random order beats sorted orders only when
    there are several tiles (B_c < N), and only when attention is peaked.
    """
    rows = []
    for sigma in sigmas:
        for seed in seeds:
            q, k, v = make_inputs(R, N, d, sigma, seed)
            for inp in (F16, B16):
                qi, ki, vi = (t.to(inp) for t in (q, k, v))
                ref, lref = refs_for(q, k, v, inp)
                scores = qi.float() @ ki.float().T
                g = torch.Generator(device=DEV).manual_seed(20_000 + seed)
                orders = {"ascending": scores.argsort(-1), "descending": scores.argsort(-1, descending=True),
                          "random": torch.stack([torch.randperm(N, generator=g, device=DEV) for _ in range(R)])}
                for oname, perm in orders.items():
                    kp, vp = ki[perm], vi[perm]
                    for bc in bcs:
                        o = flash_attn_fwd(qi[:, None, :], kp, vp, block_c=bc, prec=Precision(inp, F32),
                                           normalize="deferred")
                        rows.append({"sweep": "E", "sigma": sigma, "N": N, "Bc": bc, "seed": seed, "order": oname,
                                     "inp": NAME[inp], "acc": "fp32", "method": "tiled_deferred",
                                     **errors(o[:, 0], ref, inp)})
            print(f"[E] sigma={sigma} seed={seed} done", flush=True)
    return rows


def sweep_D(R, d, Ns, v_means, bc=64, seed=0):
    rows = []
    for N in Ns:
        for mu in v_means:
            q, k, v = make_inputs(R, N, d, 0.25, seed, v_mean=mu)   # near-uniform attention
            ref, lref = refs_for(q, k, v, F16)
            for prec in (Precision(F16, F16), Precision(F16, F32), Precision(B16, B16)):
                for norm in ("per_step", "deferred"):
                    r, lr = (ref, lref) if prec.inp == F16 else refs_for(q, k, v, prec.inp)
                    e = run_cell(q, k, v, prec, bc, norm, r, lr)
                    rows.append({"sweep": "D", "N": N, "v_mean": mu, "Bc": bc, "method": f"tiled_{norm}",
                                 "inp": NAME[prec.inp], "acc": NAME[prec.acc], **e})
        print(f"[D] N={N} done", flush=True)
    return rows


# --------------------------------------------------------------------------- analysis

def agg(rows, key_fields, val="rel_fro"):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r.get(f) for f in key_fields), []).append(r[val])
    return {k: (float(np.median(v)), float(np.min(v)), float(np.max(v))) for k, v in groups.items()}


def loglog_slope(xs, ys):
    x, y = np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float))
    return float(np.polyfit(x, y, 1)[0])


def analyse(rows):
    out = {}
    # growth exponent of error vs T_c in sweep B (same problem, only blocking changes)
    B = [r for r in rows if r["sweep"] == "B" and r["method"].startswith("tiled")]
    a = agg(B, ["sigma", "inp", "acc", "method", "Tc"])
    slopes = {}
    for (sigma, inp, acc, meth, tc) in a:
        slopes.setdefault((sigma, inp, acc, meth), []).append((tc, a[(sigma, inp, acc, meth, tc)][0]))
    out["sweepB_slope_logerr_vs_logTc"] = {
        f"sigma={s},{i},acc={c},{m}": loglog_slope(*zip(*sorted(v))) for (s, i, c, m), v in slopes.items()}
    # same for sweep A (N and Tc grow together)
    A = [r for r in rows if r["sweep"] == "A" and r["method"].startswith("tiled")]
    a = agg(A, ["sigma", "inp", "acc", "method", "Tc"])
    slopes = {}
    for (sigma, inp, acc, meth, tc) in a:
        slopes.setdefault((sigma, inp, acc, meth), []).append((tc, a[(sigma, inp, acc, meth, tc)][0]))
    out["sweepA_slope_logerr_vs_logTc"] = {
        f"sigma={s},{i},acc={c},{m}": loglog_slope(*zip(*sorted(v))) for (s, i, c, m), v in slopes.items()}
    # ordering effect (sweep C): median error ratio ascending / descending
    C = [r for r in rows if r["sweep"] == "C"]
    a = agg(C, ["sigma", "N", "inp", "acc", "p_cast", "method", "order"])
    ratios = {}
    for (s, n, i, c, pc, m, o), v in a.items():
        if o == "ascending":
            d_ = a[(s, n, i, c, pc, m, "descending")][0]
            r_ = a[(s, n, i, c, pc, m, "random")][0]
            ratios[f"sigma={s},N={n},{i},acc={c},Pcast={pc},{m}"] = {
                "asc": v[0], "desc": d_, "rand": r_, "asc_over_desc": v[0] / d_, "rand_over_desc": r_ / d_}
    out["sweepC_order"] = ratios
    out["sweepC_rescales"] = {f"{k}": v for k, v in agg(C, ["N", "order"], "n_rescale_per_row").items()}
    E = [r for r in rows if r["sweep"] == "E"]
    a = agg(E, ["sigma", "inp", "Bc", "order"])
    out["sweepE_rand_over_sorted"] = {
        f"sigma={s},{i},Bc={b}": {"rand": v[0], "asc": a[(s, i, b, "ascending")][0], "desc": a[(s, i, b, "descending")][0],
                                  "rand_over_asc": v[0] / a[(s, i, b, "ascending")][0]}
        for (s, i, b, o), v in a.items() if o == "random"}
    return out


def plot(rows):
    styles = {("fp32", "per_step"): ("C0", "-"), ("fp32", "deferred"): ("C0", "--"),
              ("fp16", "per_step"): ("C3", "-"), ("fp16", "deferred"): ("C3", "--"),
              ("bf16", "per_step"): ("C2", "-"), ("bf16", "deferred"): ("C2", "--")}
    for sweep, xkey in (("A", "N"), ("B", "Tc")):
        sub = [r for r in rows if r["sweep"] == sweep]
        sigmas = sorted({r["sigma"] for r in sub})
        fig, axes = plt.subplots(2, len(sigmas), figsize=(4.2 * len(sigmas), 7.5), squeeze=False)
        for col, sigma in enumerate(sigmas):
            for row, inp in enumerate(("fp16", "bf16")):
                ax = axes[row][col]
                cell = [r for r in sub if r["sigma"] == sigma and r["inp"] == inp]
                for acc in ("fp32", inp):
                    for norm in ("per_step", "deferred"):
                        pts = agg([r for r in cell if r.get("acc") == acc and r["method"] == f"tiled_{norm}"], [xkey])
                        xs = sorted(pts)
                        if not xs:
                            continue
                        c, ls = styles[(acc, norm)]
                        ax.errorbar([x[0] for x in xs], [pts[x][0] for x in xs],
                                    yerr=[[pts[x][0] - pts[x][1] for x in xs], [pts[x][2] - pts[x][0] for x in xs]],
                                    color=c, ls=ls, marker="o", ms=3, capsize=2, label=f"tiled acc={acc} {norm}")
                for meth, c in ((f"standard_{inp}", "k"), ("standard_fp32", "gray"),
                                (f"torch_sdpa_{inp}", "C4"), (f"triton_fused_{inp}", "C1")):
                    pts = agg([r for r in cell if r["method"] == meth], [xkey] if sweep == "A" else ["sigma"])
                    if not pts:
                        continue
                    if sweep == "A":
                        xs = sorted(pts)
                        ax.plot([x[0] for x in xs], [pts[x][0] for x in xs], color=c, ls=":", marker="x", label=meth)
                    else:
                        ax.axhline(list(pts.values())[0][0], color=c, ls=":", label=meth)
                ax.set_xscale("log", base=2)
                ax.set_yscale("log")
                ax.set_title(f"inputs {inp}, logit std sigma={sigma}", fontsize=9)
                ax.set_xlabel("N (keys), Bc=64" if sweep == "A" else "T_c = N/B_c  (N=16384 fixed)")
                ax.set_ylabel("relative error ||O-O*||_F/||O*||_F")
                ax.grid(True, which="both", alpha=0.3)
        axes[0][0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(FIGS / f"exp4_sweep{sweep}.png", dpi=150)

    C = [r for r in rows if r["sweep"] == "C"]
    if C:
        cells = sorted({(r["inp"], r["acc"], r["method"]) for r in C})
        orders = ("descending", "random", "ascending")
        N = max(r["N"] for r in C)
        sigmas = sorted({r["sigma"] for r in C})
        fig, axes = plt.subplots(len(sigmas), 2, figsize=(13, 3.6 * len(sigmas)), squeeze=False)
        width = 0.8 / len(orders)
        for si, sig in enumerate(sigmas):
            for pi, pc in enumerate((True, False)):
                ax = axes[si][pi]
                for ci, cell in enumerate(cells):
                    for oi, o in enumerate(orders):
                        vals = [r["rel_fro"] for r in C if (r["inp"], r["acc"], r["method"]) == cell
                                and r["order"] == o and r["N"] == N and r["sigma"] == sig and r["p_cast"] == pc]
                        ax.bar(ci + oi * width, np.median(vals), width, color=f"C{oi}",
                               label=o if ci == 0 else None)
                ax.set_xticks([i + 0.27 for i in range(len(cells))])
                ax.set_xticklabels([f"{a}/acc={b}\n{m.replace('tiled_', '')}" for a, b, m in cells], fontsize=6)
                ax.set_yscale("log")
                ax.set_ylabel("median rel. error")
                ax.set_title(f"sigma={sig}, N={N}, Bc=64, P~ {'rounded to input type' if pc else 'kept fp32'}",
                             fontsize=9)
                ax.legend(fontsize=7)
        fig.suptitle("Key visiting order (identical exact answer for every order)")
        fig.tight_layout()
        fig.savefig(FIGS / "exp4_sweepC_order.png", dpi=150)

    E = [r for r in rows if r["sweep"] == "E"]
    if E:
        sigmas = sorted({r["sigma"] for r in E})
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ai, inp in enumerate(("fp16", "bf16")):
            ax = axes[ai]
            for si, s in enumerate(sigmas):
                for o, ls in (("random", "-"), ("ascending", "--"), ("descending", ":")):
                    pts = agg([r for r in E if r["inp"] == inp and r["sigma"] == s and r["order"] == o], ["Bc"])
                    xs = sorted(pts)
                    ax.plot([x[0] for x in xs], [pts[x][0] for x in xs], ls, marker="o", ms=3, color=f"C{si}",
                            label=f"sigma={s} {o}")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("B_c (B_c = N: single tile)")
            ax.set_ylabel("median rel. error")
            ax.set_title(f"inputs {inp}, acc fp32: effect of rounding P~", fontsize=9)
            ax.grid(True, which="both", alpha=0.3)
        axes[0].legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(FIGS / "exp4_sweepE_mechanism.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small grid for a smoke test")
    args = ap.parse_args()
    d = 64
    if args.quick:
        seeds, R = [0, 1], 64
        A = sweep_A(seeds, R, d, [256, 1024, 4096], [1.0])
        B = sweep_B(seeds, R, d, 4096, [1.0], [32, 128, 512])
        C = sweep_C(seeds, 32, d, [1024], [0.5, 3.0])
        D = sweep_D(32, d, [4096], [0.0, 16.0])
        E = sweep_E(seeds, 32, d, 1024, [0.5, 3.0], [16, 64, 1024])
    else:
        seeds, R = [0, 1, 2, 3, 4], 512
        A = sweep_A(seeds, R, d, [2 ** p for p in range(8, 18)], [1.0, 3.0, 10.0])
        B = sweep_B(seeds, R, d, 16384, [1.0, 3.0, 10.0], [16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
        C = sweep_C(seeds, 128, d, [4096, 16384], [0.5, 3.0])
        D = sweep_D(256, d, [4096, 16384, 65536], [0.0, 1.0, 4.0, 16.0])
        E = sweep_E(seeds, 128, d, 4096, [0.5, 1.0, 3.0, 10.0], [16, 64, 256, 1024, 4096])
    rows = A + B + C + D + E
    summary = analyse(rows)
    plot(rows)
    save("exp4_precision" + ("_quick" if args.quick else ""), {"unit_roundoff": {NAME[k]: v for k, v in U.items()},
                                                               "summary": summary, "rows": rows})

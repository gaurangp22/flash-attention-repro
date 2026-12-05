"""Summarise results/exp4_precision.json into markdown tables (results/exp4_tables.md).

Every number in REPORT.md section 6 is taken from this output.
Run: python experiments/exp4_tables.py [--quick]
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
name = "exp4_precision_quick" if "--quick" in sys.argv else "exp4_precision"
D = json.loads((ROOT / "results" / f"{name}.json").read_text())
rows = D["rows"]


def med(sel, key="rel_fro"):
    v = [r[key] for r in rows if all(r.get(k) == x for k, x in sel.items())]
    if not v:
        return None
    return float(np.median(v)), float(np.min(v)), float(np.max(v)), len(v)


def f(x, rng=False):
    if x is None:
        return "–"
    s = f"{x[0]:.2e}"
    return s + (f" [{x[1]:.1e}, {x[2]:.1e}]" if rng else "")


out = [f"# Experiment 4 tables (from results/{name}.json)\n",
       "Values: median relative Frobenius error over seeds (pre-rounding output unless stated); "
       "[min, max] over seeds where shown.\n"]

# ---------------------------------------------------------------- T1: sweep A
A = [r for r in rows if r["sweep"] == "A"]
Ns = sorted({r["N"] for r in A})
pick = sorted({n for n in (Ns[0], 4096, 16384, Ns[-1]) if n in Ns})
for sigma in sorted({r["sigma"] for r in A}):
    for inp in ("fp16", "bf16"):
        out.append(f"\n## T1 sweep A: sigma={sigma}, inputs {inp}, B_c=64\n")
        out.append("| method | " + " | ".join(f"N={n} (T_c={n // 64})" for n in pick) + " |")
        out.append("|---|" + "---|" * len(pick))
        methods = [(f"standard_{inp}", {}), ("standard_fp32", {}), (f"torch_sdpa_{inp}", {}),
                   (f"triton_fused_{inp}", {}),
                   ("tiled_per_step", {"acc": "fp32"}), ("tiled_deferred", {"acc": "fp32"}),
                   ("tiled_per_step", {"acc": inp}), ("tiled_deferred", {"acc": inp})]
        for m, extra in methods:
            label = m + (f" acc={extra['acc']}" if extra else "")
            cells = []
            for n in pick:
                key = "rel_fro_out" if not m.startswith("tiled") else "rel_fro"
                cells.append(f(med({"sweep": "A", "sigma": sigma, "inp": inp, "N": n, "method": m, **extra}, key)))
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        cells = []
        for n in pick:
            cells.append(f(med({"sweep": "A", "sigma": sigma, "inp": inp, "N": n, "method": "tiled_deferred",
                                "acc": "fp32"}, "rel_fro_out")))
        out.append(f"| tiled_deferred acc=fp32, *after rounding O to {inp}* | " + " | ".join(cells) + " |")

# ---------------------------------------------------------------- T2: slopes
out.append("\n## T2 log-log slope of median error vs T_c\n")
out.append("Sweep B: fixed problem (N=16384), only B_c varies. Sweep A: N and T_c grow together (B_c=64).\n")
out.append("| config | slope B | slope A |")
out.append("|---|---|---|")
sB, sA = D["summary"]["sweepB_slope_logerr_vs_logTc"], D["summary"]["sweepA_slope_logerr_vs_logTc"]
for k in sorted(sB):
    out.append(f"| {k} | {sB[k]:+.2f} | {sA.get(k, float('nan')):+.2f} |")

B = [r for r in rows if r["sweep"] == "B"]
if B:
    tcs = sorted({r["Tc"] for r in B if r["Tc"]})
    for sigma in sorted({r["sigma"] for r in B}):
        out.append(f"\n## T3 sweep B: error vs T_c at N=16384, sigma={sigma}\n")
        out.append("| config | " + " | ".join(f"T_c={t}" for t in tcs) + " |")
        out.append("|---|" + "---|" * len(tcs))
        for inp in ("fp16", "bf16"):
            out.append(f"| standard_{inp} (no tiling) | " + " | ".join(
                [f(med({"sweep": "B", "sigma": sigma, "method": f"standard_{inp}"}, "rel_fro_out"))] * 1
                + [""] * (len(tcs) - 1)) + " |")
            for acc in ("fp32", inp):
                for m in ("tiled_per_step", "tiled_deferred"):
                    out.append(f"| {inp} acc={acc} {m[6:]} | " + " | ".join(
                        f(med({"sweep": "B", "sigma": sigma, "inp": inp, "acc": acc, "method": m, "Tc": t}))
                        for t in tcs) + " |")

# ---------------------------------------------------------------- T4: order
C = [r for r in rows if r["sweep"] == "C"]
if C:
    for N in sorted({r["N"] for r in C}):
        for sigma in sorted({r["sigma"] for r in C}):
            out.append(f"\n## T4 sweep C: key order, N={N} (T_c={N // 64}), sigma={sigma}\n")
            out.append("| inputs | acc | P~ | normalise | descending | random | ascending | asc/desc | rescales/row (asc, rand, desc) |")
            out.append("|---|---|---|---|---|---|---|---|---|")
            for inp in ("fp16", "bf16"):
                for acc in ("fp32", inp):
                    for pc in (True, False):
                        for m in ("tiled_per_step", "tiled_deferred"):
                            sel = {"sweep": "C", "N": N, "sigma": sigma, "inp": inp, "acc": acc, "p_cast": pc, "method": m}
                            v = {o: med({**sel, "order": o}) for o in ("descending", "random", "ascending")}
                            if v["ascending"] is None:
                                continue
                            rs = [med({**sel, "order": o}, "n_rescale_per_row") for o in ("ascending", "random", "descending")]
                            out.append(f"| {inp} | {acc} | {'rounded' if pc else 'fp32'} | {m[6:]} | {f(v['descending'])} | "
                                       f"{f(v['random'])} | {f(v['ascending'])} | {v['ascending'][0] / v['descending'][0]:.2f} | "
                                       + ", ".join(f"{x[0]:.1f}" for x in rs) + " |")

# ---------------------------------------------------------------- T5: overflow
Dd = [r for r in rows if r["sweep"] == "D"]
if Dd:
    out.append("\n## T5 sweep D: accumulator overflow (near-uniform attention, V ~ N(mu, 1), B_c=64, seed 0)\n")
    out.append("| N | mu | config | per_step | deferred |")
    out.append("|---|---|---|---|---|")
    for N in sorted({r["N"] for r in Dd}):
        for mu in sorted({r["v_mean"] for r in Dd}):
            for inp, acc in (("fp16", "fp16"), ("fp16", "fp32"), ("bf16", "bf16")):
                cell = []
                for m in ("tiled_per_step", "tiled_deferred"):
                    r = [x for x in Dd if x["N"] == N and x["v_mean"] == mu and x["inp"] == inp and x["acc"] == acc and x["method"] == m]
                    if not r:
                        cell.append("–")
                        continue
                    r = r[0]
                    cell.append(f"{r['rel_fro']:.2e}" if r["finite"] else "**inf/NaN**")
                out.append(f"| {N} | {mu} | {inp}/acc={acc} | {cell[0]} | {cell[1]} |")

# ---------------------------------------------------------------- T6: mechanism
E = [r for r in rows if r["sweep"] == "E"]
if E:
    bcs = sorted({r["Bc"] for r in E})
    out.append(f"\n## T6 sweep E: random-order error / ascending-order error, acc=fp32, P~ rounded, N={E[0]['N']}\n")
    out.append("(<1: random order more accurate.)\n")
    out.append("| inputs | sigma | " + " | ".join(f"B_c={b}" for b in bcs) + " |")
    out.append("|---|---|" + "---|" * len(bcs))
    for inp in ("fp16", "bf16"):
        for s in sorted({r["sigma"] for r in E}):
            cells = []
            for b in bcs:
                ra = med({"sweep": "E", "inp": inp, "sigma": s, "Bc": b, "order": "random"})
                aa = med({"sweep": "E", "inp": inp, "sigma": s, "Bc": b, "order": "ascending"})
                cells.append(f"{ra[0] / aa[0]:.2f}")
            out.append(f"| {inp} | {s} | " + " | ".join(cells) + " |")

# ---------------------------------------------------------------- T7: lse
out.append("\n## T7 max abs error of logsumexp L (needed by the backward pass), sweep A, B_c=64\n")
out.append("| sigma | inputs | acc | " + " | ".join(f"N={n}" for n in pick) + " |")
out.append("|---|---|---|" + "---|" * len(pick))
for sigma in sorted({r["sigma"] for r in A}):
    for inp in ("fp16", "bf16"):
        for acc in ("fp32", inp):
            out.append(f"| {sigma} | {inp} | {acc} | " + " | ".join(
                f(med({"sweep": "A", "sigma": sigma, "inp": inp, "acc": acc, "N": n, "method": "tiled_deferred"},
                      "lse_max_abs")) for n in pick) + " |")

path = ROOT / "results" / (name.replace("precision", "tables") + ".md")
path.write_text("\n".join(out) + "\n")
print("\n".join(out))
print(f"\nwrote {path.relative_to(ROOT)}")

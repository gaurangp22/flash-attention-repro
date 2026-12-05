"""Experiment 6 - do the precision findings (exp4) hold on *real* attention?

Exp4 used synthetic Gaussian Q, K, V. Here Q, K, V are captured from every
attention head (12 layers x 12 heads) of pretrained GPT-2 small (HF
"openai-community/gpt2") run in fp32 on 5 text windows of 1024 tokens:
documentation prose (2), Python source code (2), and technical English with
LaTeX (1, this project's README). Captures are checked against GPT-2's own
attention output before use.

Predictions, written before this script was first run (2026-12-05):
  R1 (E1)  With fp32 statistics, tiled attention rounded to fp16/bf16 is no less
           accurate than standard attention in the same type, for >= 95% of heads.
  R2 (E2)  With fp16/bf16 statistics, error is larger at B_c=16 (T_c=64) than at
           B_c=64 (T_c=16) for most heads.
  R3 (E5)  GPT-2 heads put large weight on the first token (an "attention sink").
           In natural order that key is tile 0's maximum, so its P~ is exact; the
           natural order should then be at least as accurate as ascending order
           before rounding, for most heads.
  R4 (E5 caveat) After rounding O to fp16/bf16, the error difference between any
           two key orders is below 15% for at least 90% of heads.

Parts:
  0  capture + sanity check against GPT-2's own attention output;
  1  statistics of real attention per head (logit spread, peakedness, sink weight);
  2  full causal attention (N=1024): baselines and tiled variants, error per head;
  3  key order on a sub-problem every selected query can see completely: the last
     R=128 query rows attend to the first P=896 keys (a non-causal slice of real
     attention), in natural / random / ascending / descending order.

Run: python experiments/exp6_gpt2_activations.py
"""

from common import FIGS, ROOT, configure, save  # noqa: E402

import math
import sysconfig
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from flashrepro import Precision, flash_attn_fwd, reference_attention_fp64  # noqa: E402
from flashrepro.triton_fa import triton_flash_attn  # noqa: E402

configure()
DEV = "cuda"
F16, B16, F32 = torch.float16, torch.bfloat16, torch.float32
NAME = {F16: "fp16", B16: "bf16", F32: "fp32"}
N_CTX, D = 1024, 64
R_ROWS, P_KEYS = 128, 896


# ----------------------------------------------------------------------------- inputs

def text_windows(tok):
    """5 windows of exactly N_CTX tokens from text available on any Python install + this repo."""
    from pydoc_data.topics import topics
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    docs = "\n\n".join(topics[k] for k in sorted(topics))
    code = (stdlib / "argparse.py").read_text(encoding="utf-8") + (stdlib / "inspect.py").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8") + "\n\n" + (ROOT / "docs" / "MATH.md").read_text(encoding="utf-8")
    out = []
    for name, text, start_frac in (("docs_a", docs, 0.10), ("docs_b", docs, 0.60), ("code_a", code, 0.05),
                                   ("code_b", code, 0.55), ("tech_en", readme, 0.0)):
        ids = tok(text, return_tensors="pt").input_ids[0]
        s = int(start_frac * max(0, len(ids) - N_CTX))
        assert len(ids) >= s + N_CTX, (name, len(ids))
        out.append((name, ids[s:s + N_CTX]))
    return out


def capture(model, ids):
    """Q, K, V per layer, each (12, N, 64) fp32, plus GPT-2's own merged attention output per layer."""
    qkv, merged, hooks = {}, {}, []
    for li, blk in enumerate(model.transformer.h):
        hooks.append(blk.attn.c_attn.register_forward_hook(
            lambda m, i, o, li=li: qkv.__setitem__(li, o.detach())))
        hooks.append(blk.attn.c_proj.register_forward_pre_hook(
            lambda m, i, li=li: merged.__setitem__(li, i[0].detach())))
    with torch.no_grad():
        model(ids[None].to(DEV))
    for h in hooks:
        h.remove()
    layers = []
    for li in range(len(model.transformer.h)):
        q, k, v = qkv[li][0].split(768, dim=-1)                          # (N, 768) each
        q, k, v = (t.reshape(N_CTX, 12, D).transpose(0, 1).contiguous() for t in (q, k, v))
        layers.append((q, k, v, merged[li][0].reshape(N_CTX, 12, D).transpose(0, 1)))
    return layers


# ----------------------------------------------------------------------------- helpers

def rel_per_head(o, ref):
    """Relative Frobenius error per head; o, ref: (H, ..., d)."""
    diff = (o.double() - ref).flatten(1).norm(dim=1)
    return (diff / ref.flatten(1).norm(dim=1)).cpu().numpy()


def standard(q, k, v, dtype, causal):
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    s = (q @ k.transpose(-1, -2)) * D ** -0.5
    if causal:
        n = q.shape[-2]
        s = s.masked_fill(torch.ones(n, n, device=DEV, dtype=torch.bool).triu(1), float("-inf"))
    return torch.softmax(s, -1) @ v


def head_stats(q, k, v):
    """Per-head statistics of the real causal attention pattern (rows >= 64 to skip tiny prefixes)."""
    s = (q.double() @ k.double().transpose(-1, -2)) * D ** -0.5
    mask = torch.ones(N_CTX, N_CTX, device=DEV, dtype=torch.bool).triu(1)
    s = s.masked_fill(mask, float("-inf"))
    p = torch.softmax(s, -1)[:, 64:]
    sv = s[:, 64:]
    vis = torch.isfinite(sv)
    mean = (sv.where(vis, 0).sum(-1) / vis.sum(-1))
    var = ((sv - mean[..., None]).where(vis, 0) ** 2).sum(-1) / vis.sum(-1)
    ent = -(p * torch.log(p.clamp_min(1e-300))).sum(-1)
    return {"logit_std": var.sqrt().mean(-1).cpu().numpy(),             # comparable to exp4's sigma
            "max_prob": p.max(-1).values.mean(-1).cpu().numpy(),
            "entropy_nats": ent.mean(-1).cpu().numpy(),
            "sink_weight": p[..., 0].mean(-1).cpu().numpy(),             # weight on the first token
            "v_absmax": v.abs().amax((-1, -2)).cpu().numpy()}


# ----------------------------------------------------------------------------- parts

def part2_causal(q, k, v):
    """Full causal attention, natural order. Returns {method: per-head errors}."""
    res = {}
    for inp in (F16, B16):
        qi, ki, vi = q.to(inp), k.to(inp), v.to(inp)
        ref = reference_attention_fp64(qi, ki, vi, causal=True)
        n = NAME[inp]
        res[f"standard_{n}"] = rel_per_head(standard(qi, ki, vi, inp, True).to(inp), ref)
        res[f"standard_fp32_out{n}"] = rel_per_head(standard(qi, ki, vi, F32, True).to(inp), ref)
        res[f"sdpa_{n}"] = rel_per_head(F.scaled_dot_product_attention(qi, ki, vi, is_causal=True), ref)
        res[f"triton_{n}"] = rel_per_head(triton_flash_attn(qi[None], ki[None], vi[None], causal=True)[0], ref)
        for bc in (16, 64):
            o = flash_attn_fwd(qi, ki, vi, block_c=bc, causal=True, prec=Precision(inp, F32), normalize="deferred")
            res[f"tiled_acc32_bc{bc}_{n}_pre"] = rel_per_head(o, ref)
            res[f"tiled_acc32_bc{bc}_{n}_out"] = rel_per_head(o.to(inp), ref)
            o = flash_attn_fwd(qi, ki, vi, block_c=bc, causal=True, prec=Precision(inp, inp), normalize="deferred")
            res[f"tiled_acc{n}_bc{bc}_{n}"] = rel_per_head(o, ref)
    return res


def part3_orders(q, k, v, seed):
    """Last R rows attend to the first P keys (all visible to them), in four key orders."""
    res = {}
    qs, ks, vs = q[:, -R_ROWS:], k[:, :P_KEYS], v[:, :P_KEYS]
    for inp in (F16, B16):
        qi, ki, vi = qs.to(inp), ks.to(inp), vs.to(inp)
        ref = reference_attention_fp64(qi, ki, vi)                          # (H, R, d), order-invariant
        scores = qi.float() @ ki.float().transpose(-1, -2)                   # (H, R, P): only to choose orders
        g = torch.Generator(device=DEV).manual_seed(seed)
        nat = torch.arange(P_KEYS, device=DEV).expand_as(scores)
        orders = {"natural": nat, "ascending": scores.argsort(-1), "descending": scores.argsort(-1, descending=True),
                  "random": torch.argsort(torch.rand(scores.shape, generator=g, device=DEV), -1)}
        n = NAME[inp]
        for oname, perm in orders.items():
            idx = perm[..., None].expand(-1, -1, -1, D)
            kp = torch.gather(ki[:, None].expand(-1, R_ROWS, -1, -1), 2, idx)   # (H, R, P, d)
            vp = torch.gather(vi[:, None].expand(-1, R_ROWS, -1, -1), 2, idx)
            for bc in (16, 64):
                o = flash_attn_fwd(qi[:, :, None], kp, vp, block_c=bc, prec=Precision(inp, F32),
                                   normalize="deferred")[:, :, 0]
                res[f"{oname}_acc32_bc{bc}_{n}_pre"] = rel_per_head(o, ref)
                res[f"{oname}_acc32_bc{bc}_{n}_out"] = rel_per_head(o.to(inp), ref)
                o = flash_attn_fwd(qi[:, :, None], kp, vp, block_c=bc, prec=Precision(inp, inp),
                                   normalize="deferred")[:, :, 0]
                res[f"{oname}_acc{n}_bc{bc}_{n}"] = rel_per_head(o, ref)
            del kp, vp
    return res


# ----------------------------------------------------------------------------- main

def main():
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").to(DEV).eval()
    records, sanity = [], []
    for wi, (wname, ids) in enumerate(text_windows(tok)):
        layers = capture(model, ids)
        for li, (q, k, v, merged) in enumerate(layers):
            mine = reference_attention_fp64(q, k, v, causal=True)
            sanity.append(float((mine - merged.double()).norm() / merged.double().norm()))
            st = head_stats(q, k, v)
            p2 = part2_causal(q, k, v)
            p3 = part3_orders(q, k, v, seed=1000 * wi + li)
            for h in range(12):
                rec = {"window": wname, "layer": li, "head": h}
                rec.update({key: float(val[h]) for key, val in st.items()})
                rec.update({key: float(val[h]) for key, val in p2.items()})
                rec.update({"ord_" + key: float(val[h]) for key, val in p3.items()})
                records.append(rec)
        print(f"{wname} done ({time.strftime('%H:%M:%S')}), capture check max rel err {max(sanity):.1e}", flush=True)
        torch.cuda.empty_cache()
    summary = analyse(records, sanity)
    save("exp6_gpt2_activations", {"model": "openai-community/gpt2", "n_ctx": N_CTX,
                                   "summary": summary, "records": records})
    plot(records)


def analyse(recs, sanity):
    a = lambda key: np.array([r[key] for r in recs])
    out = {"heads": len(recs), "capture_check_max_rel_err": max(sanity)}
    for stat in ("logit_std", "max_prob", "entropy_nats", "sink_weight", "v_absmax"):
        x = a(stat)
        out[stat] = {"p10": float(np.percentile(x, 10)), "median": float(np.median(x)),
                     "p90": float(np.percentile(x, 90)), "max": float(x.max())}
    for n in ("fp16", "bf16"):
        std = a(f"standard_{n}")
        t32 = a(f"tiled_acc32_bc64_{n}_out")
        out[f"R1_{n}"] = {"frac_tiled32_le_standard": float(np.mean(t32 <= std)),
                          "median_ratio_standard_over_tiled32": float(np.median(std / t32)),
                          "median": {m: float(np.median(a(m))) for m in
                                     (f"standard_{n}", f"standard_fp32_out{n}", f"sdpa_{n}", f"triton_{n}",
                                      f"tiled_acc32_bc64_{n}_out", f"tiled_acc32_bc64_{n}_pre",
                                      f"tiled_acc32_bc16_{n}_pre", f"tiled_acc{n}_bc64_{n}", f"tiled_acc{n}_bc16_{n}")},
                          "max": {m: float(a(m).max()) for m in (f"standard_{n}", f"tiled_acc32_bc64_{n}_out",
                                                                  f"triton_{n}", f"tiled_acc{n}_bc16_{n}")}}
        lo16, lo64 = a(f"tiled_acc{n}_bc16_{n}"), a(f"tiled_acc{n}_bc64_{n}")
        out[f"R2_{n}"] = {"frac_bc16_worse": float(np.mean(lo16 > lo64)), "median_ratio": float(np.median(lo16 / lo64))}
        for bc in (16, 64):
            pre = {o: a(f"ord_{o}_acc32_bc{bc}_{n}_pre") for o in ("natural", "random", "ascending", "descending")}
            post = {o: a(f"ord_{o}_acc32_bc{bc}_{n}_out") for o in pre}
            low = {o: a(f"ord_{o}_acc{n}_bc{bc}_{n}") for o in pre}
            spread_post = np.max(np.stack(list(post.values())), 0) / np.min(np.stack(list(post.values())), 0)
            out[f"orders_bc{bc}_{n}"] = {
                "R3_frac_natural_le_ascending_pre": float(np.mean(pre["natural"] <= pre["ascending"])),
                "median_ratio_pre_vs_ascending": {o: float(np.median(pre[o] / pre["ascending"])) for o in pre},
                "median_ratio_post_vs_ascending": {o: float(np.median(post[o] / post["ascending"])) for o in post},
                "R4_frac_post_spread_below_15pct": float(np.mean(spread_post < 1.15)),
                "post_spread_p90": float(np.percentile(spread_post, 90)),
                "lowprec_acc_median_ratio_vs_descending": {o: float(np.median(low[o] / low["descending"])) for o in low},
            }
    return out


def plot(recs):
    a = lambda key: np.array([r[key] for r in recs])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].hist(a("logit_std"), bins=40, color="C0")
    for s in (0.5, 1, 3, 10):
        ax[0].axvline(s, color="k", ls=":", lw=1)
    ax[0].set_xlabel("mean per-row std of scaled logits (exp4's sigma)")
    ax[0].set_ylabel("heads")
    ax[0].set_title("GPT-2 heads vs synthetic sigma values (dotted)", fontsize=10)
    std, t32 = a("standard_fp16"), a("tiled_acc32_bc64_fp16_out")
    ax[1].loglog(std, t32, ".", ms=3, alpha=0.6, label="tiled, fp32 stats, O rounded to fp16")
    ax[1].loglog(std, a("triton_fp16"), ".", ms=3, alpha=0.6, label="Triton kernel")
    lim = [min(std.min(), t32.min()) * 0.8, std.max() * 1.2]
    ax[1].plot(lim, lim, "k--", lw=1)
    ax[1].set_xlabel("standard fp16 attention, rel. error")
    ax[1].set_ylabel("rel. error")
    ax[1].legend(fontsize=7)
    ax[1].set_title("Per head (below the diagonal = more accurate than standard)", fontsize=10)
    sink = a("sink_weight")
    ratio = a("ord_natural_acc32_bc16_fp16_pre") / a("ord_ascending_acc32_bc16_fp16_pre")
    ratio_o = a("ord_natural_acc32_bc16_fp16_out") / a("ord_ascending_acc32_bc16_fp16_out")
    ax[2].semilogy(sink, ratio, ".", ms=3, alpha=0.6, label="before rounding O")
    ax[2].semilogy(sink, ratio_o, ".", ms=3, alpha=0.6, label="after rounding O to fp16")
    ax[2].axhline(1, color="k", lw=1)
    ax[2].set_xlabel("attention weight on the first token (sink)")
    ax[2].set_ylabel("error natural / error ascending")
    ax[2].legend(fontsize=7)
    ax[2].set_title("Key order on real heads (fp16, fp32 stats, B_c=16)", fontsize=10)
    for x in ax:
        x.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIGS / "exp6_gpt2.png", dpi=150)


if __name__ == "__main__":
    main()

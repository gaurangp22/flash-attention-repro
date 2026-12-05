"""Experiment 1 - exactness of the reproduced algorithm (paper Theorem 1).

In float64 the tiled forward and the recomputation backward must agree with
standard attention / autograd to within float64 rounding (~1e-15 relative),
for every block size, with and without causal masking. This separates
"the algorithm is mathematically exact" from any precision effect studied later.
Also checks the Triton kernel (fp16/bf16) against the fp64 ground truth.

Run: python experiments/exp1_exactness.py
"""

from common import configure, save  # noqa: E402

import torch

from flashrepro import FlashAttnFunction, flash_attn_fwd, reference_attention_fp64, standard_attention
from flashrepro.tiled import FP64
from flashrepro.triton_fa import HAVE_TRITON, triton_flash_attn

configure()
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    fwd, bwd, tri = [], [], []
    for (n, d) in [(128, 32), (1000, 64), (2048, 64), (4096, 128)]:
        g = torch.Generator(device=DEV).manual_seed(n)
        q, k, v, do = (torch.randn(2, n, d, generator=g, device=DEV, dtype=torch.float64) for _ in range(4))
        for causal in (False, True):
            ref = reference_attention_fp64(q, k, v, causal=causal)
            for bc in (1, 16, 64, 256, n):
                if bc == 1 and n > 1000:
                    continue
                for norm in ("per_step", "deferred"):
                    o = flash_attn_fwd(q, k, v, block_c=bc, causal=causal, prec=FP64, normalize=norm)
                    fwd.append({"N": n, "d": d, "Bc": bc, "causal": causal, "normalize": norm,
                                "max_abs_err": float((o - ref).abs().max()),
                                "rel_err": float((o - ref).norm() / ref.norm())})
            if n <= 2048:
                for bc in (16, 128):
                    a = [t.clone().requires_grad_() for t in (q, k, v)]
                    b = [t.clone().requires_grad_() for t in (q, k, v)]
                    standard_attention(*a, causal=causal).backward(do)
                    FlashAttnFunction.apply(*b, bc, causal).backward(do)
                    bwd.append({"N": n, "d": d, "Bc": bc, "causal": causal,
                                **{f"max_abs_err_d{nm}": float((x.grad - y.grad).abs().max())
                                   for nm, x, y in zip("QKV", a, b)},
                                **{f"rel_err_d{nm}": float((x.grad - y.grad).norm() / x.grad.norm())
                                   for nm, x, y in zip("QKV", a, b)}})
            if HAVE_TRITON and DEV == "cuda" and d <= 128:
                for dt in (torch.float16, torch.bfloat16):
                    qi, ki, vi = (t.to(dt)[None] for t in (q, k, v))
                    r = reference_attention_fp64(qi, ki, vi, causal=causal)
                    o = triton_flash_attn(qi, ki, vi, causal=causal)
                    s = standard_attention(qi, ki, vi, causal=causal)
                    tri.append({"N": n, "d": d, "dtype": str(dt), "causal": causal,
                                "triton_rel_err": float((o.double() - r).norm() / r.norm()),
                                "standard_same_dtype_rel_err": float((s.double() - r).norm() / r.norm())})
        print(f"N={n} d={d} done", flush=True)
    summary = {
        "fwd_max_abs_err_worst": max(r["max_abs_err"] for r in fwd),
        "bwd_max_abs_err_worst": max(max(r[f"max_abs_err_d{c}"] for c in "QKV") for r in bwd),
        "bwd_rel_err_worst": max(max(r[f"rel_err_d{c}"] for c in "QKV") for r in bwd),
    }
    print(summary)
    for r in tri:
        print(r)
    save("exp1_exactness", {"summary": summary, "forward": fwd, "backward": bwd, "triton": tri})


if __name__ == "__main__":
    main()

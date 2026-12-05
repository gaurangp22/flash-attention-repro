"""Tiled attention with online softmax: FlashAttention Algorithm 1 and its backward pass.

This module reproduces the *mathematical algorithm* of FlashAttention, not its
CUDA kernel. Tiles are processed with ordinary PyTorch operations; what is
reproduced is (i) the block decomposition, (ii) the online-softmax statistics
(m, l) that make the decomposition exact, (iii) the O(N) extra memory and
(iv) the recomputation-based backward pass.

Floating-point model
--------------------
The paper's pseudo-code does not fix data types. To study numerics we make
them explicit through `Precision`:

* ``inp``  - storage type of Q, K, V (and of the probability tile P~ before the
             P~V product when ``p_cast`` is True, as tensor-core kernels do).
* ``acc``  - type of the running statistics m, l and of the running output O
             between tiles (the "accumulator").

Tile matrix products are emulated as "low-precision inputs, fp32 multiply-
accumulate, fp32 result" by upcasting to fp32 and calling an fp32 GEMM with
TF32 disabled. A product of two fp16 (11-bit significand) or bf16 (8-bit)
numbers is exact in fp32 (24-bit), so the only rounding is in the fp32
summation; this matches a tensor-core MMA with fp32 accumulation up to
summation order. If either type is float64 everything runs in float64.

Every elementwise operation on a tensor of dtype ``acc`` rounds its result to
``acc`` (PyTorch computes in fp32 internally and rounds on store), which is the
rounding model of "an accumulator register/array of that type".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

Normalize = Literal["per_step", "deferred"]


@dataclass(frozen=True)
class Precision:
    inp: torch.dtype = torch.float32
    acc: torch.dtype = torch.float32
    p_cast: bool = True

    @property
    def compute(self) -> torch.dtype:
        return torch.float64 if torch.float64 in (self.inp, self.acc) else torch.float32

    def label(self) -> str:
        n = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32", torch.float64: "fp64"}
        return f"in={n[self.inp]},acc={n[self.acc]}" + ("" if self.p_cast else ",P=fp32")


FP64 = Precision(torch.float64, torch.float64, p_cast=False)


def _exp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """exp(a - b) with the convention exp(-inf - (-inf)) = 0 (empty rows)."""
    out = torch.exp(a - b)
    return torch.where(torch.isneginf(a), torch.zeros_like(out), out)


def _mma(a: torch.Tensor, b: torch.Tensor, cd: torch.dtype) -> torch.Tensor:
    """Matrix product with inputs rounded to their storage type and `cd` accumulation."""
    return a.to(cd) @ b.to(cd)


def _tile_update(m, l, o, s, vj, prec: Precision, normalize: Normalize):
    """One online-softmax step for a tile of scores `s` (rows x Bc) and values `vj`.

    Implements lines 9-13 of Algorithm 1:
        m~ = rowmax(S);  P~ = exp(S - m~);  l~ = rowsum(P~)
        m_new = max(m, m~);  l_new = e^{m-m_new} l + e^{m~-m_new} l~
        O <- diag(l_new)^{-1} ( diag(l) e^{m-m_new} O + e^{m~-m_new} P~ V )   [per_step]
    With normalize="deferred" the division by l is postponed to the very end
    (the FlashAttention-2 formulation): O <- e^{m-m_new} O + e^{m~-m_new} P~ V.
    Returns updated (m, l, o) and the number of rows whose running max changed.
    """
    cd, acc = prec.compute, prec.acc
    mt = s.amax(-1)                                           # (rows,)
    mt_safe = torch.where(torch.isneginf(mt), torch.zeros_like(mt), mt)
    p = torch.exp(s - mt_safe[..., None])                     # masked entries -> exp(-inf)=0
    lt = p.sum(-1)
    if prec.p_cast:
        p = p.to(prec.inp)
    pv = _mma(p, vj, cd)                                      # P~ V, (rows, d)

    mt_a = mt.to(acc)
    m_new = torch.maximum(m, mt_a)
    alpha = _exp_diff(m, m_new)                               # rescales the old state
    beta = _exp_diff(mt_a, m_new)                             # rescales the new tile
    l_new = alpha * l + beta * lt.to(acc)
    if normalize == "per_step":
        o = ((l * alpha)[..., None] * o + beta[..., None] * pv.to(acc)) / l_new[..., None]
    elif normalize == "deferred":
        o = alpha[..., None] * o + beta[..., None] * pv.to(acc)
    else:
        raise ValueError(normalize)
    # rows with a genuine (finite) previous max that was overtaken -> a rescale with alpha < 1
    n_rescale = int(((m_new > m) & torch.isfinite(m)).sum())
    return m_new, l_new, o, n_rescale


def flash_attn_fwd(q, k, v, *, block_c: int = 64, scale: float | None = None, causal: bool = False,
                   prec: Precision = Precision(), normalize: Normalize = "per_step",
                   return_stats: bool = False):
    """Tiled online-softmax attention forward, vectorised over query rows.

    q, k, v : (..., N, d). Loops over key/value blocks of size `block_c`
    (T_c = ceil(N / block_c) iterations). All query rows are processed together:
    because every output row is computed by the *same sequence* of floating-
    point operations as in the doubly-blocked Algorithm 1 (rows never interact),
    the row-block size B_r does not change the numerics; the literal doubly
    nested version `flash_attn_alg1_literal` is tested to agree with this one.

    Returns O in dtype ``prec.acc`` (not yet rounded to the output storage
    type), and optionally a dict with logsumexp L = m + log l (for backward)
    and the count of rescaling events.
    """
    d = q.shape[-1]
    scale = d ** -0.5 if scale is None else scale
    acc, cd = prec.acc, prec.compute
    q, k, v = q.to(prec.inp), k.to(prec.inp), v.to(prec.inp)
    n_q, n_k = q.shape[-2], k.shape[-2]
    batch = q.shape[:-2]

    m = torch.full((*batch, n_q), float("-inf"), dtype=acc, device=q.device)
    l = torch.zeros((*batch, n_q), dtype=acc, device=q.device)
    o = torch.zeros((*batch, n_q, v.shape[-1]), dtype=acc, device=q.device)
    rows = torch.arange(n_q, device=q.device)[:, None]
    n_rescale = 0

    for j0 in range(0, n_k, block_c):
        j1 = min(j0 + block_c, n_k)
        s = _mma(q, k[..., j0:j1, :].transpose(-1, -2), cd) * scale      # S_ij, (..., N, Bc)
        if causal:
            cols = torch.arange(j0, j1, device=q.device)[None, :]
            s = s.masked_fill(cols > rows, float("-inf"))
        m, l, o, r = _tile_update(m, l, o, s, v[..., j0:j1, :], prec, normalize)
        n_rescale += r

    if normalize == "deferred":
        o = o / l[..., None]
    if not return_stats:
        return o
    ldt = torch.float64 if cd == torch.float64 else torch.float32
    lse = m.to(ldt) + torch.log(l.to(ldt))
    return o, {"lse": lse, "m": m, "l": l, "n_rescale": n_rescale}


def flash_attn_alg1_literal(q, k, v, *, block_r: int, block_c: int, scale: float | None = None,
                            causal: bool = False, prec: Precision = Precision(),
                            normalize: Normalize = "per_step"):
    """Algorithm 1 written exactly as in the paper: outer loop over K/V blocks j,
    inner loop over Q blocks i, with O, l, m kept in (simulated) HBM arrays and
    read/written per tile. Slow; used to validate `flash_attn_fwd`.
    q, k, v: (N, d) (single head).
    """
    d = q.shape[-1]
    scale = d ** -0.5 if scale is None else scale
    acc, cd = prec.acc, prec.compute
    q, k, v = q.to(prec.inp), k.to(prec.inp), v.to(prec.inp)
    n_q, n_k = q.shape[0], k.shape[0]
    O = torch.zeros(n_q, v.shape[1], dtype=acc, device=q.device)       # line 2
    L = torch.zeros(n_q, dtype=acc, device=q.device)
    M = torch.full((n_q,), float("-inf"), dtype=acc, device=q.device)
    for j0 in range(0, n_k, block_c):                                   # line 5
        j1 = min(j0 + block_c, n_k)
        Kj, Vj = k[j0:j1], v[j0:j1]                                     # line 6: load to SRAM
        for i0 in range(0, n_q, block_r):                               # line 7
            i1 = min(i0 + block_r, n_q)
            Qi, Oi, li, mi = q[i0:i1], O[i0:i1], L[i0:i1], M[i0:i1]     # line 8
            s = _mma(Qi, Kj.T, cd) * scale                              # line 9
            if causal:
                ii = torch.arange(i0, i1, device=q.device)[:, None]
                jj = torch.arange(j0, j1, device=q.device)[None, :]
                s = s.masked_fill(jj > ii, float("-inf"))
            mi, li, Oi, _ = _tile_update(mi, li, Oi, s, Vj, prec, normalize)  # lines 10-12
            O[i0:i1], L[i0:i1], M[i0:i1] = Oi, li, mi                   # lines 12-13: write to HBM
    if normalize == "deferred":
        O = O / L[:, None]
    return O


def flash_attn_bwd(q, k, v, o, do, lse, *, block_c: int = 64, scale: float | None = None,
                   causal: bool = False, dtype: torch.dtype = torch.float32):
    """Recomputation-based backward pass (the idea of the paper's Algorithm 4).

    Only O (N x d) and the logsumexp vector L = m + log l (N) are kept from the
    forward pass. For every K/V block the score tile S_ij is *recomputed* and
    P_ij = exp(S_ij - L_i) is obtained exactly from L without renormalising.
    With D_i = rowsum(dO_i o O_i):
        dV_j  = sum_i P_ij^T dO_i
        dP_ij = dO_i V_j^T
        dS_ij = P_ij o (dP_ij - D_i)
        dQ_i += scale * dS_ij K_j
        dK_j  = scale * sum_i dS_ij^T Q_i
    Derivation in docs/MATH.md. Vectorised over query rows like the forward.
    """
    d = q.shape[-1]
    scale = d ** -0.5 if scale is None else scale
    q, k, v, o, do = (t.to(dtype) for t in (q, k, v, o, do))
    lse = lse.to(dtype)
    n_q, n_k = q.shape[-2], k.shape[-2]
    D = (do * o).sum(-1)                                                # (..., N)
    dq = torch.zeros_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    rows = torch.arange(n_q, device=q.device)[:, None]
    for j0 in range(0, n_k, block_c):
        j1 = min(j0 + block_c, n_k)
        kj, vj = k[..., j0:j1, :], v[..., j0:j1, :]
        s = (q @ kj.transpose(-1, -2)) * scale                          # recompute S_ij
        if causal:
            cols = torch.arange(j0, j1, device=q.device)[None, :]
            s = s.masked_fill(cols > rows, float("-inf"))
        p = torch.exp(s - lse[..., None])                               # exact P_ij from L
        dv[..., j0:j1, :] = p.transpose(-1, -2) @ do
        dp = do @ vj.transpose(-1, -2)
        ds = p * (dp - D[..., None])
        dq += (ds @ kj) * scale
        dk[..., j0:j1, :] = (ds.transpose(-1, -2) @ q) * scale
    return dq, dk, dv


class FlashAttnFunction(torch.autograd.Function):
    """autograd wrapper: tiled forward (saves only O and L) + recomputation backward."""

    @staticmethod
    def forward(ctx, q, k, v, block_c=64, causal=False):
        dt = q.dtype if q.dtype in (torch.float32, torch.float64) else torch.float32
        prec = Precision(dt, dt, p_cast=False)
        o, st = flash_attn_fwd(q, k, v, block_c=block_c, causal=causal, prec=prec, return_stats=True)
        ctx.save_for_backward(q, k, v, o, st["lse"])
        ctx.block_c, ctx.causal, ctx.dt = block_c, causal, dt
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = flash_attn_bwd(q, k, v, o, do, lse, block_c=ctx.block_c,
                                    causal=ctx.causal, dtype=ctx.dt)
        return dq, dk, dv, None, None

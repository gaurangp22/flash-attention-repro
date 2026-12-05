"""A fused FlashAttention forward kernel in Triton, written for this reproduction.

Purpose: to test, on the hardware actually available (a 4 GB laptop RTX 3050),
whether *fusing* the tiled algorithm into one kernel - so that S and P live only
in on-chip SRAM/registers - produces the memory and runtime behaviour the paper
attributes to IO-awareness. It is NOT the authors' CUDA kernel and makes no
claim to match its performance.

Design decisions (deviations from the paper's Algorithm 1 are deliberate):
* One program instance per (query block, batch*head). The loop over K/V blocks
  is innermost, so the running O, l, m stay in registers for the whole loop and
  are written to HBM once. Algorithm 1 as printed has the opposite loop order
  (outer K/V, inner Q) and re-reads/re-writes O, l, m for every tile; both
  orders have Theta(N^2 d^2 / M) IO (see flashrepro/iosim.py), and this order is
  the one later adopted by FlashAttention-2 (Dao, 2023) because it parallelises
  over query blocks without inter-block communication.
* Normalisation by l is deferred to the end (one division per row instead of
  one per tile), as in FlashAttention-2. The numerical consequence of this
  choice is studied separately in experiments/exp4_precision.py.
* Inputs fp16/bf16, tl.dot accumulates in fp32, running statistics in fp32,
  P is cast to the input type before the P V product (tensor-core input).
* Backward pass (added later): two kernels in the FlashAttention-2 arrangement.
  `_fa_bwd_dkdv_kernel` owns one K/V block and loops over query blocks;
  `_fa_bwd_dq_kernel` owns one Q block and loops over K/V blocks. Each recomputes
  P = exp(S - L) on chip from the stored log-sum-exp L, so neither S nor P is
  ever written to HBM. Splitting dQ into its own kernel recomputes S and dP once
  more (7 tile GEMMs instead of Algorithm 4's 5), but it avoids atomic adds and the
  read-modify-write of dQ that Algorithm 4 does for every tile.
  D = rowsum(dO * O) is computed once by a small preprocessing kernel, whereas
  Algorithm 4 (line 19) recomputes it inside the inner loop. The stored statistic
  is L = m + log(l) instead of Algorithm 4's separate (l, m); P = exp(S - L)
  equals diag(l)^-1 exp(S - m) exactly.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # pragma: no cover - triton is optional
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _fa_fwd_kernel(Q, K, V, O, L, sm_scale, N_Q, N_K,
                       stride_qz, stride_qn, stride_kz, stride_kn,
                       HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       CAUSAL: tl.constexpr):
        pid_m = tl.program_id(0)
        off_z = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        qbase = off_z * stride_qz
        kbase = off_z * stride_kz

        # Q_i is read from HBM once and stays on chip for the whole K/V loop
        q = tl.load(Q + qbase + offs_m[:, None] * stride_qn + offs_d[None, :],
                    mask=offs_m[:, None] < N_Q, other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        if CAUSAL:
            hi = tl.minimum((pid_m + 1) * BLOCK_M, N_K)        # skip tiles entirely above the diagonal
        else:
            hi = N_K
        for start_n in range(0, hi, BLOCK_N):
            cols = start_n + offs_n
            kt = tl.load(K + kbase + cols[None, :] * stride_kn + offs_d[:, None],
                         mask=cols[None, :] < N_K, other=0.0)              # K_j^T, (d, Bc)
            s = tl.dot(q, kt) * sm_scale                                   # S_ij, fp32, never leaves chip
            valid = cols[None, :] < N_K
            if CAUSAL:
                valid = valid & (offs_m[:, None] >= cols[None, :])
            s = tl.where(valid, s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, 1))                          # online softmax update
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + kbase + cols[:, None] * stride_kn + offs_d[None, :],
                        mask=cols[:, None] < N_K, other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        acc = acc / l_i[:, None]
        tl.store(O + qbase + offs_m[:, None] * stride_qn + offs_d[None, :], acc.to(O.dtype.element_ty),
                 mask=offs_m[:, None] < N_Q)
        tl.store(L + off_z * N_Q + offs_m, m_i + tl.log(l_i), mask=offs_m < N_Q)


    @triton.jit
    def _fa_bwd_preprocess(O, DO, Delta, N, HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr):
        """D_i = rowsum(dO_i * O_i) in fp32, without materialising fp32 copies of O or dO."""
        pid_m = tl.program_id(0)
        off_z = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        ptr = off_z * N * HEAD_DIM + offs_m[:, None] * HEAD_DIM + offs_d[None, :]
        msk = offs_m[:, None] < N
        o = tl.load(O + ptr, mask=msk, other=0.0).to(tl.float32)
        do = tl.load(DO + ptr, mask=msk, other=0.0).to(tl.float32)
        tl.store(Delta + off_z * N + offs_m, tl.sum(o * do, 1), mask=offs_m < N)

    @triton.jit
    def _fa_bwd_dkdv_kernel(Q, K, V, DO, L, D, DK, DV, sm_scale, N,
                            stride_z, stride_n,
                            HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                            CAUSAL: tl.constexpr):
        pid_n = tl.program_id(0)
        off_z = tl.program_id(1)
        base = off_z * stride_z
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m0 = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        kmask = offs_n[:, None] < N
        k = tl.load(K + base + offs_n[:, None] * stride_n + offs_d[None, :], mask=kmask, other=0.0)
        v = tl.load(V + base + offs_n[:, None] * stride_n + offs_d[None, :], mask=kmask, other=0.0)
        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        if CAUSAL:
            lo = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M      # query blocks before this are fully masked
        else:
            lo = 0
        for start_m in range(lo, N, BLOCK_M):
            offs_m = start_m + offs_m0
            qmask = offs_m[:, None] < N
            q = tl.load(Q + base + offs_m[:, None] * stride_n + offs_d[None, :], mask=qmask, other=0.0)
            do = tl.load(DO + base + offs_m[:, None] * stride_n + offs_d[None, :], mask=qmask, other=0.0)
            lse = tl.load(L + off_z * N + offs_m, mask=offs_m < N, other=0.0)
            Di = tl.load(D + off_z * N + offs_m, mask=offs_m < N, other=0.0)
            s = tl.dot(q, tl.trans(k)) * sm_scale                         # S_ij recomputed on chip
            p = tl.exp(s - lse[:, None])                                  # P_ij = exp(S_ij - L_i)
            valid = qmask & (offs_n[None, :] < N)
            if CAUSAL:
                valid = valid & (offs_m[:, None] >= offs_n[None, :])
            p = tl.where(valid, p, 0.0)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)                   # dV_j += P^T dO_i
            dp = tl.dot(do, tl.trans(v))                                  # dP_ij = dO_i V_j^T
            ds = p * (dp - Di[:, None])                                   # dS = P o (dP - D)
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)                     # dK_j += dS^T Q_i
        dk = dk * sm_scale
        tl.store(DK + base + offs_n[:, None] * stride_n + offs_d[None, :], dk.to(DK.dtype.element_ty), mask=kmask)
        tl.store(DV + base + offs_n[:, None] * stride_n + offs_d[None, :], dv.to(DV.dtype.element_ty), mask=kmask)

    @triton.jit
    def _fa_bwd_dq_kernel(Q, K, V, DO, L, D, DQ, sm_scale, N,
                          stride_z, stride_n,
                          HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                          CAUSAL: tl.constexpr):
        pid_m = tl.program_id(0)
        off_z = tl.program_id(1)
        base = off_z * stride_z
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n0 = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        qmask = offs_m[:, None] < N
        q = tl.load(Q + base + offs_m[:, None] * stride_n + offs_d[None, :], mask=qmask, other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * stride_n + offs_d[None, :], mask=qmask, other=0.0)
        lse = tl.load(L + off_z * N + offs_m, mask=offs_m < N, other=0.0)
        Di = tl.load(D + off_z * N + offs_m, mask=offs_m < N, other=0.0)
        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        if CAUSAL:
            hi = tl.minimum((pid_m + 1) * BLOCK_M, N)
        else:
            hi = N
        for start_n in range(0, hi, BLOCK_N):
            offs_n = start_n + offs_n0
            kmask = offs_n[:, None] < N
            k = tl.load(K + base + offs_n[:, None] * stride_n + offs_d[None, :], mask=kmask, other=0.0)
            v = tl.load(V + base + offs_n[:, None] * stride_n + offs_d[None, :], mask=kmask, other=0.0)
            s = tl.dot(q, tl.trans(k)) * sm_scale
            p = tl.exp(s - lse[:, None])
            valid = qmask & (offs_n[None, :] < N)
            if CAUSAL:
                valid = valid & (offs_m[:, None] >= offs_n[None, :])
            p = tl.where(valid, p, 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - Di[:, None])
            dq += tl.dot(ds.to(k.dtype), k)                               # dQ_i += dS K_j
        dq = dq * sm_scale
        tl.store(DQ + base + offs_m[:, None] * stride_n + offs_d[None, :], dq.to(DQ.dtype.element_ty), mask=qmask)


def triton_flash_attn_bwd(q, k, v, o, lse, do, causal: bool = False, block_m: int = 64, block_n: int = 64,
                          num_warps: int = 4, num_stages: int = 1):
    """Backward of triton_flash_attn. All of q, k, v, o, do: (B, H, N, d); lse: (B, H, N) fp32.

    Only O, L (and the inputs) are needed: P is recomputed tile by tile on chip.
    """
    B, H, N, d = q.shape
    assert k.shape[2] == N, "backward implemented for N_q == N_k"
    q, k, v, o, do = (t.contiguous() for t in (q, k, v, o, do))
    lse = lse.reshape(B * H, N).contiguous()
    delta = torch.empty((B * H, N), device=q.device, dtype=torch.float32)       # D_i = dO_i . O_i
    _fa_bwd_preprocess[(triton.cdiv(N, 128), B * H)](o, do, delta, N, HEAD_DIM=d, BLOCK_M=128)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    scale = 1.0 / math.sqrt(d)
    _fa_bwd_dkdv_kernel[(triton.cdiv(N, block_n), B * H)](
        q, k, v, do, lse, delta, dk, dv, scale, N, N * d, d,
        HEAD_DIM=d, BLOCK_M=block_m, BLOCK_N=block_n, CAUSAL=causal,
        num_warps=num_warps, num_stages=num_stages)
    _fa_bwd_dq_kernel[(triton.cdiv(N, block_m), B * H)](
        q, k, v, do, lse, delta, dq, scale, N, N * d, d,
        HEAD_DIM=d, BLOCK_M=block_m, BLOCK_N=block_n, CAUSAL=causal,
        num_warps=num_warps, num_stages=num_stages)
    return dq, dk, dv


class TritonFlashAttnFunction(torch.autograd.Function):
    """Fused forward + fused recomputation backward. Saves only q, k, v, O and L."""

    @staticmethod
    def forward(ctx, q, k, v, causal=False):
        o, lse = triton_flash_attn(q, k, v, causal=causal, return_lse=True)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.causal = causal
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = triton_flash_attn_bwd(q, k, v, o, lse, do, causal=ctx.causal)
        return dq, dk, dv, None


def triton_flash_attn_train(q, k, v, causal: bool = False):
    """Differentiable fused attention (forward and backward in Triton)."""
    return TritonFlashAttnFunction.apply(q, k, v, causal)


def triton_flash_attn(q, k, v, causal: bool = False, block_m: int = 64, block_n: int = 64,
                      num_warps: int = 4, num_stages: int = 2, return_lse: bool = False):
    """q: (B, H, Nq, d), k, v: (B, H, Nk, d); CUDA fp16/bf16; d a power of two >= 16."""
    if not HAVE_TRITON:
        raise RuntimeError("triton is not installed")
    B, H, Nq, d = q.shape
    Nk = k.shape[2]
    assert k.shape == v.shape and q.is_cuda
    if causal:
        assert Nq == Nk
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o = torch.empty_like(q)
    lse = torch.empty((B * H, Nq), device=q.device, dtype=torch.float32)
    grid = (triton.cdiv(Nq, block_m), B * H)
    _fa_fwd_kernel[grid](q, k, v, o, lse, 1.0 / math.sqrt(d), Nq, Nk,
                         Nq * d, d, Nk * d, d,
                         HEAD_DIM=d, BLOCK_M=block_m, BLOCK_N=block_n, CAUSAL=causal,
                         num_warps=num_warps, num_stages=num_stages)
    return (o, lse.view(B, H, Nq)) if return_lse else o

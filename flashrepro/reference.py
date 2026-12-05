"""Baselines: standard attention and a float64 ground truth.

Standard attention ("Algorithm 0" in the paper) materialises the N x N score
matrix S = QK^T and the probability matrix P = softmax(S) and therefore needs
Theta(N^2) memory. We implement it exactly the way it is usually written in
PyTorch, so that its rounding behaviour in fp16/bf16 is that of a real
practitioner's baseline.
"""

from __future__ import annotations

import torch


def _causal_mask(n_q: int, n_k: int, device) -> torch.Tensor:
    """Boolean mask, True where key index > query index (i.e. must be hidden)."""
    i = torch.arange(n_q, device=device)[:, None]
    j = torch.arange(n_k, device=device)[None, :]
    return j > i


def standard_attention(q, k, v, scale: float | None = None, causal: bool = False,
                       dtype: torch.dtype | None = None) -> torch.Tensor:
    """softmax(scale * Q K^T) V, materialising S and P in `dtype`.

    q, k, v : (..., N, d). All intermediate tensors are stored in `dtype`
    (default: q.dtype). Note: torch.softmax on fp16/bf16 inputs internally
    accumulates in fp32 and rounds the result to the input dtype.
    """
    dtype = dtype or q.dtype
    d = q.shape[-1]
    scale = d ** -0.5 if scale is None else scale
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    s = (q @ k.transpose(-1, -2)) * scale            # (..., N, N)  <- Theta(N^2) memory
    if causal:
        s = s.masked_fill(_causal_mask(q.shape[-2], k.shape[-2], q.device), float("-inf"))
    p = torch.softmax(s, dim=-1)                     # (..., N, N)
    return p @ v


@torch.no_grad()
def reference_attention_fp64(q, k, v, scale: float | None = None, causal: bool = False,
                             row_chunk: int = 1024) -> torch.Tensor:
    """Ground truth in float64, computed in row chunks to bound memory.

    Row chunking is exact: each output row depends only on its own score row,
    and within a row the softmax is computed in one shot (max-subtracted), so
    this is ordinary two-pass softmax in float64, not an online algorithm.
    """
    d = q.shape[-1]
    scale = d ** -0.5 if scale is None else scale
    q, k, v = q.double(), k.double(), v.double()
    n_q, n_k = q.shape[-2], k.shape[-2]
    out = torch.empty(*q.shape[:-1], v.shape[-1], dtype=torch.float64, device=q.device)
    for r0 in range(0, n_q, row_chunk):
        r1 = min(r0 + row_chunk, n_q)
        s = (q[..., r0:r1, :] @ k.transpose(-1, -2)) * scale
        if causal:
            i = torch.arange(r0, r1, device=q.device)[:, None]
            j = torch.arange(n_k, device=q.device)[None, :]
            s = s.masked_fill(j > i, float("-inf"))
        s = s - s.amax(-1, keepdim=True)
        p = torch.exp(s)
        p = p / p.sum(-1, keepdim=True)
        out[..., r0:r1, :] = p @ v
    return out

"""Correctness tests for the reproduction (run: python -m pytest -q).

All exactness tests run in float64 on CPU so that a mismatch can only come from
an algorithmic error, not from rounding.
"""

import math

import pytest
import torch

from flashrepro import (FlashAttnFunction, Precision, flash_attn_alg1_literal, flash_attn_bwd,
                        flash_attn_fwd, reference_attention_fp64, standard_attention)
from flashrepro import iosim
from flashrepro.tiled import FP64

torch.backends.cuda.matmul.allow_tf32 = False


def rand_qkv(n, d, seed=0, batch=(), nk=None, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    nk = nk or n
    q = torch.randn(*batch, n, d, generator=g, dtype=torch.float64) * scale
    k = torch.randn(*batch, nk, d, generator=g, dtype=torch.float64)
    v = torch.randn(*batch, nk, d, generator=g, dtype=torch.float64)
    return q, k, v


# ----------------------------------------------------------------- forward exactness (Theorem 1)

@pytest.mark.parametrize("n,d,bc", [(1, 8, 4), (7, 8, 3), (64, 16, 16), (100, 32, 7), (257, 64, 64)])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("normalize", ["per_step", "deferred"])
def test_forward_matches_reference_fp64(n, d, bc, causal, normalize):
    q, k, v = rand_qkv(n, d, seed=n + d, batch=(2,))
    ref = reference_attention_fp64(q, k, v, causal=causal)
    out = flash_attn_fwd(q, k, v, block_c=bc, causal=causal, prec=FP64, normalize=normalize)
    assert torch.allclose(out, ref, rtol=0, atol=1e-12), (out - ref).abs().max()


def test_forward_rectangular_and_large_logits():
    # N_q != N_k, and logits ~ +-500: a naive exp() would overflow; online softmax must not.
    q, k, v = rand_qkv(33, 16, seed=3, nk=91, scale=200.0)
    ref = reference_attention_fp64(q, k, v)
    out = flash_attn_fwd(q, k, v, block_c=10, prec=FP64)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, ref, atol=1e-12)


@pytest.mark.parametrize("br,bc", [(1, 1), (4, 16), (16, 4), (13, 29)])
@pytest.mark.parametrize("normalize", ["per_step", "deferred"])
def test_literal_algorithm1_equals_vectorised(br, bc, normalize):
    """The doubly-blocked Algorithm 1 and the row-vectorised version perform the same
    per-row floating-point operations, so they must agree in fp64 and in low precision."""
    q, k, v = rand_qkv(70, 16, seed=1)
    for prec in (FP64, Precision(torch.float16, torch.float16), Precision(torch.bfloat16, torch.float32)):
        a = flash_attn_alg1_literal(q, k, v, block_r=br, block_c=bc, prec=prec, normalize=normalize, causal=True)
        b = flash_attn_fwd(q, k, v, block_c=bc, prec=prec, normalize=normalize, causal=True)
        # Same per-row op sequence; the only permitted difference is the BLAS kernel
        # re-associating a length-d dot product for different tile shapes, which can
        # flip a final rounding: allow a few units in the last place of `acc`.
        ulp = torch.finfo(prec.acc).eps * a.double().abs().max()
        assert (a.double() - b.double()).abs().max() <= 4 * ulp


def test_single_block_equals_standard():
    q, k, v = rand_qkv(40, 8, seed=5)
    out = flash_attn_fwd(q, k, v, block_c=1000, prec=FP64)
    assert torch.allclose(out, standard_attention(q, k, v), atol=1e-13)


# ----------------------------------------------------------------- backward (recomputation)

@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("bc", [1, 5, 32, 1000])
def test_backward_matches_autograd(causal, bc):
    q, k, v = rand_qkv(45, 12, seed=7, batch=(3,))
    q1, k1, v1 = (t.clone().requires_grad_() for t in (q, k, v))
    q2, k2, v2 = (t.clone().requires_grad_() for t in (q, k, v))
    g = torch.randn(3, 45, 12, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    standard_attention(q1, k1, v1, causal=causal).backward(g)
    FlashAttnFunction.apply(q2, k2, v2, bc, causal).backward(g)
    for a, b in ((q1, q2), (k1, k2), (v1, v2)):
        assert torch.allclose(a.grad, b.grad, atol=1e-11, rtol=0), (a.grad - b.grad).abs().max()


def test_gradcheck():
    q, k, v = (t.requires_grad_() for t in rand_qkv(9, 4, seed=11))
    assert torch.autograd.gradcheck(lambda a, b, c: FlashAttnFunction.apply(a, b, c, 4, True), (q, k, v))


def test_saved_state_is_linear_in_n():
    """Forward saves O (N x d) and L (N): no N x N tensor is kept for backward."""
    q, k, v = rand_qkv(128, 16, seed=2)
    o, st = flash_attn_fwd(q, k, v, block_c=16, prec=FP64, return_stats=True)
    assert st["lse"].shape == (128,)
    # L really is the row logsumexp of the scaled scores
    lse_ref = torch.logsumexp((q @ k.T) / 4.0, -1)
    assert torch.allclose(st["lse"], lse_ref, atol=1e-12)


# ----------------------------------------------------------------- IO model (Theorem 2)

@pytest.mark.parametrize("n,d,M", [(64, 8, 128), (96, 16, 256), (128, 16, 1024), (256, 32, 2048)])
def test_io_counts_match_closed_form_and_outputs_correct(n, d, M):
    q, k, v = rand_qkv(n, d, seed=n)
    do = torch.randn(n, d, dtype=torch.float64)
    ref = reference_attention_fp64(q, k, v)

    o_s, h_s = iosim.standard_forward_io(q, k, v)
    o_f, lse, h_f, sram = iosim.flash_forward_io(q, k, v, M)
    assert torch.allclose(o_s, ref, atol=1e-12) and torch.allclose(o_f, ref, atol=1e-12)
    assert h_s.total == iosim.standard_forward_formula(n, d)
    assert h_f.total == iosim.flash_forward_formula(n, d, M)
    o_q, lse_q, h_q, _ = iosim.flash_forward_qouter_io(q, k, v, M)
    assert torch.allclose(o_q, ref, atol=1e-12) and torch.allclose(lse_q, lse, atol=1e-12)
    assert h_q.total == iosim.flash_forward_qouter_formula(n, d, M)

    (dq_s, dk_s, dv_s), hb_s = iosim.standard_backward_io(q, k, v, do)
    (dq_f, dk_f, dv_f), hb_f, _ = iosim.flash_backward_io(q, k, v, o_f, do, lse, M)
    for a, b in ((dq_s, dq_f), (dk_s, dk_f), (dv_s, dv_f)):
        assert torch.allclose(a, b, atol=1e-11)
    assert hb_s.total == iosim.standard_backward_formula(n, d)
    assert hb_f.total == iosim.flash_backward_formula(n, d, M)
    # working set is Theta(M): within a small constant of M
    assert sram.peak <= 1.5 * M + 4 * d

"""GPU tests for the fused Triton kernels (skipped without CUDA + Triton).

Accuracy target: the fused kernel must be at least as accurate as standard
attention computed in the same input precision, measured against float64.
"""

import pytest
import torch

from flashrepro import reference_attention_fp64
from flashrepro.triton_fa import HAVE_TRITON

pytestmark = pytest.mark.skipif(not (HAVE_TRITON and torch.cuda.is_available()), reason="needs CUDA + Triton")


def _rel(a, b):
    return ((a.double() - b).norm() / b.norm()).item()


def _std(q, k, v, causal):
    s = (q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5
    if causal:
        n = q.shape[-2]
        s = s.masked_fill(torch.ones(n, n, device=q.device, dtype=torch.bool).triu(1), float("-inf"))
    return s.softmax(-1) @ v


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("n", [64, 1000])
def test_triton_forward_at_least_as_accurate_as_standard(dtype, causal, n):
    from flashrepro.triton_fa import triton_flash_attn
    g = torch.Generator(device="cuda").manual_seed(n)
    q, k, v = (torch.randn(1, 2, n, 64, generator=g, device="cuda", dtype=dtype) for _ in range(3))
    ref = reference_attention_fp64(q, k, v, causal=causal)
    assert _rel(triton_flash_attn(q, k, v, causal=causal), ref) <= _rel(_std(q, k, v, causal), ref)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("n", [64, 1000])
def test_triton_backward_at_least_as_accurate_as_standard(dtype, causal, n):
    from flashrepro.triton_fa import triton_flash_attn_train
    g = torch.Generator(device="cuda").manual_seed(n + 1)
    q, k, v, do = (torch.randn(1, 2, n, 64, generator=g, device="cuda", dtype=dtype) for _ in range(4))
    leaves = {}
    for name, fn, cast in (("tri", triton_flash_attn_train, None), ("std", _std, None), ("ref", _std, torch.float64)):
        xs = [(t.to(cast) if cast else t.clone()).requires_grad_() for t in (q, k, v)]
        fn(*xs, causal).backward(do.to(cast) if cast else do)
        leaves[name] = [x.grad for x in xs]
    for tri, std, ref in zip(leaves["tri"], leaves["std"], leaves["ref"]):
        assert torch.isfinite(tri).all()
        assert _rel(tri, ref) <= _rel(std, ref)

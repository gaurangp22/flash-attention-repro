"""Independent reproduction of the FlashAttention algorithm (Dao et al., NeurIPS 2022).

Modules
-------
reference : standard (materialising) attention and a float64 ground-truth.
tiled     : the tiled, online-softmax forward pass (Algorithm 1) and the
            recomputation-based backward pass, with configurable floating-point
            precision for the numerical study.
iosim     : an instrumented "HBM" that counts element reads/writes, used to check
            the IO-complexity analysis (Theorem 2) by executing the algorithms.
triton_fa : fused forward and recomputation-backward GPU kernels in Triton (optional; needs triton).
"""

from .reference import standard_attention, reference_attention_fp64
from .tiled import Precision, flash_attn_fwd, flash_attn_alg1_literal, flash_attn_bwd, FlashAttnFunction

__all__ = [
    "standard_attention",
    "reference_attention_fp64",
    "Precision",
    "flash_attn_fwd",
    "flash_attn_alg1_literal",
    "flash_attn_bwd",
    "FlashAttnFunction",
]

# Exact but not error-free

**An independent reproduction of FlashAttention, and a study of where its floating-point error comes from.**

This repository reimplements
[*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135)
(Dao et al., NeurIPS 2022) from the paper's equations, without using any existing
FlashAttention code. It tests the paper's claims on a 4 GB laptop GPU, then asks a question
the paper does not: the algorithm is *exact* in exact arithmetic, but how exact is it in
fp16/bf16, and what controls its error?

📄 **Full write-up:** [REPORT.md](REPORT.md) · [REPORT.pdf](REPORT.pdf) &nbsp;·&nbsp; 📐 **Derivations:** [docs/MATH.md](docs/MATH.md)

> Independent undergraduate project. **Not peer reviewed.** It is a reproduction plus a
> measurement study; it does not propose a new algorithm.

---

## Results at a glance

Measured on an RTX 3050 Laptop GPU (4 GB, 16 SMs), fp16, head dimension 64. The paper
used A100s.

| | Result |
|---|---|
| **Exactness** | Tiled forward and recomputation backward match standard attention to **3×10⁻¹⁵** in float64, for every block size tested |
| **Memory** | Extra memory is linear in N: **33 MiB at N = 32 768**. Standard attention runs out of memory at N = 16 384 |
| **Forward speed** | Fused Triton kernel is **3.7–4.5× faster** than standard attention (N = 2K–8K). It reaches **13.4 TFLOP/s, ≈ 89 %** of the measured fp16 matrix-multiply peak |
| **Training step** (forward + backward) | **2.3–2.5× faster** than standard attention; **3.8–6.7×** with a causal mask. The paper reports 2.5–4.5× on an RTX 3090 |
| **Recomputation** | The recomputing backward is **≈ 1.9× faster** than standard attention's backward despite doing **1.75× more** matrix-multiply work. This is the paper's central argument |
| **IO complexity** | Counted memory traffic matches exact closed forms, which scale as Θ(N²d²/M) (Theorem 2). Tiling only *reduces* traffic when SRAM size M ≳ 3d² |

<p align="center">
  <img src="results/figures/exp5_training_step.png" width="820" alt="Training-step time and peak memory: fused Triton kernels vs standard attention vs PyTorch SDPA">
</p>

## The extension: how exact is "exact attention" in fp16/bf16?

Five predictions were written down before the experiments ran. One of them (P3) was
wrong, and following it up produced the most interesting results. I then re-tested the
findings on **all 144 attention heads of pretrained GPT-2 small** (720 head instances).
Four new predictions were written before that run, and all four held.

| Finding | Evidence |
|---|---|
| **With fp32 running statistics, tiling costs no accuracy.** Fused attention is *more* accurate than naive fp16/bf16 attention, because it never rounds the logits to fp16. | Synthetic: 2–14× more accurate, more so for peaked attention. **GPT-2: on 100 % of heads**, median 2.0×, up to 11.7× |
| **With fp16/bf16 running statistics, error grows with the number of key tiles.** bf16 statistics fail outright on long sequences (relative error 0.85 at 1024 tiles), and the stored log-sum-exp that the backward pass needs is corrupted too. | Synthetic sweeps to N = 131 072; GPT-2: 99 %+ of heads |
| **Algorithm 1's per-step update, as printed, is not overflow-safe in fp16.** It forms the unnormalised accumulator before dividing, so it overflows exactly where the deferred form does. | Overflow sweep |
| **Key order matters, though the exact answer does not.** Visiting keys in *ascending* score order is the most accurate order for low-precision statistics. This is the opposite of my prediction; the cause is the classic increasing-order summation effect. | Synthetic, and again on GPT-2 |
| **With fp32 statistics, error depends on which keys share a tile.** Each tile's maximum gets probability exactly 1, which has no rounding error. In GPT-2 the "attention sink" at the first token benefits from this. | Up to 20× before the output is rounded, but **only 3–11 % after** rounding to fp16/bf16, so it is a mechanism, not a practical lever |

<p align="center">
  <img src="results/figures/exp6_gpt2.png" width="900" alt="GPT-2: logit spread of real heads, per-head error vs standard attention, and the key-order effect against attention-sink weight">
</p>

How this relates to prior work is set out in [REPORT.md §6.5](REPORT.md):
- FlashAttention-3 already reported the main accuracy result, so the first finding
  *confirms* it rather than being new.
- [Golden et al. 2024](https://arxiv.org/abs/2405.02803) attribute FlashAttention's error
  growth to the number of rescaling steps; my key-order experiment points to summation
  length instead.
- [Qiu & Yao 2025](https://arxiv.org/abs/2510.04212) also single out the probability
  entries that equal exactly 1, but they study bias during training rather than error size.

## What is and is not reproduced

| Claim of the paper | Status | Where |
|---|---|---|
| Tiling + online softmax computes exact attention (Thm. 1) | ✅ Reproduced (float64, ≤ 3e-15) | `flashrepro/tiled.py`, exp1 |
| Backward from O and log-sum-exp by recomputation | ✅ Reproduced (≤ 3e-15; `gradcheck`) | `flash_attn_bwd`, exp1 |
| O(N) extra memory | ✅ Reproduced on GPU | exp3, exp5 |
| HBM accesses Θ(N²d²/M) vs Θ(N² + Nd) (Thm. 2) | ✅ Reproduced in an executed, counted memory model; **not** measured with hardware counters | `flashrepro/iosim.py`, exp2 |
| Wall-clock speed-ups from IO-awareness | ✅ At attention level, with my own Triton kernels on one consumer GPU | `flashrepro/triton_fa.py`, exp3–5 |
| Authors' CUDA kernels, dropout/masking fusion, block-sparse attention, end-to-end model training | ❌ Not reproduced | — |

The report keeps a full [claims ledger](REPORT.md#9-claims-ledger) that marks every claim
as reproduced, extended, supported or unverified, and a
[limitations](REPORT.md#8-limitations-and-threats-to-validity) section.

## Quick start

```bash
git clone https://github.com/gaurangp22/flash-attention-repro.git
cd flash-attention-repro
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt      # on Linux, drop triton-windows: torch ships triton
pytest -q                            # 60 tests; the 16 GPU tests skip without CUDA + Triton
```

Fused attention with a recomputation backward:

```python
import torch
from flashrepro.triton_fa import triton_flash_attn_train

q, k, v = (torch.randn(1, 8, 4096, 64, device="cuda", dtype=torch.float16, requires_grad=True)
           for _ in range(3))
o = triton_flash_attn_train(q, k, v, causal=True)   # fused forward; saves only O and L
o.sum().backward()                                   # fused backward, recomputes P on chip
```

The tiled algorithm with an explicit precision model, as used in the numerical study:

```python
from flashrepro import Precision, flash_attn_fwd, reference_attention_fp64

q, k, v = (torch.randn(4096, 64, device="cuda").to(torch.bfloat16) for _ in range(3))
ref = reference_attention_fp64(q, k, v)
for acc in (torch.float32, torch.bfloat16):          # type of the running statistics m, l, O
    o = flash_attn_fwd(q, k, v, block_c=64, prec=Precision(torch.bfloat16, acc))
    print(acc, ((o.double() - ref).norm() / ref.norm()).item())
# float32 statistics: ~1e-3 (the bf16 input floor); bfloat16 statistics: ~1.6e-2
```

## Reproducing the experiments

Run from `experiments/`. Each script is seeded, writes `results/<name>.json` (which
records the software and hardware it ran on) and its figures to `results/figures/`.

| Script | What it tests | Notes |
|---|---|---|
| `exp1_exactness.py` | Exactness of forward and backward, float64; fused-kernel accuracy | |
| `exp2_io_complexity.py` | Counted HBM traffic vs closed forms; the M ≈ 3d² crossover | CPU only |
| `exp3_gpu_benchmark.py` | Forward memory and runtime; block-size sweep | |
| `exp3b_interleaved_timing.py` | Forward runtimes with an interleaved, rotated timing protocol | used for the speed claims |
| `exp4_precision.py` | Synthetic precision study (sweeps A–E) | several hours; `--quick` for a smoke test |
| `exp4_tables.py` | Builds `results/exp4_tables.md`, the source of every number in report §6 | |
| `exp5_training_step.py` | Forward + backward time and memory | ~15 min |
| `exp6_gpt2_activations.py` | Precision findings on real GPT-2 activations | downloads GPT-2 small (~550 MB) |

Timings depend on the GPU. Errors and IO counts should reproduce closely on any hardware.
`python tools/build_pdf.py` rebuilds the PDF report from `REPORT.md` (needs Edge or
Chrome).

## Repository layout

```
flashrepro/
  reference.py   standard attention and a float64 ground truth
  tiled.py       Algorithm 1 (literal and vectorised), recomputation backward, precision model
  iosim.py       instrumented two-level memory that counts every HBM read and write
  triton_fa.py   fused forward and backward kernels in Triton
tests/           60 tests: exactness, gradients, IO counts (CPU); kernel accuracy (GPU)
experiments/     exp1–exp6
results/         raw JSON, logs and figures behind every number in the report
docs/MATH.md     derivations: online softmax, IO counts, backward pass, error analysis
tools/           build_pdf.py
REPORT.md/.pdf   the write-up
```

## Implementation notes

- **Two versions of Algorithm 1.** `flash_attn_alg1_literal` follows the paper's pseudo-code
  line by line. `flash_attn_fwd` is vectorised over query rows and is what the numerical
  sweeps use. A test checks the two agree to within 4 ulp.
- **Explicit precision model.** The paper's pseudo-code does not specify data types, so here
  they are parameters:
  - the input type, which also covers the probability tile P̃;
  - the type of the running statistics m, ℓ and O;
  - whether P̃ is rounded before the P̃V product.
- **Triton kernels.**
  - **Loop order.** They follow FlashAttention-2's order (queries outer), not Algorithm 1's.
    Both have Θ(N²d²/M) IO.
  - **Backward layout.** The backward uses separate dK/dV and dQ kernels. That avoids
    atomics at the cost of 7 tile matrix-multiplies instead of Algorithm 4's 5.
  - **Validated against the paper.** The differences from the paper's Algorithm 4 were
    checked against the arXiv text and are listed in [REPORT.md §4](REPORT.md).
- **Ground truth** for every error measurement is float64 attention on the *same rounded
  inputs*, so input quantisation, which every method shares, is excluded.

## Limitations

- **Hardware.** One 4 GB laptop GPU under Windows. Absolute timings are not comparable to
  the paper's A100 numbers.
- **Not a model.** Attention-level benchmarks only; no end-to-end model training, and no
  dropout or padding-mask fusion.
- **No hardware counters.** Memory traffic comes from a model, not from Nsight measurements.
- **Narrow inputs for the precision study.** It is synthetic plus one small model (GPT-2,
  ≤ 1024 tokens). Long-context models and larger models are untested.
- **Short literature search.** It was not a systematic review.

## Citation

The paper reproduced here:

```bibtex
@inproceedings{dao2022flashattention,
  title     = {FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness},
  author    = {Dao, Tri and Fu, Daniel Y. and Ermon, Stefano and Rudra, Atri and R{\'e}, Christopher},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2022}
}
```

## License

[MIT](LICENSE)

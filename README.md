# FlashAttention, reproduced and stress-tested on a 4 GB laptop GPU

An independent undergraduate reproduction of

> T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. *FlashAttention: Fast and Memory-Efficient
> Exact Attention with IO-Awareness.* NeurIPS 2022. arXiv:2205.14135.

with one experimental extension: **how "exact" is the online-softmax algorithm in finite
precision, and what controls its error?** (§6 of the report, including how the findings
relate to prior work on FlashAttention numerics.)

This is not peer-reviewed work. The full write-up is **[REPORT.md](REPORT.md)** (also as
**[REPORT.pdf](REPORT.pdf)**, built by `tools/build_pdf.py`); the
derivations are in **[docs/MATH.md](docs/MATH.md)**.

## What is and is not reproduced

| Claim of the paper | Status here | Where |
|---|---|---|
| Tiling + online softmax computes *exact* attention (Thm. 1) | Reproduced (fp64, error ≤ 3e-15) | `flashrepro/tiled.py`, exp1 |
| Backward pass from O and logsumexp only, by recomputation | Reproduced (fp64 gradients ≤ 3e-15; `gradcheck`) | `flash_attn_bwd`, exp1 |
| O(N) extra memory | Reproduced (measured on GPU) | exp3 |
| HBM accesses Θ(N²d²/M) vs Θ(N²+Nd) (Thm. 2) | Reproduced in an *executed, counted* memory model | `flashrepro/iosim.py`, exp2 |
| Wall-clock speed-ups from IO-awareness | Reproduced at attention level with own Triton kernels (forward **and** recomputation backward), RTX 3050: training step 2.3–2.5× faster (paper: 2.5–4.5× on RTX 3090) | `flashrepro/triton_fa.py`, exp3, exp3b, exp5 |
| Recomputing P in the backward is faster than storing it | Reproduced (≈1.9× faster backward despite 1.75× the GEMM work) | exp5 |
| *Extension:* finite-precision behaviour, synthetic (exp4) and on real GPT-2 activations (exp6) | Own study; see REPORT.md §6 | exp4, exp6 |
| Authors' CUDA kernels, dropout/masking fusion, block-sparse, end-to-end model training | **Not reproduced** | — |

## Layout

```
flashrepro/      implementation (reference, tiled algorithm, IO model, Triton kernel)
tests/           pytest suite: exactness, backward, literal-vs-vectorised, IO counts (CPU);
                 Triton forward/backward accuracy (GPU) - 60 tests
experiments/     exp1..exp6 scripts; each writes results/<name>.json and figures
tools/           build_pdf.py (REPORT.md -> REPORT.pdf)
results/         raw JSON results, logs, figures/
docs/MATH.md     derivations and the error analysis behind the extension
REPORT.md        the research report
```

## Running

Python 3.14, Windows 11, CUDA GPU (results were produced on an RTX 3050 Laptop, 4 GB).

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
```

```powershell
cd experiments; ..\.venv\Scripts\python exp1_exactness.py
```

Then likewise `exp2_io_complexity.py` (CPU only), `exp3_gpu_benchmark.py`,
`exp3b_interleaved_timing.py`, `exp4_precision.py` (several hours on the RTX 3050;
`--quick` for a smoke test) and `exp4_tables.py` (writes `results/exp4_tables.md`, the source of every number in REPORT.md §6), then
`exp5_training_step.py` (forward + backward benchmark, ~15 min) and
`exp6_gpt2_activations.py` (needs `transformers`; downloads GPT-2 small, ~550 MB, ~6 min). Everything is seeded; each JSON file records the software
and hardware environment it was produced on. Timings will differ on other machines;
errors and IO counts should reproduce closely.

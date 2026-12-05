# Exact but not error-free: an independent reproduction of FlashAttention and a study of its finite-precision behaviour

*Independent undergraduate reproduction. Not peer reviewed. December 2026.*

## Abstract

FlashAttention (Dao et al., 2022) computes exact softmax attention without materialising
the $N\times N$ score matrix. It splits $Q,K,V$ into tiles that fit in on-chip SRAM and
combines per-tile softmax statistics with an *online softmax* recurrence. I reimplemented
the algorithm from the paper's equations, without using any existing FlashAttention code. The
reimplementation covers the forward pass (Algorithm 1), the recomputation-based backward
pass, an element-counting two-level memory model, and a fused forward GPU kernel in Triton.

On the mathematical side, the tiled forward and backward agree with standard attention
to $3\times10^{-15}$ in float64 for every block size tested. Executed memory-traffic
counts match exact closed forms, which scale as $\Theta(N^2d^2/M)$ as Theorem 2 states.
On the hardware side, measured on a 4 GB laptop RTX 3050 rather than an A100:
- the fused kernel's extra memory grows linearly in $N$ (33 MiB at $N=32768$), while
  standard attention runs out of device memory at $N=16384$;
- the forward pass is 3.7–4.5× faster than standard fp16 attention for
  $N=2048$–$8192$ (interleaved timing, §5.3);
- it reaches 13.4 TFLOP/s, about 89% of the measured fp16 GEMM throughput.
- with my own fused *backward* kernel added, a full attention training step (forward +
  backward) is 2.3–2.5× faster than standard attention, and 3.8–6.7× faster with a causal
  mask. That is in the range the paper reports for an RTX 3090 (2.5–4.5×). The recomputing
  backward is ≈1.9× faster than standard attention's backward even though it does 1.75×
  more matrix-multiply work, which is the paper's central argument.

End-to-end model training (BERT/GPT-2) and the paper's A100 numbers are **not** reproduced.

The extension asks how "exact" the algorithm is in floating point. The answer depends on
where rounding happens:
- **Accumulators in fp32:** the tiled algorithm is 2–14× *more* accurate than naive
  attention run in the same input precision, depending on logit scale. Its error does not
  grow with the number of tiles; for peaked attention it even falls.
- **Accumulators in fp16/bf16:** the error grows with the number of key tiles $T_c$. bf16
  accumulators fail outright beyond a few hundred tiles. Algorithm 1's per-step update, as
  printed, overflows in fp16 just like the deferred form.
- **Key visiting order:** the error depends on it, even though the exact result does not.

My pre-registered prediction about key order was wrong. The run that tested it uncovered
two mechanisms, which I then tested separately:
1. a summation-order effect in the accumulators;
2. exact representation of each tile's maximum when the probability tile is rounded.

§6 gives the numbers. A follow-up on real activations from all 144 heads of GPT-2 small
(§6.6) confirmed all four predictions written before it ran.
- Fused attention with fp32 statistics was more accurate than naive attention on 100% of
  heads.
- The model's natural key order benefits from the "attention sink" at the first token.
- Key-order effects shrink to a few percent once the output is rounded.

---

## 1. Attribution: what is whose

| | Content |
|---|---|
| **Original contributions (Dao et al. 2022)** | IO-aware analysis of attention; Algorithm 1 (tiling + online softmax in one kernel); backward pass by recomputation from stored $(m,\ell)$; Theorem 2 (IO complexity) and Prop. 3 (lower bound); CUDA kernels; block-sparse variant; end-to-end training results. |
| **Prior work they build on** | Online softmax normaliser (Milakov & Gimelshein, 2018); $O(\sqrt n)$/linear-memory attention by chunking (Rabe & Staats, 2021); gradient checkpointing (Chen et al., 2016); the external-memory IO model (Aggarwal & Vitter, 1988). |
| **Independently reproduced here** | Exactness (Thm. 1) for forward and backward; $O(N)$ extra memory; the IO-count scaling of Thm. 2 in an executed model; qualitative runtime/memory advantage of a fused kernel on different hardware; the existence of an optimal block size limited by on-chip resources. |
| **Extensions introduced here** | (i) exact closed-form IO counts and the crossover $M^\*\approx3d^2$ below which tiling moves *more* data; (ii) the finite-precision study (accumulator type, $T_c$, normalisation timing, key order, overflow); (iii) an interleaved timing protocol on a power-managed laptop GPU. |
| **Not verified** | Paper's A100 numbers, end-to-end model training speed-ups and model-quality results, block-sparse results, behaviour with dropout. I derived the backward pass myself (docs/MATH.md §4) and validated it against autograd. I then checked it against the paper's Algorithm 4 text; the differences are listed in §4. |

## 2. Scope and the two meanings of "reproduce"

The paper makes two kinds of claim, and they need different evidence:

1. **Algorithmic claims.** Exactness, FLOPs, extra memory, and the IO complexity in an abstract
   two-level memory model. These can be reproduced exactly on any hardware, because they are
   mathematical statements about a procedure.
2. **Hardware claims.** Wall-clock speed-ups and memory savings of the authors' CUDA kernels on
   A100/RTX 3090/T4 GPUs. These depend on the kernel engineering and on the GPU.

Available compute was one RTX 3050 Laptop GPU:
- 4 GB of memory, 16 SMs, compute capability 8.6;
- up to 99 KiB of shared memory per thread block;
- measured 179 GB/s copy bandwidth and 15.1 TFLOP/s fp16 GEMM (exp3);
- Windows 11, Python 3.14, PyTorch 2.11, Triton 3.7 (Windows build).

No CUDA C toolchain was installed, so the hardware-level part uses a fused kernel written
in Triton. A Triton kernel exercises the same idea: tiles in SRAM and registers, with $S$ and
$P$ never written to HBM. But it is not the authors' kernel, and absolute numbers are not
comparable to theirs.

## 3. Mathematical foundations (summary; full derivations in docs/MATH.md)

For a row of scores split into blocks, the pair (running max $m$, running normaliser
$\ell$) of a concatenation is a function of the pairs of its parts:
$\ell = e^{m_1-m}\ell_1 + e^{m_2-m}\ell_2$, with $m=\max(m_1,m_2)$. The same rescaling
applies to the un-normalised output. Applying it block by block gives an exact recurrence
(MATH.md §2). Both the order of the blocks and their size are irrelevant in exact
arithmetic, but not in floating point (§6).

Backward: with $D_i=\sum_j P_{ij}dP_{ij} = dO_i\cdot O_i$, the softmax gradient
$dS=P\circ(dP-D\mathbf1^\top)$ needs only $O$ and $dO$. $P$ itself is recomputed tile by
tile as $\exp(S_{ij}-L_i)$ from the stored log-sum-exp $L$ (MATH.md §4).

IO model: standard attention moves exactly $4N^2+4Nd$ elements in the forward pass.
Algorithm 1 with $B_c=\lceil M/4d\rceil$ moves $3Nd+2N+T_cN(3d+4)\approx12N^2d^2/M$
(MATH.md §3).

## 4. Implementation and design decisions

- **`flashrepro/tiled.py`**: Algorithm 1 in two forms.
  - `flash_attn_alg1_literal` follows the pseudo-code line by line, with the outer loop over
    K/V blocks, the inner loop over Q blocks, and O/ℓ/m read and written per tile.
  - `flash_attn_fwd` loops only over K/V blocks and processes all query rows at once. This
    is valid because rows never interact, so each row goes through the same sequence of
    floating-point operations. A test checks that the two versions agree to within 4 ulp of
    the accumulator type, in fp64, fp16 and bf16. This made the numerical sweeps (up to
    $N=131072$) feasible in Python.
- **Explicit precision model.** The paper's pseudo-code does not specify data types, so I
  made them parameters:
  - `inp` is the type of Q, K, V, and of the probability tile P̃ before the P̃V product;
  - `acc` is the type of $m,\ell,O$ between tiles.
  Tile GEMMs are emulated as "exact products, fp32 accumulation" by upcasting, with TF32
  disabled. This is exact for the products, because fp16×fp16 and bf16×bf16 fit in fp32's
  significand, and matches tensor-core MMA up to summation order.
- **Backward** (`flash_attn_bwd`, `FlashAttnFunction`). The forward saves only $O$ and $L$.
  The backward recomputes tiles. Checked against autograd and with `torch.autograd.gradcheck`.
- **IO model** (`flashrepro/iosim.py`). The algorithms run against an `HBM` object that
  counts every element read or written and tracks the peak on-chip working set. Tests assert
  that the counts equal the closed forms *and* that the outputs and gradients are correct, so
  the counts belong to correct executions.
- **Triton forward kernel** (`flashrepro/triton_fa.py`). One program per (query block,
  head), with the K/V loop innermost, so $O,\ell,m$ live in registers and are written once.
  Normalisation by $\ell$ is deferred to the end. Both choices follow FlashAttention-2
  (Dao, 2023) rather than Algorithm 1's printed loop order. The IO model shows both orders
  are $\Theta(N^2d^2/M)$, with the Q-outer order lower by a constant (≈8 vs ≈12 $N^2d^2/M$).
- **Triton backward kernels** (same file; exp5). The forward saves only $O$ and
  $L=m+\log\ell$. Three kernels:
  - one computes $D=\mathrm{rowsum}(dO\circ O)$;
  - one owns a K/V block and accumulates $dK,dV$ over query blocks;
  - one owns a Q block and accumulates $dQ$ over K/V blocks.

  Each recomputes $P=\exp(S-L)$ on chip; $S$, $P$, $dP$ and $dS$ never reach HBM.
  Differences from the paper's Algorithm 4, which I checked against the arXiv text:
  - Algorithm 4 stores $\ell$ and $m$ separately and forms
    $P=\mathrm{diag}(\ell)^{-1}\exp(S-m)$. This is mathematically identical to $\exp(S-L)$.
  - Algorithm 4 recomputes $D_i$ inside the inner loop. I compute it once.
  - Algorithm 4 uses a single kernel that reads and writes $dQ_i$ to HBM on every inner
    iteration (line 21). I use a separate $dQ$ kernel instead, as the FlashAttention-2 Triton
    design does. That avoids the read-modify-write and atomics, but it costs 7 tile GEMMs per
    tile pair instead of 5.

  Tested against float64 autograd, causal and non-causal, fp16 and bf16, and with $N$ not a
  multiple of the block size (`tests/test_triton.py`).
- **Ground truth** for all error measurements is float64 attention on the *same rounded
  inputs*. This excludes input quantisation, which is common to every method.

## 5. Reproduction results

### 5.1 Exactness (exp1; paper Theorem 1)

**Setup.** float64; $N\in\{128,1000,2048,4096\}$, $d\in\{32,64,128\}$, $B_c$ from 1 to $N$,
causal and non-causal, per-step and deferred normalisation: 72 forward configurations.
Gradients were checked on 12 configurations.

| quantity | worst case |
|---|---|
| forward max abs error vs fp64 reference | 2.7e-15 |
| backward max abs error (dQ, dK, dV) vs autograd | 3.1e-15 |
| backward relative error | 1.8e-15 |

This is float64 round-off, so the tiling and recomputation are exact. The 44-test pytest
suite also covers $N$ not divisible by the block size, $N_q\neq N_k$, logits of magnitude
~500 (where a naive `exp` overflows), and `gradcheck`.

Triton kernel vs fp64 truth, over 8 configurations per input type:
- fp16 inputs: relative error 2.3e-4 to 2.8e-4, against 4.6e-4 to 7.2e-4 for standard
  attention in fp16;
- bf16 inputs: 1.9e-3 to 2.3e-3, against 3.5e-3 to 5.8e-3.

The fused kernel is about 2× more accurate than the naive baseline. Its error stays within
about one output-rounding unit of the inputs' type.

### 5.2 IO complexity (exp2; paper Theorem 2)

Counted HBM accesses equalled the closed forms in all instrumented runs, and all outputs
were correct to $5\times10^{-16}$. Forward pass at $N=4096$, $d=64$:

| SRAM $M$ (elements) | standard | tiled (Alg. 1 order) | tiled (Q-outer) | standard / Alg. 1 |
|---|---|---|---|---|
| 4 096 | 68.2 M | 206.3 M | 134.7 M | **0.33×** (tiling is worse) |
| 16 384 | 68.2 M | 52.2 M | 34.1 M | 1.31× |
| 65 536 | 68.2 M | 13.6 M | 8.9 M | 5.0× |

Observations:
- **Scaling.** The counts follow $N^2d^2/M$: slope −1 in $M$ and slope 2 in $N$
  (`results/figures/exp2_io_complexity.png`).
- **IO saving is a constant factor, not an asymptotic one in $N$.** Both standard and tiled
  traffic grow as $N^2$; the gain is the factor $\approx M/(3d^2)$. This is consistent with
  the paper, which states complexity in $N$, $d$ and $M$, but it is easy to misread as
  "linear IO". What is linear in $N$ is the extra *memory*, not the *traffic*.
- **Crossover (extension).** Tiling reduces traffic only if $M > M^*$. Measured
  $M^*/d^2$ = 3.0–3.2 (Algorithm 1 order) and 1.9–2.0 (Q-outer), for $d\in\{32,64,128\}$
  and $N\in\{1\text{K},4\text{K},16\text{K}\}$. For $d=128$ this is ≈49 K elements (96 KiB
  in fp16), about the whole per-block shared memory of this GPU (99 KiB).
- **Working-set constant.** With $B_c=\lceil M/4d\rceil$, the counted on-chip working set
  peaked at 1.0–1.28 $M$ in the forward pass and 2.0–2.5 $M$ in the backward pass. The paper
  hides constants in $\Theta(\cdot)$; a real kernel must size blocks so the backward working
  set fits.
- **Paper's Figure 2 setting** (GPT-2 medium attention, fwd+bwd, fp16). My minimal model
  gives 25.2 GB for standard attention, against 40.3 GB measured in the paper. For the tiled
  algorithm it gives 4.3–13.0 GB depending on the assumed $M$ (192 KiB → 4.3 GB; the paper
  reports 4.4 GB). The gap for standard attention plausibly comes from extra
  elementwise passes (scaling, masking, dropout) that my model omits. This is a hypothesis.
  The near-match for FlashAttention depends on choosing $M$ and should not be read as a
  confirmation.

![Counted HBM traffic vs SRAM size and sequence length (exp2).](results/figures/exp2_io_complexity.png)

### 5.3 Memory and runtime on the RTX 3050 (exp3, exp3b)

**Setup.** fp16, batch 1, 8 heads, $d=64$, non-causal unless stated. Memory is the peak
allocation beyond the inputs.

**Memory, forward** (MiB):

| N | standard fp16 | tiled (PyTorch loop) | Triton fused | PyTorch SDPA (mem-efficient) |
|---|---|---|---|---|
| 2 048 | 130 | 52 | 2.1 | 2.0 |
| 8 192 | 2 056 | 209 | 8.2 | 8.0 |
| 16 384 | 8 208 † | 418 | 16.5 | 16.0 |
| 32 768 | OOM | — | 33.0 | 32.0 |

† Exceeds physical memory. Windows' WDDM driver pages the allocation to system RAM instead of
failing, so the run "succeeds" at 2.5 s. This is flagged in the data and excluded from speed
comparisons.

Readings:
- Standard attention grows exactly as $2\cdot BH\cdot N^2$ bytes ($S$ and $P$ in fp16).
- The fused kernel's extra memory is just its output, which is linear in $N$.
- My PyTorch tiled implementation is also linear, but with a larger constant ($N\times B_c$
  tiles in fp32). That is the algorithmic memory saving without fusion.

**Memory, forward + backward** (fp32; standard autograd stores $P$; mine stores $O$ and $L$):
| N | standard | recomputation | ratio |
|---|---|---|---|
| 2 048 | 532 MiB | 124 MiB | 4.3× |
| 4 096 | 2 088 MiB | 248 MiB | 8.4× |
| 8 192 | 8 272 MiB † | 497 MiB | 16.7× |

This reproduces the trend of the paper's Table 21: the gap widens linearly with $N$. The
paper reports ≈20× at $N=4096$ on A100, but its baseline also counts dropout masks.

**Runtime, forward** (exp3b: interleaved protocol). Each method is timed once per round,
in a rotated order, for 7 rounds. The table gives the median over rounds; speed-up ranges
are min–max over rounds.

| N | standard fp16 | Triton fused | SDPA (mem-efficient) | Triton speed-up | SDPA speed-up |
|---|---|---|---|---|---|
| 2 048 | 2.87 ms | 0.78 ms | 0.92 ms | 3.7× (2.9–4.1) | 3.1× (2.7–3.6) |
| 4 096 | 11.98 ms | 2.75 ms | 3.22 ms | 4.3× (4.32–4.41) | 3.7× (3.64–3.74) |
| 8 192 | 46.78 ms | 10.38 ms | 12.41 ms | 4.5× (4.48–4.53) | 3.8× (3.76–3.79) |

Readings:
- **Standard attention is memory-bound.** It runs at a flat ≈2.9 TFLOP/s, about a fifth of
  the GEMM peak. At $N=8192$ its time implies ≈92 GB/s of $S$/$P$ traffic, about half the
  measured copy bandwidth; the rest goes on the separate softmax kernels.
- **The fused kernel approaches compute-bound.** It reaches 11.0 → 13.2 TFLOP/s as $N$ grows.
  In the single-pass sweep (exp3) it reached 13.3 TFLOP/s at $N=16384$ (41.2 ms) and
  13.4 TFLOP/s at $N=32768$ (163.9 ms), ≈89% of the measured fp16 GEMM throughput. Standard
  attention cannot run there.
- **My kernel vs PyTorch's.** It is 15–20% faster than PyTorch's memory-efficient SDPA
  kernel on this GPU. I tuned block sizes on this GPU and this shape (§ block size below);
  PyTorch's kernel is generic and also supports features mine lacks. So this is not a claim
  that mine is better in general. (PyTorch's own FlashAttention backend is not built for
  Windows, so it could not be compared.)
- **Causal** (exp3, single pass):
  - $N=4096$: standard 19.98 ms, Triton 3.85 ms, SDPA 3.94 ms. Standard is slower than in the
    non-causal case because masking is an extra $N^2$ pass; the fused kernels skip masked
    tiles.
  - $N=16384$: standard runs out of memory; Triton 21.96 ms, SDPA 26.24 ms.
- **Why exp3b exists.** In exp3's sweep the Triton kernel at $N=4096$ measured 4.92 ms, but
  2.70 ms in the later block-size sweep with the same configuration. Interleaved re-measurement
  gives 2.75 ms with a 2% range across rounds. The 4.92 ms was therefore an artefact of
  measuring methods back-to-back while the laptop's clocks and a concurrent CPU job varied.
  exp3's fixed-order numbers are kept in the JSON, but the speed-up claims use exp3b.
- **Small $N$ is noisy.** Below $N=2048$ all methods take <1 ms and are launch-bound, and
  round-to-round ranges are wide. I make no speed claims there.

**Block size** (Triton, $N=4096$, 50 configurations; `results/figures/exp3_gpu.png` right).
- Runtime is flat (2.7–3.1 ms) across a broad middle range of tile shapes.
- It degrades for small tiles: 7.5 ms at 16×16, with poor tensor-core utilisation and more
  passes over K/V.
- It collapses for large tiles: up to 70 ms at 256×256 with 4 warps.
- The collapse is **not** a shared-memory limit. Every configuration fit, the largest using
  96 KiB of the 99 KiB available. The cause is register pressure: the slow configurations
  spill 246–3074 registers per thread to local memory.
- This matches the paper's qualitative Figure 2 (middle): larger blocks help until another
  resource binds. The binding resource on this GPU is the register file.

![Forward runtime, memory and block-size sweep (exp3).](results/figures/exp3_gpu.png)

### 5.4 Training step: forward + recomputation backward (exp5)

This tests the paper's central hardware claim: training is faster with IO-aware attention
*even though* the backward pass recomputes $S$ and $P$ rather than reading them back.

**Setup.** fp16, $B=1$, $H=8$, $d=64$. One step is forward + `backward(dO)`, compared across:
- standard attention through PyTorch autograd, which saves $P$;
- my fused forward + fused backward, which saves only $O$ and $L$;
- PyTorch's memory-efficient SDPA kernel, forward and backward.

Timing uses the interleaved protocol of exp3b (5 rounds, rotated order).

**Training step** (median ms; speed-up range is min–max over rounds):

| N | standard fp16 | Triton fused | SDPA (mem-eff.) | Triton speed-up | SDPA speed-up |
|---|---|---|---|---|---|
| 2 048 | 7.95 | 3.53 | 4.36 | 2.3× (2.22–2.44) | 1.8× |
| 4 096 | 30.56 | 12.11 | 16.36 | 2.5× (2.52–2.53) | 1.9× |
| 8 192 | — † | 47.9 | 65.0 | — | — |
| 16 384 | OOM | 191.2 | 264.4 | — | — |
| 2 048, causal | 11.63 | 3.03 | 3.20 | 3.8× (1.2–4.6) ‡ | 3.6× |
| 4 096, causal | 45.55 | 6.82 | 9.40 | 6.7× (6.58–6.81) | 4.9× |
| 16 384, causal | OOM | 99.7 | 140.4 | — | — |

† Standard attention needs 4.1 GB for one step at $N=8192$, more than the GPU has. It is
paged to system RAM, so it is not timed.
‡ One slow round; the median is robust to it. $N=1024$ was too noisy to interpret (ranges
1.4–8.5×) and is omitted.

**Memory.** At $N=4096$ one step needs 1032 MiB of extra memory with standard attention,
which is dominated by the saved $P$. It needs 4.2 MiB with the fused kernels and 16.3 MiB
with SDPA. Gradient buffers are not counted; see `results/exp5_training_step.json`.

**Readings:**
- **The paper's speed claim reproduces in range.** For a forward + backward pass against
  standard PyTorch attention, the paper reports 2–4× on A100 and 2.5–4.5× on RTX 3090
  (its Appendix E.5, with dropout and masking fused). Mine is 2.3–2.5× without a mask and
  3.8–6.7× with a causal mask. Standard attention computes the masked half; the fused
  kernels skip it.
- **Recomputation is faster than reading $P$ back.** Taking forward times from exp3b, standard attention's
  backward at $N=4096$ costs ≈30.6 − 12.0 ≈ 18.6 ms. My recomputing backward costs 9.6 ms.
  That is ≈1.9× faster while doing 7 tile GEMMs per tile pair, against the standard
  backward's 4. This is the paper's argument in miniature: extra FLOPs are cheaper than
  $N^2$ HBM traffic. (The subtraction mixes two runs, so treat 1.9× as approximate.)
- **My backward is compute-bound, and its cost tracks its GEMM count.**
  - The backward/forward time ratio is 3.4–3.5 for $N \ge 4096$. My design does 7 tile
    GEMMs in the backward against 2 in the forward, a ratio of 3.5.
  - Counting every executed GEMM, the training step runs at ≈12.9 TFLOP/s, ≈86% of the
    measured fp16 GEMM peak. Counting only "useful" FLOPs (the 6 GEMMs standard attention
    needs) it is 8.6 TFLOP/s.
  - So the remaining cost of my design is the two recomputations I chose in order to avoid
    atomics. Algorithm 4's single-kernel layout needs 5 GEMMs; at best that would make the
    backward ≈2/7 cheaper, at the price of atomic or serialised $dQ$ updates. I did not
    implement it.
- **Backward block size.** Over 9 configurations at $N=4096$ the default (64×64, 4 warps)
  was fastest at 9.4 ms; 64×32 was within 1%. 8-warp configurations were 1.5–2.2× slower.
- **Comparison with PyTorch's kernel.** For training, my kernels are 24–38% faster than
  PyTorch's memory-efficient SDPA without a mask, and 6–41% faster with a causal mask. The same caveat as §5.3 applies: mine is tuned for
  this GPU and this shape and does less (no dropout, no arbitrary masks).

![Training-step time and memory (exp5).](results/figures/exp5_training_step.png)

## 6. Extension: finite-precision behaviour of the online softmax (exp4)

### 6.1 Question and design

**Question.** Theorem 1 says the algorithm is *exact*: in exact arithmetic it returns the
same matrix as standard attention. The paper's kernels run in mixed precision, so what is
the error of the online-softmax recurrence in floating point, and what controls it?

**Factors.**
- input type `inp` (fp16, bf16);
- accumulator type `acc` for $m,\ell,O$ (fp32, or the input type);
- whether the probability tile P̃ is rounded to `inp` before the P̃V product (`p_cast`;
  tensor-core kernels do this);
- number of key tiles $T_c = N/B_c$;
- per-step vs deferred normalisation;
- the order in which keys are visited;
- logit scale σ, which sets how peaked attention is.

**Inputs.** Gaussian $Q,K$ scaled so the logits have standard deviation σ, and $V\sim\mathcal
N(0,1)$, with $d=64$. Each cell uses R query rows (512 in sweep A) and 5 seeds. Error is the
relative Frobenius error against float64 attention on the same rounded inputs.

**Sweeps.**
| sweep | what varies | what it tests |
|---|---|---|
| A | $N=2^8$…$2^{17}$ at $B_c=64$, σ ∈ {1, 3, 10}, all baselines | error vs sequence length |
| B | $B_c$ at fixed $N=16384$ | error vs $T_c$ with the problem fixed |
| C | key order (ascending, random, descending by true score) × `p_cast` | P3 |
| D | near-uniform attention, $V\sim\mathcal N(\mu,1)$ | overflow (P4) |
| E | σ × $B_c$ at $N=4096$, fp32 accumulators | the mechanism proposed after C (§6.4) |

**Pre-registration.** Predictions P1–P5 (docs/MATH.md §6) were written from the error analysis alone, before
any precision data existed. They were not committed or timestamped, so this rests on my own
account. Sweep E was designed *after* a pilot of
C refuted P3, so its hypothesis is post hoc. It was tested on new data with new predictions,
but it is weaker evidence than P1–P5.

All numbers below come from `results/exp4_tables.md`, generated by
`experiments/exp4_tables.py` from `results/exp4_precision.json`.

### 6.2 Outcomes of the pre-registered predictions

| | Prediction | Outcome |
|---|---|---|
| P1 | Low-precision acc: error grows with $T_c$, log-log slope 0.5–1; falls as $B_c$ grows. fp32 acc: flat. | **Mostly supported, with a σ-dependence I did not predict.** See E2 and E1. |
| P2 | bf16 accumulators degrade sharply for $T_c\gtrsim256$ (swamping) | **Supported** (E2) |
| P3 | error(ascending) ≥ error(random) ≥ error(descending) | **Refuted.** Ascending is usually the *most* accurate (E4). |
| P4 | Deferred fp16 accumulator overflows; per-step does not | **Half refuted.** Both overflow (E3). |
| P5 | fp32-acc tiled beats naive fp16 attention, more so as σ grows | **Supported** (E1) |

### 6.3 Findings

**E1. With fp32 accumulators, tiling costs no accuracy, and it is more accurate than naive
attention.** Sweep A, fp16 inputs, $B_c=64$, output rounded to fp16 for a like-for-like
comparison:

| σ | standard fp16 | standard fp32 → fp16 | Triton fused | tiled, acc fp32 → fp16 |
|---|---|---|---|---|
| 1 | 5.7e-4 | 2.1e-4 | 2.9e-4 | 2.6e-4 |
| 3 | 1.6e-3 | 2.1e-4 | 2.2e-4 | 2.1e-4 |
| 10 | 2.8e-3 | 2.1e-4 | 2.1e-4 | 2.1e-4 |

(values at $N=4096$; bf16 shows the same pattern at ≈8× larger values)

- Every method with fp32 statistics sits at the same floor. That floor is the cost of rounding the
  output to fp16 ($\approx u_{\text{fp16}}/\sqrt3$ in RMS).
- Naive fp16 attention is 2.2× (σ=1) to 14× (σ=10) worse. It rounds the logits to fp16
  before exponentiating, and that error grows with logit magnitude (P5).
- The error does not grow with $N$ up to $131072$.
- Before the output is rounded, the tiled error is far below the floor: 1.6e-4 at σ=1,
  2.5e-5 at σ=3 and 6.8e-6 at σ=10. Almost all of it comes from rounding P̃. With
  `p_cast` off it drops to 3–8e-7, which is fp32 level (sweep C). So in a real kernel the
  dominant internal error is the tensor-core requirement that P̃ be fp16/bf16, not the
  recurrence.
- **Unpredicted:** for σ ≥ 3 the pre-rounding error *decreases* as $T_c$ grows (slope −0.3
  to −0.6 in both sweeps). P1 predicted it would be flat. E5 explains this.

![Error vs sequence length, all methods (exp4 sweep A). Tiled methods are shown before output rounding; standard fp32 is shown unrounded.](results/figures/exp4_sweepA.png)

**E2. With fp16/bf16 accumulators, error grows with the number of tiles, and bf16 fails
for long sequences.**

| config (sweep B, $N=16384$, σ=1) | $T_c=4$ | 64 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| fp16, acc fp16 | 9.1e-4 | 1.7e-3 | 3.1e-3 | 4.4e-3 | 7.4e-3 |
| bf16, acc bf16 | 7.3e-3 | 1.5e-2 | 6.4e-2 | 0.23 | 0.85 |
| fp16, acc fp32 (for contrast) | 2.0e-4 | 1.8e-4 | 1.6e-4 | 1.4e-4 | 1.3e-4 |

Log-log slopes of error against $T_c$:

| | σ=1 | σ=3 | σ=10 |
|---|---|---|---|
| fp16 acc, sweep B (fixed $N$) | +0.37 to +0.40 | +0.47 to +0.48 | +0.04 |
| fp16 acc, sweep A ($N$ grows) | +0.61 | +0.62 | +0.17 to +0.18 |
| bf16 acc, sweep B (fixed $N$) | +0.81 to +0.82 | +0.53 | +0.03 |
| bf16 acc, sweep A ($N$ grows) | +0.98 to +1.00 | +0.66 to +0.67 | +0.16 |

- **P1** holds for bf16 and in sweep A. For fp16 at fixed $N$ the slope is slightly below
  its lower bound (0.37–0.48).
- **σ-dependence (unpredicted).** With peaked attention (σ=10) the slope is ≈0: a handful
  of keys in a handful of tiles carry almost all the weight, so the *effective* number of
  summands is small whatever $T_c$ is. P1 assumed all tiles contribute similarly.
- **P2 (swamping).** bf16 error rises 3.5× between $T_c=256$ and 512 and reaches 0.85 at
  1024. At $N=131072$ (sweep A) it is 2.9: the output's norm is wrong, not just its digits.
  The fp16 sweep-A curve bends upward between $T_c=512$ and 2048 (6.0e-2 at 2048), in line
  with the predicted onset near $1/u_{\text{fp16}}=2048$ blocks.
- **The logsumexp is damaged too** (sweep A, T7). The stored $L$ feeds the backward pass.
  - fp32 accumulators: max abs error ≤ 1e-5 everywhere;
  - bf16 accumulators: 0.16 at $N=16384$ and 1.7 at $N=131072$. $P=\exp(S-L)$ would be off
    by a factor of up to $e^{1.7}\approx5.5$, so the gradients would be meaningless.
- **Takeaway.** FlashAttention's exactness is safe only because real kernels keep $m,\ell,O$
  in fp32 registers. A kernel that stored its statistics in bf16 to save registers would be
  incorrect at long context, and the failure grows with $N$.

**E3. Normalisation timing: a small, consistent accuracy difference; per-step does not
prevent overflow.**
- **Accuracy.** With fp32 accumulators the two forms agree to three significant digits.
  With fp16/bf16 accumulators, deferred is more accurate in nearly every cell of sweeps A
  and B, by 5–20% (e.g. 7.4e-3 vs 8.6e-3 at $T_c=1024$, fp16, σ=1). It does one rounded
  operation less per step. The sign is consistent, but the size is at my "do not
  interpret" threshold.
- **Overflow (P4), sweep D.** Near-uniform attention, $V\sim\mathcal N(\mu,1)$,
  fp16 accumulators. Both forms produce inf/NaN at the same points:
  - $(N,\mu)=(16384,16)$;
  - $(65536,4)$;
  - $(65536,16)$.

  Neither overflows at $(16384,4)$, where the un-normalised sum $\approx N\mu\bar p$ stays just
  under 65504. P4 assumed per-step keeps $|O|\le\max|v|$. That is true of the *stored* $O$.
  But Algorithm 1's update, as printed, first forms $\mathrm{diag}(\ell)\,e^{m-m_{\text{new}}}O$,
  which is the un-normalised accumulator, then divides. The intermediate overflows exactly
  where the deferred accumulator does.
- **Untested hypothesis:** an overflow-safe per-step variant would fold $1/\ell_{\text{new}}$
  into the coefficients first: $O\leftarrow(\alpha\ell/\ell_{\text{new}})O + (\beta/\ell_{\text{new}})\tilde PV$.
- bf16 accumulators never overflow (fp32 range), but swamp instead (error 1.86 at $N=65536$,
  μ=0). fp32 accumulators are fine everywhere (error ≤ 2.1e-4).

### 6.4 Key order: a refuted prediction and the two mechanisms behind it

**E4. Key order changes the error, but not as P3 predicted.**

**The prediction and the test.** P3 reasoned that visiting keys in ascending score order makes the running max change at
every tile. Each change multiplies the state by a rounded $\alpha<1$, so ascending should be
worst and descending best. The rescale counts behaved as expected: 63 (ascending), 3.7
(random) and 0 (descending) rescales per row at $T_c=64$. The errors did not.

Sweep C, error ratio ascending/descending (<1 means ascending is *better*):

| config | σ=0.5, N=4096 | σ=0.5, N=16384 | σ=3, N=4096 | σ=3, N=16384 |
|---|---|---|---|---|
| fp16 in, acc fp16 (deferred) | 1.28 | 1.76 | **0.30** | **0.12** |
| bf16 in, acc bf16 (deferred) | 1.15 | **0.24** | **0.32** | **0.16** |
| fp16 in, acc fp32, P̃ in fp32 | 0.93 | 1.06 | 0.80 | 0.64 |
| fp16 in, acc fp32, P̃ rounded | 1.00 | 1.00 | 1.00 | 1.00 |

**What the test showed.**
- **Low-precision accumulators, peaked attention.** Ascending is 3–9× *more* accurate than
  descending, the opposite of P3. Random vs descending has no consistent sign.
- **Mechanism 1 (proposed): summation order.** For $\alpha=1$ the recurrence is recursive
  summation. Summing non-negative terms in *increasing* order is the most accurate order
  (Higham 2002, §4.2), because each new term is added to a partial sum of similar size. In
  ascending order each tile's contribution is the largest so far. Each rescale also
  multiplies the accumulated error by $\alpha<1$, so early errors are attenuated rather than
  amplified. In descending order the first tile fixes a large $\ell$, and every later, smaller
  contribution is rounded against it: the swamping of E2 in miniature. The extra rounding
  from each $\alpha$ is evidently smaller than this effect.
- **What mechanism 1 does not explain.** It does not account for the diffuse case
  (σ=0.5), where the ratios point both ways (1.76 for fp16, 0.24 for bf16 at $N=16384$).
  When all scores are similar, sorting matters less, and I do not interpret those cells.

**E5. With fp32 accumulators, the error depends on which keys share a tile, not on the
order: exact tile maxima.**
- **The puzzle.** With fp32 accumulators and P̃ rounded, ascending and descending give
  *identical* errors (ratio 1.00 in every cell), while random order is up to 6× more
  accurate for σ=3.
- **Proposed mechanism.** The two sorted orders split the keys into the same sets of tiles,
  only visited in reverse. P̃ is computed per tile as $\exp(s-\tilde m)$ with the tile's own
  maximum $\tilde m$ and then rounded. The rounded values are therefore identical, and fp32
  accumulation adds nothing visible. In every tile the maximum key gets $\tilde P=e^0=1$,
  which is *exact* in any format. With peaked attention the output is dominated by the top
  few keys:
  - sorted tiles put them together, so only one of them is a tile maximum;
  - random tiles scatter them, so many of the heaviest weights are exactly 1 and carry no
    rounding error.
- **Predictions that follow from it, which sweep E was designed to test:**
  - (a) the effect vanishes at $B_c=N$ (one tile);
  - (b) it grows with σ;
  - (c) it grows as tiles get smaller (more tile maxima);
  - (d) it vanishes when P̃ is not rounded.
- **Sweep E** (ratio random/ascending; <1 means random is more accurate; fp16 inputs; bf16 is
  within 0.03 of each value; `results/figures/exp4_sweepE_mechanism.png`):

| σ | $B_c=16$ | 64 | 256 | 1024 | 4096 (=N) |
|---|---|---|---|---|---|
| 0.5 | 1.23 | 1.27 | 1.19 | 1.06 | 1.00 |
| 1 | 0.85 | 0.96 | 0.96 | 0.97 | 1.00 |
| 3 | 0.14 | 0.26 | 0.44 | 0.68 | 1.00 |
| 10 | **0.05** | 0.15 | 0.27 | 0.53 | 1.00 |

![Random-order vs sorted-order error as tiles shrink (exp4 sweep E).](results/figures/exp4_sweepE_mechanism.png)

- **Results.**
  - (a), (b) and (c) hold exactly as stated. At σ=10, $B_c=16$, random order is 20× more
    accurate than sorted, for the same keys and the same arithmetic. This is the error of the
    fp32 output *before* it is rounded to the input type (see the practical caveat below).
  - (d) holds in sweep C: without P̃ rounding the errors fall to 3–8e-7, and the
    ascending/descending tie disappears.
  - The same mechanism explains E1's unpredicted fall in error with $T_c$. More tiles means
    more exactly-represented maxima, and in natural (unsorted) order the heavy keys are
    spread across tiles.
- **Still unexplained.** For diffuse attention (σ=0.5) random order is 1.2–1.3× *worse*.
  This is consistent across seeds and both input types. I have no tested explanation. One
  untested guess is that the effect depends on where the P̃ values fall within their binade
  (the range between two powers of two).

**Practical relevance: small, and I want to be explicit about it.** Real kernels round
the output $O$ to fp16/bf16. That rounding adds an error (≈2e-4 in fp16) far larger than the
internal error E5 acts on (2e-6 to 1e-4). After rounding, the 20× advantage shrinks a lot
(sweep E, median over seeds):

| inputs | σ | $B_c$ | random / ascending, before rounding $O$ | after rounding $O$ |
|---|---|---|---|---|
| fp16 | 3 | 16 | 0.14 | 0.89 |
| fp16 | 10 | 16 | 0.05 | 0.96 |
| bf16 | 3 | 16 | 0.14 | 0.91 |
| bf16 | 10 | 16 | 0.04 | 0.97 |

So in a kernel that returns fp16/bf16, tile membership changes the final error by only
3–11%. E5 matters only where the fp32 result is used directly. One example is the stored
log-sum-exp $L$, which is kept in fp32 and feeds the backward pass. Another is a fused
consumer of $O$ that reads it before rounding. I did not test either case. Production
kernels also visit keys in natural order, which is neither sorted nor random. E5 is best
read as an explanation of a mechanism, not as an effect a practitioner needs to act on.

### 6.6 Real activations: GPT-2 small (exp6)

Everything above uses synthetic Gaussian inputs. Here the findings are re-tested on real
attention.

**Setup.**
- **Model.** I captured $Q,K,V$ from all 144 heads (12 layers × 12 heads) of pretrained
  GPT-2 small, run in fp32.
- **Text.** Five 1024-token windows: Python documentation prose (2), Python source code (2),
  and this project's README and derivations, which are technical English with LaTeX (1).
  That gives 720 head instances.
- **Capture check.** My float64 recomputation from the captured $Q,K,V$ matches GPT-2's
  own attention output to $7\times10^{-7}$, which is fp32 round-off. So these are the real
  attention inputs.
- **Precision.** The captured activations are rounded to fp16/bf16. That approximates, but
  is not identical to, running the whole model in fp16/bf16.
- **Predictions R1–R4** were written in the script's docstring before the first run.

**What real attention looks like.**

| per-head statistic (rows ≥ 64) | 10th pct. | median | 90th pct. | max |
|---|---|---|---|---|
| std of scaled logits (exp4's σ) | 1.6 | 2.8 | 13.2 | 52 |
| mean largest attention probability | 0.10 | 0.41 | 0.67 | 0.98 |
| mean weight on the first token ("sink") | 0.002 | 0.33 | 0.62 | 0.94 |

- Most heads fall inside the synthetic σ range of 0.5–10, but 15% are more peaked than
  σ = 10 and a few reach 50.
- A typical head puts a third of its attention on the first token. This is the
  "attention sink" pattern, which my synthetic inputs did not have.

**Results** (fp16; bf16 behaves the same at ≈8× larger errors; full numbers in
`results/exp6_gpt2_activations.json`):

| prediction | outcome on 720 real heads |
|---|---|
| **R1 (E1).** With fp32 statistics and $O$ rounded to fp16, tiled ≤ standard fp16 for ≥ 95% of heads | **Held for 100% of heads** (fp16 and bf16). Median 2.0× more accurate; up to 11.7× on the most peaked heads. Worst case over heads: standard 2.6e-3, tiled 2.4e-4. The advantage grows with logit spread (Spearman ρ = 0.72). |
| **R2 (E2).** With fp16/bf16 statistics, $B_c=16$ ($T_c=64$) worse than $B_c=64$ ($T_c=16$) for most heads | **Held for 99.6% (fp16) and 99.3% (bf16)** of heads; median 1.34× worse. |
| **R3 (E5).** Natural order at least as accurate as ascending before rounding, for most heads, because of the sink | **Held for 93% of heads.** Median natural/ascending error 0.63 ($B_c=16$). Ascending and descending tie again (ratio 1.000), as tile membership predicts. The gain grows with sink weight (ρ = −0.50): median 0.87 for heads with sink < 0.05, 0.54 for sink > 0.3. |
| **R4.** After rounding $O$, all key orders within 15% of each other for ≥ 90% of heads | **Held for 99.4% of heads**; the 90th-percentile spread is 6%. |

![GPT-2: logit spread of real heads, per-head error vs standard attention, and the key-order effect against attention-sink weight (exp6).](results/figures/exp6_gpt2.png)

**E4 on real activations.** With fp16 statistics, ascending order is again the most
accurate: its median error is 0.44× descending at $B_c=16$, and 0.52× with bf16. The
summation-order effect therefore also holds for real score distributions.

**What exp6 adds.**
- The accuracy picture of §6.3–6.4 survives real attention, including heads more peaked
  than anything in the synthetic study.
- The natural key order of a real model sits between the sorted and random extremes. The
  attention sink helps: the most important key is the first key, so it is tile 0's maximum
  and is represented exactly.
- As §6.4 already established, all of this is a pre-rounding effect. Once $O$ is rounded,
  key order changes the error by a few percent.

**Limits of exp6.**
- **Short context.** GPT-2's context is 1024 tokens, so $T_c\le64$. The long-context swamping
  of E2 (bf16 statistics failing beyond ≈256 tiles) cannot be tested with this model.
- **Small sample.** One small model and five text windows. The 720 heads are not
  independent (144 heads × 5 windows), so I report rank correlations without p-values.
- **Order sub-problem.** The order experiment uses a non-causal slice of real attention: the
  last 128 queries over the first 896 keys, all of which those queries can see.

### 6.5 Related work on FlashAttention numerics, and what is and is not new here

I searched for prior work only *after* the experiments. Four sources bear on these
findings.

**Shah et al. (2024), FlashAttention-3.** They report that their fp16 kernel matches
FlashAttention-2's error and beats standard attention, because intermediates such as
the softmax rescaling stay in fp32. So **E1 confirms a known result** on a different kernel
and GPU; it is not new.

**Golden et al. (2024), "Is Flash Attention Stable?"** An arXiv preprint. In their
re-implementation, Flash Attention showed about 10× the max-abs deviation of baseline
attention at bf16, measured against an fp64 reference. The deviation grew with sequence
length and shrank with block size. They attribute this to the number of rescaling steps.
- **How this relates to E1 and E2.** The text I read does not say which precision their
  running statistics use. If they are bf16, their trends match my E2: error grows with
  $T_c$ and falls as $B_c$ grows. If they are fp32, their 10× gap would conflict with my
  E1. I cannot tell which.
- **Where I differ.** My key-order experiment (E4) separates "number of rescalings" from
  "length of the summation". The order with 63–255 rescalings per row was the *most*
  accurate. On my evidence, the growth with $T_c$ comes from accumulating many partial
  sums in low precision, not from the rescaling factors themselves. This alternative
  explanation of an effect they reported is, as far as I found, new.

**Qiu and Yao (2025/26), "Why Low-Precision Transformer Training Fails: An Analysis on
Flash Attention."** They trace bf16 training blow-ups to a *biased* rounding error in the
P̃V accumulation. Entries of P̃ equal to exactly 1 play the central role: the tile/row
maximum, especially when it is repeated. Their fix shifts the maximum so that every P̃
entry is below 1.
- **Overlap with E5.** Their work and E5 both single out the exact-1 entries of P̃.
- **Differences.**
  - They study the *sign bias* of errors in bf16 additions and its effect on training.
  - E5 measures the *magnitude* of forward error with fp32 accumulation. It shows that
    exact-1 entries remove rounding error from the heaviest weights, and that the effect
    is controlled by which keys share a tile.
- **What this means for novelty.** The importance of exact-1 maxima is not new. What I did
  not find in the papers I read is the quantification:
  - error depends on tile membership, not visiting order;
  - the effect grows to 20× with peakedness and tile count, and disappears with a single
    tile;
  - but after the output is rounded to fp16/bf16 it is only 3–11% (§6.4).

  That last point limits its practical weight considerably.
- **Tension.** Their fix (all P̃ < 1) would remove the exact entries that E5 finds help
  accuracy. Given the post-rounding numbers in §6.4, I would expect the cost to the final
  fp16/bf16 output to be at most a few percent. That is an expectation, not a measurement.

**Classical results.** Recursive summation is most accurate in increasing order (Higham
2002), and swamping in low precision is well known. E2 and E4 apply these known facts to
the online-softmax recurrence. They are not new numerical analysis.

**Net claim.** I make no claim of a new algorithm. The extension contributes three things:
- a controlled measurement of where FlashAttention's floating-point error comes from;
- one alternative explanation of a reported effect (summation length, not rescaling count).
  This evidence comes from *emulated* low-precision accumulators, a configuration that
  production kernels do not use. It also bears on Golden et al. only if their emulation
  stored statistics in low precision, which their text does not say;
- a quantified tile-membership effect related to, but distinct from, Qiu and Yao's. It is
  large internally but small after output rounding.

My search was short, not a systematic review.

## 7. Discussion

**What reproduced cleanly, and why.** Everything that is a statement about the
*algorithm* reproduced to the precision of the arithmetic:
- exactness of the forward and backward passes;
- linear extra memory;
- the $N^2d^2/M$ traffic scaling.

That is expected for mathematical claims, and it is the strongest part of this work.

**What reproduced in kind, and roughly in number.** On a GPU unlike the paper's, my
independently written fused kernels gave:
- forward 3.7–4.5× faster than standard attention;
- forward + backward 2.3–2.5× faster (3.8–6.7× causal). This overlaps the range the paper
  reports for an RTX 3090.

The mechanism the paper proposes fits all the observations:
- standard attention sat at ≈3 TFLOP/s, limited by memory traffic;
- the fused kernels ran at 86–89% of GEMM peak once the $N^2$ traffic was gone;
- the recomputing backward beat standard attention's backward despite doing more FLOPs;
- the best tile size was limited by an on-chip resource.

These observations do not *test* that mechanism directly. That would need hardware traffic
counters.

**Two corrections to common readings of the paper.**
1. The IO saving is a constant factor $\approx M/(3d^2)$, not a change in the power of $N$.
   Tiling only reduces traffic above $M^\*\approx3d^2$. For $d=128$ that is nearly all of
   this GPU's shared memory. This is one reason head dimensions larger than 128 are awkward
   for fused attention on small GPUs. That last point is an inference I have not tested.
2. The limit on tile size on this GPU was the register file, not SRAM capacity.

**The extension, in one sentence.** The online softmax is exact, but its numerical quality
is decided entirely by *where values are rounded*:
- **fp32 statistics:** tiling is free in accuracy and better than naive fp16 attention. The
  remaining internal error is the rounding of P̃ for the tensor-core product.
- **low-precision statistics:** the recurrence behaves like long recursive summation. It
  accumulates error with the number of tiles, swamps in bf16 past ≈256 tiles, and corrupts
  the stored log-sum-exp that the backward pass depends on.

**What this means for practice.** The constraint "keep $m,\ell,O$ in fp32" is not an
implementation detail. It is what makes "exact" true in practice. Algorithm 1's per-step
update, as printed, is not overflow-safe in fp16 either.

**What I learned from being wrong.** P3 was the cleanest-looking prediction and it failed:
I had counted operations (rescalings) rather than thinking about which partial sums the
roundings act on. Following up the failure produced the two most interesting results,
the summation-order effect and the exact-tile-maximum effect. The second is a property of
*tiling plus low-precision P̃* that does not exist in standard attention.

**What would change my conclusions.**
- Hardware counters showing the Triton kernel's DRAM traffic differs from the model by more
  than a constant factor.
- Results on larger or long-context models that contradict E1–E5. On GPT-2 small (exp6)
  every prediction held, but only up to 1024 tokens.
- A tensor-core summation order that changes the P̃ rounding picture.

**Next steps, in order of value.**
1. Nsight Compute traffic measurements of the fused kernels, to test the IO mechanism
   directly.
2. The precision study on a long-context model (≥ 32K tokens), to test E2's swamping on
   real activations, which GPT-2's 1024-token context cannot reach.
3. A single-kernel backward in the layout of Algorithm 4 (5 GEMMs, atomic $dQ$), to measure
   the recomputation-vs-atomics trade-off.
4. The overflow-safe per-step variant of E3, and whether Qiu and Yao's "all P̃ < 1" fix
   costs forward accuracy (§6.5).
5. Training a small model end to end with the fused kernels.

## 8. Limitations and threats to validity

- **Hardware.** One consumer laptop GPU: 4 GB, power-managed clocks, Windows/WDDM, other
  user processes active (a CPU-heavy job was running during the benchmarks). Absolute
  timings are not comparable to the paper's A100 numbers.
- **Attention-level training step, not model training.** exp5 times one attention layer's
  forward + backward. It does not include dropout or padding masks, which the paper's
  benchmarks fuse, and it does not train a model.
- **IO model, not IO measurement.** HBM traffic is counted in an abstract model with an
  idealised block-size rule. I did not have hardware counters (Nsight Compute) to measure
  the Triton kernel's actual DRAM traffic. Caches (the 1 MB L2) are ignored.
- **Precision emulation.** fp16/bf16 accumulators are emulated by rounding every elementwise
  result, and tile GEMMs by fp32 matmul. Real tensor cores can sum in a different order, and
  for bf16 sometimes with truncation. Real kernels keep accumulators in fp32 registers, so
  the fp16/bf16-accumulator configurations are deliberately *hypothetical*: they map a design
  space, they do not describe a shipped kernel.
- **Mostly synthetic inputs.** exp4 uses Gaussian $Q,K,V$ with a controlled logit scale σ.
  exp6 re-tests the main findings on real activations from one small model, GPT-2 small,
  at up to 1024 tokens. Larger models, with outlier features, and longer contexts are
  untested.
- **Ordering experiment.** The sorted orders use the *true* scores. They are diagnostic
  extremes, not orders a kernel would see.
- **Statistics.** 5 seeds per cell; I report medians with min/max, not confidence intervals.
  The trends I interpret are large relative to the seed spread. Small differences (<20%) are
  not interpreted.
- **Paper reading.** Algorithms 1, 2 and 4, Theorems 1, 2 and 5, Proposition 3 and
  Appendix E.5 were checked against the arXiv text (v2). The appendix proofs were not
  checked line by line.
- **Related work.** The literature search (§6.5) was short and is not a systematic review.
  Results I describe as "not found in the papers I read" may exist elsewhere.

## 9. Claims ledger

| # | Claim | Type | Evidence | Status |
|---|---|---|---|---|
| 1 | Tiled online-softmax attention equals standard attention | paper (Thm. 1) | exp1, tests | **Reproduced** (≤3e-15, fp64) |
| 2 | Backward from $O$ and $L$ by recomputation is exact | paper (§3.1, App. B) | exp1, `gradcheck` | **Reproduced** (≤3e-15) |
| 3 | Extra memory is $O(N)$ | paper (Thm. 1) | exp3 memory tables | **Reproduced** on GPU |
| 4 | HBM accesses $\Theta(N^2d^2/M)$ vs $\Theta(N^2+Nd)$ | paper (Thm. 2) | exp2, executed counting model | **Reproduced in the model**; not measured with hardware counters |
| 5 | A fused kernel is faster than standard attention because it avoids $N^2$ HBM traffic | paper (§4, App. E.5) | exp3/3b (forward), exp5 (forward + backward), own Triton kernels | **Reproduced at attention level** on one consumer GPU: 2.3–2.5× training step (paper: 2.5–4.5× on RTX 3090); mechanism consistent but not measured with counters |
| 5b | Recomputing $P$ in the backward is faster than reading it from HBM | paper (§3.1) | exp5 | **Reproduced** (≈1.9× faster backward with 1.75× the GEMM work; approximate, cross-run subtraction) |
| 6 | Larger blocks help until on-chip resources run out | paper (Fig. 2) | exp3 block sweep | **Reproduced qualitatively**; on this GPU the limit is registers, not shared memory |
| 7 | Tiling reduces IO only when $M \gtrsim 3d^2$ (Alg. 1) / $2d^2$ (Q-outer) | extension | exp2 closed forms + counts | **Shown in the model** (constant depends on block-size rule) |
| 8 | Paper's 40.3 GB standard-attention traffic includes passes my model omits | extension | exp2 (model gives 25.2 GB) | **Unverified hypothesis** |
| 9a | E1: with fp32 statistics, tiling adds no error and beats naive fp16 attention (P5) | extension | exp4 A/B | **Supported** (pre-registered), synthetic inputs |
| 9b | E2: with fp16/bf16 statistics, error grows with $T_c$; bf16 swamps (P1, P2) | extension | exp4 A/B, T7 | **Supported**, with an unpredicted σ-dependence |
| 9c | E3: per-step normalisation as printed in Alg. 1 overflows in fp16 like deferred (P4) | extension | exp4 D | **Observed**; P4 half refuted |
| 9d | E4: ascending key order is most accurate with low-precision statistics; summation-order mechanism | extension | exp4 C | **Observed**; P3 refuted; mechanism is a post-hoc explanation |
| 9e | E5: with fp32 statistics, error depends on tile membership via exact tile maxima | extension | exp4 C/E | **Supported** by post-hoc predictions (a)–(d) on new data; σ=0.5 reversal unexplained; effect shrinks from up to 20× to 3–11% once $O$ is rounded to fp16/bf16 |
| 10 | The precision findings hold on real attention activations | extension | exp6, GPT-2 small, 720 heads | **Supported** for N ≤ 1024 (R1–R4 all held); long context and larger models not tested |
| 11 | The precision effects occur in production kernels | — | none (Triton kernel consistent with E1 only) | **Not tested** |

## References

- Aggarwal, A. and Vitter, J. S. (1988). The input/output complexity of sorting and related problems. *Communications of the ACM* 31(9).
- Chen, T., Xu, B., Zhang, C. and Guestrin, C. (2016). Training deep nets with sublinear memory cost. arXiv:1604.06174.
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A. and Ré, C. (2022). FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *NeurIPS 2022*. arXiv:2205.14135.
- Dao, T. (2023). FlashAttention-2: Faster attention with better parallelism and work partitioning. arXiv:2307.08691.
- Golden, A., Hsia, S., Sun, F., Acun, B., Hosmer, B., Lee, Y., DeVito, Z., Johnson, J., Wei, G.-Y., Brooks, D. and Wu, C.-J. (2024). Is Flash Attention stable? arXiv:2405.02803.
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd ed. SIAM. (Ch. 4, summation.)
- Milakov, M. and Gimelshein, N. (2018). Online normalizer calculation for softmax. arXiv:1805.02867.
- Qiu, H. and Yao, Q. (2025). Why low-precision transformer training fails: an analysis on Flash Attention. arXiv:2510.04212.
- Rabe, M. N. and Staats, C. (2021). Self-attention does not need O(n²) memory. arXiv:2112.05682.
- Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P. and Dao, T. (2024). FlashAttention-3: Fast and accurate attention with asynchrony and low-precision. *NeurIPS 2024*. arXiv:2407.08608.
- Tillet, P., Kung, H. T. and Cox, D. (2019). Triton: an intermediate language and compiler for tiled neural network computations. *MAPL 2019*.

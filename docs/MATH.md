# Mathematical foundations

Notes written for this reproduction. Notation follows Dao et al. (2022) where possible.
Everything here is either a restatement of the paper's mathematics (marked **[paper]**)
or a derivation/analysis written for this project (marked **[this work]**).

Inputs: $Q, K, V \in \mathbb{R}^{N\times d}$, scale $\tau = 1/\sqrt d$.
Standard attention:

$$S = \tau QK^\top \in \mathbb{R}^{N\times N},\qquad P = \mathrm{softmax}_{\text{row}}(S),\qquad O = PV.$$

---

## 1. Safe softmax and why a running maximum is needed

For one row $s \in \mathbb{R}^{N}$,
$\mathrm{softmax}(s)_j = e^{s_j}/\sum_k e^{s_k}$. In floating point $e^{s_j}$ overflows
for $s_j \gtrsim 88.7$ (fp32) or $\gtrsim 11.1$ (fp16). Because softmax is invariant
to subtracting a constant, one computes it with $m=\max_j s_j$:

$$\mathrm{softmax}(s)_j = \frac{e^{s_j-m}}{\sum_k e^{s_k-m}},\qquad 0 < e^{s_j-m}\le 1.$$

This requires knowing $m$ before any exponential is taken, i.e. a full pass over the
row. That is the obstacle to computing softmax block by block.

## 2. Online softmax: the decomposition that makes tiling exact  **[paper, §3.1; Milakov & Gimelshein 2018]**

Split the row into blocks $s = [s^{(1)}, s^{(2)}]$. Define for each block
$m(s^{(b)}) = \max_j s^{(b)}_j$, $\ell(s^{(b)}) = \sum_j e^{s^{(b)}_j - m(s^{(b)})}$.
Then, with $m = \max(m(s^{(1)}), m(s^{(2)}))$,

$$\ell(s) = e^{m(s^{(1)})-m}\,\ell(s^{(1)}) + e^{m(s^{(2)})-m}\,\ell(s^{(2)}).$$

*Proof.* $\sum_j e^{s_j - m} = \sum_{j\in 1} e^{s_j - m(s^{(1)})} e^{m(s^{(1)}) - m} + \sum_{j\in 2}(\dots)$. ∎

So the pair $(m,\ell)$ for a concatenation is a function of the pairs of its parts.
The same holds for the *un-normalised* output $\tilde o = \sum_j e^{s_j - m} v_j$:

$$\tilde o(s) = e^{m(s^{(1)})-m}\,\tilde o(s^{(1)}) + e^{m(s^{(2)})-m}\,\tilde o(s^{(2)}),\qquad o = \tilde o/\ell.$$

Applying this left to right over $T_c$ key blocks gives the recurrence used by
Algorithm 1 (state after block $j$: $m_j, \ell_j, O_j$):

$$
\begin{aligned}
\tilde m &= \mathrm{rowmax}(S_{:,j}), \quad \tilde P = e^{S_{:,j}-\tilde m}, \quad \tilde\ell = \mathrm{rowsum}(\tilde P)\\
m_j &= \max(m_{j-1}, \tilde m), \quad \alpha = e^{m_{j-1}-m_j},\ \beta = e^{\tilde m-m_j}\\
\ell_j &= \alpha\,\ell_{j-1} + \beta\,\tilde\ell\\
O_j &= \mathrm{diag}(\ell_j)^{-1}\big(\mathrm{diag}(\ell_{j-1})\,\alpha\,O_{j-1} + \beta\,\tilde P V_j\big)\qquad\text{(per-step normalised)}
\end{aligned}
$$

with $m_0=-\infty$, $\ell_0=0$, $O_0=0$ (and the convention $e^{-\infty-(-\infty)}=0$ for
rows that have seen no unmasked key yet).

**Invariant** (proved by induction): after block $j$, $m_j$ is the max over keys
$1..jB_c$, $\ell_j = \sum_{k\le jB_c} e^{s_k-m_j}$, and $O_j = \sum_{k\le jB_c} \frac{e^{s_k-m_j}}{\ell_j} v_k$,
i.e. $O_j$ is the exact attention output restricted to the keys seen so far. After
$T_c$ blocks, $O_{T_c}=O$. This is Theorem 1's correctness claim; the FLOP count is
$O(N^2 d)$ (the same two matrix products) and the extra memory is $m,\ell\in\mathbb{R}^N$.

**Deferred normalisation** **[FlashAttention-2, Dao 2023]**: keep $\tilde O_j = \ell_j O_j$, i.e.
$\tilde O_j = \alpha\,\tilde O_{j-1} + \beta\,\tilde P V_j$ and divide once at the end.
Algebraically identical; numerically different (Section 6).

Note on what is *not* special: in exact arithmetic the order in which key blocks
are visited, and the block size, do not matter. Both matter in floating point.

## 3. IO complexity  **[paper, Theorem 2, Prop. 3]** and our exact counts **[this work]**

Model: HBM of unbounded size, SRAM of $M$ elements, $d \le M \le Nd$. Cost = number
of elements moved between them.

**Standard attention (Algorithm 0)** writes $S$ and $P$ to HBM and reads them back.
Counted exactly (elements): reads $2Nd$ (Q,K) $+ N^2$ (S) $+ N^2$ (P) $+ Nd$ (V),
writes $N^2$ (S) $+ N^2$ (P) $+ Nd$ (O):

$$\mathrm{IO}_{\text{std,fwd}} = 4N^2 + 4Nd = \Theta(N^2 + Nd).$$

**Algorithm 1** with $B_c=\lceil M/4d\rceil$, $B_r=\min(B_c,d)$: K and V are read once
($2Nd$); for each of the $T_c = N/B_c$ outer iterations the whole of $Q, O, \ell, m$ is
read and $O,\ell,m$ written: $N(3d+4)$ per outer iteration. Plus initialisation
($Nd+2N$ writes):

$$\mathrm{IO}_{\text{alg1}} = 3Nd + 2N + T_c\,N(3d+4) \approx \frac{12\,N^2d^2}{M} = \Theta\!\left(\frac{N^2d^2}{M}\right).$$

**Q-outer order** (our Triton kernel; FlashAttention-2): Q read once, O and
$L=m+\log\ell$ written once, K and V re-read for every one of $T_r=N/B_r$ query blocks,
$B_r=\lceil M/4d\rceil$:
$\mathrm{IO} = 2Nd + N + T_r\cdot 2Nd \approx 8N^2d^2/M$.

These closed forms are not just derived: `flashrepro/iosim.py` executes the algorithms
against a counting memory and `tests/` assert counted = closed form, with outputs
correct to $10^{-12}$.

**Crossover [this work].** The tiled algorithm is *not* IO-better for every $M$.
$\mathrm{IO}_{\text{alg1}} < \mathrm{IO}_{\text{std}}$ requires roughly
$12N^2d^2/M < 4N^2$, i.e. $M > 3d^2$; for the Q-outer order $M > 2d^2$. For $d=64$ this
is $M \gtrsim 12\,288$ elements (24 KiB in fp16); for $d=128$, $\approx 49\,152$ elements
(96 KiB) — about the whole per-block shared memory of consumer Ampere GPUs. The paper's
statement "$d^2 \ll M$" is exactly this condition; the constant matters at $d=128$.
(This is a property of the stated block-size rule and our counting model, not a
measurement of a real kernel.)

**Why fewer IOs can mean less time.** On a GPU, a kernel's time is roughly
$\max(\text{FLOPs}/\pi,\ \text{bytes}/\beta)$ (roofline). Attention's two GEMMs have
arithmetic intensity $\sim d$ FLOP/element, but the softmax/mask/dropout steps of
standard attention are elementwise on an $N\times N$ matrix (intensity $O(1)$) and are
bandwidth-bound. Fusion removes those $\Theta(N^2)$ HBM round-trips. The FLOPs do not
go down (they go *up* in the backward pass because of recomputation).

## 4. Backward pass with recomputation  **[paper, §3.1, App. B]**; derivation **[this work]**

Given $dO$, standard backprop through $O=PV$, $P=\mathrm{softmax}(S)$, $S=\tau QK^\top$:

$$dV = P^\top dO,\qquad dP = dO\,V^\top.$$

Softmax Jacobian per row: $\partial P_{ij}/\partial S_{ik} = P_{ij}(\delta_{jk}-P_{ik})$, so

$$dS_{ik} = \sum_j dP_{ij} P_{ij}(\delta_{jk}-P_{ik}) = P_{ik}\Big(dP_{ik} - \sum_j P_{ij}dP_{ij}\Big).$$

The key observation: $\sum_j P_{ij} dP_{ij} = \sum_j P_{ij}\, (dO_i \cdot v_j) = dO_i \cdot \sum_j P_{ij}v_j = dO_i\cdot O_i =: D_i$.
So $D = \mathrm{rowsum}(dO\circ O)$ needs only $O$ and $dO$ (both $N\times d$), not $P$.
Then $dS = P\circ(dP - D\mathbf 1^\top)$, $dQ = \tau\, dS\,K$, $dK = \tau\, dS^\top Q$.

**Recomputation.** The forward pass stores only $O$ and $L_i = m_i + \log \ell_i$
(the row log-sum-exp). In the backward pass each tile is recomputed:
$S_{ij} = \tau Q_iK_j^\top$ and $P_{ij} = \exp(S_{ij} - L_i)$ — this is *exactly* the
softmax (no renormalisation needed) because $L_i$ is the full-row normaliser. Every
term of $dV_j, dP_{ij}, dS_{ij}, dQ_i, dK_j$ is then tile-local. Memory: $O(N)$ beyond
inputs/outputs instead of $O(N^2)$; FLOPs: one extra $QK^\top$ product.
Implemented in `flash_attn_bwd`, verified against autograd (max abs error $\sim10^{-15}$
in fp64) and by `torch.autograd.gradcheck`.

## 5. Floating-point model used in the precision study  **[this work]**

Round-to-nearest with unit roundoff $u$: $\mathrm{fl}(a\circ b) = (a\circ b)(1+\delta)$, $|\delta|\le u$.
$u_{\text{fp16}} = 2^{-11}\approx 4.9\times10^{-4}$, $u_{\text{bf16}} = 2^{-8}\approx 3.9\times10^{-3}$,
$u_{\text{fp32}}=2^{-24}\approx 6\times 10^{-8}$. fp16 also has a small range (max 65504);
bf16 has the fp32 range.

Tile GEMMs are modelled as exact products with fp32 accumulation (exact because an
fp16×fp16 or bf16×bf16 product fits in fp32's 24-bit significand). The *accumulator*
dtype $\mathrm{acc}$ is the type in which $m,\ell,O$ are kept between tiles; every
update is rounded to it.

## 6. Error analysis of the recurrence  **[this work]** — predictions tested in Experiment 4

Consider the deferred form $\ell_j = \alpha_j\ell_{j-1} + \beta_j\tilde\ell_j$ (same for each
coordinate of $\tilde O$). When the running maximum does not change, $\alpha_j = 1$ exactly
and this is plain recursive summation of $T_c$ terms. The classical bound (Higham, *Accuracy
and Stability of Numerical Algorithms*, §4.2) for recursive summation of non-negative terms is

$$\frac{|\hat\ell - \ell|}{\ell} \le (T_c - 1)\,u + O(u^2).$$

The bound is linear in $T_c$; if the rounding errors behave like independent random
variables the typical error grows like $\sqrt{T_c}\,u$. **Prediction P1:** with acc = fp16 or
bf16, error grows with $T_c$ at a log-log slope between 0.5 and 1, and at fixed $N$ it
*decreases* as $B_c$ grows (fewer, larger tiles; the within-tile sum is done in fp32).
With acc = fp32, the $T_c u_{\text{fp32}}$ term is negligible next to the unavoidable
error from rounding $P$ and the inputs to fp16/bf16, so error should be flat in $T_c$.

**Swamping.** For near-uniform attention, $\tilde\ell_j/\ell_{j-1}\approx 1/(j-1)$. Once
this ratio falls below $u$ an addition changes nothing: the sum stagnates. This happens
after $j\approx 1/u$ blocks: $\approx 2048$ blocks in fp16, $\approx 256$ blocks in bf16.
**Prediction P2:** bf16 accumulators degrade sharply for $T_c \gtrsim 256$.

**Rescaling.** When the maximum changes, $\alpha_j<1$ is itself a rounded exponential and
multiplies the whole state, adding one more rounding to $\ell$ and to each element of $O$.
If keys are visited in ascending order of score, the maximum changes in every block; in
descending order it never changes after the first block, so all later $\alpha_j=1$
exactly. **Prediction P3:** error(ascending) ≥ error(random) ≥ error(descending), with
a visible gap only for low-precision accumulators. (The exact result is identical for all
orders, so this isolates the rescaling mechanism.)

**Per-step vs deferred.** Per-step normalisation keeps $O_j$ a convex combination of value
rows, so $|O_j|\le\max|v|$ and it cannot overflow; it pays one extra rounded multiply and a
division per step. Deferred keeps $|\tilde O_j|$ up to $\ell_j\max|v|\le N\max|v|$.
**Prediction P4:** in fp16 (range 65504) the deferred accumulator overflows when values have
a consistent sign, e.g. $N\cdot\mathbb E|v| \gtrsim 6.5\times10^4$; per-step does not; with
bf16 (fp32 range) neither overflows. The accuracy difference between the two without
overflow is not predicted by this analysis in sign; it is measured.

**Comparison with standard attention in fp16.** Naive fp16 attention rounds $S$ to fp16
*before* softmax. An absolute error of $u|s|$ in a logit becomes a relative error of
$\approx u|s|$ in $e^{s}$, so error grows with the logit magnitude. The fused/tiled
algorithm keeps $S$ in fp32 on chip. **Prediction P5:** tiled attention with fp32
accumulators is *more* accurate than naive fp16 standard attention, increasingly so for
larger logit scale σ.

### 6.1 Outcomes (added after Experiment 4; the predictions above are left as written)

See REPORT.md §6 for the numbers.

| | Outcome |
|---|---|
| **P1** | Mostly supported. Slopes are 0.37–1.0 for σ ≤ 3; at fixed $N$ the fp16 slope falls slightly below 0.5. **Not anticipated:** with peaked attention (σ = 10) the slope is ≈ 0, because only a few tiles carry weight. With fp32 accumulators the error is flat for σ = 1 and *falls* with $T_c$ for σ ≥ 3 (see E5 below). |
| **P2** | Supported. bf16 error goes 0.06 → 0.23 → 0.85 for $T_c$ = 256, 512, 1024 at $N=16384$. |
| **P3** | **Refuted.** With low-precision accumulators, ascending order is usually the *most* accurate, 3–9× better than descending for σ = 3. |
| **P4** | Half refuted. Algorithm 1's per-step update forms $\mathrm{diag}(\ell)e^{m-m_\text{new}}O$, which is the un-normalised accumulator, *before* dividing. So it overflows exactly where the deferred form does. The bound $\lvert O_j\rvert\le\max\lvert v\rvert$ holds for the stored $O$, not for this intermediate. |
| **P5** | Supported. After rounding the output, the tiled algorithm is 2.2× (σ = 1) to 14× (σ = 10) more accurate than naive fp16 attention. |

**Why P3 failed.** It counted rescalings and ignored *which partial sums* the roundings act
on.
- With $\alpha = 1$ the recurrence is recursive summation. For non-negative terms that is
  most accurate in increasing order (Higham §4.2): each addend is comparable to the partial
  sum.
- In ascending order every rescale also multiplies the accumulated error by $\alpha<1$.
- In descending order the first tile fixes a large $\ell$, and later small contributions
  are rounded against it.

**Exact tile maxima (E5).** P̃ is computed as $\exp(s-\tilde m)$ with each tile's own
maximum, so the maximum entry of every tile is exactly 1 in any format. With fp32
accumulators the remaining error is almost entirely the rounding of P̃. It therefore
depends on *which keys share a tile*, not on the visiting order:
- ascending and descending give identical errors;
- random partitions make more of the heavy keys tile maxima.

The mechanism predicts the effect disappears for a single tile and grows with σ and with
$T_c$. Experiment 4, sweep E confirms all three. These are post-hoc hypotheses tested on new
data.

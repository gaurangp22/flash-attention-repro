# Experiment 4 tables (from results/exp4_precision_quick.json)

Values: median relative Frobenius error over seeds (pre-rounding output unless stated); [min, max] over seeds where shown.


## T1 sweep A: sigma=1.0, inputs fp16, B_c=64

| method | N=256 (T_c=4) | N=4096 (T_c=64) | N=4096 (T_c=64) |
|---|---|---|---|
| standard_fp16 | 5.20e-04 | 5.34e-04 | 5.34e-04 |
| standard_fp32 | 2.11e-04 | 2.05e-04 | 2.05e-04 |
| torch_sdpa_fp16 | 2.75e-04 | 2.83e-04 | 2.83e-04 |
| triton_fused_fp16 | 2.75e-04 | 2.83e-04 | 2.83e-04 |
| tiled_per_step acc=fp32 | 1.65e-04 | 1.61e-04 | 1.61e-04 |
| tiled_deferred acc=fp32 | 1.65e-04 | 1.61e-04 | 1.61e-04 |
| tiled_per_step acc=fp16 | 8.02e-04 | 2.00e-03 | 2.00e-03 |
| tiled_deferred acc=fp16 | 7.74e-04 | 1.68e-03 | 1.68e-03 |
| tiled_deferred acc=fp32, *after rounding O to fp16* | 2.68e-04 | 2.60e-04 | 2.60e-04 |

## T1 sweep A: sigma=1.0, inputs bf16, B_c=64

| method | N=256 (T_c=4) | N=4096 (T_c=64) | N=4096 (T_c=64) |
|---|---|---|---|
| standard_bf16 | 4.24e-03 | 4.24e-03 | 4.24e-03 |
| standard_fp32 | 1.63e-03 | 1.67e-03 | 1.67e-03 |
| torch_sdpa_bf16 | 2.16e-03 | 2.30e-03 | 2.30e-03 |
| triton_fused_bf16 | 2.16e-03 | 2.30e-03 | 2.30e-03 |
| tiled_per_step acc=fp32 | 1.30e-03 | 1.30e-03 | 1.30e-03 |
| tiled_deferred acc=fp32 | 1.30e-03 | 1.30e-03 | 1.30e-03 |
| tiled_per_step acc=bf16 | 6.64e-03 | 1.61e-02 | 1.61e-02 |
| tiled_deferred acc=bf16 | 6.35e-03 | 1.38e-02 | 1.38e-02 |
| tiled_deferred acc=fp32, *after rounding O to bf16* | 2.08e-03 | 2.12e-03 | 2.12e-03 |

## T2 log-log slope of median error vs T_c

Sweep B: fixed problem (N=16384), only B_c varies. Sweep A: N and T_c grow together (B_c=64).

| config | slope B | slope A |
|---|---|---|
| sigma=1.0,bf16,acc=bf16,tiled_deferred | +0.37 | +0.28 |
| sigma=1.0,bf16,acc=bf16,tiled_per_step | +0.38 | +0.32 |
| sigma=1.0,bf16,acc=fp32,tiled_deferred | -0.09 | -0.00 |
| sigma=1.0,bf16,acc=fp32,tiled_per_step | -0.09 | -0.00 |
| sigma=1.0,fp16,acc=fp16,tiled_deferred | +0.31 | +0.28 |
| sigma=1.0,fp16,acc=fp16,tiled_per_step | +0.36 | +0.33 |
| sigma=1.0,fp16,acc=fp32,tiled_deferred | -0.09 | -0.01 |
| sigma=1.0,fp16,acc=fp32,tiled_per_step | -0.09 | -0.01 |

## T3 sweep B: error vs T_c at N=16384, sigma=1.0

| config | T_c=8 | T_c=32 | T_c=128 |
|---|---|---|---|
| standard_fp16 (no tiling) | 5.34e-04 |  |  |
| fp16 acc=fp32 per_step | 1.89e-04 | 1.72e-04 | 1.46e-04 |
| fp16 acc=fp32 deferred | 1.89e-04 | 1.72e-04 | 1.46e-04 |
| fp16 acc=fp16 per_step | 1.01e-03 | 1.55e-03 | 2.75e-03 |
| fp16 acc=fp16 deferred | 9.50e-04 | 1.37e-03 | 2.27e-03 |
| standard_bf16 (no tiling) | 4.24e-03 |  |  |
| bf16 acc=fp32 per_step | 1.51e-03 | 1.36e-03 | 1.17e-03 |
| bf16 acc=fp32 deferred | 1.51e-03 | 1.36e-03 | 1.17e-03 |
| bf16 acc=bf16 per_step | 8.16e-03 | 1.21e-02 | 2.37e-02 |
| bf16 acc=bf16 deferred | 7.58e-03 | 1.03e-02 | 2.09e-02 |

## T4 sweep C: key order, N=1024 (T_c=16), sigma=0.5

| inputs | acc | P~ | normalise | descending | random | ascending | asc/desc | rescales/row (asc, rand, desc) |
|---|---|---|---|---|---|---|---|---|
| fp16 | fp32 | rounded | per_step | 1.55e-04 | 1.85e-04 | 1.55e-04 | 1.00 | 15.0, 2.0, 0.0 |
| fp16 | fp32 | rounded | deferred | 1.55e-04 | 1.85e-04 | 1.55e-04 | 1.00 | 15.0, 2.0, 0.0 |
| fp16 | fp32 | fp32 | per_step | 1.84e-07 | 1.65e-07 | 1.62e-07 | 0.88 | 15.0, 2.0, 0.0 |
| fp16 | fp32 | fp32 | deferred | 1.69e-07 | 1.57e-07 | 1.59e-07 | 0.94 | 15.0, 2.0, 0.0 |
| fp16 | fp16 | rounded | per_step | 1.17e-03 | 1.10e-03 | 9.21e-04 | 0.79 | 15.0, 2.0, 0.0 |
| fp16 | fp16 | rounded | deferred | 1.01e-03 | 9.99e-04 | 8.66e-04 | 0.86 | 15.0, 2.0, 0.0 |
| fp16 | fp16 | fp32 | per_step | 1.16e-03 | 1.08e-03 | 9.12e-04 | 0.79 | 15.0, 2.0, 0.0 |
| fp16 | fp16 | fp32 | deferred | 9.94e-04 | 9.83e-04 | 8.55e-04 | 0.86 | 15.0, 2.0, 0.0 |
| bf16 | fp32 | rounded | per_step | 1.24e-03 | 1.43e-03 | 1.24e-03 | 1.00 | 15.0, 2.1, 0.0 |
| bf16 | fp32 | rounded | deferred | 1.24e-03 | 1.43e-03 | 1.24e-03 | 1.00 | 15.0, 2.1, 0.0 |
| bf16 | fp32 | fp32 | per_step | 1.87e-07 | 1.70e-07 | 1.57e-07 | 0.84 | 15.0, 2.1, 0.0 |
| bf16 | fp32 | fp32 | deferred | 1.70e-07 | 1.58e-07 | 1.51e-07 | 0.88 | 15.0, 2.1, 0.0 |
| bf16 | bf16 | rounded | per_step | 1.01e-02 | 8.68e-03 | 7.69e-03 | 0.76 | 15.0, 2.0, 0.0 |
| bf16 | bf16 | rounded | deferred | 8.35e-03 | 7.86e-03 | 7.56e-03 | 0.91 | 15.0, 2.0, 0.0 |
| bf16 | bf16 | fp32 | per_step | 9.97e-03 | 8.45e-03 | 7.70e-03 | 0.77 | 15.0, 2.0, 0.0 |
| bf16 | bf16 | fp32 | deferred | 8.34e-03 | 7.61e-03 | 7.37e-03 | 0.88 | 15.0, 2.0, 0.0 |

## T4 sweep C: key order, N=1024 (T_c=16), sigma=3.0

| inputs | acc | P~ | normalise | descending | random | ascending | asc/desc | rescales/row (asc, rand, desc) |
|---|---|---|---|---|---|---|---|---|
| fp16 | fp32 | rounded | per_step | 1.08e-04 | 4.53e-05 | 1.08e-04 | 1.00 | 15.0, 2.0, 0.0 |
| fp16 | fp32 | rounded | deferred | 1.08e-04 | 4.53e-05 | 1.08e-04 | 1.00 | 15.0, 2.0, 0.0 |
| fp16 | fp32 | fp32 | per_step | 3.94e-07 | 3.67e-07 | 3.37e-07 | 0.85 | 15.0, 2.0, 0.0 |
| fp16 | fp32 | fp32 | deferred | 3.80e-07 | 3.60e-07 | 3.37e-07 | 0.88 | 15.0, 2.0, 0.0 |
| fp16 | fp16 | rounded | per_step | 1.16e-03 | 1.76e-03 | 5.35e-04 | 0.46 | 15.0, 2.0, 0.0 |
| fp16 | fp16 | rounded | deferred | 1.04e-03 | 1.68e-03 | 5.36e-04 | 0.51 | 15.0, 2.0, 0.0 |
| fp16 | fp16 | fp32 | per_step | 1.16e-03 | 1.76e-03 | 5.36e-04 | 0.46 | 15.0, 2.0, 0.0 |
| fp16 | fp16 | fp32 | deferred | 1.05e-03 | 1.68e-03 | 5.37e-04 | 0.51 | 15.0, 2.0, 0.0 |
| bf16 | fp32 | rounded | per_step | 8.04e-04 | 3.51e-04 | 8.04e-04 | 1.00 | 15.0, 2.1, 0.0 |
| bf16 | fp32 | rounded | deferred | 8.04e-04 | 3.51e-04 | 8.04e-04 | 1.00 | 15.0, 2.1, 0.0 |
| bf16 | fp32 | fp32 | per_step | 3.53e-07 | 3.46e-07 | 3.06e-07 | 0.87 | 15.0, 2.1, 0.0 |
| bf16 | fp32 | fp32 | deferred | 3.46e-07 | 3.42e-07 | 3.06e-07 | 0.88 | 15.0, 2.1, 0.0 |
| bf16 | bf16 | rounded | per_step | 8.14e-03 | 1.41e-02 | 4.30e-03 | 0.53 | 15.0, 2.1, 0.0 |
| bf16 | bf16 | rounded | deferred | 7.59e-03 | 1.35e-02 | 4.30e-03 | 0.57 | 15.0, 2.1, 0.0 |
| bf16 | bf16 | fp32 | per_step | 8.08e-03 | 1.41e-02 | 4.29e-03 | 0.53 | 15.0, 2.1, 0.0 |
| bf16 | bf16 | fp32 | deferred | 7.56e-03 | 1.35e-02 | 4.28e-03 | 0.57 | 15.0, 2.1, 0.0 |

## T5 sweep D: accumulator overflow (near-uniform attention, V ~ N(mu, 1), B_c=64, seed 0)

| N | mu | config | per_step | deferred |
|---|---|---|---|---|
| 4096 | 0.0 | fp16/acc=fp16 | 2.00e-03 | 1.65e-03 |
| 4096 | 0.0 | fp16/acc=fp32 | 2.02e-04 | 2.02e-04 |
| 4096 | 0.0 | bf16/acc=bf16 | 2.30e-02 | 2.18e-02 |
| 4096 | 16.0 | fp16/acc=fp16 | 2.18e-03 | 1.27e-03 |
| 4096 | 16.0 | fp16/acc=fp32 | 3.07e-06 | 3.06e-06 |
| 4096 | 16.0 | bf16/acc=bf16 | 1.07e-02 | 5.14e-03 |

## T6 sweep E: random-order error / ascending-order error, acc=fp32, P~ rounded, N=1024

(<1: random order more accurate.)

| inputs | sigma | B_c=16 | B_c=64 | B_c=1024 |
|---|---|---|---|---|
| fp16 | 0.5 | 1.20 | 1.17 | 1.00 |
| fp16 | 3.0 | 0.21 | 0.43 | 1.00 |
| bf16 | 0.5 | 1.19 | 1.16 | 1.00 |
| bf16 | 3.0 | 0.22 | 0.45 | 1.00 |

## T7 max abs error of logsumexp L (needed by the backward pass), sweep A, B_c=64

| sigma | inputs | acc | N=256 | N=4096 | N=4096 |
|---|---|---|---|---|---|
| 1.0 | fp16 | fp32 | 4.33e-07 | 8.00e-07 | 8.00e-07 |
| 1.0 | fp16 | fp16 | 1.12e-03 | 2.14e-03 | 2.14e-03 |
| 1.0 | bf16 | fp32 | 4.26e-07 | 8.33e-07 | 8.33e-07 |
| 1.0 | bf16 | bf16 | 8.65e-03 | 1.98e-02 | 1.98e-02 |

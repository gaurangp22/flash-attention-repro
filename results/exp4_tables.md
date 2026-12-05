# Experiment 4 tables (from results/exp4_precision.json)

Values: median relative Frobenius error over seeds (pre-rounding output unless stated); [min, max] over seeds where shown.


## T1 sweep A: sigma=1.0, inputs fp16, B_c=64

| method | N=256 (T_c=4) | N=4096 (T_c=64) | N=16384 (T_c=256) | N=131072 (T_c=2048) |
|---|---|---|---|---|
| standard_fp16 | 5.25e-04 | 5.74e-04 | 5.73e-04 | 1.47e-03 |
| standard_fp32 | 2.08e-04 | 2.06e-04 | 2.07e-04 | 2.08e-04 |
| torch_sdpa_fp16 | 2.66e-04 | 2.87e-04 | 2.89e-04 | 3.55e-04 |
| triton_fused_fp16 | 2.66e-04 | 2.87e-04 | 2.89e-04 | 3.55e-04 |
| tiled_per_step acc=fp32 | 1.55e-04 | 1.61e-04 | 1.58e-04 | 1.60e-04 |
| tiled_deferred acc=fp32 | 1.55e-04 | 1.61e-04 | 1.58e-04 | 1.60e-04 |
| tiled_per_step acc=fp16 | 8.08e-04 | 1.99e-03 | 3.77e-03 | 6.03e-02 |
| tiled_deferred acc=fp16 | 7.71e-04 | 1.70e-03 | 3.12e-03 | 6.02e-02 |
| tiled_deferred acc=fp32, *after rounding O to fp16* | 2.59e-04 | 2.64e-04 | 2.59e-04 | 2.63e-04 |

## T1 sweep A: sigma=1.0, inputs bf16, B_c=64

| method | N=256 (T_c=4) | N=4096 (T_c=64) | N=16384 (T_c=256) | N=131072 (T_c=2048) |
|---|---|---|---|---|
| standard_bf16 | 4.19e-03 | 4.44e-03 | 4.44e-03 | 4.58e-03 |
| standard_fp32 | 1.66e-03 | 1.66e-03 | 1.66e-03 | 1.66e-03 |
| torch_sdpa_bf16 | 2.15e-03 | 2.30e-03 | 2.29e-03 | 2.36e-03 |
| triton_fused_bf16 | 2.15e-03 | 2.30e-03 | 2.29e-03 | 2.36e-03 |
| tiled_per_step acc=fp32 | 1.24e-03 | 1.28e-03 | 1.27e-03 | 1.27e-03 |
| tiled_deferred acc=fp32 | 1.24e-03 | 1.28e-03 | 1.27e-03 | 1.27e-03 |
| tiled_per_step acc=bf16 | 6.40e-03 | 1.62e-02 | 6.65e-02 | 2.93e+00 |
| tiled_deferred acc=bf16 | 6.18e-03 | 1.39e-02 | 6.41e-02 | 2.94e+00 |
| tiled_deferred acc=fp32, *after rounding O to bf16* | 2.07e-03 | 2.10e-03 | 2.08e-03 | 2.10e-03 |

## T1 sweep A: sigma=3.0, inputs fp16, B_c=64

| method | N=256 (T_c=4) | N=4096 (T_c=64) | N=16384 (T_c=256) | N=131072 (T_c=2048) |
|---|---|---|---|---|
| standard_fp16 | 1.15e-03 | 1.63e-03 | 1.66e-03 | 2.14e-03 |
| standard_fp32 | 2.09e-04 | 2.08e-04 | 2.08e-04 | 2.05e-04 |
| torch_sdpa_fp16 | 2.21e-04 | 2.22e-04 | 2.26e-04 | 3.04e-04 |
| triton_fused_fp16 | 2.21e-04 | 2.22e-04 | 2.26e-04 | 3.04e-04 |
| tiled_per_step acc=fp32 | 5.61e-05 | 2.46e-05 | 1.56e-05 | 9.52e-06 |
| tiled_deferred acc=fp32 | 5.61e-05 | 2.46e-05 | 1.56e-05 | 9.50e-06 |
| tiled_per_step acc=fp16 | 1.15e-03 | 2.54e-03 | 4.92e-03 | 7.30e-02 |
| tiled_deferred acc=fp16 | 1.13e-03 | 2.29e-03 | 4.57e-03 | 7.22e-02 |
| tiled_deferred acc=fp32, *after rounding O to fp16* | 2.16e-04 | 2.09e-04 | 2.09e-04 | 2.05e-04 |

## T1 sweep A: sigma=3.0, inputs bf16, B_c=64

| method | N=256 (T_c=4) | N=4096 (T_c=64) | N=16384 (T_c=256) | N=131072 (T_c=2048) |
|---|---|---|---|---|
| standard_bf16 | 9.15e-03 | 1.27e-02 | 1.35e-02 | 1.87e-02 |
| standard_fp32 | 1.66e-03 | 1.66e-03 | 1.65e-03 | 1.66e-03 |
| torch_sdpa_bf16 | 1.76e-03 | 1.77e-03 | 1.77e-03 | 1.82e-03 |
| triton_fused_bf16 | 1.76e-03 | 1.77e-03 | 1.77e-03 | 1.82e-03 |
| tiled_per_step acc=fp32 | 4.41e-04 | 1.90e-04 | 1.27e-04 | 7.56e-05 |
| tiled_deferred acc=fp32 | 4.41e-04 | 1.90e-04 | 1.27e-04 | 7.56e-05 |
| tiled_per_step acc=bf16 | 9.07e-03 | 2.17e-02 | 7.61e-02 | 4.73e-01 |
| tiled_deferred acc=bf16 | 8.90e-03 | 2.00e-02 | 7.48e-02 | 4.71e-01 |
| tiled_deferred acc=fp32, *after rounding O to bf16* | 1.72e-03 | 1.67e-03 | 1.66e-03 | 1.66e-03 |

## T1 sweep A: sigma=10.0, inputs fp16, B_c=64

| method | N=256 (T_c=4) | N=4096 (T_c=64) | N=16384 (T_c=256) | N=131072 (T_c=2048) |
|---|---|---|---|---|
| standard_fp16 | 1.51e-03 | 2.81e-03 | 3.29e-03 | 3.46e-03 |
| standard_fp32 | 2.02e-04 | 2.05e-04 | 2.05e-04 | 2.07e-04 |
| torch_sdpa_fp16 | 2.05e-04 | 2.09e-04 | 2.09e-04 | 2.11e-04 |
| triton_fused_fp16 | 2.05e-04 | 2.09e-04 | 2.09e-04 | 2.11e-04 |
| tiled_per_step acc=fp32 | 2.43e-05 | 6.80e-06 | 3.51e-06 | 2.73e-06 |
| tiled_deferred acc=fp32 | 2.43e-05 | 6.80e-06 | 3.51e-06 | 2.71e-06 |
| tiled_per_step acc=fp16 | 1.40e-03 | 2.98e-03 | 3.66e-03 | 4.29e-03 |
| tiled_deferred acc=fp16 | 1.39e-03 | 2.95e-03 | 3.64e-03 | 4.25e-03 |
| tiled_deferred acc=fp32, *after rounding O to fp16* | 2.03e-04 | 2.05e-04 | 2.05e-04 | 2.07e-04 |

## T1 sweep A: sigma=10.0, inputs bf16, B_c=64

| method | N=256 (T_c=4) | N=4096 (T_c=64) | N=16384 (T_c=256) | N=131072 (T_c=2048) |
|---|---|---|---|---|
| standard_bf16 | 1.25e-02 | 2.33e-02 | 2.51e-02 | 2.84e-02 |
| standard_fp32 | 1.57e-03 | 1.59e-03 | 1.62e-03 | 1.64e-03 |
| torch_sdpa_bf16 | 1.59e-03 | 1.62e-03 | 1.65e-03 | 1.67e-03 |
| triton_fused_bf16 | 1.59e-03 | 1.62e-03 | 1.65e-03 | 1.67e-03 |
| tiled_per_step acc=fp32 | 1.94e-04 | 5.09e-05 | 2.30e-05 | 4.28e-06 |
| tiled_deferred acc=fp32 | 1.94e-04 | 5.09e-05 | 2.30e-05 | 4.27e-06 |
| tiled_per_step acc=bf16 | 1.12e-02 | 2.40e-02 | 2.66e-02 | 3.06e-02 |
| tiled_deferred acc=bf16 | 1.12e-02 | 2.40e-02 | 2.65e-02 | 3.05e-02 |
| tiled_deferred acc=fp32, *after rounding O to bf16* | 1.58e-03 | 1.59e-03 | 1.62e-03 | 1.64e-03 |

## T2 log-log slope of median error vs T_c

Sweep B: fixed problem (N=16384), only B_c varies. Sweep A: N and T_c grow together (B_c=64).

| config | slope B | slope A |
|---|---|---|
| sigma=1.0,bf16,acc=bf16,tiled_deferred | +0.82 | +1.00 |
| sigma=1.0,bf16,acc=bf16,tiled_per_step | +0.81 | +0.98 |
| sigma=1.0,bf16,acc=fp32,tiled_deferred | -0.08 | +0.00 |
| sigma=1.0,bf16,acc=fp32,tiled_per_step | -0.08 | +0.00 |
| sigma=1.0,fp16,acc=fp16,tiled_deferred | +0.37 | +0.61 |
| sigma=1.0,fp16,acc=fp16,tiled_per_step | +0.40 | +0.61 |
| sigma=1.0,fp16,acc=fp32,tiled_deferred | -0.08 | +0.00 |
| sigma=1.0,fp16,acc=fp32,tiled_per_step | -0.08 | +0.00 |
| sigma=10.0,bf16,acc=bf16,tiled_deferred | +0.03 | +0.16 |
| sigma=10.0,bf16,acc=bf16,tiled_per_step | +0.03 | +0.16 |
| sigma=10.0,bf16,acc=fp32,tiled_deferred | -0.64 | -0.61 |
| sigma=10.0,bf16,acc=fp32,tiled_per_step | -0.64 | -0.61 |
| sigma=10.0,fp16,acc=fp16,tiled_deferred | +0.04 | +0.17 |
| sigma=10.0,fp16,acc=fp16,tiled_per_step | +0.04 | +0.18 |
| sigma=10.0,fp16,acc=fp32,tiled_deferred | -0.49 | -0.40 |
| sigma=10.0,fp16,acc=fp32,tiled_per_step | -0.49 | -0.40 |
| sigma=3.0,bf16,acc=bf16,tiled_deferred | +0.53 | +0.67 |
| sigma=3.0,bf16,acc=bf16,tiled_per_step | +0.53 | +0.66 |
| sigma=3.0,bf16,acc=fp32,tiled_deferred | -0.38 | -0.29 |
| sigma=3.0,bf16,acc=fp32,tiled_per_step | -0.38 | -0.29 |
| sigma=3.0,fp16,acc=fp16,tiled_deferred | +0.47 | +0.62 |
| sigma=3.0,fp16,acc=fp16,tiled_per_step | +0.48 | +0.62 |
| sigma=3.0,fp16,acc=fp32,tiled_deferred | -0.39 | -0.29 |
| sigma=3.0,fp16,acc=fp32,tiled_per_step | -0.39 | -0.29 |

## T3 sweep B: error vs T_c at N=16384, sigma=1.0

| config | T_c=4 | T_c=8 | T_c=16 | T_c=32 | T_c=64 | T_c=128 | T_c=256 | T_c=512 | T_c=1024 |
|---|---|---|---|---|---|---|---|---|---|
| standard_fp16 (no tiling) | 5.73e-04 |  |  |  |  |  |  |  |  |
| fp16 acc=fp32 per_step | 1.98e-04 | 1.94e-04 | 1.90e-04 | 1.85e-04 | 1.79e-04 | 1.70e-04 | 1.58e-04 | 1.44e-04 | 1.27e-04 |
| fp16 acc=fp32 deferred | 1.98e-04 | 1.94e-04 | 1.90e-04 | 1.85e-04 | 1.79e-04 | 1.70e-04 | 1.58e-04 | 1.44e-04 | 1.27e-04 |
| fp16 acc=fp16 per_step | 9.37e-04 | 1.05e-03 | 1.24e-03 | 1.54e-03 | 2.01e-03 | 2.74e-03 | 3.77e-03 | 5.27e-03 | 8.58e-03 |
| fp16 acc=fp16 deferred | 9.12e-04 | 9.84e-04 | 1.13e-03 | 1.37e-03 | 1.72e-03 | 2.31e-03 | 3.12e-03 | 4.36e-03 | 7.44e-03 |
| standard_bf16 (no tiling) | 4.44e-03 |  |  |  |  |  |  |  |  |
| bf16 acc=fp32 per_step | 1.59e-03 | 1.57e-03 | 1.54e-03 | 1.48e-03 | 1.44e-03 | 1.36e-03 | 1.27e-03 | 1.15e-03 | 1.00e-03 |
| bf16 acc=fp32 deferred | 1.59e-03 | 1.57e-03 | 1.54e-03 | 1.48e-03 | 1.44e-03 | 1.36e-03 | 1.27e-03 | 1.15e-03 | 1.00e-03 |
| bf16 acc=bf16 per_step | 7.56e-03 | 8.37e-03 | 9.95e-03 | 1.24e-02 | 1.74e-02 | 3.27e-02 | 6.65e-02 | 2.28e-01 | 8.50e-01 |
| bf16 acc=bf16 deferred | 7.31e-03 | 7.96e-03 | 9.11e-03 | 1.10e-02 | 1.53e-02 | 3.06e-02 | 6.41e-02 | 2.27e-01 | 8.51e-01 |

## T3 sweep B: error vs T_c at N=16384, sigma=3.0

| config | T_c=4 | T_c=8 | T_c=16 | T_c=32 | T_c=64 | T_c=128 | T_c=256 | T_c=512 | T_c=1024 |
|---|---|---|---|---|---|---|---|---|---|
| standard_fp16 (no tiling) | 1.66e-03 |  |  |  |  |  |  |  |  |
| fp16 acc=fp32 per_step | 7.00e-05 | 5.79e-05 | 4.63e-05 | 3.65e-05 | 2.84e-05 | 2.14e-05 | 1.56e-05 | 1.16e-05 | 8.18e-06 |
| fp16 acc=fp32 deferred | 7.00e-05 | 5.79e-05 | 4.63e-05 | 3.65e-05 | 2.84e-05 | 2.14e-05 | 1.56e-05 | 1.16e-05 | 8.16e-06 |
| fp16 acc=fp16 per_step | 1.59e-03 | 1.75e-03 | 1.90e-03 | 2.17e-03 | 2.55e-03 | 3.24e-03 | 4.92e-03 | 1.20e-02 | 2.97e-02 |
| fp16 acc=fp16 deferred | 1.57e-03 | 1.72e-03 | 1.83e-03 | 2.05e-03 | 2.32e-03 | 2.89e-03 | 4.57e-03 | 1.17e-02 | 2.93e-02 |
| standard_bf16 (no tiling) | 1.35e-02 |  |  |  |  |  |  |  |  |
| bf16 acc=fp32 per_step | 5.52e-04 | 4.57e-04 | 3.68e-04 | 2.89e-04 | 2.23e-04 | 1.72e-04 | 1.27e-04 | 9.13e-05 | 6.56e-05 |
| bf16 acc=fp32 deferred | 5.52e-04 | 4.57e-04 | 3.68e-04 | 2.89e-04 | 2.23e-04 | 1.72e-04 | 1.27e-04 | 9.13e-05 | 6.56e-05 |
| bf16 acc=bf16 per_step | 1.24e-02 | 1.40e-02 | 1.52e-02 | 1.76e-02 | 2.21e-02 | 3.71e-02 | 7.61e-02 | 1.39e-01 | 1.95e-01 |
| bf16 acc=bf16 deferred | 1.23e-02 | 1.38e-02 | 1.47e-02 | 1.66e-02 | 2.07e-02 | 3.55e-02 | 7.48e-02 | 1.38e-01 | 1.94e-01 |

## T3 sweep B: error vs T_c at N=16384, sigma=10.0

| config | T_c=4 | T_c=8 | T_c=16 | T_c=32 | T_c=64 | T_c=128 | T_c=256 | T_c=512 | T_c=1024 |
|---|---|---|---|---|---|---|---|---|---|
| standard_fp16 (no tiling) | 3.29e-03 |  |  |  |  |  |  |  |  |
| fp16 acc=fp32 per_step | 2.82e-05 | 2.10e-05 | 1.46e-05 | 1.12e-05 | 7.73e-06 | 5.91e-06 | 3.51e-06 | 2.34e-06 | 2.09e-06 |
| fp16 acc=fp32 deferred | 2.82e-05 | 2.10e-05 | 1.46e-05 | 1.12e-05 | 7.73e-06 | 5.91e-06 | 3.51e-06 | 2.34e-06 | 2.08e-06 |
| fp16 acc=fp16 per_step | 2.89e-03 | 3.15e-03 | 3.29e-03 | 3.39e-03 | 3.50e-03 | 3.60e-03 | 3.66e-03 | 3.69e-03 | 3.70e-03 |
| fp16 acc=fp16 deferred | 2.89e-03 | 3.13e-03 | 3.28e-03 | 3.37e-03 | 3.48e-03 | 3.57e-03 | 3.64e-03 | 3.67e-03 | 3.68e-03 |
| standard_bf16 (no tiling) | 2.51e-02 |  |  |  |  |  |  |  |  |
| bf16 acc=fp32 per_step | 2.30e-04 | 1.74e-04 | 1.19e-04 | 8.83e-05 | 6.39e-05 | 3.55e-05 | 2.30e-05 | 1.20e-05 | 6.07e-06 |
| bf16 acc=fp32 deferred | 2.30e-04 | 1.74e-04 | 1.19e-04 | 8.83e-05 | 6.39e-05 | 3.55e-05 | 2.30e-05 | 1.20e-05 | 6.07e-06 |
| bf16 acc=bf16 per_step | 2.16e-02 | 2.33e-02 | 2.48e-02 | 2.56e-02 | 2.62e-02 | 2.65e-02 | 2.66e-02 | 2.66e-02 | 2.66e-02 |
| bf16 acc=bf16 deferred | 2.16e-02 | 2.33e-02 | 2.47e-02 | 2.56e-02 | 2.61e-02 | 2.64e-02 | 2.65e-02 | 2.65e-02 | 2.65e-02 |

## T4 sweep C: key order, N=4096 (T_c=64), sigma=0.5

| inputs | acc | P~ | normalise | descending | random | ascending | asc/desc | rescales/row (asc, rand, desc) |
|---|---|---|---|---|---|---|---|---|
| fp16 | fp32 | rounded | per_step | 1.55e-04 | 1.97e-04 | 1.55e-04 | 1.00 | 63.0, 3.7, 0.0 |
| fp16 | fp32 | rounded | deferred | 1.55e-04 | 1.97e-04 | 1.55e-04 | 1.00 | 63.0, 3.7, 0.0 |
| fp16 | fp32 | fp32 | per_step | 3.12e-07 | 2.71e-07 | 2.67e-07 | 0.86 | 63.0, 3.7, 0.0 |
| fp16 | fp32 | fp32 | deferred | 2.64e-07 | 2.38e-07 | 2.47e-07 | 0.93 | 63.0, 3.7, 0.0 |
| fp16 | fp16 | rounded | per_step | 2.22e-03 | 2.00e-03 | 2.41e-03 | 1.08 | 63.0, 3.7, 0.0 |
| fp16 | fp16 | rounded | deferred | 1.78e-03 | 1.70e-03 | 2.28e-03 | 1.28 | 63.0, 3.7, 0.0 |
| fp16 | fp16 | fp32 | per_step | 2.18e-03 | 1.98e-03 | 2.41e-03 | 1.10 | 63.0, 3.7, 0.0 |
| fp16 | fp16 | fp32 | deferred | 1.78e-03 | 1.66e-03 | 2.29e-03 | 1.28 | 63.0, 3.7, 0.0 |
| bf16 | fp32 | rounded | per_step | 1.24e-03 | 1.57e-03 | 1.24e-03 | 1.00 | 63.0, 3.7, 0.0 |
| bf16 | fp32 | rounded | deferred | 1.24e-03 | 1.57e-03 | 1.24e-03 | 1.00 | 63.0, 3.7, 0.0 |
| bf16 | fp32 | fp32 | per_step | 3.14e-07 | 2.68e-07 | 2.68e-07 | 0.85 | 63.0, 3.7, 0.0 |
| bf16 | fp32 | fp32 | deferred | 2.64e-07 | 2.32e-07 | 2.49e-07 | 0.95 | 63.0, 3.7, 0.0 |
| bf16 | bf16 | rounded | per_step | 1.74e-02 | 1.83e-02 | 1.67e-02 | 0.96 | 63.0, 3.6, 0.0 |
| bf16 | bf16 | rounded | deferred | 1.37e-02 | 1.62e-02 | 1.58e-02 | 1.15 | 63.0, 3.6, 0.0 |
| bf16 | bf16 | fp32 | per_step | 1.73e-02 | 1.81e-02 | 1.68e-02 | 0.97 | 63.0, 3.6, 0.0 |
| bf16 | bf16 | fp32 | deferred | 1.37e-02 | 1.61e-02 | 1.58e-02 | 1.15 | 63.0, 3.6, 0.0 |

## T4 sweep C: key order, N=4096 (T_c=64), sigma=3.0

| inputs | acc | P~ | normalise | descending | random | ascending | asc/desc | rescales/row (asc, rand, desc) |
|---|---|---|---|---|---|---|---|---|
| fp16 | fp32 | rounded | per_step | 1.06e-04 | 2.66e-05 | 1.06e-04 | 1.00 | 63.0, 3.7, 0.0 |
| fp16 | fp32 | rounded | deferred | 1.06e-04 | 2.66e-05 | 1.06e-04 | 1.00 | 63.0, 3.7, 0.0 |
| fp16 | fp32 | fp32 | per_step | 5.42e-07 | 4.85e-07 | 4.08e-07 | 0.75 | 63.0, 3.7, 0.0 |
| fp16 | fp32 | fp32 | deferred | 5.10e-07 | 4.66e-07 | 4.09e-07 | 0.80 | 63.0, 3.7, 0.0 |
| fp16 | fp16 | rounded | per_step | 2.45e-03 | 2.62e-03 | 6.90e-04 | 0.28 | 63.0, 3.7, 0.0 |
| fp16 | fp16 | rounded | deferred | 2.31e-03 | 2.39e-03 | 6.90e-04 | 0.30 | 63.0, 3.7, 0.0 |
| fp16 | fp16 | fp32 | per_step | 2.43e-03 | 2.62e-03 | 6.80e-04 | 0.28 | 63.0, 3.7, 0.0 |
| fp16 | fp16 | fp32 | deferred | 2.30e-03 | 2.39e-03 | 6.80e-04 | 0.30 | 63.0, 3.7, 0.0 |
| bf16 | fp32 | rounded | per_step | 8.18e-04 | 2.13e-04 | 8.18e-04 | 1.00 | 63.0, 3.7, 0.0 |
| bf16 | fp32 | rounded | deferred | 8.18e-04 | 2.13e-04 | 8.18e-04 | 1.00 | 63.0, 3.7, 0.0 |
| bf16 | fp32 | fp32 | per_step | 4.69e-07 | 4.02e-07 | 3.16e-07 | 0.67 | 63.0, 3.7, 0.0 |
| bf16 | fp32 | fp32 | deferred | 4.35e-07 | 3.81e-07 | 3.16e-07 | 0.73 | 63.0, 3.7, 0.0 |
| bf16 | bf16 | rounded | per_step | 1.69e-02 | 2.11e-02 | 5.13e-03 | 0.30 | 63.0, 3.6, 0.0 |
| bf16 | bf16 | rounded | deferred | 1.58e-02 | 1.97e-02 | 5.13e-03 | 0.32 | 63.0, 3.6, 0.0 |
| bf16 | bf16 | fp32 | per_step | 1.69e-02 | 2.11e-02 | 5.07e-03 | 0.30 | 63.0, 3.6, 0.0 |
| bf16 | bf16 | fp32 | deferred | 1.58e-02 | 1.97e-02 | 5.06e-03 | 0.32 | 63.0, 3.6, 0.0 |

## T4 sweep C: key order, N=16384 (T_c=256), sigma=0.5

| inputs | acc | P~ | normalise | descending | random | ascending | asc/desc | rescales/row (asc, rand, desc) |
|---|---|---|---|---|---|---|---|---|
| fp16 | fp32 | rounded | per_step | 1.45e-04 | 1.91e-04 | 1.45e-04 | 1.00 | 255.0, 4.9, 0.0 |
| fp16 | fp32 | rounded | deferred | 1.45e-04 | 1.91e-04 | 1.45e-04 | 1.00 | 255.0, 4.9, 0.0 |
| fp16 | fp32 | fp32 | per_step | 5.72e-07 | 4.68e-07 | 5.52e-07 | 0.97 | 255.0, 4.9, 0.0 |
| fp16 | fp32 | fp32 | deferred | 4.83e-07 | 3.95e-07 | 5.14e-07 | 1.06 | 255.0, 4.9, 0.0 |
| fp16 | fp16 | rounded | per_step | 4.26e-03 | 3.79e-03 | 6.03e-03 | 1.41 | 255.0, 4.9, 0.0 |
| fp16 | fp16 | rounded | deferred | 3.32e-03 | 3.18e-03 | 5.82e-03 | 1.76 | 255.0, 4.9, 0.0 |
| fp16 | fp16 | fp32 | per_step | 4.27e-03 | 3.80e-03 | 6.01e-03 | 1.41 | 255.0, 4.9, 0.0 |
| fp16 | fp16 | fp32 | deferred | 3.32e-03 | 3.17e-03 | 5.82e-03 | 1.75 | 255.0, 4.9, 0.0 |
| bf16 | fp32 | rounded | per_step | 1.15e-03 | 1.53e-03 | 1.15e-03 | 1.00 | 255.0, 4.9, 0.0 |
| bf16 | fp32 | rounded | deferred | 1.15e-03 | 1.53e-03 | 1.15e-03 | 1.00 | 255.0, 4.9, 0.0 |
| bf16 | fp32 | fp32 | per_step | 5.62e-07 | 4.73e-07 | 5.57e-07 | 0.99 | 255.0, 4.9, 0.0 |
| bf16 | fp32 | fp32 | deferred | 4.74e-07 | 4.01e-07 | 5.25e-07 | 1.11 | 255.0, 4.9, 0.0 |
| bf16 | bf16 | rounded | per_step | 1.55e-01 | 8.11e-02 | 4.16e-02 | 0.27 | 255.0, 4.8, 0.0 |
| bf16 | bf16 | rounded | deferred | 1.54e-01 | 7.93e-02 | 3.63e-02 | 0.24 | 255.0, 4.8, 0.0 |
| bf16 | bf16 | fp32 | per_step | 1.55e-01 | 8.12e-02 | 4.18e-02 | 0.27 | 255.0, 4.8, 0.0 |
| bf16 | bf16 | fp32 | deferred | 1.54e-01 | 7.92e-02 | 3.64e-02 | 0.24 | 255.0, 4.8, 0.0 |

## T4 sweep C: key order, N=16384 (T_c=256), sigma=3.0

| inputs | acc | P~ | normalise | descending | random | ascending | asc/desc | rescales/row (asc, rand, desc) |
|---|---|---|---|---|---|---|---|---|
| fp16 | fp32 | rounded | per_step | 1.00e-04 | 1.62e-05 | 1.00e-04 | 1.00 | 255.0, 4.9, 0.0 |
| fp16 | fp32 | rounded | deferred | 1.00e-04 | 1.62e-05 | 1.00e-04 | 1.00 | 255.0, 4.9, 0.0 |
| fp16 | fp32 | fp32 | per_step | 7.94e-07 | 6.36e-07 | 4.42e-07 | 0.56 | 255.0, 4.9, 0.0 |
| fp16 | fp32 | fp32 | deferred | 6.95e-07 | 5.59e-07 | 4.42e-07 | 0.64 | 255.0, 4.9, 0.0 |
| fp16 | fp16 | rounded | per_step | 7.69e-03 | 4.88e-03 | 8.66e-04 | 0.11 | 255.0, 4.9, 0.0 |
| fp16 | fp16 | rounded | deferred | 7.42e-03 | 4.31e-03 | 8.67e-04 | 0.12 | 255.0, 4.9, 0.0 |
| fp16 | fp16 | fp32 | per_step | 7.68e-03 | 4.87e-03 | 8.62e-04 | 0.11 | 255.0, 4.9, 0.0 |
| fp16 | fp16 | fp32 | deferred | 7.42e-03 | 4.31e-03 | 8.61e-04 | 0.12 | 255.0, 4.9, 0.0 |
| bf16 | fp32 | rounded | per_step | 8.02e-04 | 1.27e-04 | 8.02e-04 | 1.00 | 255.0, 4.9, 0.0 |
| bf16 | fp32 | rounded | deferred | 8.02e-04 | 1.27e-04 | 8.02e-04 | 1.00 | 255.0, 4.9, 0.0 |
| bf16 | fp32 | fp32 | per_step | 7.55e-07 | 5.71e-07 | 3.39e-07 | 0.45 | 255.0, 4.9, 0.0 |
| bf16 | fp32 | fp32 | deferred | 6.63e-07 | 5.23e-07 | 3.39e-07 | 0.51 | 255.0, 4.9, 0.0 |
| bf16 | bf16 | rounded | per_step | 4.18e-02 | 8.34e-02 | 6.60e-03 | 0.16 | 255.0, 4.8, 0.0 |
| bf16 | bf16 | rounded | deferred | 4.05e-02 | 8.22e-02 | 6.59e-03 | 0.16 | 255.0, 4.8, 0.0 |
| bf16 | bf16 | fp32 | per_step | 4.19e-02 | 8.34e-02 | 6.58e-03 | 0.16 | 255.0, 4.8, 0.0 |
| bf16 | bf16 | fp32 | deferred | 4.06e-02 | 8.22e-02 | 6.57e-03 | 0.16 | 255.0, 4.8, 0.0 |

## T5 sweep D: accumulator overflow (near-uniform attention, V ~ N(mu, 1), B_c=64, seed 0)

| N | mu | config | per_step | deferred |
|---|---|---|---|---|
| 4096 | 0.0 | fp16/acc=fp16 | 1.93e-03 | 1.61e-03 |
| 4096 | 0.0 | fp16/acc=fp32 | 2.07e-04 | 2.07e-04 |
| 4096 | 0.0 | bf16/acc=bf16 | 2.57e-02 | 2.44e-02 |
| 4096 | 1.0 | fp16/acc=fp16 | 1.76e-03 | 1.35e-03 |
| 4096 | 1.0 | fp16/acc=fp32 | 4.58e-06 | 4.58e-06 |
| 4096 | 1.0 | bf16/acc=bf16 | 2.66e-02 | 2.28e-02 |
| 4096 | 4.0 | fp16/acc=fp16 | 1.86e-03 | 1.36e-03 |
| 4096 | 4.0 | fp16/acc=fp32 | 3.31e-06 | 3.31e-06 |
| 4096 | 4.0 | bf16/acc=bf16 | 1.53e-02 | 9.93e-03 |
| 4096 | 16.0 | fp16/acc=fp16 | 2.04e-03 | 1.22e-03 |
| 4096 | 16.0 | fp16/acc=fp32 | 3.22e-06 | 3.22e-06 |
| 4096 | 16.0 | bf16/acc=bf16 | 1.02e-02 | 5.35e-03 |
| 16384 | 0.0 | fp16/acc=fp16 | 6.30e-03 | 5.96e-03 |
| 16384 | 0.0 | fp16/acc=fp32 | 1.89e-04 | 1.89e-04 |
| 16384 | 0.0 | bf16/acc=bf16 | 1.12e-01 | 1.11e-01 |
| 16384 | 1.0 | fp16/acc=fp16 | 6.65e-03 | 5.80e-03 |
| 16384 | 1.0 | fp16/acc=fp32 | 2.27e-06 | 2.26e-06 |
| 16384 | 1.0 | bf16/acc=bf16 | 6.65e-02 | 5.53e-02 |
| 16384 | 4.0 | fp16/acc=fp16 | 5.78e-03 | 3.66e-03 |
| 16384 | 4.0 | fp16/acc=fp32 | 1.64e-06 | 1.62e-06 |
| 16384 | 4.0 | bf16/acc=bf16 | 3.36e-02 | 1.61e-02 |
| 16384 | 16.0 | fp16/acc=fp16 | **inf/NaN** | **inf/NaN** |
| 16384 | 16.0 | fp16/acc=fp32 | 1.61e-06 | 1.58e-06 |
| 16384 | 16.0 | bf16/acc=bf16 | 1.75e-02 | 5.93e-03 |
| 65536 | 0.0 | fp16/acc=fp16 | 5.58e-02 | 5.56e-02 |
| 65536 | 0.0 | fp16/acc=fp32 | 2.07e-04 | 2.07e-04 |
| 65536 | 0.0 | bf16/acc=bf16 | 1.86e+00 | 1.86e+00 |
| 65536 | 1.0 | fp16/acc=fp16 | 4.31e-02 | 3.82e-02 |
| 65536 | 1.0 | fp16/acc=fp32 | 1.35e-06 | 1.25e-06 |
| 65536 | 1.0 | bf16/acc=bf16 | 2.09e-01 | 2.08e-01 |
| 65536 | 4.0 | fp16/acc=fp16 | **inf/NaN** | **inf/NaN** |
| 65536 | 4.0 | fp16/acc=fp32 | 1.10e-06 | 9.81e-07 |
| 65536 | 4.0 | bf16/acc=bf16 | 3.80e-03 | 4.47e-03 |
| 65536 | 16.0 | fp16/acc=fp16 | **inf/NaN** | **inf/NaN** |
| 65536 | 16.0 | fp16/acc=fp32 | 1.08e-06 | 9.62e-07 |
| 65536 | 16.0 | bf16/acc=bf16 | 2.38e-03 | 2.05e-03 |

## T6 sweep E: random-order error / ascending-order error, acc=fp32, P~ rounded, N=4096

(<1: random order more accurate.)

| inputs | sigma | B_c=16 | B_c=64 | B_c=256 | B_c=1024 | B_c=4096 |
|---|---|---|---|---|---|---|
| fp16 | 0.5 | 1.23 | 1.27 | 1.19 | 1.06 | 1.00 |
| fp16 | 1.0 | 0.85 | 0.96 | 0.96 | 0.97 | 1.00 |
| fp16 | 3.0 | 0.14 | 0.26 | 0.44 | 0.68 | 1.00 |
| fp16 | 10.0 | 0.05 | 0.15 | 0.27 | 0.53 | 1.00 |
| bf16 | 0.5 | 1.26 | 1.28 | 1.20 | 1.05 | 1.00 |
| bf16 | 1.0 | 0.84 | 0.95 | 0.97 | 0.97 | 1.00 |
| bf16 | 3.0 | 0.14 | 0.26 | 0.43 | 0.70 | 1.00 |
| bf16 | 10.0 | 0.04 | 0.14 | 0.27 | 0.55 | 1.00 |

## T7 max abs error of logsumexp L (needed by the backward pass), sweep A, B_c=64

| sigma | inputs | acc | N=256 | N=4096 | N=16384 | N=131072 |
|---|---|---|---|---|---|---|
| 1.0 | fp16 | fp32 | 4.71e-07 | 9.74e-07 | 1.22e-06 | 2.36e-06 |
| 1.0 | fp16 | fp16 | 1.38e-03 | 2.96e-03 | 6.27e-03 | 1.48e-01 |
| 1.0 | bf16 | fp32 | 4.44e-07 | 9.69e-07 | 1.26e-06 | 2.29e-06 |
| 1.0 | bf16 | bf16 | 1.26e-02 | 2.59e-02 | 1.57e-01 | 1.73e+00 |
| 3.0 | fp16 | fp32 | 1.17e-06 | 1.08e-06 | 1.48e-06 | 2.48e-06 |
| 3.0 | fp16 | fp16 | 3.71e-03 | 5.11e-03 | 1.53e-02 | 1.19e-01 |
| 3.0 | bf16 | fp32 | 1.01e-06 | 9.87e-07 | 1.27e-06 | 2.92e-06 |
| 3.0 | bf16 | bf16 | 3.46e-02 | 5.12e-02 | 1.58e-01 | 7.73e-01 |
| 10.0 | fp16 | fp32 | 5.47e-06 | 6.12e-06 | 6.51e-06 | 1.01e-05 |
| 10.0 | fp16 | fp16 | 1.55e-02 | 1.58e-02 | 1.65e-02 | 1.90e-02 |
| 10.0 | bf16 | fp32 | 4.59e-06 | 4.81e-06 | 5.21e-06 | 9.31e-06 |
| 10.0 | bf16 | bf16 | 1.26e-01 | 1.24e-01 | 1.27e-01 | 1.27e-01 |

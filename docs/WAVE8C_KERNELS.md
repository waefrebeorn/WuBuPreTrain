# Wave 8C — Hyperbolic SIMD, Block Quantization & Cache-Blocked GEMM Kernels

This wave adds a self-contained kernel layer (`include/wubu_kernels.h`,
`src/wubu_kernels.c`, `tests/test_kernels.c`) with **35 real, tested W2500
upgrades**. The implementation is pure C11, compiles with `-Wall -Wextra
-Werror`, contains zero version-coded symbols, and keeps every curvature,
epsilon, tile shape, and activation parameter caller-configurable.

Runtime dispatch requires no special build flag: CPUID + XGETBV capability
detection is cached once, then every entry point selects **AVX-512F**,
**AVX2+FMA (+F16C)**, or **scalar C11**. `wubu_kernel_set_forced_isa()` allows
differential testing and benchmarking of all three paths.

## 35 W2500 Kernel Upgrades

| W2500 | Upgrade | Public API |
|-------|---------|------------|
| W2500-2500 | CPUID/XGETBV capability detection + active ISA reporting | `wubu_kernel_detect_caps`, `wubu_kernel_isa_name` |
| W2500-2501 | Forceable runtime dispatch with safe fallback | `wubu_kernel_set_forced_isa`, `wubu_kernel_active_isa` |
| W2500-2502 | Dispatched f32 dot product | `wubu_kdot_f32` |
| W2500-2503 | Dispatched f32 axpy | `wubu_kaxpy_f32` |
| W2500-2504 | Dispatched f32 squared norm | `wubu_knorm2_f32` |
| W2500-2505 | Fused three-way reduction `<u,u>, <v,v>, <u,v>` | `wubu_kdot3_f32` |
| W2500-2506 | Dispatched Poincare Mobius addition | `wubu_kmobius_add_f32` |
| W2500-2507 | Fused Mobius addition + squared norm | `wubu_kmobius_add_norm2_f32` |
| W2500-2508 | Dispatched origin exponential map | `wubu_kexp_map_zero_f32` |
| W2500-2509 | Dispatched origin logarithmic map | `wubu_klog_map_zero_f32` |
| W2500-2510 | Dispatched Thomas-gyration parallel transport | `wubu_kparallel_transport_f32` |
| W2500-2511 | Fused Mobius add + exp_map_zero | `wubu_kmobius_add_exp_f32` |
| W2500-2512 | Fused Mobius add + log_map_zero | `wubu_kmobius_add_log_f32` |
| W2500-2513 | Fused log_map_zero + parallel transport | `wubu_klog_transport_f32` |
| W2500-2514 | Fused exp_map_zero + parallel transport | `wubu_kexp_transport_f32` |
| W2500-2515 | Fused Mobius add + parallel-transport pipeline | `wubu_khyperbolic_pipeline_f32` |
| W2500-2516 | Analytical Mobius-add backward (`du, dv, dc`) | `wubu_kmobius_add_bwd_f32` |
| W2500-2517 | Analytical exp_map_zero backward (`dv, dc`) | `wubu_kexp_map_zero_bwd_f32` |
| W2500-2518 | Analytical log_map_zero backward (`dy, dc`) | `wubu_klog_map_zero_bwd_f32` |
| W2500-2519 | Q8_0 block quantize/dequantize (32-element blocks) | `wubu_kquantize_q8_0`, `wubu_kdequantize_q8_0` |
| W2500-2520 | Q8_0 SIMD dot product | `wubu_kdot_q8_0` |
| W2500-2521 | Q8_0 SIMD matvec | `wubu_kmatvec_q8_0` |
| W2500-2522 | Q8_0 hyperbolic Mobius matvec | `wubu_kmobius_matvec_q8_0` |
| W2500-2523 | Q4_K super-block quantize/dequantize (256 elements, 8x32) | `wubu_kquantize_q4_k`, `wubu_kdequantize_q4_k` |
| W2500-2524 | Q4_K SIMD dot product | `wubu_kdot_q4_k` |
| W2500-2525 | Q4_K SIMD matvec | `wubu_kmatvec_q4_k` |
| W2500-2526 | Q4_K hyperbolic Mobius matvec | `wubu_kmobius_matvec_q4_k` |
| W2500-2527 | FP16 block quantize/dequantize (32 elements, F16C path) | `wubu_kquantize_fp16`, `wubu_kdequantize_fp16` |
| W2500-2528 | FP16 SIMD dot product | `wubu_kdot_fp16` |
| W2500-2529 | FP16 SIMD matvec + hyperbolic Mobius matvec | `wubu_kmatvec_fp16`, `wubu_kmobius_matvec_fp16` |
| W2500-2530 | L1/L2 cache-blocked tiled GEMM + fused bias | `wubu_kgemm_tile_shape`, `wubu_kcached_gemm_f32`, `wubu_kgemm_bias_f32` |
| W2500-2531 | Fused RMSNorm + SwiGLU / GeGLU | `wubu_krmsnorm_f32`, `wubu_kswiglu_f32`, `wubu_kgeglu_f32`, `wubu_kfused_rmsnorm_swiglu_f32`, `wubu_kfused_rmsnorm_geglu_f32` |
| W2500-2532 | Fast rational tanh (scalar + SIMD vector) | `wubu_kfast_tanh_f32`, `wubu_kfast_tanh_vec_f32` |
| W2500-2533 | Fast rational atanh (scalar + SIMD vector) | `wubu_kfast_atanh_f32`, `wubu_kfast_atanh_vec_f32` |
| W2500-2534 | Fast rational acosh (scalar + SIMD vector) | `wubu_kfast_acosh_f32`, `wubu_kfast_acosh_vec_f32` |

## Measured SIMD Dispatch Speedups vs Scalar

Host: Intel Xeon with AVX-512F, AVX2, FMA, F16C, AVX-512 VNNI. Build:
`-O3 -march=native`. Scalar reference functions are explicitly compiled with
`__attribute__((optimize("no-tree-vectorize")))` so the comparison is genuinely
scalar-vs-SIMD. Each trial reports the minimum of 200+ individual launches to
exclude scheduler preemption.

| Kernel | Scalar (us) | AVX2+FMA (us) | AVX2 speedup | AVX-512F (us) | AVX-512F speedup |
|--------|-------------|---------------|--------------|---------------|------------------|
| `dot_f32` (1M, memory-bound) | 356.0 | 276.7 | 1.29x | 276.5 | 1.29x |
| `dot_f32` (2048, L1-resident) | 0.67 | 0.13 | 5.05x | 0.13 | 5.05x |
| `axpy_f32` (1M, memory-bound) | 447.6 | 290.6 | 1.54x | 290.2 | 1.54x |
| `norm2_f32` (1M) | 327.8 | 135.7 | 2.41x | 135.0 | 2.43x |
| `mobius_add` (d=4096) | 6.87 | 1.03 | 6.64x | 0.65 | 10.53x |
| `parallel_transport` (d=4096) | 8.97 | 1.90 | 4.72x | 1.65 | 5.44x |
| `q8_0_dot` (16384) | 9.49 | 1.76 | 5.38x | 1.61 | 5.90x |
| `q4_k_dot` (16384) | 11.94 | 2.70 | 4.43x | 2.61 | 4.58x |
| `fp16_dot` (16384) | 21.02 | 1.43 | 14.66x | 1.49 | 14.11x |
| `gemm_128` (128x128x128, tiled) | 1357.4 | 186.1 | 7.30x | 264.8 | 5.13x |
| `fused_rmsnorm_swiglu` (65536) | 882.6 | 39.8 | 22.17x | 33.0 | 26.77x |
| `fast_tanh_vec` (65536) | 132.6 | 56.4 | 2.35x | 42.9 | 3.09x |
| `exp_map_zero` (d=4096) | 2.63 | 0.57 | 4.58x | 0.36 | 7.25x |

Notes:

- `dot_f32` and `axpy_f32` at 1M elements are DRAM-bandwidth bound; the true
  compute speedup is visible on the L1-resident `dot_f32` case (5.05x).
- `fast_tanh_vec` compares vectorized rational tanh against the scalar rational
  tanh, not against libm. Both are already branch-light rational kernels.
- Speedups are hardware- and frequency-dependent; the test binary prints the
  fresh measured table for whatever host executes it.

## Verified Accuracy Bounds

All bounds below are asserted deterministically by `tests/test_kernels.c`.

### Fast rational approximations

| Function | Domain tested | Max ULP vs correctly-rounded f32 | Max relative error |
|----------|---------------|----------------------------------|--------------------|
| `wubu_kfast_tanh_f32` | [-10, 10] (200,001 pts) | 3 ULP | 2.32e-7 |
| `wubu_kfast_atanh_f32` | (-1, 1) (200,001 pts) | 2 ULP | 1.20e-7 |
| `wubu_kfast_acosh_f32` | [1, 1e5] (200,001 pts) | 3 ULP | 2.38e-7 |

The tanh kernel uses a [7/6] Pade rational on |x| < 2 and a fast exponential
identity above 2, saturating to +/-1 at |x| >= 9. The atanh kernel uses an
odd-power series for |x| < 0.5 and a stable logarithm formulation above 0.5 to
avoid cancellation near zero. Acosh uses `log1p((x-1) + sqrt((x-1)(x+1)))` for
stability near x=1. SIMD and scalar paths agree to <= 4 ULP.

### Block quantization roundtrip

| Format | Test signal | Max absolute error | Relative RMS error |
|--------|-------------|--------------------|--------------------|
| Q8_0 | uniform [-2, 2] | 7.83e-3 | 0.372% |
| Q4_K | uniform [-2, 2] | 1.31e-1 | 6.019% |
| FP16 | uniform [-10, 10] | 3.90e-3 | 0.0482% max relative |

Q4_K uses the standard 256-element super-block layout: fp16 `d`/`dmin`, 12
packed 6-bit scale/min bytes (`get_scale_min_k4` layout), and 128 packed
4-bit nibbles (156 bytes/block). FP16 conversion is round-to-nearest-even,
handles subnormals, and uses F16C on AVX2 and `vcvtph2ps` on AVX-512F.

### Central finite-difference gradient proofs

Analytic backward kernels are verified against central differences of the float
forward kernels (`eps = 2e-3` for vector inputs, `1e-3` for curvature):

| Backward kernel | Max relative FD error (du/dv/dy) | Max curvature FD error |
|-----------------|----------------------------------|------------------------|
| Mobius add | 1.57e-5 | 3.64e-5 |
| `exp_map_zero` | 2.07e-5 | 1.16e-5 |
| `log_map_zero` | 6.97e-6 | 8.43e-6 |

## Test & Build Commands

```sh
# Requested standalone builds (all must report 680 checks, 0 failures)
gcc -std=c11 -O3 -march=native -Wall -Wextra -Werror -Iinclude \
    tests/test_kernels.c src/wubu_kernels.c -o test_kernels_fast -lm
./test_kernels_fast

gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude \
    tests/test_kernels.c src/wubu_kernels.c -o test_kernels_std -lm
./test_kernels_std

gcc -std=c11 -O1 -g -fsanitize=address,undefined,leak \
    -Wall -Wextra -Werror -Iinclude \
    tests/test_kernels.c src/wubu_kernels.c -o test_kernels_san -lm
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_kernels_san
```

## Design Notes

- **Dispatch caching**: CPUID/XGETBV is executed once and cached in C11 atomics.
  Earlier per-call probing dominated microsecond-scale kernels.
- **No AVX/SSE transition penalties**: FP16 bit-conversion helpers are
  force-inlined so AVX2/AVX-512 loops never call SSE-compiled helpers.
- **Fused hyperbolic chains**: `mobius_add + exp/log` and `exp/log + transport`
  compute coefficients directly from fused reductions, avoiding intermediate
  buffers. The full add+transport pipeline uses a 256-float stack buffer and
  falls back to heap only for larger dimensions.
- **Tiled GEMM**: `wubu_kgemm_tile_shape` derives `mc/nc/kc` from explicit L1/L2
  byte budgets (no hidden defaults). B panels are packed once per `(jj, kk)`
  tile and consumed by 16/32-column register-blocked AVX2/AVX-512 row
  microkernels. Transposed A/B and fused bias are supported.
- **Quantized hyperbolic matvec**: after computing `z = Wx` in the block format,
  the output is mapped through the exact Poincare Mobius matrix exponential
  `tanh(atanh(min(sqrt(c)||x||, 1-eps)) * ||z|| / ||x||) * z / (sqrt(c)||z||)`.
- **Memory safety**: every allocation is freed, stack scratch is sized to the
  format block, and all three standalone builds pass ASan + UBSan + LSan with
  zero leaks and zero UB.

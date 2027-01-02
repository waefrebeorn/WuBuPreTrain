# WuBuRegister Kernel Hot Paths and Strict Regression Suite

`src/wubu_register.c` (Level 0 of Plato's Key) packs values into 64-bit
registers and exposes exact IEEE-754 f16 conversion, group quantization, and
quantized matvec kernels used for weight storage. This note records the
measured improvement to the two slowest kernels (ternary 2-bit and Q4_0
block-32) and the dedicated regression suite (`tests/test_register.c`,
`make test_register`).

## Measured before / after

Single-core, `gcc -std=c11 -O3 -march=native`, 64 rows x 1024 columns, median
of 5 runs, 20,000 matvec iterations per timing (same binary and data before and
after the change):

| Kernel | Before | After | Speedup | Throughput (packed bytes) |
|---|---:|---:|---:|---:|
| `wubu_ternary_matvec_avx2` | 12,600 ns | 5,350 ns | 2.35x | 1.3 -> 3.0 GB/s |
| `wubu_q4_0_matvec_simd` | 11,200 ns | 7,600 ns | 1.47x | 3.6 -> 5.4 GB/s |
| `wubu_int8_matvec_simd` (unchanged) | 1,560 ns | 1,560 ns | 1.00x | 42.1 GB/s |
| scalar f32 GEMV reference (same shape) | 39,000 ns | 39,000 ns | - | 6.7 GB/s |

The optimized ternary kernel is ~7.3x faster than the scalar f32 GEMV and the
Q4_0 kernel ~5.1x; both stay behind the VNNI int8 kernel, which uses
`vpdpbusd` on 64 weights per instruction.

## What changed

- **Ternary 2-bit matvec (`WUBU_REG_TARGET_AVX512_BMI2`)** — each 32-bit word
  of the existing packed layout holds 16 trits. BMI2 `pext` extracts the two
  bitplanes directly (`0x55555555` / `0xAAAAAAAA`), giving the 16-bit `+1`
  (`01`) and `-1` (`11`) masks without a code->float conversion or multiply.
  The inner loop is two masked 512-bit adds into separate positive/negative
  accumulators, reduced once per row. This mirrors the bitplane-mask ternary
  kernel structure used by state-of-the-art CPU ternary engines (e.g.
  `ternary_kernel.c`: "no multiplication at all — just masked add/subtract")
  while keeping the existing 2-bit-packed row layout. Dispatch requires
  `avx512f + bmi2`; otherwise the previous AVX2 or scalar path runs unchanged.
- **Q4_0 block-32 matvec (AVX-512 and AVX2)** — the old loops reduced every
  32-weight block horizontally, creating a serial dependency per block. The
  new loops keep four (AVX-512) / two (AVX2) independent vector accumulators
  across blocks, fold the block scale into the activation vector before the
  FMA, and perform a single horizontal reduction per row. Block scales are
  still validated per block; partial tail blocks still use the scalar oracle.
- No API, layout, or header changes. Scalar fallbacks remain the exact
  reference.

## Consolidated f16 ladder and `--f16-register` fast path

`include/wubu_f16_bits.h` is now the single owner of the register-stacking
integer f16 ladder: `wubu_f32_bits_from_f16`,
`wubu_f16_from_f32_bits`, the branchless `wubu_f16_bits_from_f32_fast`, the
f16 <-> f64 / binary128 rungs, explicit `wubu_f16_from_bytes` /
`wubu_f16_to_bytes` byte-order helpers, the 16-bit slot container helpers and
the 8-lane widen/pack helpers (F16C `_mm256_cvtph_ps` / `_mm256_cvtps_ph` with
scalar fallbacks). `src/wubu_register.c` includes it instead of carrying a
private copy.

`wubu_reg_pack4_f16` and `wubu_reg_dot_f16` use the fast path when the runtime
toggle `wubu_register_f16_fast()` is on (default on; live CLI
`--f16-register` / `--no-f16-register`, `WuBuConfig.f16_register`, default 1 per
the ALL-DESIGNS-ON order). The toggle is thread-local and is set once at
`wubu_init()` from the model config, so it is not mutated as a side effect of a
forward call and concurrent models cannot race. Both the 4-lane pack path
(`wubu_f16_pack8_dispatch`) and the dot path (`wubu_f16_widen8_dispatch`) go
through runtime CPUID-dispatched F16C helpers with scalar fallbacks; the public
inline wrappers in the header (`wubu_f16_widen8`, `wubu_f16_pack8`, and the
array variants) perform the same runtime check and never execute AVX2/F16C
instructions on a host without those features.

The packed f16 tiled GEMM is enabled in the live CPU trainer by the same config
(`tcfg.use_register_f16`). Note that this path is *not* bit-identical to the f32
GEMM: it rounds both operands to f16 before multiplying, so the output differs
from the f32 reference by the f16 quantization error (measured relative
deviation ~1e-4 on the shapes in `tests/test_wubu_tiling.c`, bounded by a 1e-3
relative regression check there, with the packed path itself matching the
f16-rounded reference GEMM to 1e-5). The CUDA trainer has no register-stack
consumer, so the flag is carried in the shared config and checkpoint KV but does
not change any CUDA kernel; this is recorded honestly rather than claiming a
CUDA speedup.

The fast encoder is bit-identical to the careful encoder over all 2^32 f32
patterns (`WUBU_F16_EXHAUSTIVE=1 ./test_register`). `tests/test_register.c`
covers the fast vs careful register pack path over 8M random f32, the widen
dispatch over all 65,536 f16 patterns, the `wubu_reg_dot_f16` fast vs careful
path over all 65,536 f16 patterns (including NaN, Inf, signed zero, subnormals
and overflow) plus random full-range register pairs and 8M finite lanes. The
F16C widen/pack helpers canonicalise signaling NaNs (the x86 quiet bit), which
the test allows for sNaN inputs only; finite, subnormal, infinity and QNaN
patterns match bit-for-bit.

Matched-token CPU A/B (seeds 42/43/44, 2,000,000 tokens/seed, per-domain
`data/wubu_val.txt` and FineWeb, `scripts/wubu_efficiency_pareto.py`, run on
the 5050 laptop host with `--gpu-backend cpu` because the CUDA trainer has no
register-stack consumer) is queued in `docs/NOW.md` under `## needs-gpu`; no
throughput or BPC win is claimed here.

## Verification

```
make -j2 all && make -j2 fast          # -Wall -Wextra -Werror
./scripts/check_all_headers.sh
make test_register                     # 229,196 assertions, 0 failures
./test_register
WUBU_F16_EXHAUSTIVE=1 ./test_register  # all 2^32 f32 patterns, 0 mismatches
make test_wubu_tiling && ./test_wubu_tiling
```

`tests/test_register.c` covers:

- all 65,536 f16 bit patterns against an independent `ldexp`-based reference,
  plus ties-to-even and overflow cases;
- 4x f16, 8x symmetric int8 and 8x asymmetric uint8 register pack/unpack error
  bounds and `wubu_reg_dot8_i8` / `wubu_reg_dot_f16` exact oracles;
- all five matvec kernels (`packed_f16`, `int8`, `u8_i8`, `ternary`, `q4_0`)
  against independent double-precision oracles over 23 edge widths
  (1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
  257, 1023, 1024, 1025), exercising the unrolled block loops, vector tails and
  scalar remainders;
- the Q4_0 quantizer error bound `|w - dequant| <= 0.5 * scale` on every
  weight and the ternary absmean/2-bit encoding fixture;
- NaN/Inf inputs, NULL/zero-shape guards, stacking byte contract and a
  pack->scale->unpack `wubu_nest_execute` round trip.

## Caveats

- Throughput was measured on one host with AVX-512F/BW and BMI2; the AVX2 and
  scalar paths are correct but were not timed separately after the change.
- The tuned kernels accumulate in float vector lanes (before, one accumulator
  per block, now per row), so results differ from the double-precision oracle
  at the ~1e-8 relative level; the strict suite bound is 1e-4 relative.
- The tuned kernels are library-level matvec implementations; the training
  front-end still calls the ternary *quantizer* only (see `src/wubu_model.c`).

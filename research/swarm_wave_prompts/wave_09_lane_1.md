# WuBu Swarm Wave Lane wave_09_lane_1

Wave: `wave_09`  |  Lane: 1  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_register.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0071 (P0, original wave 1)

- **File:** `src/wubu_register.c`
- **Weakness:** Packed register kernels each maintain independent packing conventions, so conversion and vector selection are not shared or cross-ISA tested. Boundary coverage for wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Unify packed layouts behind one descriptor and add differential tests across scalar, AVX2, and AVX-512 paths. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** all ISA paths agree within 1e-5 and the ternary path reaches >= 2x fp32 GEMV; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0072 (P0, original wave 1)

- **File:** `src/wubu_register.c`
- **Weakness:** Packed register kernels each maintain independent packing conventions, so conversion and vector selection are not shared or cross-ISA tested. No finite-value, norm, or epsilon guard exists around wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Unify packed layouts behind one descriptor and add differential tests across scalar, AVX2, and AVX-512 paths. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** all ISA paths agree within 1e-5 and the ternary path reaches >= 2x fp32 GEMV; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0861 (P0, original wave 1)

- **File:** `src/wubu_register.c`
- **Weakness:** Register-level pack and unpack helpers use independent rounding rules, causing cross-path accumulation mismatch. Boundary coverage for wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16 is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Unify rounding mode and add exhaustive 4-bit and 8-bit pattern parity tests. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% pattern parity over all 65,536 f16 bit patterns and <= 1 ULP max error; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0862 (P0, original wave 1)

- **File:** `src/wubu_register.c`
- **Weakness:** Register-level pack and unpack helpers use independent rounding rules, causing cross-path accumulation mismatch. No finite-value, norm, or epsilon guard exists around wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16 at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Unify rounding mode and add exhaustive 4-bit and 8-bit pattern parity tests. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** 100% pattern parity over all 65,536 f16 bit patterns and <= 1 ULP max error; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0073 (P0, original wave 2)

- **File:** `src/wubu_register.c`
- **Weakness:** Packed register kernels each maintain independent packing conventions, so conversion and vector selection are not shared or cross-ISA tested. There is no independent differential or brute-force oracle for wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd, so silent drift from the reference math is undetected.
- **Fix:** Unify packed layouts behind one descriptor and add differential tests across scalar, AVX2, and AVX-512 paths. Add finite-difference or brute-force reference tests for wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd over multiple seeds with tolerance assertions.
- **Metric target:** all ISA paths agree within 1e-5 and the ternary path reaches >= 2x fp32 GEMV; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0074 (P0, original wave 2)

- **File:** `src/wubu_register.c`
- **Weakness:** Packed register kernels each maintain independent packing conventions, so conversion and vector selection are not shared or cross-ISA tested. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd.
- **Fix:** Unify packed layouts behind one descriptor and add differential tests across scalar, AVX2, and AVX-512 paths. Add a deterministic fuzz corpus and fast regression fixture for wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd to scripts/wubu_regression_eval.sh.
- **Metric target:** all ISA paths agree within 1e-5 and the ternary path reaches >= 2x fp32 GEMV; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0863 (P0, original wave 2)

- **File:** `src/wubu_register.c`
- **Weakness:** Register-level pack and unpack helpers use independent rounding rules, causing cross-path accumulation mismatch. There is no independent differential or brute-force oracle for wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16, so silent drift from the reference math is undetected.
- **Fix:** Unify rounding mode and add exhaustive 4-bit and 8-bit pattern parity tests. Add finite-difference or brute-force reference tests for wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16 over multiple seeds with tolerance assertions.
- **Metric target:** 100% pattern parity over all 65,536 f16 bit patterns and <= 1 ULP max error; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0864 (P0, original wave 2)

- **File:** `src/wubu_register.c`
- **Weakness:** Register-level pack and unpack helpers use independent rounding rules, causing cross-path accumulation mismatch. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16.
- **Fix:** Unify rounding mode and add exhaustive 4-bit and 8-bit pattern parity tests. Add a deterministic fuzz corpus and fast regression fixture for wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16 to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% pattern parity over all 65,536 f16 bit patterns and <= 1 ULP max error; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0075 (P1, original wave 3)

- **File:** `src/wubu_register.c`
- **Weakness:** Packed register kernels each maintain independent packing conventions, so conversion and vector selection are not shared or cross-ISA tested. The wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Unify packed layouts behind one descriptor and add differential tests across scalar, AVX2, and AVX-512 paths. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** all ISA paths agree within 1e-5 and the ternary path reaches >= 2x fp32 GEMV; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0076 (P1, original wave 3)

- **File:** `src/wubu_register.c`
- **Weakness:** Packed register kernels each maintain independent packing conventions, so conversion and vector selection are not shared or cross-ISA tested. The wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Unify packed layouts behind one descriptor and add differential tests across scalar, AVX2, and AVX-512 paths. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** all ISA paths agree within 1e-5 and the ternary path reaches >= 2x fp32 GEMV; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

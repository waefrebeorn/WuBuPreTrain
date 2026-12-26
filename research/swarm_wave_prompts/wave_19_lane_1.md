# WuBu Swarm Wave Lane wave_19_lane_1

Wave: `wave_19`  |  Lane: 1  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_register.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0865 (P1, original wave 3)

- **File:** `src/wubu_register.c`
- **Weakness:** Register-level pack and unpack helpers use independent rounding rules, causing cross-path accumulation mismatch. The wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16 hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Unify rounding mode and add exhaustive 4-bit and 8-bit pattern parity tests. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** 100% pattern parity over all 65,536 f16 bit patterns and <= 1 ULP max error; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0866 (P1, original wave 3)

- **File:** `src/wubu_register.c`
- **Weakness:** Register-level pack and unpack helpers use independent rounding rules, causing cross-path accumulation mismatch. The wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16 path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Unify rounding mode and add exhaustive 4-bit and 8-bit pattern parity tests. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** 100% pattern parity over all 65,536 f16 bit patterns and <= 1 ULP max error; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0077 (P1, original wave 4)

- **File:** `src/wubu_register.c`
- **Weakness:** Packed register kernels each maintain independent packing conventions, so conversion and vector selection are not shared or cross-ISA tested. Only an f32 path exists for wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Unify packed layouts behind one descriptor and add differential tests across scalar, AVX2, and AVX-512 paths. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** all ISA paths agree within 1e-5 and the ternary path reaches >= 2x fp32 GEMV; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0078 (P1, original wave 4)

- **File:** `src/wubu_register.c`
- **Weakness:** Packed register kernels each maintain independent packing conventions, so conversion and vector selection are not shared or cross-ISA tested. Thresholds in wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Unify packed layouts behind one descriptor and add differential tests across scalar, AVX2, and AVX-512 paths. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** all ISA paths agree within 1e-5 and the ternary path reaches >= 2x fp32 GEMV; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0867 (P1, original wave 4)

- **File:** `src/wubu_register.c`
- **Weakness:** Register-level pack and unpack helpers use independent rounding rules, causing cross-path accumulation mismatch. Only an f32 path exists for wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Unify rounding mode and add exhaustive 4-bit and 8-bit pattern parity tests. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** 100% pattern parity over all 65,536 f16 bit patterns and <= 1 ULP max error; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0868 (P1, original wave 4)

- **File:** `src/wubu_register.c`
- **Weakness:** Register-level pack and unpack helpers use independent rounding rules, causing cross-path accumulation mismatch. Thresholds in wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16 are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Unify rounding mode and add exhaustive 4-bit and 8-bit pattern parity tests. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% pattern parity over all 65,536 f16 bit patterns and <= 1 ULP max error; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0079 (P2, original wave 5)

- **File:** `src/wubu_register.c`
- **Weakness:** Packed register kernels each maintain independent packing conventions, so conversion and vector selection are not shared or cross-ISA tested. The wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Unify packed layouts behind one descriptor and add differential tests across scalar, AVX2, and AVX-512 paths. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** all ISA paths agree within 1e-5 and the ternary path reaches >= 2x fp32 GEMV; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0080 (P2, original wave 5)

- **File:** `src/wubu_register.c`
- **Weakness:** Packed register kernels each maintain independent packing conventions, so conversion and vector selection are not shared or cross-ISA tested. State or configuration for wubu_packed_f16_matvec, wubu_int8_matvec_simd, wubu_ternary_matvec_avx2, wubu_q4_0_matvec_simd is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Unify packed layouts behind one descriptor and add differential tests across scalar, AVX2, and AVX-512 paths. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** all ISA paths agree within 1e-5 and the ternary path reaches >= 2x fp32 GEMV; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0869 (P2, original wave 5)

- **File:** `src/wubu_register.c`
- **Weakness:** Register-level pack and unpack helpers use independent rounding rules, causing cross-path accumulation mismatch. The wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16 path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Unify rounding mode and add exhaustive 4-bit and 8-bit pattern parity tests. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% pattern parity over all 65,536 f16 bit patterns and <= 1 ULP max error; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0870 (P2, original wave 5)

- **File:** `src/wubu_register.c`
- **Weakness:** Register-level pack and unpack helpers use independent rounding rules, causing cross-path accumulation mismatch. State or configuration for wubu_reg_pack4_f16, wubu_reg_pack8_i8, wubu_reg_pack8_u8_asym, wubu_reg_dot_f16 is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Unify rounding mode and add exhaustive 4-bit and 8-bit pattern parity tests. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 100% pattern parity over all 65,536 f16 bit patterns and <= 1 ULP max error; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

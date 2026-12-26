# WuBu Swarm Wave Lane wave_14_lane_5

Wave: `wave_14`  |  Lane: 5  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/wubu_ckpt_tool.py`
- `src/wubu_bitball.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0847 (P1, original wave 4)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Activation quantization is statically configured and precision planning ignores observed activation-range drift. Only an f32 path exists for wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add runtime range calibration, a per-layer precision plan, and f32 fallback for outlier layers. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** activation SNR >= 30 dB and 0 layer-level accuracy drop > 1%; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0848 (P1, original wave 4)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Activation quantization is statically configured and precision planning ignores observed activation-range drift. Thresholds in wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add runtime range calibration, a per-layer precision plan, and f32 fallback for outlier layers. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** activation SNR >= 30 dB and 0 layer-level accuracy drop > 1%; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0897 (P1, original wave 4)

- **File:** `scripts/wubu_ckpt_tool.py, src/wubu_bitball.c`
- **Weakness:** Checkpoint tooling can verify and inspect but cannot export quantized edge bundles or validate conversion equivalence. Only an f32 path exists for checkpoint verify, inspect, and quantized export path; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add BitBall export and import commands with roundtrip equivalence checks and manifest signing. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** export plus verify passes 100% and <= 50 ms verification for a 100 MB bundle; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0898 (P1, original wave 4)

- **File:** `scripts/wubu_ckpt_tool.py, src/wubu_bitball.c`
- **Weakness:** Checkpoint tooling can verify and inspect but cannot export quantized edge bundles or validate conversion equivalence. Thresholds in checkpoint verify, inspect, and quantized export path are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add BitBall export and import commands with roundtrip equivalence checks and manifest signing. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** export plus verify passes 100% and <= 50 ms verification for a 100 MB bundle; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0947 (P1, original wave 4)

- **File:** `scripts/wubu_ckpt_tool.py`
- **Weakness:** Checkpoint verification checks structure but does not recompute tensor hashes, audit metadata consistency, or detect silent truncation. The checkpoint verify, manifest, overlap, inspect output has no compact machine-readable form, forcing verbose text logs and fragile parsing.
- **Fix:** Add per-tensor SHA-256, metadata cross-checks, truncation detection, and a canonical JSON certificate. Add compact JSON/JSONL output with schema validation and a stable summary digest.
- **Metric target:** 100% detection of single-byte corruption and <= 2 s verify on a 1 GB checkpoint; 100% schema-valid outputs and >= 3x smaller artifact size

### GAP-0948 (P1, original wave 4)

- **File:** `scripts/wubu_ckpt_tool.py`
- **Weakness:** Checkpoint verification checks structure but does not recompute tensor hashes, audit metadata consistency, or detect silent truncation. Thresholds in checkpoint verify, manifest, overlap, inspect are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add per-tensor SHA-256, metadata cross-checks, truncation detection, and a canonical JSON certificate. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% detection of single-byte corruption and <= 2 s verify on a 1 GB checkpoint; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0809 (P2, original wave 5)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Ternary packing supports two encodings but has no AVX-512 VBMI unpack path or per-group scale error budget. The wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3 path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add VBMI fast unpack, per-group scales, and encode-mode selection from zero density. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** packed size <= 2.0 bits/weight and unpack throughput >= 10 GB/s; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0810 (P2, original wave 5)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Ternary packing supports two encodings but has no AVX-512 VBMI unpack path or per-group scale error budget. State or configuration for wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3 is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add VBMI fast unpack, per-group scales, and encode-mode selection from zero density. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** packed size <= 2.0 bits/weight and unpack throughput >= 10 GB/s; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0819 (P2, original wave 5)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Matrix quantization verifies only roundtrip equality, with no per-row outlier handling, calibration set, or relative-error gate. The wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add row-wise scales, outlier clipping, calibration, and measured error metrics. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** max relative error <= 2% and >= 8x memory reduction vs f32; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0820 (P2, original wave 5)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Matrix quantization verifies only roundtrip equality, with no per-row outlier handling, calibration set, or relative-error gate. State or configuration for wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add row-wise scales, outlier clipping, calibration, and measured error metrics. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** max relative error <= 2% and >= 8x memory reduction vs f32; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

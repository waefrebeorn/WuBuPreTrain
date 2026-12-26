# WuBu Swarm Wave Lane wave_03_lane_5

Wave: `wave_03`  |  Lane: 5  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/wubu_ckpt_tool.py`
- `src/wubu_bitball.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0833 (P0, original wave 2)

- **File:** `src/wubu_bitball.c`
- **Weakness:** QAT uses a fixed straight-through estimator and no latent-weight scaling schedule, so low-bit training can stall at high LR. There is no independent differential or brute-force oracle for wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract, so silent drift from the reference math is undetected.
- **Fix:** Add learnable per-row scales, STE clipping, and a curvature-aware retraction schedule. Add finite-difference or brute-force reference tests for wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract over multiple seeds with tolerance assertions.
- **Metric target:** >= 5% lower perplexity than fixed-scale QAT after 2k steps; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0834 (P0, original wave 2)

- **File:** `src/wubu_bitball.c`
- **Weakness:** QAT uses a fixed straight-through estimator and no latent-weight scaling schedule, so low-bit training can stall at high LR. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract.
- **Fix:** Add learnable per-row scales, STE clipping, and a curvature-aware retraction schedule. Add a deterministic fuzz corpus and fast regression fixture for wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 5% lower perplexity than fixed-scale QAT after 2k steps; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0843 (P0, original wave 2)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Activation quantization is statically configured and precision planning ignores observed activation-range drift. There is no independent differential or brute-force oracle for wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan, so silent drift from the reference math is undetected.
- **Fix:** Add runtime range calibration, a per-layer precision plan, and f32 fallback for outlier layers. Add finite-difference or brute-force reference tests for wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan over multiple seeds with tolerance assertions.
- **Metric target:** activation SNR >= 30 dB and 0 layer-level accuracy drop > 1%; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0844 (P0, original wave 2)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Activation quantization is statically configured and precision planning ignores observed activation-range drift. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan.
- **Fix:** Add runtime range calibration, a per-layer precision plan, and f32 fallback for outlier layers. Add a deterministic fuzz corpus and fast regression fixture for wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan to scripts/wubu_regression_eval.sh.
- **Metric target:** activation SNR >= 30 dB and 0 layer-level accuracy drop > 1%; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0893 (P0, original wave 2)

- **File:** `scripts/wubu_ckpt_tool.py, src/wubu_bitball.c`
- **Weakness:** Checkpoint tooling can verify and inspect but cannot export quantized edge bundles or validate conversion equivalence. There is no independent differential or brute-force oracle for checkpoint verify, inspect, and quantized export path, so silent drift from the reference math is undetected.
- **Fix:** Add BitBall export and import commands with roundtrip equivalence checks and manifest signing. Add finite-difference or brute-force reference tests for checkpoint verify, inspect, and quantized export path over multiple seeds with tolerance assertions.
- **Metric target:** export plus verify passes 100% and <= 50 ms verification for a 100 MB bundle; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0894 (P0, original wave 2)

- **File:** `scripts/wubu_ckpt_tool.py, src/wubu_bitball.c`
- **Weakness:** Checkpoint tooling can verify and inspect but cannot export quantized edge bundles or validate conversion equivalence. No deterministic malformed-input fuzz or regression fixture is wired into the gate for checkpoint verify, inspect, and quantized export path.
- **Fix:** Add BitBall export and import commands with roundtrip equivalence checks and manifest signing. Add a deterministic fuzz corpus and fast regression fixture for checkpoint verify, inspect, and quantized export path to scripts/wubu_regression_eval.sh.
- **Metric target:** export plus verify passes 100% and <= 50 ms verification for a 100 MB bundle; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0943 (P0, original wave 2)

- **File:** `scripts/wubu_ckpt_tool.py`
- **Weakness:** Checkpoint verification checks structure but does not recompute tensor hashes, audit metadata consistency, or detect silent truncation. There is no independent differential or brute-force oracle for checkpoint verify, manifest, overlap, inspect, so silent drift from the reference math is undetected.
- **Fix:** Add per-tensor SHA-256, metadata cross-checks, truncation detection, and a canonical JSON certificate. Add finite-difference or brute-force reference tests for checkpoint verify, manifest, overlap, inspect over multiple seeds with tolerance assertions.
- **Metric target:** 100% detection of single-byte corruption and <= 2 s verify on a 1 GB checkpoint; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0944 (P0, original wave 2)

- **File:** `scripts/wubu_ckpt_tool.py`
- **Weakness:** Checkpoint verification checks structure but does not recompute tensor hashes, audit metadata consistency, or detect silent truncation. No deterministic malformed-input fuzz or regression fixture is wired into the gate for checkpoint verify, manifest, overlap, inspect.
- **Fix:** Add per-tensor SHA-256, metadata cross-checks, truncation detection, and a canonical JSON certificate. Add a deterministic fuzz corpus and fast regression fixture for checkpoint verify, manifest, overlap, inspect to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% detection of single-byte corruption and <= 2 s verify on a 1 GB checkpoint; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0805 (P1, original wave 3)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Ternary packing supports two encodings but has no AVX-512 VBMI unpack path or per-group scale error budget. The wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3 hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add VBMI fast unpack, per-group scales, and encode-mode selection from zero density. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** packed size <= 2.0 bits/weight and unpack throughput >= 10 GB/s; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0806 (P1, original wave 3)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Ternary packing supports two encodings but has no AVX-512 VBMI unpack path or per-group scale error budget. The wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3 path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add VBMI fast unpack, per-group scales, and encode-mode selection from zero density. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** packed size <= 2.0 bits/weight and unpack throughput >= 10 GB/s; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

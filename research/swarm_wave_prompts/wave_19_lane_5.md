# WuBu Swarm Wave Lane wave_19_lane_5

Wave: `wave_19`  |  Lane: 5  |  Priority mix: {"P0": 0, "P1": 0, "P2": 10}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/wubu_ckpt_tool.py`
- `src/wubu_bitball.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0829 (P2, original wave 5)

- **File:** `src/wubu_bitball.c`
- **Weakness:** LUT GEMV and GEMM perform scalar table lookups per output with no tiled reuse of LUT entries or fused activation quantization. The wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Tile rows over shared LUT blocks and fuse activation quantization inside the GEMV loop. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 2x LUT GEMV throughput and <= 1% output drift vs the dequantize path; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0830 (P2, original wave 5)

- **File:** `src/wubu_bitball.c`
- **Weakness:** LUT GEMV and GEMM perform scalar table lookups per output with no tiled reuse of LUT entries or fused activation quantization. State or configuration for wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Tile rows over shared LUT blocks and fuse activation quantization inside the GEMV loop. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 2x LUT GEMV throughput and <= 1% output drift vs the dequantize path; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0839 (P2, original wave 5)

- **File:** `src/wubu_bitball.c`
- **Weakness:** QAT uses a fixed straight-through estimator and no latent-weight scaling schedule, so low-bit training can stall at high LR. The wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add learnable per-row scales, STE clipping, and a curvature-aware retraction schedule. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 5% lower perplexity than fixed-scale QAT after 2k steps; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0840 (P2, original wave 5)

- **File:** `src/wubu_bitball.c`
- **Weakness:** QAT uses a fixed straight-through estimator and no latent-weight scaling schedule, so low-bit training can stall at high LR. State or configuration for wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add learnable per-row scales, STE clipping, and a curvature-aware retraction schedule. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 5% lower perplexity than fixed-scale QAT after 2k steps; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0849 (P2, original wave 5)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Activation quantization is statically configured and precision planning ignores observed activation-range drift. The wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add runtime range calibration, a per-layer precision plan, and f32 fallback for outlier layers. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** activation SNR >= 30 dB and 0 layer-level accuracy drop > 1%; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0850 (P2, original wave 5)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Activation quantization is statically configured and precision planning ignores observed activation-range drift. State or configuration for wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add runtime range calibration, a per-layer precision plan, and f32 fallback for outlier layers. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** activation SNR >= 30 dB and 0 layer-level accuracy drop > 1%; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0899 (P2, original wave 5)

- **File:** `scripts/wubu_ckpt_tool.py, src/wubu_bitball.c`
- **Weakness:** Checkpoint tooling can verify and inspect but cannot export quantized edge bundles or validate conversion equivalence. The checkpoint verify, inspect, and quantized export path path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add BitBall export and import commands with roundtrip equivalence checks and manifest signing. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** export plus verify passes 100% and <= 50 ms verification for a 100 MB bundle; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0900 (P2, original wave 5)

- **File:** `scripts/wubu_ckpt_tool.py, src/wubu_bitball.c`
- **Weakness:** Checkpoint tooling can verify and inspect but cannot export quantized edge bundles or validate conversion equivalence. State or configuration for checkpoint verify, inspect, and quantized export path is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add BitBall export and import commands with roundtrip equivalence checks and manifest signing. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** export plus verify passes 100% and <= 50 ms verification for a 100 MB bundle; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0949 (P2, original wave 5)

- **File:** `scripts/wubu_ckpt_tool.py`
- **Weakness:** Checkpoint verification checks structure but does not recompute tensor hashes, audit metadata consistency, or detect silent truncation. The checkpoint verify, manifest, overlap, inspect path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add per-tensor SHA-256, metadata cross-checks, truncation detection, and a canonical JSON certificate. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% detection of single-byte corruption and <= 2 s verify on a 1 GB checkpoint; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0950 (P2, original wave 5)

- **File:** `scripts/wubu_ckpt_tool.py`
- **Weakness:** Checkpoint verification checks structure but does not recompute tensor hashes, audit metadata consistency, or detect silent truncation. The checkpoint verify, manifest, overlap, inspect result is not reproducibly archived with hashes and environment metadata, so reruns cannot be audited.
- **Fix:** Add per-tensor SHA-256, metadata cross-checks, truncation detection, and a canonical JSON certificate. Archive a manifest with source hash, binary hash, seeds, and gate results, then replay from that manifest.
- **Metric target:** 100% detection of single-byte corruption and <= 2 s verify on a 1 GB checkpoint; 100% of runs emit replayable manifests and byte-identical reruns

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

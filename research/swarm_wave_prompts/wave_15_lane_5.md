# WuBu Swarm Wave Lane wave_15_lane_5

Wave: `wave_15`  |  Lane: 5  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kvfs_pager.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0667 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Tensor page quantization uses fixed levels without per-page scale metadata validation or error-budget selection. Only an f32 path exists for pager_encode_tensor, pager_decode_tensor, pager_quant_levels; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add explicit per-page scales, error-budget-driven mode choice, and decode validation. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** <= 1% reconstruction error at q8 and >= 3x storage reduction vs f32; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0668 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Tensor page quantization uses fixed levels without per-page scale metadata validation or error-budget selection. Thresholds in pager_encode_tensor, pager_decode_tensor, pager_quant_levels are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add explicit per-page scales, error-budget-driven mode choice, and decode validation. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** <= 1% reconstruction error at q8 and >= 3x storage reduction vs f32; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0697 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** The needle benchmark writes and queries real filesystem pages but does not report IO amplification, cache hit rate, or tail latency. Only an f32 path exists for wubu_kvfs_pager_bench_needle; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Extend benchmark output with p50/p99 latency, IO bytes, hit rate, and retrieval recall. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** complete benchmark JSON with p99 <= 50 ms and hit rate >= 90%; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0698 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** The needle benchmark writes and queries real filesystem pages but does not report IO amplification, cache hit rate, or tail latency. Thresholds in wubu_kvfs_pager_bench_needle are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Extend benchmark output with p50/p99 latency, IO bytes, hit rate, and retrieval recall. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** complete benchmark JSON with p99 <= 50 ms and hit rate >= 90%; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0887 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Stored KV pages use one global quantization mode, so high-magnitude layers dominate the error budget. Only an f32 path exists for pager_encode_tensor, page quantization path; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add per-layer and per-page mode selection and error-aware page packing. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 30% storage reduction at equal retrieval recall@16; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0888 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Stored KV pages use one global quantization mode, so high-magnitude layers dominate the error budget. Thresholds in pager_encode_tensor, page quantization path are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add per-layer and per-page mode selection and error-aware page packing. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 30% storage reduction at equal retrieval recall@16; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0629 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager recovery replays whole journal records without parallel layer recovery or partial-write checksum verification. The wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add per-record CRC verification, parallel layer recovery, and explicit corrupt-record quarantine. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% recovery of committed pages and <= 2 s p99 recovery for 1M tokens; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0630 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager recovery replays whole journal records without parallel layer recovery or partial-write checksum verification. State or configuration for wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add per-record CRC verification, parallel layer recovery, and explicit corrupt-record quarantine. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 100% recovery of committed pages and <= 2 s p99 recovery for 1M tokens; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0639 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager writes pages synchronously and leaves a checksum placeholder in the record path, so commit verification is incomplete. The wubu_kvfs_pager_append_tokens, pager_write_page, journal path path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Fill the CRC before commit, batch page writes, and double-buffer page slots. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 0 CRC placeholder records and >= 2x append throughput; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0640 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager writes pages synchronously and leaves a checksum placeholder in the record path, so commit verification is incomplete. State or configuration for wubu_kvfs_pager_append_tokens, pager_write_page, journal path is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Fill the CRC before commit, batch page writes, and double-buffer page slots. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 0 CRC placeholder records and >= 2x append throughput; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

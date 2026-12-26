# WuBu Swarm Wave Lane wave_05_lane_2

Wave: `wave_05`  |  Lane: 2  |  Priority mix: {"P0": 4, "P1": 6, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_infer.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0543 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** CFG and JSON grammar masks support only shallow state tables and lack escaped-string validation and incremental state compaction. There is no independent differential or brute-force oracle for wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept, so silent drift from the reference math is undetected.
- **Fix:** Add pushdown state for recursive descent, strict escape validation, and incremental mask caching. Add finite-difference or brute-force reference tests for wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept over multiple seeds with tolerance assertions.
- **Metric target:** 100% valid JSON/schema outputs on a 5k-prompt fuzz set and <= 1 ms mask cost; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0544 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** CFG and JSON grammar masks support only shallow state tables and lack escaped-string validation and incremental state compaction. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept.
- **Fix:** Add pushdown state for recursive descent, strict escape validation, and incremental mask caching. Add a deterministic fuzz corpus and fast regression fixture for wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% valid JSON/schema outputs on a 5k-prompt fuzz set and <= 1 ms mask cost; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0553 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Tool calling is a single-path JSON emitter with no schema-driven argument validation, retry on validation error, or multi-tool routing. There is no independent differential or brute-force oracle for wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL, so silent drift from the reference math is undetected.
- **Fix:** Add schema compilation, argument type validation, structured retry feedback, and deterministic multi-tool dispatch. Add finite-difference or brute-force reference tests for wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL over multiple seeds with tolerance assertions.
- **Metric target:** >= 95% valid tool-call JSON on the test set and <= 2 attempts average; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0554 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Tool calling is a single-path JSON emitter with no schema-driven argument validation, retry on validation error, or multi-tool routing. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL.
- **Fix:** Add schema compilation, argument type validation, structured retry feedback, and deterministic multi-tool dispatch. Add a deterministic fuzz corpus and fast regression fixture for wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 95% valid tool-call JSON on the test set and <= 2 attempts average; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0505 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** The sampler implements top-k, top-p, min-p, typical, and Mirostat in one branch with no reproducible seed stream or per-request determinism test. The wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default sampling and verification hot path is scalar with no SIMD probability scan, batched request loop, or measured scaling.
- **Fix:** Split each sampler into a pure function, add explicit RNG state per request, and test exact seed reproducibility. Add SIMD logit scan, batched sampling, and measured multi-request scaling.
- **Metric target:** bit-identical samples for the same seed across 100 runs and <= 5% sampling overhead; >= 2x tokens/s at batch 8 with identical samples for fixed seeds

### GAP-0506 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** The sampler implements top-k, top-p, min-p, typical, and Mirostat in one branch with no reproducible seed stream or per-request determinism test. The wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default search and decoding path allocates per-token workspaces and duplicates logit buffers instead of reusing a bounded arena.
- **Fix:** Split each sampler into a pure function, add explicit RNG state per request, and test exact seed reproducibility. Use a caller-provided decoding arena, reuse logit scratch, and bound queue depth.
- **Metric target:** bit-identical samples for the same seed across 100 runs and <= 5% sampling overhead; >= 30% lower peak RSS at 8 concurrent requests

### GAP-0515 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Speculative verification accepts flat per-token drafts without tree masking, entropy-aware acceptance, or draft-length adaptation. The wubu_speculative_verify, speculative draft-verify path sampling and verification hot path is scalar with no SIMD probability scan, batched request loop, or measured scaling.
- **Fix:** Add tree-structured draft verification, entropy-adjusted acceptance thresholds, and adaptive draft length. Add SIMD logit scan, batched sampling, and measured multi-request scaling.
- **Metric target:** acceptance >= 70% and >= 1.5x decode throughput with 0 distribution drift; >= 2x tokens/s at batch 8 with identical samples for fixed seeds

### GAP-0516 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Speculative verification accepts flat per-token drafts without tree masking, entropy-aware acceptance, or draft-length adaptation. The wubu_speculative_verify, speculative draft-verify path search and decoding path allocates per-token workspaces and duplicates logit buffers instead of reusing a bounded arena.
- **Fix:** Add tree-structured draft verification, entropy-adjusted acceptance thresholds, and adaptive draft length. Use a caller-provided decoding arena, reuse logit scratch, and bound queue depth.
- **Metric target:** acceptance >= 70% and >= 1.5x decode throughput with 0 distribution drift; >= 30% lower peak RSS at 8 concurrent requests

### GAP-0525 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Diffusion unmasking uses a fixed confidence schedule and the flow integrator has no adaptive step size or multimodal timestep alignment. The wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss sampling and verification hot path is scalar with no SIMD probability scan, batched request loop, or measured scaling.
- **Fix:** Add confidence-adaptive unmasking, adaptive Runge-Kutta steps, and timestamp-aligned multimodal flow. Add SIMD logit scan, batched sampling, and measured multi-request scaling.
- **Metric target:** <= 5% quality loss at 2x fewer steps and >= 1.4x generation speed; >= 2x tokens/s at batch 8 with identical samples for fixed seeds

### GAP-0526 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Diffusion unmasking uses a fixed confidence schedule and the flow integrator has no adaptive step size or multimodal timestep alignment. The wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss search and decoding path allocates per-token workspaces and duplicates logit buffers instead of reusing a bounded arena.
- **Fix:** Add confidence-adaptive unmasking, adaptive Runge-Kutta steps, and timestamp-aligned multimodal flow. Use a caller-provided decoding arena, reuse logit scratch, and bound queue depth.
- **Metric target:** <= 5% quality loss at 2x fewer steps and >= 1.4x generation speed; >= 30% lower peak RSS at 8 concurrent requests

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

# WuBu Swarm Wave Lane wave_15_lane_2

Wave: `wave_15`  |  Lane: 2  |  Priority mix: {"P0": 0, "P1": 8, "P2": 2}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_infer.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0527 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Diffusion unmasking uses a fixed confidence schedule and the flow integrator has no adaptive step size or multimodal timestep alignment. The wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss decoding path keeps f32 logits and KV caches only, with no fp16 or quantized low-memory variant for edge decoding.
- **Fix:** Add confidence-adaptive unmasking, adaptive Runge-Kutta steps, and timestamp-aligned multimodal flow. Add fp16 logits and KV paths with max error bounds and a fallback to f32.
- **Metric target:** <= 5% quality loss at 2x fewer steps and >= 1.4x generation speed; >= 2x KV memory reduction with <= 0.5% top-1 divergence

### GAP-0528 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Diffusion unmasking uses a fixed confidence schedule and the flow integrator has no adaptive step size or multimodal timestep alignment. Thresholds in wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add confidence-adaptive unmasking, adaptive Runge-Kutta steps, and timestamp-aligned multimodal flow. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** <= 5% quality loss at 2x fewer steps and >= 1.4x generation speed; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0537 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Beam search and hyperbolic MCTS allocate per-node results and have no shared expansion cache or budget-aware early stopping. The wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats decoding path keeps f32 logits and KV caches only, with no fp16 or quantized low-memory variant for edge decoding.
- **Fix:** Share KV and expansion caches across branches and add budget-aware stopping with identical tie-breaking. Add fp16 logits and KV paths with max error bounds and a fallback to f32.
- **Metric target:** >= 30% lower search memory and >= 1.3x TTC throughput at equal accuracy; >= 2x KV memory reduction with <= 0.5% top-1 divergence

### GAP-0538 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Beam search and hyperbolic MCTS allocate per-node results and have no shared expansion cache or budget-aware early stopping. Thresholds in wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Share KV and expansion caches across branches and add budget-aware stopping with identical tie-breaking. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 30% lower search memory and >= 1.3x TTC throughput at equal accuracy; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0547 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** CFG and JSON grammar masks support only shallow state tables and lack escaped-string validation and incremental state compaction. The wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept decoding path keeps f32 logits and KV caches only, with no fp16 or quantized low-memory variant for edge decoding.
- **Fix:** Add pushdown state for recursive descent, strict escape validation, and incremental mask caching. Add fp16 logits and KV paths with max error bounds and a fallback to f32.
- **Metric target:** 100% valid JSON/schema outputs on a 5k-prompt fuzz set and <= 1 ms mask cost; >= 2x KV memory reduction with <= 0.5% top-1 divergence

### GAP-0548 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** CFG and JSON grammar masks support only shallow state tables and lack escaped-string validation and incremental state compaction. Thresholds in wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add pushdown state for recursive descent, strict escape validation, and incremental mask caching. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% valid JSON/schema outputs on a 5k-prompt fuzz set and <= 1 ms mask cost; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0557 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Tool calling is a single-path JSON emitter with no schema-driven argument validation, retry on validation error, or multi-tool routing. The wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL decoding path keeps f32 logits and KV caches only, with no fp16 or quantized low-memory variant for edge decoding.
- **Fix:** Add schema compilation, argument type validation, structured retry feedback, and deterministic multi-tool dispatch. Add fp16 logits and KV paths with max error bounds and a fallback to f32.
- **Metric target:** >= 95% valid tool-call JSON on the test set and <= 2 attempts average; >= 2x KV memory reduction with <= 0.5% top-1 divergence

### GAP-0558 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Tool calling is a single-path JSON emitter with no schema-driven argument validation, retry on validation error, or multi-tool routing. Thresholds in wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add schema compilation, argument type validation, structured retry feedback, and deterministic multi-tool dispatch. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 95% valid tool-call JSON on the test set and <= 2 attempts average; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0509 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** The sampler implements top-k, top-p, min-p, typical, and Mirostat in one branch with no reproducible seed stream or per-request determinism test. The wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Split each sampler into a pure function, add explicit RNG state per request, and test exact seed reproducibility. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** bit-identical samples for the same seed across 100 runs and <= 5% sampling overhead; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0510 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** The sampler implements top-k, top-p, min-p, typical, and Mirostat in one branch with no reproducible seed stream or per-request determinism test. State or configuration for wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Split each sampler into a pure function, add explicit RNG state per request, and test exact seed reproducibility. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** bit-identical samples for the same seed across 100 runs and <= 5% sampling overhead; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

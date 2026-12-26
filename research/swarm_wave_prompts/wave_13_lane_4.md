# WuBu Swarm Wave Lane wave_13_lane_4

Wave: `wave_13`  |  Lane: 4  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_infer.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0535 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Beam search and hyperbolic MCTS allocate per-node results and have no shared expansion cache or budget-aware early stopping. The wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats sampling and verification hot path is scalar with no SIMD probability scan, batched request loop, or measured scaling.
- **Fix:** Share KV and expansion caches across branches and add budget-aware stopping with identical tie-breaking. Add SIMD logit scan, batched sampling, and measured multi-request scaling.
- **Metric target:** >= 30% lower search memory and >= 1.3x TTC throughput at equal accuracy; >= 2x tokens/s at batch 8 with identical samples for fixed seeds

### GAP-0536 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Beam search and hyperbolic MCTS allocate per-node results and have no shared expansion cache or budget-aware early stopping. The wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats search and decoding path allocates per-token workspaces and duplicates logit buffers instead of reusing a bounded arena.
- **Fix:** Share KV and expansion caches across branches and add budget-aware stopping with identical tie-breaking. Use a caller-provided decoding arena, reuse logit scratch, and bound queue depth.
- **Metric target:** >= 30% lower search memory and >= 1.3x TTC throughput at equal accuracy; >= 30% lower peak RSS at 8 concurrent requests

### GAP-0545 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** CFG and JSON grammar masks support only shallow state tables and lack escaped-string validation and incremental state compaction. The wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept sampling and verification hot path is scalar with no SIMD probability scan, batched request loop, or measured scaling.
- **Fix:** Add pushdown state for recursive descent, strict escape validation, and incremental mask caching. Add SIMD logit scan, batched sampling, and measured multi-request scaling.
- **Metric target:** 100% valid JSON/schema outputs on a 5k-prompt fuzz set and <= 1 ms mask cost; >= 2x tokens/s at batch 8 with identical samples for fixed seeds

### GAP-0546 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** CFG and JSON grammar masks support only shallow state tables and lack escaped-string validation and incremental state compaction. The wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept search and decoding path allocates per-token workspaces and duplicates logit buffers instead of reusing a bounded arena.
- **Fix:** Add pushdown state for recursive descent, strict escape validation, and incremental mask caching. Use a caller-provided decoding arena, reuse logit scratch, and bound queue depth.
- **Metric target:** 100% valid JSON/schema outputs on a 5k-prompt fuzz set and <= 1 ms mask cost; >= 30% lower peak RSS at 8 concurrent requests

### GAP-0555 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Tool calling is a single-path JSON emitter with no schema-driven argument validation, retry on validation error, or multi-tool routing. The wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL sampling and verification hot path is scalar with no SIMD probability scan, batched request loop, or measured scaling.
- **Fix:** Add schema compilation, argument type validation, structured retry feedback, and deterministic multi-tool dispatch. Add SIMD logit scan, batched sampling, and measured multi-request scaling.
- **Metric target:** >= 95% valid tool-call JSON on the test set and <= 2 attempts average; >= 2x tokens/s at batch 8 with identical samples for fixed seeds

### GAP-0556 (P1, original wave 3)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Tool calling is a single-path JSON emitter with no schema-driven argument validation, retry on validation error, or multi-tool routing. The wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL search and decoding path allocates per-token workspaces and duplicates logit buffers instead of reusing a bounded arena.
- **Fix:** Add schema compilation, argument type validation, structured retry feedback, and deterministic multi-tool dispatch. Use a caller-provided decoding arena, reuse logit scratch, and bound queue depth.
- **Metric target:** >= 95% valid tool-call JSON on the test set and <= 2 attempts average; >= 30% lower peak RSS at 8 concurrent requests

### GAP-0507 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** The sampler implements top-k, top-p, min-p, typical, and Mirostat in one branch with no reproducible seed stream or per-request determinism test. The wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default decoding path keeps f32 logits and KV caches only, with no fp16 or quantized low-memory variant for edge decoding.
- **Fix:** Split each sampler into a pure function, add explicit RNG state per request, and test exact seed reproducibility. Add fp16 logits and KV paths with max error bounds and a fallback to f32.
- **Metric target:** bit-identical samples for the same seed across 100 runs and <= 5% sampling overhead; >= 2x KV memory reduction with <= 0.5% top-1 divergence

### GAP-0508 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** The sampler implements top-k, top-p, min-p, typical, and Mirostat in one branch with no reproducible seed stream or per-request determinism test. Thresholds in wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Split each sampler into a pure function, add explicit RNG state per request, and test exact seed reproducibility. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** bit-identical samples for the same seed across 100 runs and <= 5% sampling overhead; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0517 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Speculative verification accepts flat per-token drafts without tree masking, entropy-aware acceptance, or draft-length adaptation. The wubu_speculative_verify, speculative draft-verify path decoding path keeps f32 logits and KV caches only, with no fp16 or quantized low-memory variant for edge decoding.
- **Fix:** Add tree-structured draft verification, entropy-adjusted acceptance thresholds, and adaptive draft length. Add fp16 logits and KV paths with max error bounds and a fallback to f32.
- **Metric target:** acceptance >= 70% and >= 1.5x decode throughput with 0 distribution drift; >= 2x KV memory reduction with <= 0.5% top-1 divergence

### GAP-0518 (P1, original wave 4)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Speculative verification accepts flat per-token drafts without tree masking, entropy-aware acceptance, or draft-length adaptation. Thresholds in wubu_speculative_verify, speculative draft-verify path are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add tree-structured draft verification, entropy-adjusted acceptance thresholds, and adaptive draft length. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** acceptance >= 70% and >= 1.5x decode throughput with 0 distribution drift; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

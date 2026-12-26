# WuBu Swarm Wave Lane wave_20_lane_1

Wave: `wave_20`  |  Lane: 1  |  Priority mix: {"P0": 0, "P1": 0, "P2": 10}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_infer.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0519 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Speculative verification accepts flat per-token drafts without tree masking, entropy-aware acceptance, or draft-length adaptation. The wubu_speculative_verify, speculative draft-verify path path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add tree-structured draft verification, entropy-adjusted acceptance thresholds, and adaptive draft length. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** acceptance >= 70% and >= 1.5x decode throughput with 0 distribution drift; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0520 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Speculative verification accepts flat per-token drafts without tree masking, entropy-aware acceptance, or draft-length adaptation. State or configuration for wubu_speculative_verify, speculative draft-verify path is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add tree-structured draft verification, entropy-adjusted acceptance thresholds, and adaptive draft length. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** acceptance >= 70% and >= 1.5x decode throughput with 0 distribution drift; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0529 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Diffusion unmasking uses a fixed confidence schedule and the flow integrator has no adaptive step size or multimodal timestep alignment. The wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add confidence-adaptive unmasking, adaptive Runge-Kutta steps, and timestamp-aligned multimodal flow. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** <= 5% quality loss at 2x fewer steps and >= 1.4x generation speed; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0530 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Diffusion unmasking uses a fixed confidence schedule and the flow integrator has no adaptive step size or multimodal timestep alignment. State or configuration for wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add confidence-adaptive unmasking, adaptive Runge-Kutta steps, and timestamp-aligned multimodal flow. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** <= 5% quality loss at 2x fewer steps and >= 1.4x generation speed; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0539 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Beam search and hyperbolic MCTS allocate per-node results and have no shared expansion cache or budget-aware early stopping. The wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Share KV and expansion caches across branches and add budget-aware stopping with identical tie-breaking. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 30% lower search memory and >= 1.3x TTC throughput at equal accuracy; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0540 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Beam search and hyperbolic MCTS allocate per-node results and have no shared expansion cache or budget-aware early stopping. State or configuration for wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Share KV and expansion caches across branches and add budget-aware stopping with identical tie-breaking. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 30% lower search memory and >= 1.3x TTC throughput at equal accuracy; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0549 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** CFG and JSON grammar masks support only shallow state tables and lack escaped-string validation and incremental state compaction. The wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add pushdown state for recursive descent, strict escape validation, and incremental mask caching. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% valid JSON/schema outputs on a 5k-prompt fuzz set and <= 1 ms mask cost; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0550 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** CFG and JSON grammar masks support only shallow state tables and lack escaped-string validation and incremental state compaction. State or configuration for wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add pushdown state for recursive descent, strict escape validation, and incremental mask caching. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 100% valid JSON/schema outputs on a 5k-prompt fuzz set and <= 1 ms mask cost; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0559 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Tool calling is a single-path JSON emitter with no schema-driven argument validation, retry on validation error, or multi-tool routing. The wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add schema compilation, argument type validation, structured retry feedback, and deterministic multi-tool dispatch. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 95% valid tool-call JSON on the test set and <= 2 attempts average; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0560 (P2, original wave 5)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Tool calling is a single-path JSON emitter with no schema-driven argument validation, retry on validation error, or multi-tool routing. State or configuration for wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add schema compilation, argument type validation, structured retry feedback, and deterministic multi-tool dispatch. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 95% valid tool-call JSON on the test set and <= 2 attempts average; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

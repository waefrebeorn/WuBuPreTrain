# WuBu Swarm Wave Lane wave_02_lane_4

Wave: `wave_02`  |  Lane: 4  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_infer.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0501 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** The sampler implements top-k, top-p, min-p, typical, and Mirostat in one branch with no reproducible seed stream or per-request determinism test. Boundary coverage for wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Split each sampler into a pure function, add explicit RNG state per request, and test exact seed reproducibility. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** bit-identical samples for the same seed across 100 runs and <= 5% sampling overhead; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0502 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** The sampler implements top-k, top-p, min-p, typical, and Mirostat in one branch with no reproducible seed stream or per-request determinism test. The wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default path has no guard for all-masked logits, NaN logits, zero temperature, or zero-probability tails.
- **Fix:** Split each sampler into a pure function, add explicit RNG state per request, and test exact seed reproducibility. Add finite logit checks, temperature floors, mask-aware fallbacks, and explicit error codes.
- **Metric target:** bit-identical samples for the same seed across 100 runs and <= 5% sampling overhead; 0 NaN/Inf samples over 10,000 adversarial logit vectors

### GAP-0511 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Speculative verification accepts flat per-token drafts without tree masking, entropy-aware acceptance, or draft-length adaptation. Boundary coverage for wubu_speculative_verify, speculative draft-verify path is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add tree-structured draft verification, entropy-adjusted acceptance thresholds, and adaptive draft length. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** acceptance >= 70% and >= 1.5x decode throughput with 0 distribution drift; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0512 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Speculative verification accepts flat per-token drafts without tree masking, entropy-aware acceptance, or draft-length adaptation. The wubu_speculative_verify, speculative draft-verify path path has no guard for all-masked logits, NaN logits, zero temperature, or zero-probability tails.
- **Fix:** Add tree-structured draft verification, entropy-adjusted acceptance thresholds, and adaptive draft length. Add finite logit checks, temperature floors, mask-aware fallbacks, and explicit error codes.
- **Metric target:** acceptance >= 70% and >= 1.5x decode throughput with 0 distribution drift; 0 NaN/Inf samples over 10,000 adversarial logit vectors

### GAP-0521 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Diffusion unmasking uses a fixed confidence schedule and the flow integrator has no adaptive step size or multimodal timestep alignment. Boundary coverage for wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add confidence-adaptive unmasking, adaptive Runge-Kutta steps, and timestamp-aligned multimodal flow. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** <= 5% quality loss at 2x fewer steps and >= 1.4x generation speed; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0522 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Diffusion unmasking uses a fixed confidence schedule and the flow integrator has no adaptive step size or multimodal timestep alignment. The wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss path has no guard for all-masked logits, NaN logits, zero temperature, or zero-probability tails.
- **Fix:** Add confidence-adaptive unmasking, adaptive Runge-Kutta steps, and timestamp-aligned multimodal flow. Add finite logit checks, temperature floors, mask-aware fallbacks, and explicit error codes.
- **Metric target:** <= 5% quality loss at 2x fewer steps and >= 1.4x generation speed; 0 NaN/Inf samples over 10,000 adversarial logit vectors

### GAP-0531 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Beam search and hyperbolic MCTS allocate per-node results and have no shared expansion cache or budget-aware early stopping. Boundary coverage for wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Share KV and expansion caches across branches and add budget-aware stopping with identical tie-breaking. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 30% lower search memory and >= 1.3x TTC throughput at equal accuracy; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0532 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Beam search and hyperbolic MCTS allocate per-node results and have no shared expansion cache or budget-aware early stopping. The wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats path has no guard for all-masked logits, NaN logits, zero temperature, or zero-probability tails.
- **Fix:** Share KV and expansion caches across branches and add budget-aware stopping with identical tie-breaking. Add finite logit checks, temperature floors, mask-aware fallbacks, and explicit error codes.
- **Metric target:** >= 30% lower search memory and >= 1.3x TTC throughput at equal accuracy; 0 NaN/Inf samples over 10,000 adversarial logit vectors

### GAP-0541 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** CFG and JSON grammar masks support only shallow state tables and lack escaped-string validation and incremental state compaction. Boundary coverage for wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add pushdown state for recursive descent, strict escape validation, and incremental mask caching. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% valid JSON/schema outputs on a 5k-prompt fuzz set and <= 1 ms mask cost; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0542 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** CFG and JSON grammar masks support only shallow state tables and lack escaped-string validation and incremental state compaction. The wubu_cfg_grammar_mask, wubu_cfg_grammar_accept, wubu_json_grammar_mask, wubu_json_grammar_accept path has no guard for all-masked logits, NaN logits, zero temperature, or zero-probability tails.
- **Fix:** Add pushdown state for recursive descent, strict escape validation, and incremental mask caching. Add finite logit checks, temperature floors, mask-aware fallbacks, and explicit error codes.
- **Metric target:** 100% valid JSON/schema outputs on a 5k-prompt fuzz set and <= 1 ms mask cost; 0 NaN/Inf samples over 10,000 adversarial logit vectors

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

# WuBu Swarm Wave Lane wave_04_lane_1

Wave: `wave_04`  |  Lane: 1  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_infer.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0551 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Tool calling is a single-path JSON emitter with no schema-driven argument validation, retry on validation error, or multi-tool routing. Boundary coverage for wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add schema compilation, argument type validation, structured retry feedback, and deterministic multi-tool dispatch. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 95% valid tool-call JSON on the test set and <= 2 attempts average; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0552 (P0, original wave 1)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Tool calling is a single-path JSON emitter with no schema-driven argument validation, retry on validation error, or multi-tool routing. The wubu_flex_tool_call, WUBU_FLEX_MODE_TOOL_CALL path has no guard for all-masked logits, NaN logits, zero temperature, or zero-probability tails.
- **Fix:** Add schema compilation, argument type validation, structured retry feedback, and deterministic multi-tool dispatch. Add finite logit checks, temperature floors, mask-aware fallbacks, and explicit error codes.
- **Metric target:** >= 95% valid tool-call JSON on the test set and <= 2 attempts average; 0 NaN/Inf samples over 10,000 adversarial logit vectors

### GAP-0503 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** The sampler implements top-k, top-p, min-p, typical, and Mirostat in one branch with no reproducible seed stream or per-request determinism test. There is no independent differential or brute-force oracle for wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default, so silent drift from the reference math is undetected.
- **Fix:** Split each sampler into a pure function, add explicit RNG state per request, and test exact seed reproducibility. Add finite-difference or brute-force reference tests for wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default over multiple seeds with tolerance assertions.
- **Metric target:** bit-identical samples for the same seed across 100 runs and <= 5% sampling overhead; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0504 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** The sampler implements top-k, top-p, min-p, typical, and Mirostat in one branch with no reproducible seed stream or per-request determinism test. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default.
- **Fix:** Split each sampler into a pure function, add explicit RNG state per request, and test exact seed reproducibility. Add a deterministic fuzz corpus and fast regression fixture for wubu_softmax, wubu_sample_logits, wubu_mirostat_init, wubu_sampler_config_default to scripts/wubu_regression_eval.sh.
- **Metric target:** bit-identical samples for the same seed across 100 runs and <= 5% sampling overhead; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0513 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Speculative verification accepts flat per-token drafts without tree masking, entropy-aware acceptance, or draft-length adaptation. There is no independent differential or brute-force oracle for wubu_speculative_verify, speculative draft-verify path, so silent drift from the reference math is undetected.
- **Fix:** Add tree-structured draft verification, entropy-adjusted acceptance thresholds, and adaptive draft length. Add finite-difference or brute-force reference tests for wubu_speculative_verify, speculative draft-verify path over multiple seeds with tolerance assertions.
- **Metric target:** acceptance >= 70% and >= 1.5x decode throughput with 0 distribution drift; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0514 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Speculative verification accepts flat per-token drafts without tree masking, entropy-aware acceptance, or draft-length adaptation. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_speculative_verify, speculative draft-verify path.
- **Fix:** Add tree-structured draft verification, entropy-adjusted acceptance thresholds, and adaptive draft length. Add a deterministic fuzz corpus and fast regression fixture for wubu_speculative_verify, speculative draft-verify path to scripts/wubu_regression_eval.sh.
- **Metric target:** acceptance >= 70% and >= 1.5x decode throughput with 0 distribution drift; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0523 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Diffusion unmasking uses a fixed confidence schedule and the flow integrator has no adaptive step size or multimodal timestep alignment. There is no independent differential or brute-force oracle for wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss, so silent drift from the reference math is undetected.
- **Fix:** Add confidence-adaptive unmasking, adaptive Runge-Kutta steps, and timestamp-aligned multimodal flow. Add finite-difference or brute-force reference tests for wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss over multiple seeds with tolerance assertions.
- **Metric target:** <= 5% quality loss at 2x fewer steps and >= 1.4x generation speed; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0524 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Diffusion unmasking uses a fixed confidence schedule and the flow integrator has no adaptive step size or multimodal timestep alignment. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss.
- **Fix:** Add confidence-adaptive unmasking, adaptive Runge-Kutta steps, and timestamp-aligned multimodal flow. Add a deterministic fuzz corpus and fast regression fixture for wubu_diffusion_unmask, wubu_rectified_flow_integrate, wubu_reason_flow_matching_loss to scripts/wubu_regression_eval.sh.
- **Metric target:** <= 5% quality loss at 2x fewer steps and >= 1.4x generation speed; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0533 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Beam search and hyperbolic MCTS allocate per-node results and have no shared expansion cache or budget-aware early stopping. There is no independent differential or brute-force oracle for wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats, so silent drift from the reference math is undetected.
- **Fix:** Share KV and expansion caches across branches and add budget-aware stopping with identical tie-breaking. Add finite-difference or brute-force reference tests for wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats over multiple seeds with tolerance assertions.
- **Metric target:** >= 30% lower search memory and >= 1.3x TTC throughput at equal accuracy; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0534 (P0, original wave 2)

- **File:** `src/wubu_flex_infer.c`
- **Weakness:** Beam search and hyperbolic MCTS allocate per-node results and have no shared expansion cache or budget-aware early stopping. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats.
- **Fix:** Share KV and expansion caches across branches and add budget-aware stopping with identical tie-breaking. Add a deterministic fuzz corpus and fast regression fixture for wubu_beam_search, wubu_hyperbolic_mcts, WuBuMctsStats to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 30% lower search memory and >= 1.3x TTC throughput at equal accuracy; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

# WuBu Swarm Wave Lane wave_04_lane_2

Wave: `wave_04`  |  Lane: 2  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_train.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0403 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO advantages use per-group normalization without mean-only (Dr. GRPO) or heterogeneous-reward scale correction, and KL uses stale probabilities. There is no independent differential or brute-force oracle for wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence, so silent drift from the reference math is undetected.
- **Fix:** Add a configurable advantage estimator, stable log-ratio KL, and reference-policy snapshots. Add finite-difference or brute-force reference tests for wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence over multiple seeds with tolerance assertions.
- **Metric target:** advantage scale drift <= 1% across reward ranges and finite KL over a 10k-step run; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0404 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO advantages use per-group normalization without mean-only (Dr. GRPO) or heterogeneous-reward scale correction, and KL uses stale probabilities. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence.
- **Fix:** Add a configurable advantage estimator, stable log-ratio KL, and reference-policy snapshots. Add a deterministic fuzz corpus and fast regression fixture for wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence to scripts/wubu_regression_eval.sh.
- **Metric target:** advantage scale drift <= 1% across reward ranges and finite KL over a 10k-step run; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0413 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO rollouts are synchronous and single-process, with no batched sampling, entropy tracking, or per-token masks for padded responses. There is no independent differential or brute-force oracle for wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite, so silent drift from the reference math is undetected.
- **Fix:** Add batched rollout workers, token-level loss masks, and entropy plus clipping-fraction telemetry. Add finite-difference or brute-force reference tests for wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite over multiple seeds with tolerance assertions.
- **Metric target:** >= 2x rollout throughput and 0 padded-token gradient leakage; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0414 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO rollouts are synchronous and single-process, with no batched sampling, entropy tracking, or per-token masks for padded responses. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite.
- **Fix:** Add batched rollout workers, token-level loss masks, and entropy plus clipping-fraction telemetry. Add a deterministic fuzz corpus and fast regression fixture for wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 2x rollout throughput and 0 padded-token gradient leakage; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0423 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Verifiable rewards are a small arithmetic-only op set with no code execution, exact/fuzzy match, or unit-test-backed reward registry. There is no independent differential or brute-force oracle for wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg, so silent drift from the reference math is undetected.
- **Fix:** Add a pluggable verifier registry covering math, code tests, label matching, and JSON-schema validation with timeout isolation. Add finite-difference or brute-force reference tests for wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg over multiple seeds with tolerance assertions.
- **Metric target:** 100% verifier determinism on 500 golden prompts and <= 50 ms p99 verifier latency; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0424 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Verifiable rewards are a small arithmetic-only op set with no code execution, exact/fuzzy match, or unit-test-backed reward registry. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg.
- **Fix:** Add a pluggable verifier registry covering math, code tests, label matching, and JSON-schema validation with timeout isolation. Add a deterministic fuzz corpus and fast regression fixture for wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% verifier determinism on 500 golden prompts and <= 50 ms p99 verifier latency; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0433 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** The post-training trainer has no SFT packing and loss masking and no DPO, IPO, or KTO preference objective with a reference log-prob cache. There is no independent differential or brute-force oracle for SFT and preference-training paths (missing), so silent drift from the reference math is undetected.
- **Fix:** Add instruction-masking SFT batches and a pairwise preference loss with reference-model logits and configurable beta. Add finite-difference or brute-force reference tests for SFT and preference-training paths (missing) over multiple seeds with tolerance assertions.
- **Metric target:** SFT loss decreases monotonically on a 200-step smoke run and DPO preference accuracy >= 55% on a toy pair set; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0434 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** The post-training trainer has no SFT packing and loss masking and no DPO, IPO, or KTO preference objective with a reference log-prob cache. No deterministic malformed-input fuzz or regression fixture is wired into the gate for SFT and preference-training paths (missing).
- **Fix:** Add instruction-masking SFT batches and a pairwise preference loss with reference-model logits and configurable beta. Add a deterministic fuzz corpus and fast regression fixture for SFT and preference-training paths (missing) to scripts/wubu_regression_eval.sh.
- **Metric target:** SFT loss decreases monotonically on a 200-step smoke run and DPO preference accuracy >= 55% on a toy pair set; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0195 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Ball projection and Poincare distance are standalone helpers, and the training loop has no saturation guard when projection hits the boundary. The wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Integrate saturation detection, scale-invariant gradient recovery, and low-rank compression into the training loop. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** max_bn2 <= 0.95 through a 5k-step high-LR run with finite loss; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0196 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Ball projection and Poincare distance are standalone helpers, and the training loop has no saturation guard when projection hits the boundary. The wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Integrate saturation detection, scale-invariant gradient recovery, and low-rank compression into the training loop. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** max_bn2 <= 0.95 through a 5k-step high-LR run with finite loss; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

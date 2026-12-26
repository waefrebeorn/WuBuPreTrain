# WuBu Swarm Wave Lane wave_02_lane_5

Wave: `wave_02`  |  Lane: 5  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_train.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0421 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Verifiable rewards are a small arithmetic-only op set with no code execution, exact/fuzzy match, or unit-test-backed reward registry. Boundary coverage for wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add a pluggable verifier registry covering math, code tests, label matching, and JSON-schema validation with timeout isolation. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% verifier determinism on 500 golden prompts and <= 50 ms p99 verifier latency; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0422 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Verifiable rewards are a small arithmetic-only op set with no code execution, exact/fuzzy match, or unit-test-backed reward registry. The wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg path has no guard for non-finite rewards, zero-variance groups, or overflowing KL terms.
- **Fix:** Add a pluggable verifier registry covering math, code tests, label matching, and JSON-schema validation with timeout isolation. Add finite reward clamps, epsilon floors for group mean/std, and KL clamping.
- **Metric target:** 100% verifier determinism on 500 golden prompts and <= 50 ms p99 verifier latency; 0 NaN/Inf over 10,000 randomized reward distributions

### GAP-0431 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** The post-training trainer has no SFT packing and loss masking and no DPO, IPO, or KTO preference objective with a reference log-prob cache. Boundary coverage for SFT and preference-training paths (missing) is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add instruction-masking SFT batches and a pairwise preference loss with reference-model logits and configurable beta. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** SFT loss decreases monotonically on a 200-step smoke run and DPO preference accuracy >= 55% on a toy pair set; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0432 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** The post-training trainer has no SFT packing and loss masking and no DPO, IPO, or KTO preference objective with a reference log-prob cache. The SFT and preference-training paths (missing) path has no guard for non-finite rewards, zero-variance groups, or overflowing KL terms.
- **Fix:** Add instruction-masking SFT batches and a pairwise preference loss with reference-model logits and configurable beta. Add finite reward clamps, epsilon floors for group mean/std, and KL clamping.
- **Metric target:** SFT loss decreases monotonically on a 200-step smoke run and DPO preference accuracy >= 55% on a toy pair set; 0 NaN/Inf over 10,000 randomized reward distributions

### GAP-0193 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Ball projection and Poincare distance are standalone helpers, and the training loop has no saturation guard when projection hits the boundary. There is no independent differential or brute-force oracle for wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k, so silent drift from the reference math is undetected.
- **Fix:** Integrate saturation detection, scale-invariant gradient recovery, and low-rank compression into the training loop. Add finite-difference or brute-force reference tests for wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k over multiple seeds with tolerance assertions.
- **Metric target:** max_bn2 <= 0.95 through a 5k-step high-LR run with finite loss; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0194 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Ball projection and Poincare distance are standalone helpers, and the training loop has no saturation guard when projection hits the boundary. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k.
- **Fix:** Integrate saturation detection, scale-invariant gradient recovery, and low-rank compression into the training loop. Add a deterministic fuzz corpus and fast regression fixture for wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k to scripts/wubu_regression_eval.sh.
- **Metric target:** max_bn2 <= 0.95 through a 5k-step high-LR run with finite loss; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0223 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MLA compression has no absorbed projection path for inference and reconstructs full K/V at every decode step. There is no independent differential or brute-force oracle for wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio, so silent drift from the reference math is undetected.
- **Fix:** Add an absorbed latent attention path and cache compressed latents plus RoPE keys only. Add finite-difference or brute-force reference tests for wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio over multiple seeds with tolerance assertions.
- **Metric target:** >= 4x KV cache reduction and <= 1% top-1 logit divergence; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0224 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MLA compression has no absorbed projection path for inference and reconstructs full K/V at every decode step. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio.
- **Fix:** Add an absorbed latent attention path and cache compressed latents plus RoPE keys only. Add a deterministic fuzz corpus and fast regression fixture for wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 4x KV cache reduction and <= 1% top-1 logit divergence; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0233 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MTP trains with plain cross-entropy only, ignoring rejection-sampling acceptance and entropy-aware multi-step targets. There is no independent differential or brute-force oracle for wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step, so silent drift from the reference math is undetected.
- **Fix:** Add an optional total-variation MTP objective and track acceptance rate and entropy per horizon. Add finite-difference or brute-force reference tests for wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step over multiple seeds with tolerance assertions.
- **Metric target:** speculative acceptance >= 70% on held-out prose and >= 10% draft speedup; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0234 (P0, original wave 2)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MTP trains with plain cross-entropy only, ignoring rejection-sampling acceptance and entropy-aware multi-step targets. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step.
- **Fix:** Add an optional total-variation MTP objective and track acceptance rate and entropy per horizon. Add a deterministic fuzz corpus and fast regression fixture for wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step to scripts/wubu_regression_eval.sh.
- **Metric target:** speculative acceptance >= 70% on held-out prose and >= 10% draft speedup; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

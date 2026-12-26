# WuBu Swarm Wave Lane wave_01_lane_4

Wave: `wave_01`  |  Lane: 4  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_train.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0191 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Ball projection and Poincare distance are standalone helpers, and the training loop has no saturation guard when projection hits the boundary. Boundary coverage for wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Integrate saturation detection, scale-invariant gradient recovery, and low-rank compression into the training loop. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** max_bn2 <= 0.95 through a 5k-step high-LR run with finite loss; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0192 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Ball projection and Poincare distance are standalone helpers, and the training loop has no saturation guard when projection hits the boundary. No finite-value, norm, or epsilon guard exists around wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Integrate saturation detection, scale-invariant gradient recovery, and low-rank compression into the training loop. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** max_bn2 <= 0.95 through a 5k-step high-LR run with finite loss; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0221 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MLA compression has no absorbed projection path for inference and reconstructs full K/V at every decode step. Boundary coverage for wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add an absorbed latent attention path and cache compressed latents plus RoPE keys only. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 4x KV cache reduction and <= 1% top-1 logit divergence; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0222 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MLA compression has no absorbed projection path for inference and reconstructs full K/V at every decode step. No finite-value, norm, or epsilon guard exists around wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add an absorbed latent attention path and cache compressed latents plus RoPE keys only. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 4x KV cache reduction and <= 1% top-1 logit divergence; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0231 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MTP trains with plain cross-entropy only, ignoring rejection-sampling acceptance and entropy-aware multi-step targets. Boundary coverage for wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add an optional total-variation MTP objective and track acceptance rate and entropy per horizon. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** speculative acceptance >= 70% on held-out prose and >= 10% draft speedup; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0232 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MTP trains with plain cross-entropy only, ignoring rejection-sampling acceptance and entropy-aware multi-step targets. No finite-value, norm, or epsilon guard exists around wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add an optional total-variation MTP objective and track acceptance rate and entropy per horizon. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** speculative acceptance >= 70% on held-out prose and >= 10% draft speedup; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0401 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO advantages use per-group normalization without mean-only (Dr. GRPO) or heterogeneous-reward scale correction, and KL uses stale probabilities. Boundary coverage for wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add a configurable advantage estimator, stable log-ratio KL, and reference-policy snapshots. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** advantage scale drift <= 1% across reward ranges and finite KL over a 10k-step run; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0402 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO advantages use per-group normalization without mean-only (Dr. GRPO) or heterogeneous-reward scale correction, and KL uses stale probabilities. The wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence path has no guard for non-finite rewards, zero-variance groups, or overflowing KL terms.
- **Fix:** Add a configurable advantage estimator, stable log-ratio KL, and reference-policy snapshots. Add finite reward clamps, epsilon floors for group mean/std, and KL clamping.
- **Metric target:** advantage scale drift <= 1% across reward ranges and finite KL over a 10k-step run; 0 NaN/Inf over 10,000 randomized reward distributions

### GAP-0411 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO rollouts are synchronous and single-process, with no batched sampling, entropy tracking, or per-token masks for padded responses. Boundary coverage for wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add batched rollout workers, token-level loss masks, and entropy plus clipping-fraction telemetry. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 2x rollout throughput and 0 padded-token gradient leakage; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0412 (P0, original wave 1)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO rollouts are synchronous and single-process, with no batched sampling, entropy tracking, or per-token masks for padded responses. The wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite path has no guard for non-finite rewards, zero-variance groups, or overflowing KL terms.
- **Fix:** Add batched rollout workers, token-level loss masks, and entropy plus clipping-fraction telemetry. Add finite reward clamps, epsilon floors for group mean/std, and KL clamping.
- **Metric target:** >= 2x rollout throughput and 0 padded-token gradient leakage; 0 NaN/Inf over 10,000 randomized reward distributions

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

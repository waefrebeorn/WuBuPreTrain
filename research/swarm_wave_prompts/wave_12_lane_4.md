# WuBu Swarm Wave Lane wave_12_lane_4

Wave: `wave_12`  |  Lane: 4  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_train.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0225 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MLA compression has no absorbed projection path for inference and reconstructs full K/V at every decode step. The wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add an absorbed latent attention path and cache compressed latents plus RoPE keys only. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 4x KV cache reduction and <= 1% top-1 logit divergence; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0226 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MLA compression has no absorbed projection path for inference and reconstructs full K/V at every decode step. The wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add an absorbed latent attention path and cache compressed latents plus RoPE keys only. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 4x KV cache reduction and <= 1% top-1 logit divergence; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0235 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MTP trains with plain cross-entropy only, ignoring rejection-sampling acceptance and entropy-aware multi-step targets. The wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add an optional total-variation MTP objective and track acceptance rate and entropy per horizon. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** speculative acceptance >= 70% on held-out prose and >= 10% draft speedup; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0236 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MTP trains with plain cross-entropy only, ignoring rejection-sampling acceptance and entropy-aware multi-step targets. The wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add an optional total-variation MTP objective and track acceptance rate and entropy per horizon. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** speculative acceptance >= 70% on held-out prose and >= 10% draft speedup; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0405 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO advantages use per-group normalization without mean-only (Dr. GRPO) or heterogeneous-reward scale correction, and KL uses stale probabilities. The wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence rollout and update path runs synchronously and single-process with no batched or parallel execution or measured scaling.
- **Fix:** Add a configurable advantage estimator, stable log-ratio KL, and reference-policy snapshots. Add batched rollout workers and parallel gradient accumulation with deterministic reduction order.
- **Metric target:** advantage scale drift <= 1% across reward ranges and finite KL over a 10k-step run; >= 2x rollout throughput on 4 workers with identical updates

### GAP-0406 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO advantages use per-group normalization without mean-only (Dr. GRPO) or heterogeneous-reward scale correction, and KL uses stale probabilities. The wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence path allocates per-rollout buffers and copies full prompt histories for every group member.
- **Fix:** Add a configurable advantage estimator, stable log-ratio KL, and reference-policy snapshots. Share prompt state across group rollouts, reuse bounded buffers, and stage responses one at a time.
- **Metric target:** advantage scale drift <= 1% across reward ranges and finite KL over a 10k-step run; >= 30% lower peak RSS at group size 8

### GAP-0415 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO rollouts are synchronous and single-process, with no batched sampling, entropy tracking, or per-token masks for padded responses. The wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite rollout and update path runs synchronously and single-process with no batched or parallel execution or measured scaling.
- **Fix:** Add batched rollout workers, token-level loss masks, and entropy plus clipping-fraction telemetry. Add batched rollout workers and parallel gradient accumulation with deterministic reduction order.
- **Metric target:** >= 2x rollout throughput and 0 padded-token gradient leakage; >= 2x rollout throughput on 4 workers with identical updates

### GAP-0416 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO rollouts are synchronous and single-process, with no batched sampling, entropy tracking, or per-token masks for padded responses. The wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite path allocates per-rollout buffers and copies full prompt histories for every group member.
- **Fix:** Add batched rollout workers, token-level loss masks, and entropy plus clipping-fraction telemetry. Share prompt state across group rollouts, reuse bounded buffers, and stage responses one at a time.
- **Metric target:** >= 2x rollout throughput and 0 padded-token gradient leakage; >= 30% lower peak RSS at group size 8

### GAP-0425 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Verifiable rewards are a small arithmetic-only op set with no code execution, exact/fuzzy match, or unit-test-backed reward registry. The wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg rollout and update path runs synchronously and single-process with no batched or parallel execution or measured scaling.
- **Fix:** Add a pluggable verifier registry covering math, code tests, label matching, and JSON-schema validation with timeout isolation. Add batched rollout workers and parallel gradient accumulation with deterministic reduction order.
- **Metric target:** 100% verifier determinism on 500 golden prompts and <= 50 ms p99 verifier latency; >= 2x rollout throughput on 4 workers with identical updates

### GAP-0426 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Verifiable rewards are a small arithmetic-only op set with no code execution, exact/fuzzy match, or unit-test-backed reward registry. The wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg path allocates per-rollout buffers and copies full prompt histories for every group member.
- **Fix:** Add a pluggable verifier registry covering math, code tests, label matching, and JSON-schema validation with timeout isolation. Share prompt state across group rollouts, reuse bounded buffers, and stage responses one at a time.
- **Metric target:** 100% verifier determinism on 500 golden prompts and <= 50 ms p99 verifier latency; >= 30% lower peak RSS at group size 8

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

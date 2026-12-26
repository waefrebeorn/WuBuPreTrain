# WuBu Swarm Wave Lane wave_20_lane_2

Wave: `wave_20`  |  Lane: 2  |  Priority mix: {"P0": 0, "P1": 0, "P2": 10}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_train.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0239 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MTP trains with plain cross-entropy only, ignoring rejection-sampling acceptance and entropy-aware multi-step targets. The wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add an optional total-variation MTP objective and track acceptance rate and entropy per horizon. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** speculative acceptance >= 70% on held-out prose and >= 10% draft speedup; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0240 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MTP trains with plain cross-entropy only, ignoring rejection-sampling acceptance and entropy-aware multi-step targets. State or configuration for wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add an optional total-variation MTP objective and track acceptance rate and entropy per horizon. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** speculative acceptance >= 70% on held-out prose and >= 10% draft speedup; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0409 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO advantages use per-group normalization without mean-only (Dr. GRPO) or heterogeneous-reward scale correction, and KL uses stale probabilities. The wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add a configurable advantage estimator, stable log-ratio KL, and reference-policy snapshots. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** advantage scale drift <= 1% across reward ranges and finite KL over a 10k-step run; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0410 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO advantages use per-group normalization without mean-only (Dr. GRPO) or heterogeneous-reward scale correction, and KL uses stale probabilities. The wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence policy and preference caches are not serialized with CRC, so resumed RL runs cannot reproduce advantages or KL terms.
- **Fix:** Add a configurable advantage estimator, stable log-ratio KL, and reference-policy snapshots. Serialize policy, reference-logit cache, and RNG state with CRC and replay parity.
- **Metric target:** advantage scale drift <= 1% across reward ranges and finite KL over a 10k-step run; 100% resume parity and 0 stale-reference drift

### GAP-0419 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO rollouts are synchronous and single-process, with no batched sampling, entropy tracking, or per-token masks for padded responses. The wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add batched rollout workers, token-level loss masks, and entropy plus clipping-fraction telemetry. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 2x rollout throughput and 0 padded-token gradient leakage; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0420 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO rollouts are synchronous and single-process, with no batched sampling, entropy tracking, or per-token masks for padded responses. The wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite policy and preference caches are not serialized with CRC, so resumed RL runs cannot reproduce advantages or KL terms.
- **Fix:** Add batched rollout workers, token-level loss masks, and entropy plus clipping-fraction telemetry. Serialize policy, reference-logit cache, and RNG state with CRC and replay parity.
- **Metric target:** >= 2x rollout throughput and 0 padded-token gradient leakage; 100% resume parity and 0 stale-reference drift

### GAP-0429 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Verifiable rewards are a small arithmetic-only op set with no code execution, exact/fuzzy match, or unit-test-backed reward registry. The wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add a pluggable verifier registry covering math, code tests, label matching, and JSON-schema validation with timeout isolation. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% verifier determinism on 500 golden prompts and <= 50 ms p99 verifier latency; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0430 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Verifiable rewards are a small arithmetic-only op set with no code execution, exact/fuzzy match, or unit-test-backed reward registry. The wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg policy and preference caches are not serialized with CRC, so resumed RL runs cannot reproduce advantages or KL terms.
- **Fix:** Add a pluggable verifier registry covering math, code tests, label matching, and JSON-schema validation with timeout isolation. Serialize policy, reference-logit cache, and RNG state with CRC and replay parity.
- **Metric target:** 100% verifier determinism on 500 golden prompts and <= 50 ms p99 verifier latency; 100% resume parity and 0 stale-reference drift

### GAP-0439 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** The post-training trainer has no SFT packing and loss masking and no DPO, IPO, or KTO preference objective with a reference log-prob cache. The SFT and preference-training paths (missing) path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add instruction-masking SFT batches and a pairwise preference loss with reference-model logits and configurable beta. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** SFT loss decreases monotonically on a 200-step smoke run and DPO preference accuracy >= 55% on a toy pair set; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0440 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** The post-training trainer has no SFT packing and loss masking and no DPO, IPO, or KTO preference objective with a reference log-prob cache. The SFT and preference-training paths (missing) policy and preference caches are not serialized with CRC, so resumed RL runs cannot reproduce advantages or KL terms.
- **Fix:** Add instruction-masking SFT batches and a pairwise preference loss with reference-model logits and configurable beta. Serialize policy, reference-logit cache, and RNG state with CRC and replay parity.
- **Metric target:** SFT loss decreases monotonically on a 200-step smoke run and DPO preference accuracy >= 55% on a toy pair set; 100% resume parity and 0 stale-reference drift

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

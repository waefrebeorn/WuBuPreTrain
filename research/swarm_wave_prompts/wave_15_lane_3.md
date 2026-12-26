# WuBu Swarm Wave Lane wave_15_lane_3

Wave: `wave_15`  |  Lane: 3  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_train.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0417 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO rollouts are synchronous and single-process, with no batched sampling, entropy tracking, or per-token masks for padded responses. The wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite post-training path caches full f32 logits and oversized token masks with no fp16 reference cache or compact mask representation.
- **Fix:** Add batched rollout workers, token-level loss masks, and entropy plus clipping-fraction telemetry. Add fp16 reference logits, packed uint8 masks, and measured reward drift bounds.
- **Metric target:** >= 2x rollout throughput and 0 padded-token gradient leakage; >= 2x memory reduction with <= 0.5% reward drift

### GAP-0418 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO rollouts are synchronous and single-process, with no batched sampling, entropy tracking, or per-token masks for padded responses. Thresholds in wubu_grpo_policy_probs, wubu_grpo_run_stage, wubu_grpo_policy_all_finite are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add batched rollout workers, token-level loss masks, and entropy plus clipping-fraction telemetry. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 2x rollout throughput and 0 padded-token gradient leakage; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0427 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Verifiable rewards are a small arithmetic-only op set with no code execution, exact/fuzzy match, or unit-test-backed reward registry. The wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg post-training path caches full f32 logits and oversized token masks with no fp16 reference cache or compact mask representation.
- **Fix:** Add a pluggable verifier registry covering math, code tests, label matching, and JSON-schema validation with timeout isolation. Add fp16 reference logits, packed uint8 masks, and measured reward drift bounds.
- **Metric target:** 100% verifier determinism on 500 golden prompts and <= 50 ms p99 verifier latency; >= 2x memory reduction with <= 0.5% reward drift

### GAP-0428 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Verifiable rewards are a small arithmetic-only op set with no code execution, exact/fuzzy match, or unit-test-backed reward registry. Thresholds in wubu_reward_oracle, wubu_reward_reference_value, WuBuRewardCfg are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add a pluggable verifier registry covering math, code tests, label matching, and JSON-schema validation with timeout isolation. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% verifier determinism on 500 golden prompts and <= 50 ms p99 verifier latency; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0437 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** The post-training trainer has no SFT packing and loss masking and no DPO, IPO, or KTO preference objective with a reference log-prob cache. The SFT and preference-training paths (missing) post-training path caches full f32 logits and oversized token masks with no fp16 reference cache or compact mask representation.
- **Fix:** Add instruction-masking SFT batches and a pairwise preference loss with reference-model logits and configurable beta. Add fp16 reference logits, packed uint8 masks, and measured reward drift bounds.
- **Metric target:** SFT loss decreases monotonically on a 200-step smoke run and DPO preference accuracy >= 55% on a toy pair set; >= 2x memory reduction with <= 0.5% reward drift

### GAP-0438 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** The post-training trainer has no SFT packing and loss masking and no DPO, IPO, or KTO preference objective with a reference log-prob cache. Thresholds in SFT and preference-training paths (missing) are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add instruction-masking SFT batches and a pairwise preference loss with reference-model logits and configurable beta. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** SFT loss decreases monotonically on a 200-step smoke run and DPO preference accuracy >= 55% on a toy pair set; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0199 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Ball projection and Poincare distance are standalone helpers, and the training loop has no saturation guard when projection hits the boundary. The wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Integrate saturation detection, scale-invariant gradient recovery, and low-rank compression into the training loop. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** max_bn2 <= 0.95 through a 5k-step high-LR run with finite loss; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0200 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Ball projection and Poincare distance are standalone helpers, and the training loop has no saturation guard when projection hits the boundary. State or configuration for wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Integrate saturation detection, scale-invariant gradient recovery, and low-rank compression into the training loop. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** max_bn2 <= 0.95 through a 5k-step high-LR run with finite loss; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0229 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MLA compression has no absorbed projection path for inference and reconstructs full K/V at every decode step. The wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add an absorbed latent attention path and cache compressed latents plus RoPE keys only. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 4x KV cache reduction and <= 1% top-1 logit divergence; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0230 (P2, original wave 5)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MLA compression has no absorbed projection path for inference and reconstructs full K/V at every decode step. State or configuration for wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add an absorbed latent attention path and cache compressed latents plus RoPE keys only. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 4x KV cache reduction and <= 1% top-1 logit divergence; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

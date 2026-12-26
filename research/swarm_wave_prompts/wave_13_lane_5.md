# WuBu Swarm Wave Lane wave_13_lane_5

Wave: `wave_13`  |  Lane: 5  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_flex_train.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0435 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** The post-training trainer has no SFT packing and loss masking and no DPO, IPO, or KTO preference objective with a reference log-prob cache. The SFT and preference-training paths (missing) rollout and update path runs synchronously and single-process with no batched or parallel execution or measured scaling.
- **Fix:** Add instruction-masking SFT batches and a pairwise preference loss with reference-model logits and configurable beta. Add batched rollout workers and parallel gradient accumulation with deterministic reduction order.
- **Metric target:** SFT loss decreases monotonically on a 200-step smoke run and DPO preference accuracy >= 55% on a toy pair set; >= 2x rollout throughput on 4 workers with identical updates

### GAP-0436 (P1, original wave 3)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** The post-training trainer has no SFT packing and loss masking and no DPO, IPO, or KTO preference objective with a reference log-prob cache. The SFT and preference-training paths (missing) path allocates per-rollout buffers and copies full prompt histories for every group member.
- **Fix:** Add instruction-masking SFT batches and a pairwise preference loss with reference-model logits and configurable beta. Share prompt state across group rollouts, reuse bounded buffers, and stage responses one at a time.
- **Metric target:** SFT loss decreases monotonically on a 200-step smoke run and DPO preference accuracy >= 55% on a toy pair set; >= 30% lower peak RSS at group size 8

### GAP-0197 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Ball projection and Poincare distance are standalone helpers, and the training loop has no saturation guard when projection hits the boundary. Only an f32 path exists for wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Integrate saturation detection, scale-invariant gradient recovery, and low-rank compression into the training loop. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** max_bn2 <= 0.95 through a 5k-step high-LR run with finite loss; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0198 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** Ball projection and Poincare distance are standalone helpers, and the training loop has no saturation guard when projection hits the boundary. Thresholds in wubu_flex_poincare_dist, wubu_flex_ball_project, wubu_flex_svd_rank_k are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Integrate saturation detection, scale-invariant gradient recovery, and low-rank compression into the training loop. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** max_bn2 <= 0.95 through a 5k-step high-LR run with finite loss; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0227 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MLA compression has no absorbed projection path for inference and reconstructs full K/V at every decode step. Only an f32 path exists for wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add an absorbed latent attention path and cache compressed latents plus RoPE keys only. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 4x KV cache reduction and <= 1% top-1 logit divergence; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0228 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MLA compression has no absorbed projection path for inference and reconstructs full K/V at every decode step. Thresholds in wubu_mla_compress, wubu_mla_expand_kv, wubu_mla_forward, wubu_mla_kv_compression_ratio are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add an absorbed latent attention path and cache compressed latents plus RoPE keys only. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 4x KV cache reduction and <= 1% top-1 logit divergence; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0237 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MTP trains with plain cross-entropy only, ignoring rejection-sampling acceptance and entropy-aware multi-step targets. Only an f32 path exists for wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add an optional total-variation MTP objective and track acceptance rate and entropy per horizon. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** speculative acceptance >= 70% on held-out prose and >= 10% draft speedup; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0238 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** MTP trains with plain cross-entropy only, ignoring rejection-sampling acceptance and entropy-aware multi-step targets. Thresholds in wubu_mtp_forward, wubu_mtp_loss_and_grad, wubu_mtp_adam_step are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add an optional total-variation MTP objective and track acceptance rate and entropy per horizon. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** speculative acceptance >= 70% on held-out prose and >= 10% draft speedup; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0407 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO advantages use per-group normalization without mean-only (Dr. GRPO) or heterogeneous-reward scale correction, and KL uses stale probabilities. The wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence post-training path caches full f32 logits and oversized token masks with no fp16 reference cache or compact mask representation.
- **Fix:** Add a configurable advantage estimator, stable log-ratio KL, and reference-policy snapshots. Add fp16 reference logits, packed uint8 masks, and measured reward drift bounds.
- **Metric target:** advantage scale drift <= 1% across reward ranges and finite KL over a 10k-step run; >= 2x memory reduction with <= 0.5% reward drift

### GAP-0408 (P1, original wave 4)

- **File:** `src/wubu_flex_train.c`
- **Weakness:** GRPO advantages use per-group normalization without mean-only (Dr. GRPO) or heterogeneous-reward scale correction, and KL uses stale probabilities. Thresholds in wubu_grpo_update, wubu_grpo_group_advantages, wubu_grpo_kl_divergence are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add a configurable advantage estimator, stable log-ratio KL, and reference-policy snapshots. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** advantage scale drift <= 1% across reward ranges and finite KL over a 10k-step run; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

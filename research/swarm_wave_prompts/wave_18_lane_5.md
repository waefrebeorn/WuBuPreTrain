# WuBu Swarm Wave Lane wave_18_lane_5

Wave: `wave_18`  |  Lane: 5  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_plato_absorb.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0475 (P1, original wave 3)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Grafting lacks a frozen-teacher EMA anchor and rollback when held-out loss degrades beyond tolerance. The wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule rollout and update path runs synchronously and single-process with no batched or parallel execution or measured scaling.
- **Fix:** Add EMA teacher anchors, gradient conflict measurement, and automatic rollback on regression. Add batched rollout workers and parallel gradient accumulation with deterministic reduction order.
- **Metric target:** 0 regression > 0.5% on probe BPC and 100% reversible grafts; >= 2x rollout throughput on 4 workers with identical updates

### GAP-0476 (P1, original wave 3)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Grafting lacks a frozen-teacher EMA anchor and rollback when held-out loss degrades beyond tolerance. The wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule path allocates per-rollout buffers and copies full prompt histories for every group member.
- **Fix:** Add EMA teacher anchors, gradient conflict measurement, and automatic rollback on regression. Share prompt state across group rollouts, reuse bounded buffers, and stage responses one at a time.
- **Metric target:** 0 regression > 0.5% on probe BPC and 100% reversible grafts; >= 30% lower peak RSS at group size 8

### GAP-0467 (P1, original wave 4)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Distillation and contrastive objectives are decoupled functions with no temperature scheduling or batch-size normalization parity. The wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad post-training path caches full f32 logits and oversized token masks with no fp16 reference cache or compact mask representation.
- **Fix:** Add a unified loss composer with temperature annealing, normalized gradients, and teacher-student alignment. Add fp16 reference logits, packed uint8 masks, and measured reward drift bounds.
- **Metric target:** teacher-student KL <= 0.02 after 500 steps and loss scale norm <= 1.0; >= 2x memory reduction with <= 0.5% reward drift

### GAP-0468 (P1, original wave 4)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Distillation and contrastive objectives are decoupled functions with no temperature scheduling or batch-size normalization parity. Thresholds in wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add a unified loss composer with temperature annealing, normalized gradients, and teacher-student alignment. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** teacher-student KL <= 0.02 after 500 steps and loss scale norm <= 1.0; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0477 (P1, original wave 4)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Grafting lacks a frozen-teacher EMA anchor and rollback when held-out loss degrades beyond tolerance. The wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule post-training path caches full f32 logits and oversized token masks with no fp16 reference cache or compact mask representation.
- **Fix:** Add EMA teacher anchors, gradient conflict measurement, and automatic rollback on regression. Add fp16 reference logits, packed uint8 masks, and measured reward drift bounds.
- **Metric target:** 0 regression > 0.5% on probe BPC and 100% reversible grafts; >= 2x memory reduction with <= 0.5% reward drift

### GAP-0478 (P1, original wave 4)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Grafting lacks a frozen-teacher EMA anchor and rollback when held-out loss degrades beyond tolerance. Thresholds in wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add EMA teacher anchors, gradient conflict measurement, and automatic rollback on regression. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 0 regression > 0.5% on probe BPC and 100% reversible grafts; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0469 (P2, original wave 5)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Distillation and contrastive objectives are decoupled functions with no temperature scheduling or batch-size normalization parity. The wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add a unified loss composer with temperature annealing, normalized gradients, and teacher-student alignment. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** teacher-student KL <= 0.02 after 500 steps and loss scale norm <= 1.0; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0470 (P2, original wave 5)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Distillation and contrastive objectives are decoupled functions with no temperature scheduling or batch-size normalization parity. The wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad policy and preference caches are not serialized with CRC, so resumed RL runs cannot reproduce advantages or KL terms.
- **Fix:** Add a unified loss composer with temperature annealing, normalized gradients, and teacher-student alignment. Serialize policy, reference-logit cache, and RNG state with CRC and replay parity.
- **Metric target:** teacher-student KL <= 0.02 after 500 steps and loss scale norm <= 1.0; 100% resume parity and 0 stale-reference drift

### GAP-0479 (P2, original wave 5)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Grafting lacks a frozen-teacher EMA anchor and rollback when held-out loss degrades beyond tolerance. The wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add EMA teacher anchors, gradient conflict measurement, and automatic rollback on regression. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 0 regression > 0.5% on probe BPC and 100% reversible grafts; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0480 (P2, original wave 5)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Grafting lacks a frozen-teacher EMA anchor and rollback when held-out loss degrades beyond tolerance. The wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule policy and preference caches are not serialized with CRC, so resumed RL runs cannot reproduce advantages or KL terms.
- **Fix:** Add EMA teacher anchors, gradient conflict measurement, and automatic rollback on regression. Serialize policy, reference-logit cache, and RNG state with CRC and replay parity.
- **Metric target:** 0 regression > 0.5% on probe BPC and 100% reversible grafts; 100% resume parity and 0 stale-reference drift

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

# WuBu Swarm Wave Lane wave_08_lane_5

Wave: `wave_08`  |  Lane: 5  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_plato_absorb.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0461 (P0, original wave 1)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Distillation and contrastive objectives are decoupled functions with no temperature scheduling or batch-size normalization parity. Boundary coverage for wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add a unified loss composer with temperature annealing, normalized gradients, and teacher-student alignment. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** teacher-student KL <= 0.02 after 500 steps and loss scale norm <= 1.0; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0462 (P0, original wave 1)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Distillation and contrastive objectives are decoupled functions with no temperature scheduling or batch-size normalization parity. The wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad path has no guard for non-finite rewards, zero-variance groups, or overflowing KL terms.
- **Fix:** Add a unified loss composer with temperature annealing, normalized gradients, and teacher-student alignment. Add finite reward clamps, epsilon floors for group mean/std, and KL clamping.
- **Metric target:** teacher-student KL <= 0.02 after 500 steps and loss scale norm <= 1.0; 0 NaN/Inf over 10,000 randomized reward distributions

### GAP-0471 (P0, original wave 1)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Grafting lacks a frozen-teacher EMA anchor and rollback when held-out loss degrades beyond tolerance. Boundary coverage for wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add EMA teacher anchors, gradient conflict measurement, and automatic rollback on regression. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 0 regression > 0.5% on probe BPC and 100% reversible grafts; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0472 (P0, original wave 1)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Grafting lacks a frozen-teacher EMA anchor and rollback when held-out loss degrades beyond tolerance. The wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule path has no guard for non-finite rewards, zero-variance groups, or overflowing KL terms.
- **Fix:** Add EMA teacher anchors, gradient conflict measurement, and automatic rollback on regression. Add finite reward clamps, epsilon floors for group mean/std, and KL clamping.
- **Metric target:** 0 regression > 0.5% on probe BPC and 100% reversible grafts; 0 NaN/Inf over 10,000 randomized reward distributions

### GAP-0463 (P0, original wave 2)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Distillation and contrastive objectives are decoupled functions with no temperature scheduling or batch-size normalization parity. There is no independent differential or brute-force oracle for wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad, so silent drift from the reference math is undetected.
- **Fix:** Add a unified loss composer with temperature annealing, normalized gradients, and teacher-student alignment. Add finite-difference or brute-force reference tests for wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad over multiple seeds with tolerance assertions.
- **Metric target:** teacher-student KL <= 0.02 after 500 steps and loss scale norm <= 1.0; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0464 (P0, original wave 2)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Distillation and contrastive objectives are decoupled functions with no temperature scheduling or batch-size normalization parity. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad.
- **Fix:** Add a unified loss composer with temperature annealing, normalized gradients, and teacher-student alignment. Add a deterministic fuzz corpus and fast regression fixture for wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad to scripts/wubu_regression_eval.sh.
- **Metric target:** teacher-student KL <= 0.02 after 500 steps and loss scale norm <= 1.0; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0473 (P0, original wave 2)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Grafting lacks a frozen-teacher EMA anchor and rollback when held-out loss degrades beyond tolerance. There is no independent differential or brute-force oracle for wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule, so silent drift from the reference math is undetected.
- **Fix:** Add EMA teacher anchors, gradient conflict measurement, and automatic rollback on regression. Add finite-difference or brute-force reference tests for wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule over multiple seeds with tolerance assertions.
- **Metric target:** 0 regression > 0.5% on probe BPC and 100% reversible grafts; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0474 (P0, original wave 2)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Grafting lacks a frozen-teacher EMA anchor and rollback when held-out loss degrades beyond tolerance. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule.
- **Fix:** Add EMA teacher anchors, gradient conflict measurement, and automatic rollback on regression. Add a deterministic fuzz corpus and fast regression fixture for wubu_absorb_graft_step, wubu_absorb_anchor_loss, wubu_absorb_graft_schedule to scripts/wubu_regression_eval.sh.
- **Metric target:** 0 regression > 0.5% on probe BPC and 100% reversible grafts; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0465 (P1, original wave 3)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Distillation and contrastive objectives are decoupled functions with no temperature scheduling or batch-size normalization parity. The wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad rollout and update path runs synchronously and single-process with no batched or parallel execution or measured scaling.
- **Fix:** Add a unified loss composer with temperature annealing, normalized gradients, and teacher-student alignment. Add batched rollout workers and parallel gradient accumulation with deterministic reduction order.
- **Metric target:** teacher-student KL <= 0.02 after 500 steps and loss scale norm <= 1.0; >= 2x rollout throughput on 4 workers with identical updates

### GAP-0466 (P1, original wave 3)

- **File:** `src/wubu_plato_absorb.c`
- **Weakness:** Distillation and contrastive objectives are decoupled functions with no temperature scheduling or batch-size normalization parity. The wubu_absorb_distill_grad, wubu_absorb_infonce_grad, wubu_absorb_relational_grad path allocates per-rollout buffers and copies full prompt histories for every group member.
- **Fix:** Add a unified loss composer with temperature annealing, normalized gradients, and teacher-student alignment. Share prompt state across group rollouts, reuse bounded buffers, and stage responses one at a time.
- **Metric target:** teacher-student KL <= 0.02 after 500 steps and loss scale norm <= 1.0; >= 30% lower peak RSS at group size 8

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.

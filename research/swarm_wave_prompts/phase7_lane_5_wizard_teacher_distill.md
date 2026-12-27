# Phase 7 Lane 5: `wizard` Teacher-Shard Distillation and Output-Quality Acceptance (Gate AJ)

Owned files (disjoint): `include/wubu_wizard_distill.h` (new), `src/wubu_wizard_distill.c` (new), `tests/test_wizard_distill.c` (new), `docs/WIZARD_DISTILL.md` (new), `scripts/wubu_wizard_distill_gate.py` (new), `research/swarm_wave_prompts/phase7_lane_5_wizard_teacher_distill.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-wizard-distill` plus new `SRCS`/`TEST_SUITES` entries for `wubu_wizard_distill` and `test_wizard_distill` only; `scripts/wubu_regression_eval.sh` Gate `AJ` (`gate_AJ`, `[AJ]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry) and `CONFIG_SPEC` keys `gate_aj_*`.

Goal:
1. Add a teacher-shard distillation module on top of `include/wubu_wizard_shard.h` (`WuBuShard`, BF16/F16→F32 decode, deterministic spectral projection into the Poincare ball) and `include/wubu_plato_absorb.h` (`wubu_absorb_dist`, `wubu_absorb_graft_step`, `wubu_absorb_exp0`/`log0`). Do not re-implement the shard reader or the absorption math.
2. Implement the **merge-once-then-distill** recipe driven by config: (a) absorb `gate_aj_donors` teacher shards into a shared Poincare-ball student via geodesic grafting; (b) run on-policy logit distillation over student-generated samples (`wubu_rlvr` GRPO / `wubu_flex_train` primitives); (c) blend the geodesic weight-space term and the logit KL term with configurable weights. All shapes, ranks, seed, curvature, blend and thresholds come from caller-owned config — nothing hardcoded.
3. Implement a rollback path that restores the pre-merge student weights bit-exactly when held-out BPC regresses past the configured bound.
4. `tests/test_wizard_distill.c` must cover BF16/F16 decode round-trip, wrong-shape shard rejection, NaN teacher-logit rejection, missing shard-file rejection, a poisoned-shard rollback fixture, and a held-out teacher/student agreement check; `scripts/wubu_wizard_distill_gate.py` parses the JSON report and exits non-zero on any violation.

Strict numeric failing gates (fail loudly, never warn):
- held-out BPC improvement over the base model `>= gate_aj_min_bpc_gain` (default `0.01`); BPC gap to the teacher `<= gate_aj_max_bpc_gap` (default `0.25`).
- teacher-student top-1 agreement `>= gate_aj_min_teacher_agreement` (default `0.50`) on `gate_aj_eval_tokens` (default `500000`) held-out tokens.
- output-quality: continuation byte-accuracy `>= gate_aj_min_cont_accuracy` (default `0.55`).
- absorbing `gate_aj_donors` (default `2`) shards keeps held-out BPC delta `<= gate_aj_max_merge_bpc_delta` (default `0.02`) and `max_bn2 <= gate_aj_bn2_max` (default `0.80`).
- base-skill preservation: no D10/D11/D12 sniff family regresses by more than `gate_aj_max_sniff_regress_pp` (default `0.5`) after distillation.
- rollback restores weights bit-exactly (`0` bytes differ); wrong-shape, NaN and missing-shard fixtures all rejected; `0` leaks under `make san` and `0` UBSan diagnostics.
- Any missing or non-finite metric in the gate JSON must fail the gate.

Sources / graph-hop (all URLs from live `keenable` calls on 2026-12-26):
- Merge Once, Then Distill: Multi-Teacher On-Policy Distillation — https://arxiv.org/pdf/2612.28478v1.pdf
- The Arithmetic of LLM Post-Training: Merging and Distillation on a Moving Recipient — https://arxiv.org/pdf/2612.17722
- Off-Policy Merging Beats On-Policy Self-Distillation for Continual Learning — https://arxiv.org/pdf/2610.05872.pdf
- GRAFT: Growing Agglomerative Foundation Models via Continual Teacher Distillation — https://arxiv.org/pdf/2610.02597v1
- Where Do Distilled Students Store Thinking? — https://arxiv.org/html/2611.04141v1
- No Pain, More Gain: Iterative Merging for Effective Multi-Teacher On-Policy Distillation — https://arxiv.org/html/2609.34745v1
- Train What You Deploy: Closing the MLP Reachability Gap in Low-Rank Clone Distillation — https://arxiv.org/abs/2609.02006?context=cs.CL

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test` (100% pass), `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB), `scripts/check_all_headers.sh --json` (pass), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AJ` green; commit cleanly on branch (do NOT push). Do not implement anything outside the owned files and shared hot-file anchors.

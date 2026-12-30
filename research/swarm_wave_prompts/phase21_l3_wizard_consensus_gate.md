# Phase 21 Lane 3: wizard consensus-gated privileged self-teacher

Work in /workspace/WuBuPreTrain-phase21-l3 on branch feat/phase21-l3-wizard-consensus-gate, starting from finished commit 8c7d5b5 on feat/phase20-l22-self-teacher-seed-losses.

## Goal
Extend the privileged self-teacher with consensus gating: before distilling an answer position, sample k tutor rollouts (config-driven consensus_samples and consensus_threshold) and only apply the KL pull when the rollouts agree. Questions without consensus contribute zero loss. This replaces a single-rollout confidence gate with an agreement signal and must stay compatible with the existing drift/distill split (control_bpc, drift_gain, distill_gain) and the zero-kept control.

Measure first: reproduce the current L22 numbers on seeds 42, 43, 44, 7, 99 (baseline_bpc, control_bpc, student_bpc, drift_gain, distill_gain) before any change. Then measure the consensus-gated arm on the same seeds and steps. Do not tune seeds or change the baseline.

Do not repeat the gate variants phase20_l22 already tried and rejected: gate margins 0.005/0.01/0.02, on-policy-token gate, top-1 gate, and on-oracle-prefix gate. Consensus across k sampled tutor rollouts is a new mechanism.

Before designing, check the primary sources with /home/box/.cargo/bin/keenable search and keenable fetch:
- GATES: Self-Distillation under Privileged Context with Consensus Gating — https://arxiv.org/pdf/2602.20574v1
- On-Policy Self-Distillation (OPSD) — https://arxiv.org/pdf/2601.18734
Do not fabricate sources. If seeds 43/44 still lose to baseline after the change, record them as CONFIRMED_WEAKNESS and do not hide the losses.

Eligible files: include/wubu_wizard_distill.h, src/wubu_wizard_distill.c, tests/test_wizard_self_teacher.c, README.md, docs/WIZARD_PRIVILEGED_SELF_TEACHER.md, docs/WIZARD_TRAIN.md. Do not edit src/wubu_main.c or src/wubu_os_main.c.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train or the running lanes phase20_l20, phase20_l21, phase20_l24.
- Do not edit the phase20-l22 worktree; this lane starts from its finished commit.
- Timeless C11 naming only. No hardcoded manifold constants; consensus_samples/threshold are config/CLI fields.
- Keep the drift/distill separation: bpc_gain == drift_gain + distill_gain, and a matching zero-kept control.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified self-teacher tests (std + sanitizer) plus the matched seed comparisons. Never full regression.
- Update README.md and docs/WIZARD_PRIVILEGED_SELF_TEACHER.md with exact before/after numbers and any residual seed losses.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.

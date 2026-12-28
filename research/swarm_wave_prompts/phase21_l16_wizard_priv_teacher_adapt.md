# Phase 21 Lane 16: adapt the privileged wizard teacher to use its context

Work in `/workspace/WuBuPreTrain-phase21-l16` on branch `feat/phase21-l16-wizard-teacher-adapt`, starting from `feat/phase21-l3-wizard-consensus-gate` at `cf5421a`.

Do not touch main, push, or use another lane's worktree. Do not edit BLT BPC, D12 curriculum quality, continual live interaction/chat training, or add another sandbox wrapper.

## Measured weakness (verified on `cf5421a`)

Phase 21 Lane 3 recorded a `CONFIRMED_WEAKNESS`: consensus gating helps seed 43 but lowers the 40-step matched BPC gain on seeds 44, 7, and 99 (`-0.0005533763655`, `-0.005329191841`, `-0.002154107729`) and shrinks the seed-42 win from `+0.00776555372` to `+0.003032532262` while reducing kept positions from `114/242` to `36/271`.

The Lane 3 report identifies the root cause, and the code confirms it:

- Every self-teacher step begins by copying the current student into the teacher (`src/wubu_wizard_distill.c`, `memcpy(teacher.params, student.params, ...)`). The only prior training of that byte model is plain CE warm-up on unprivileged text.
- The teacher is therefore evaluated on `[privileged_marker][feedback][prompt]` without ever having learned that prefix format. In the recorded seed-42 run the raw privileged teacher was worse than the student (`teacher_oracle_nll = 1.580097867` versus `1.578730663`), so consensus selects weak or noisy targets instead of making the teacher useful.
- `docs/WIZARD_PRIVILEGED_SELF_TEACHER.md` records the same diagnosis: the tiny CE-warmed model never learned to condition on the out-of-distribution privileged prefix, and consensus agreement does not imply teacher improvement.

This is not a request to retune the consensus threshold. The next compounding step is to teach the privileged copy how to use its privileged view, while keeping the student unprivileged and keeping the no-adaptation path bit-for-bit compatible with `cf5421a`.

## Research hop (Keenable primary sources)

Use `/home/box/.cargo/bin/keenable search` and `keenable fetch` for any additional live research; do not invent citations.

- **π-Distill — Privileged Information Distillation for Language Models**, <https://arxiv.org/abs/2602.04942>: a non-frontier model often cannot use privileged information reliably and must explicitly learn to use it; joint adaptation must also control the teacher–student distribution gap.
- **PAST — Privileged Adaptation from Complete Student Trajectories for On-Policy Self-Distillation**, <https://arxiv.org/abs/2608.08726>: adapt the privileged teacher while regularizing it toward the frozen student, then freeze the adapted teacher and distill onto the student's original prefixes.
- **GATES — Self-Distillation under Privileged Context with Consensus Gating**, <https://arxiv.org/abs/2602.20574>: the existing consensus gate. Keep it; this lane fixes the teacher-quality input to that gate.

## Goal

Add explicit, config-driven privileged-teacher adaptation before each self-teacher distillation step so the teacher learns to exploit `[marker][feedback][prompt]` instead of remaining an out-of-distribution copy of the student.

1. Add a reusable teacher-adaptation routine in `src/wubu_wizard_distill.c` and declare it in `include/wubu_wizard_distill.h`. At each self-teacher step, after taking the frozen student snapshot and before constructing student/teacher targets, optionally run `teacher_adapt_steps` updates on that teacher only.
   - Train against the oracle continuation under the privileged teacher view.
   - Regularize the adapted teacher toward the frozen student snapshot with a configurable proximity term, following π-Distill/PAST rather than unrestricted fine-tuning.
   - Keep all adapter behavior config/CLI driven: at minimum `teacher_adapt_steps`, `teacher_adapt_lr`, and `teacher_adapt_kl_weight`, with range validation and clear invalid-config failures. Add corresponding `--teacher-adapt-*` options and `key=value` config parsing.
   - Use the existing model optimizer and norm/ball guards. Do not hardcode learning rates, KL coefficients, manifold constants, or model dimensions.
2. Add fail-closed acceptance accounting. Measure the teacher's privileged oracle NLL before and after adaptation and restore the teacher snapshot if adaptation fails to improve it, produces non-finite values, or violates the configured bound. Report attempted, accepted, and rejected updates plus before/after NLL. Never update student parameters during teacher adaptation.
3. Preserve the security and determinism invariants:
   - The student view must remain prompt-only and contain no marker or feedback bytes; retain and test the existing leak gates.
   - Teacher adaptation uses its own deterministic RNG stream so it cannot perturb student rollout or consensus randomness.
   - `teacher_adapt_steps = 0` must reproduce `cf5421a` exactly (including the five recorded seed numbers and `--consensus-samples 0` compatibility).
4. Measure the actual five-seed 40-step sweep on the same tiny geometry, seed set (42, 43, 44, 7, 99), warm-up, held-out window, and `min_bpc_gain` used by Lane 3. Report before/after BPC gain, drift/distill split, kept positions, consensus pass counts, teacher oracle NLL, and adaptation acceptance. Do not set a nonzero default or claim a default win unless the measured sweep supports it; otherwise leave the feature opt-in and record the result as a `CONFIRMED_WEAKNESS` with exact numbers. Any performance claim must include the seed table.
5. Update `README.md`, `docs/WIZARD_PRIVILEGED_SELF_TEACHER.md`, and any directly relevant wizard-training doc with the exact measurements, configuration, and remaining limitations.

## Required feature verification (fast only)

Run only focused checks; never run the full `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- Your new/modified test suite(s), including deterministic, isolation, rollback, invalid-config, and `teacher_adapt_steps = 0` compatibility cases, plus the existing `test_wizard_self_teacher` target. If you add a targeted gate, run it directly with `make`.
- Run a narrowly targeted five-seed measurement command, not the full repo regression suite.

## Rules

- Timeless names only; no version suffixes or `vX.Y` names.
- No hardcoded manifold constants or hyperparameters.
- Do not modify D10/D11/D12 quality or NIAH fixtures. Keep D10/D11/D12 and NIAH (`2/4 = 50%`, one-sided `p = 0.2617`) as `CONFIRMED_WEAKNESS` unless separately measured.
- Do not touch main, do not push, and do not run the full regression script.
- Remove build artifacts, inspect the staged diff for secrets or unrelated changes, and commit cleanly on `feat/phase21-l16-wizard-teacher-adapt` only.

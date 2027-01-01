# Live Verifiable Reasoning & OS-Agent RL Frontier (Gate AT)

Phase 11 Lane 2 connects `wubu_fast` + `wubuos` to a live verifiable RL
post-training loop (GRPO / R1-Zero-style verifiable rewards / Gate AN ProRL
task domains / Gate AI `wubuos` OS-shell tasks) over held-out math, code and
OS-shell tasks with exact verifier rewards, KL / ball-norm stability and
checkpoint rollback on regression.

The implementation is timeless and config-driven:

| File | Role |
| --- | --- |
| `include/wubu_live_rl.h` | Public API + config/report structs |
| `src/wubu_live_rl.c` | Task suites, exact verifiers, GRPO loop, rollback, report |
| `tests/test_live_rl.c` | Unit + live integration + planted rollback fixtures |
| `tests/test_live_rl_gradcheck.c` | Finite-difference check of the digit-restricted policy gradient |
| `scripts/wubu_live_rl_gate.py` | Gate AT numeric gate |
| `src/wubu_main.c` | `--rl-train` / `--rl-eval` CLI wiring in `wubu` / `wubu_fast` |

Nothing about the manifold or the optimiser is baked into the module: group
size, KL coefficient, learning rate, clip epsilon, AdamW betas, ball-norm
bound (`max_bn2`), KL bound (`max_kl`), rollback threshold (`max_drop_pp`),
task counts, operand range, digit budget and seeds all come from
`WuBuLiveRlCfg` / `WuBuLiveRlSuiteCfg` (CLI-configurable).

## Held-out task suites

`wubu_live_rl_suite_build()` generates three deterministic task domains from a
config seed, then a held-out split from a second, disjoint seed:

- **Math** — integer arithmetic expressions (`a+b`, `a-b`, `a*b`, `a+b*c`,
  `(a+b)*c`, `min+max`). The exact expected answer is recomputed with
  `wubu_sym_eval`.
- **Code** — tiny code tasks (`x*y+2`, `x+y*3`, `x*x-y`, `(x+y)*2`,
  `max-min`) with the argument values substituted; the verifier re-evaluates
  the substituted expression with `wubu_sym_eval`.
- **OS-shell** — shell-style calculator commands evaluated through the real
  `wubuos` trapped tool evaluator (`wubu_os_tool_eval`, the same symbolic
  evaluator behind `wubu_os_submit` / `WUBU_OS_SYSCALL_TOOL_EXEC`).

Held-out task prompts are filtered so they never collide with the train split;
`WuBuLiveRlSuite.overlap` must be `0`, and the gate asserts it.

## Exact verifier rewards

`wubu_live_rl_verify()` parses the integer answer, re-runs the domain's exact
verifier (symbolic evaluator / WuBuOS trap) and returns:

- `exact` / `reward` — `1.0` iff the parsed answer is the exact expected value;
- `shape` — the exact digit-match fraction of the canonical expected answer
  (used only as a dense, still-exact credit-assignment signal during training).

Wrong answers, malformed completions and unsafe OS expressions score `0`; an
unsafe OS expression is rejected outright (`WUBU_LIVE_RL_ERR_VERIFIER`).

## Live GRPO loop

`wubu_live_rl_train()` runs on real `WuBuModel` parameters:

1. Greedy held-out accuracy is measured before training and after every
   `eval_every` steps (`wubu_live_rl_evaluate`).
2. For each train task, `group_size` digit-level rollouts are sampled from the
   model's byte logits restricted to the `'0'..'9'` digit alphabet
   (`wubu_seq_logits`), producing a sampled answer and per-token log-probs.
3. The exact verifier scores each rollout; per-position (digit) rewards are
   group-normalised with `wubu_rlvr_group_advantages`.
4. `ppo_epochs` clipped-surrogate passes are applied with a frozen reference
   policy (`ref_copy`) supplying the KL penalty.  The ratio and the k3 KL are
   defined over the digit-restricted policy `p_digit = softmax('0'..'9')`, so
   the gradient is `∇(-log p_digit(a))`, computed by
   `wubu_live_rl_digit_policy_grad()` from
   `wubu_seq_last_token_loss_grad()` plus the digit-renormalisation correction
   `-Σ_d p_digit(d) ∇(-log p_full(d))` (the raw full-vocabulary CE gradient is
   not the gradient of the policy being optimised).  Gradients are applied
   with a config-driven AdamW step and global gradient clip.
5. Stability guards track the per-step KL estimate and the maximum ball norm
   (`max_bn2`) returned by every gradient call. Any KL / ball-norm /
   non-finite violation restores the best snapshot and stops the run.
6. When held-out accuracy regresses by more than `max_drop_pp` percentage
   points, `wubu_live_rl_guard_regression()` restores the best snapshot
   (parameters + AdamW moments + step counter) and increments
   `stats.rollbacks`.

The CLI writes the (current/best) model with an atomic temp-file + rename
(`wubu_live_rl_save_checkpoint`) and a JSON report with
`wubu_live_rl_write_report`.

## CLI

```bash
# live GRPO post-training with held-out evaluation + rollback + report
./wubu_fast --rl-train --scale tiny \
  --rl-steps 100 --rl-group-size 8 --rl-epochs 1 \
  --rl-tasks 2 --rl-heldout 4 --rl-operand-max 9 --rl-max-digits 1 \
  --rl-lr 0.01 --rl-seed 11 --rl-holdout-seed 71 --rl-max-kl 50 \
  --rl-eval-every 20 --rl-report /tmp/live_rl_report.json \
  --save /tmp/live_rl_best.wubu

# held-out verifiable benchmark evaluator on any checkpoint
./wubu_fast --rl-eval --load /tmp/live_rl_best.wubu \
  --rl-tasks 2 --rl-heldout 4 --rl-operand-max 9 --rl-max-digits 1 \
  --rl-seed 11 --rl-holdout-seed 71

# or evaluate a freshly initialised model (the "before" baseline)
./wubu_fast --rl-eval --scale tiny --seed 42 \
  --rl-tasks 2 --rl-heldout 4 --rl-operand-max 9 --rl-max-digits 1 \
  --rl-seed 11 --rl-holdout-seed 71
```

For `--rl-eval` pass the same `--rl-tasks` / `--rl-heldout` / operand flags
used for training so the held-out suite (which is filtered against the train
split) is identical.

## Real before/after checkpoint accuracy (measured on this box)

Measured with `wubu` (std `-O2`, identical algorithm to `wubu_fast`) and a
randomly initialised 1-layer `d_model=32` tiny model (`--scale tiny --seed
42`), 12 held-out tasks (4 per domain, `--rl-heldout 4 --rl-tasks 2
--rl-operand-max 9 --rl-max-digits 1`).

| Run | Held-out exact before | Held-out exact after | Per-domain after (math / code / os) | Steps (of 100) | Rollbacks | Params changed | max_bn2 | mean KL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seed 11 / holdout 71 | 0/12 = 0.0000 | **2/12 = 0.1667** | 0.00 / 0.25 / 0.25 | 40 | 1 | 77,506 | 0.7419 | 0.1408 |
| seed 13 / holdout 77 | 0/12 = 0.0000 | **2/12 = 0.1667** | 0.25 / 0.25 / 0.00 | 40 | 1 | 77,570 | 0.7235 | 0.2290 |

(Run with the corrected digit-restricted policy gradient.  Before that fix the
same two seeds reported `0.2500` and `0.3333`; across six seeds the corrected
run is statistically indistinguishable — mean held-out exact 0.153 vs 0.167 —
so the fix is a correctness fix, not an accuracy claim.)

Run 1 report (`--rl-report`):

```text
[WuBu LIVE-RL] steps=40 tasks=80 rollouts=640 rollbacks=1
heldout 0.0000->0.1667 (math 0.0000->0.0000 code 0.0000->0.2500 os 0.0000->0.2500)
loss=0.0028 kl=0.1408 max_kl=10.0868 max_bn2=0.7419 changed=77506 finite=1
```

Run 2 (seed 13) report:

```text
[WuBu LIVE-RL] steps=40 tasks=80 rollouts=640 rollbacks=1
heldout 0.0000->0.1667 (math 0.0000->0.2500 code 0.0000->0.2500 os 0.0000->0.0000)
loss=0.0046 kl=0.2290 max_kl=48.2745 max_bn2=0.7235 changed=77570 finite=1
```

Both runs end with `rollbacks=1`: an evaluation point regressed past
`max_drop_pp = 5.0` pp, the best snapshot was restored, and training stopped
early; the reported "after" accuracy and the saved checkpoint are the best
snapshot, not the regressed state.

## Digit-policy gradient check

The GRPO ratio and the k3 KL are defined over the digit-restricted policy
`p_digit = softmax('0'..'9' logits)`.  `wubu_seq_last_token_loss_grad()`
returns the gradient of the *full-vocabulary* cross-entropy, whose gradient
differs by the digit renormaliser
`Z = Σ_d p_full('0' + d)`: `∇(-log p_digit(a)) = ∇(-log p_full(a)) - Σ_d
p_digit(d) ∇(-log p_full(d))`.  Using the raw full-vocabulary gradient makes
the update scale with `Z` (about 0.045 for a byte-vocab model) and leaks
probability mass onto non-digit tokens: on the tiny test model the old
direction has cosine 0.678 with the correct one.

`wubu_live_rl_digit_policy_grad()` applies the correction and is covered by
`tests/test_live_rl_gradcheck.c` (`make test_live_rl_gradcheck`), which
central-differences `-log p_digit(action | prompt)` over the model parameters:

- corrected gradient max relative error `1.12e-2` / `7.92e-3` over 2039 / 1428
  significant parameters (float32 finite-difference noise floor);
- the uncorrected full-vocabulary CE gradient fails the same check with max
  relative error `2.53e6` / `3.55e6`, so a revert of the fix is caught.

## Gate AT

`make eval-live-rl` builds `test_live_rl` and runs
`scripts/wubu_live_rl_gate.py`. The gate asserts:

- disjoint train/held-out suites (0 prompt overlap, 3 domains);
- exact verifiers accept exact answers, reject wrong/malformed answers and
  reject unsafe OS expressions;
- the OS-shell task executes through `wubu_os_submit` / `wubu_os_run_pending`;
- live training changes parameters (>= 1), stays finite, and respects the
  configured `max_bn2` and `mean_kl` bounds;
- the rollback guard restores the best snapshot on accuracy regression;
- an instability run rolls the model back bit-identically; the bound is
  calibrated from the measured ball norm of a non-zero-advantage group on
  the same fresh tiny model (permissive-bound negative control first, then
  `max_bn2 = 0.5 * measured_bn2`), so the fixture does not depend on sampler
  luck or on the current all-on curvature scale;
- `wubu --rl-eval` runs end-to-end.

`STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` includes Gate AT with
config keys `gate_at_train_tasks`, `gate_at_heldout_tasks`, `gate_at_steps`,
`gate_at_seed`, `gate_at_max_bn2`, `gate_at_max_kl`.

## Honest caveats

- The measured numbers use a tiny randomly initialised model and a small
  1-digit-answer suite (12 held-out tasks) so the gate is fast on CPU; they
  show the loop is live, stable and able to improve exact held-out accuracy,
  not a frontier-model reasoning result.
- The KL gauge is the same per-action k3-style ratio estimator used by
  `wubu_rlvr` (`q/p - log(q/p) - 1`), so its scale is large and spiky after an
  aggressive update; the default `max_kl` and CLI tuning must be set from the
  config (the doc runs use `--rl-max-kl 50`).
- The held-out suite is generated with a second seed and filtered against the
  train split, so `--rl-eval` should be given the same suite-defining flags as
  training.
- `--rl-train` here post-trains from a random init or a `--load` checkpoint;
  it does not download a pretrained model or touch `/workspace/WuBuPreTrain`.

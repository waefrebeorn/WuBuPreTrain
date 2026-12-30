# Hyperbolic GRPO/RLVR Reward Shaping (Gate AA)

`include/wubu_hyper_rl.h` + `src/wubu_hyper_rl.c` add a Riemannian GRPO/RLVR
shaping layer on top of the existing RLVR, Riemannian-optimizer and
Plato-absorption primitives:

| Primitive | Used for |
| --- | --- |
| `wubu_sym_eval` (`wubu_rlvr.h`) | exact-integer verifier for every scored reward |
| `wubu_rlvr_group_advantages` (`wubu_rlvr.h`) | inside-group advantage normalisation |
| `wubu_absorb_exp0` / `wubu_absorb_log0` / `wubu_absorb_dist` (`wubu_plato_absorb.h`) | Poincare-ball latent lift and geodesic distance |
| `wubu_riem_project` (`wubu_riemann_opt.h`) | interior-boundary projection under `max_bn2` |

Every geometry and training parameter is supplied by the caller through
`WuBuHyperRlShapeCfg` / `WuBuHyperRlTrainCfg`; nothing is a compile-time
manifold constant.

## Geodesic potential dense reward (LaPha pattern)

For each group member `i` a latent state `x_i in B_c^d` is lifted from a
tangent feature vector with `wubu_absorb_exp0` and projected under `max_bn2`.
The verified-correct state `x*` is the prototype of the task's exact answer.
The node potential is the negative Poincare geodesic distance

```
phi_i = - d_c(x_i, x*)                (wubu_absorb_dist)
r'_i  = r_i + potential_scale * phi_i
```

so members whose latent state is closer to the verified-correct state receive a
higher dense reward. All geometry (`curvature`, `potential_scale`, `max_bn2`,
`max_norm_ratio`) comes from `WuBuHyperRlShapeCfg`.

## Worst-case constrained objective (Weakest Link pattern)

`wubu_hyper_rl_group_objective`:

1. adds the scaled potentials to the terminal verifiable rewards;
2. normalises the group with `wubu_rlvr_group_advantages`;
3. multiplies the lowest-reward group member's advantage by `worst_case_weight`
   and re-normalises inside the group;
4. caps the normalised advantage standard deviation at `max_adv_std`.

A zero-variance group is reported as `collapsed`; `wubu_hyper_rl_group_is_valid`
rejects a collapsed group on a non-trivial task. This prevents a sub-1B student
from collapsing to one easy mode.

## On-policy distillation term (CoDistill-GRPO pattern)

`wubu_hyper_rl_distill_reward` consumes a caller-owned teacher distribution
tensor (`teacher_probs` pointer + `teacher_len` element count, shape
`[n_tasks, vocab]`) and returns the log-probability bonus for the on-policy
sampled action. No teacher file format is hardcoded; the tensor is supplied by
config pointer + length and is optional (`teacher_len == 0`).

## Deterministic verifiable task set

`wubu_hyper_rl_task_count` / `wubu_hyper_rl_task_prompt` expose 32 exact-integer
arithmetic prompts with answers in `[0, 9]`. Every expected answer and every
accepted reward is reproduced with `wubu_sym_eval`
(`wubu_hyper_rl_verify_task`, `wubu_hyper_rl_verify_reward`); anything the
symbolic evaluator cannot reproduce is rejected (zero non-verifiable rewards
allowed by the gate).

## Offline harness + Gate AA

`wubu_hyper_rl_gate_run` trains three policies over the same seeded initial
state for `steps` deterministic steps:

* flat-GRPO control: terminal reward only, no worst-case weighting;
* mean-mode control: geodesic shaping with `worst_case_weight = 1`;
* worst-case mode: geodesic shaping + weakest-link weighting.

It reports held-out pass@1 gain over the flat control, worst-case-mode gain
over the mean-mode control on the hardest quartile, `max_bn2`, `max_adv_std`,
collapse events, non-verifiable rewards, tasks scored and the same-run
wall-clock overhead of reward shaping versus the flat baseline.

`tests/test_hyper_rl.c` runs unit tests, planted failing fixtures (collapsed
group, NaN state, out-of-ball state, non-verifiable reward) and emits a
`HYPER_RL_GATE_JSON` report. `scripts/wubu_hyper_rl_gate.py` runs the binary,
parses the report and fails loudly on any violation.

Run it directly with:

```
make eval-hyper-rl
```

or through the regression harness (Gate AA):

```
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```

Gate AA thresholds live in the runner config (`gate_aa_*`):

| Key | Default |
| --- | --- |
| `gate_aa_steps` | 200 |
| `gate_aa_min_pass_gain_pp` | 3.0 |
| `gate_aa_bn2_max` | 0.80 |
| `gate_aa_max_adv_std` | 2.0 |
| `gate_aa_max_overhead_pct` | 15.0 |
| `gate_aa_min_tasks` | 24 |
| `gate_aa_min_worst_mode_gain_pp` | 2.0 |
| `gate_aa_seed` | 42 |
| `gate_aa_seeds` | 5 |

## Red-team caveats

The independent Phase 6 audit ([`research/REDTEAM_PHASE6.md`](../research/REDTEAM_PHASE6.md)) confirmed three limits that Gate AA does not hide:

- the 32-task arithmetic suite is used for both training and evaluation, so the reported pass gain is in-sample rather than held-out;
- `wubu_hyper_rl.c` is not called by the `wubu_fast` training runtime;
- the on-policy distillation term defaults off (`distill_weight = 0.0`, no teacher tensor), so Gate AA does not establish a distillation gain.

## Live model trainer: KL anchor temperature + gradient safety

`wubu_hyper_rl_model_train` now measures and applies the KL anchor on the base
(temperature 1) policy: the roll-out sampling temperature only changes the
exploration distribution, so `mean_kl`/`max_kl` and the anchor gradient are
temperature-independent. The analytic last-token NLL gradient is checked for a
finite returned loss, and an optimizer allocation failure fails the run instead
of silently skipping the update.

`tests/test_hyper_rl_model.c` (`make test_hyper_rl_model`) adds:

* central finite-difference verification of `wubu_seq_last_token_loss_grad` on
  a tiny `WuBuModel` (24 parameter probes, max relative error <= 5e-2);
* policy-gradient sign regression: 64 training steps raise the verified digit
  probability on a trained prompt;
* KL anchor regression: reported `mean_kl` at `temperature = 0.01` is 0 (60.22
  before the fix), and `kl_beta = 0.5` does not increase reference KL.

## References

* Latent Poincare shaping for agentic RL (LaPha) — https://arxiv.org/pdf/2602.09375v1
* CoDistill-GRPO — https://arxiv.org/abs/2605.08873
* The Weakest Link: worst-case constrained reasoning distillation — https://arxiv.org/html/2610.00332
* Self-Supervised On-Policy Distillation — https://arxiv.org/abs/2605.17497
* When and Where to Trust the Teacher — https://arxiv.org/abs/2609.28385
* Beyond the Best Teacher (solution manifold) — https://arxiv.org/html/2607.27770v1
* Reinforcement Learning vs. Distillation — https://arxiv.org/pdf/2505.14216v2.pdf
* Learning to Steer, Steering to See (RLVR geometry) — https://arxiv.org/html/2609.34344

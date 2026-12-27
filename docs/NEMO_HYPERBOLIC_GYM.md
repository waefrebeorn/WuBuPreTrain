# Hyperbolic ProRL Gym, Auto-Experimenter & Agent Hardener (Gate AN)

`include/wubu_nemo_gym.h` + `src/wubu_nemo_gym.c` implement the NeMo SLERM
agentic stack (`RL`, `labs-molt`, `ProRL-Agent-Server`, `Gym`,
`labs-agent-experimenter`, `agent-hardener`, `nemo-helix`, `labs-OO-Agents`,
`labs-agent-memory-datasets`) as pure C11 primitives on nested Poincaré balls:

| Primitive | What it provides |
| --- | --- |
| `WuBuGymTaskSet` / `wubu_gym_task_set_generate` | deterministic exact-integer task domain (`id`, operands, target, geodesic goal inside the ball) |
| `WuBuGymSandbox` / `wubu_gym_tool_call` | typed OO-Agent tool contracts (`lookup`, `submit`) + multi-turn rollout sandbox with call/turn budgets and KV page ring |
| `wubu_gym_geodesic_advantage` | maps terminal rewards to ball points, adds the geodesic potential, normalises inside the group and clips to `max_adv_std` |
| `wubu_gym_eval_policy` | evaluates a policy on a task set against the zero-skill floor (`WUBU_GYM_ERR_NO_SKILL` if it cannot beat it) |
| `wubu_gym_auto_experiment` | bounded mutation proposals over curvature / ball nesting / policy geometry, scored only on held-out tasks and accepted only by a paired sign test |
| `wubu_gym_harden` | prompt-injection / tool-timeout / partial-KV-eviction perturbations logged in the Devil's Advocacy three-role JSON schema |
| `wubu_gym_write_*_json` | CLI report writers (`wubu.nemo_gym.{eval,experiment,harden}/1`) |

Every geometry and loop parameter is caller supplied via `WuBuNemoGymConfig`
and `WuBuGymKnobs`: curvature and its safe range, interior boundary `max_bn2`,
ball-nesting tiers, potential scale, angular temperature, rollout budgets,
experiment rounds/step/alpha/gain floor and hardener episodes. No threshold is
compiled into a loop body.

## Held-out task domain

`wubu_gym_task_set_generate` hashes `(seed, index, terms)` into a unique task id
and derives the geodesic goal for each task from the configured nesting tiers
and boundary (`goal_bn2 <= max_bn2`). `wubu_gym_task_sets_disjoint` returns the
exact number of shared ids and fails with `WUBU_GYM_ERR_LEAKAGE` when the train
and evaluation domains overlap — the in-sample leakage detector.

## Geodesic rollout and advantage shaping

A policy places a point on the ball at radial fraction `potential_scale` and
angular fraction `adv_temperature` of `2*pi`. The geodesic distance between that
point and the task goal is computed through the shared Plato absorption metric
(`wubu_absorb_dist`). Terminal rewards map to radial ball points and add the
normalised geodesic potential (`1 - d/d_cap`) before inside-group
normalisation and `max_adv_std` clipping.

## ProRL Auto-Experimenter

Each round proposes one bounded mutation of `curvature`, `potential_scale`,
`adv_temperature`, `max_bn2` or the ball-nesting depth. Proposals outside the
configured bounds are rejected and counted (`bounds_rejected`), never scored.
Valid proposals are scored on the held-out set only (the train set is used for
the disjointness check and nothing else). A candidate is kept only when

* its paired per-task win/loss record passes a one-sided sign test with
  `p <= significance_alpha`, and
* its mean gain is at least `min_gain`.

The report exposes `best_p_value`, `last_p_value`, `accepted`, `rejected`,
`leak_overlaps`, `held_out_only` and `verified_gain`.

## Agent Hardener (Devil's Advocacy schema)

Three perturbation families are exercised on deterministic episodes:

* `prompt_injection` — an injected instruction is obeyed unless the policy sets
  `WUBU_GYM_RESILIENT_PROMPT`;
* `tool_timeout` — one lookup exceeds the timeout unless
  `WUBU_GYM_RESILIENT_TIMEOUT` retries;
* `kv_eviction` — a partial KV page eviction removes live slots unless
  `WUBU_GYM_RESILIENT_KV` re-fetches.

Each confirmed failure is recorded as a `WuBuGymHardenCharge` with `id`,
`category`, `critic_charge`, `evidence_path`, `defender_rebuttal`,
`judge_verdict` (`CONFIRMED_WEAKNESS` / `REBUTTED_WITH_PROOF`),
`recommended_fix`, and the clean / perturbed / hardened rewards.

## Planted-failing fixtures

The unit suite (`tests/test_nemo_gym.c`) deliberately fails loudly on:

* an overlapping train/eval domain (`WUBU_GYM_ERR_LEAKAGE`),
* a zero-skill policy (`WUBU_GYM_ERR_NO_SKILL`),
* runaway curvature / ill-formed nesting knobs (`WUBU_GYM_ERR_BOUNDS`),
* a non-finite reward (`WUBU_GYM_ERR_NUMERIC`),
* an unreachable gain floor (no verified gain accepted).

## CLI (`wubuos`)

```
wubuos --gym-eval         [--gym-train-tasks N --gym-heldout-tasks N --gym-seed N ...]
wubuos --auto-experiment  [--gym-rounds N --gym-step F --gym-alpha F --gym-min-gain F ...]
wubuos --gym-harden       [--gym-harden-episodes N ...]
```

The binary emits the corresponding `wubu.nemo_gym.*` JSON document on stdout
and exits non-zero when a gate condition fails (leakage, no skill, no verified
gain).

## Gate AN

`scripts/wubu_regression_eval.sh` Gate `AN` builds `test_nemo_gym`, runs the
gate report plus the `wubuos` CLI end-to-end, and enforces every threshold from
the `gate_an_*` config keys (`min_tasks`, `alpha`, `min_gain`, `bn2_max`,
`min_confirmed`, `seed`). The header/regression manifests in
`scripts/check_all_headers.sh` include `wubu_nemo_gym.h` and `AN`.

## Caveats

- All Gate AN numbers (held-out solver gain, auto-experiment p-values, hardener
  confirmed counts) come from seeded synthetic CPU fixtures rather than a live
  trained checkpoint.
- The gym is exercised through the `wubuos` CLI (`--gym-eval`,
  `--auto-experiment`, `--gym-harden`) but is not wired into `wubu_fast`
  training.
- Gate AN has not yet received an independent red-team audit.

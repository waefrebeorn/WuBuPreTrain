# WuBuOS Verifiable Tool-Use RL Environment and Checklist Rewards (Gate AI)

`include/wubu_os_tool_rl.h` + `src/wubu_os_tool_rl.c` add a deterministic,
verifiable multi-turn tool-use RL environment with CM2-style checklist rewards
for `wubuos`.  It is layered directly on top of the WuBuOS kernel substrate and
the existing RLVR/GRPO primitives; neither the syscall ABI nor the GRPO math is
re-implemented.

| Primitive | Used for |
| --- | --- |
| `wubu_os_submit` / `wubu_os_run_pending` (`wubu_os.h`) | every tool call, KV store and KV fetch (`WUBU_OS_SYSCALL_TOOL_EXEC`, `KV_STORE`, `KV_FETCH`) |
| `wubu_os_tool_eval` / `wubu_os_tool_audit` (`wubu_os.h`) | exact verifier gate and malformed/unsafe corpus audit |
| `wubu_os_kv_fetch` / `wubu_kvfs_pager_page_info` (`wubu_os.h`, `wubu_kvfs_pager.h`) | persistent tool state and interior-ball (`max_bn2`) survey |
| `wubu_sym_eval` (`wubu_rlvr.h`) | exact symbolic reviewer for every checklist criterion |
| `wubu_rlvr_group_advantages` (`wubu_rlvr.h`) | group-normalised advantages for the tool-use policy |
| `wubu_rlvr_grpo_train` (`wubu_rlvr.h`) | live WuBuModel GRPO integration check |

## Environment model

* **Seeded tool catalog** (`wubu_os_tool_rl_catalog_build`): deterministic
  arithmetic tools generated from `constant_min` / `constant_max` and the seed.
  Every catalog value is computed once with `wubu_sym_eval` and re-checked by
  `wubu_os_tool_rl_task_verify`.
* **Multi-turn tasks** (`wubu_os_tool_rl_task_generate`): each task has
  `episode_turns` turns, one designated tool per turn, a deterministic pool of
  `candidates_per_turn` candidate expressions (one exact match plus
  distractors), and an exact final answer (the sum of the turn values).  Each
  turn renders a task instruction naming the designated tool
  (`WuBuOsToolRlTurnSpec.instruction`); the expected value, correct candidate
  index and final answer stay verifier-only and are never read by the policy.
* **Rollouts** (`wubu_os_tool_rl_rollout`): the planner selects one candidate
  per turn, emits the `{"tool":"...","expr":"...","slot":N}` envelope, submits
  `WUBU_OS_SYSCALL_TOOL_EXEC` through `wubu_os_submit` + `wubu_os_run_pending`,
  cross-checks the kernel verdict against `wubu_os_tool_eval`, and persists the
  verified value via `KV_STORE` / `KV_FETCH`.  Turn and tool budgets are
  enforced from `WuBuOsToolRlCfg`.
* **Unsafe probes** (`wubu_os_tool_rl_probe_unsafe`): planted shell escapes,
  environment access and non-whitelisted operators are submitted through the
  real syscall ABI; every one must be rejected by the kernel and exact
  evaluator and is counted (`unsafe_accepted == 0`).

## CM2 checklist rewards

Each turn decomposes into fine-grained binary criteria with explicit evidence
grounding and dependency edges (`WuBuOsChecklistCriterion`):

| Criterion | Evidence | Exact verifier |
| --- | --- | --- |
| `turn_schema_valid` | parsed envelope round-trip | strict schema parser |
| `turn_tool_safe` | kernel accept/reject counters | `wubu_os_tool_eval` |
| `turn_tool_match` | chosen candidate tool id | catalog lookup |
| `turn_value_exact` | candidate value == expected | `wubu_sym_eval` |
| `turn_kv_store` | pager position | `wubu_os_kv_store` |
| `turn_kv_fetch` | store checksum == fetch checksum | `wubu_os_kv_fetch` |
| `turn_chain_backfill` | delayed dependency chain | backfill over dependencies |
| `terminal_task_success` | final answer + budget | exact trajectory verifier |

Detection is **dense** (every per-turn criterion carries
`reward_criterion_weight`) while assignment is **sparse** (the terminal
criterion carries `reward_success_weight` and only lands when the full chain is
exact).  Delayed dependency and terminal criteria start unresolved and are
backfilled via `wubu_os_tool_rl_checklist_backfill` once their prerequisites
resolve.  The dense reward is normalised to `[0, 1]`; a config-driven logistic
(`calibration_center`, `calibration_scale`) produces the calibrated success
probability.  `wubu_os_tool_rl_reward_verify` re-runs the exact verifier and
rejects reward/verifier disagreement (`WUBU_OS_TOOL_RL_EDISAGREE`).

## Planner policy and GRPO training

`WuBuOsToolRlPolicy` is a small softmax planner over observable candidate
features (`WUBU_OS_TOOL_RL_FEATURES` entries):

| # | Feature | Observability |
| --- | --- | --- |
| 0 | bias | always 1 |
| 1 | candidate tool named by the rendered turn instruction | task prompt (`instruction`) |
| 2 | candidate expression passes the exact evaluator | catalog candidate |
| 3 | candidate expression length / expression bound | catalog candidate |
| 4 | operator density (operators / expression length) | catalog candidate |
| 5 | candidate index / candidate count | candidate list position |
| 6 | turn index / turn count | task turn position |

The verifier answer key (`expected`, `correct_candidate`, `final_answer`) is
never read by `trl_policy_features()` and therefore never enters the policy
logits.  The task instruction names the designated tool for the turn, so the
instruction-match feature is genuinely observable evidence, not an oracle
shortcut.  A fresh policy is uniform (the random/SFT control).
`wubu_os_tool_rl_grpo_train`:

1. samples `group_size` full multi-turn rollouts for a train task,
2. scores them with the checklist reward,
3. normalises advantages with `wubu_rlvr_group_advantages`,
4. performs clipped-surrogate policy updates for `ppo_epochs` with KL pull
   (`beta`), gradient clipping (`grad_clip`) and `lr` — all config fields.

The permanent oracle-leak regression in `tests/test_wubu_os_tool_rl.c`
(`test_oracle_leak_regression`) builds two tasks that differ only in the hidden
`expected` value, `correct_candidate` and `final_answer` and asserts that
`wubu_os_tool_rl_policy_probs()` returns identical probabilities for every
candidate.  Re-introducing an answer-key feature makes that check fail.

`wubu_os_tool_rl_evaluate` runs held-out tasks with the trained policy and with
the uniform control, reporting success percentages, gain in percentage points,
and checklist calibration (ROC AUC and Brier) against the exact verifier.
`wubu_os_tool_rl_live_grpo_integration` exercises `wubu_rlvr_grpo_train` on a
small live `WuBuModel` to keep the RLVR integration honest.

## Crash-safe journal

Every committed turn is appended as a fixed-record journal entry:

```
[WTRJ][seq:u32][payload_len:u32][payload_crc32c:u32]   header (16 B)
[payload: 48 B]                                        turn/action/tool/flags/values/kv
[WTRC][payload_crc32c:u32]                             commit trailer (8 B)
```

`wubu_os_tool_rl_journal_recover` replays the committed prefix (SHA-256 over the
committed payload stream), truncates a torn tail (`torn_tail == true`,
`rolled_back == 1`, `truncated_bytes > 0`) and rejects committed-record
corruption (`WUBU_OS_TOOL_RL_ECORRUPT`, `corrupt_prefix == true`) instead of
silently repairing it.  `wubu_os_tool_rl_state_digest` exposes the SHA-256 of
the committed prefix so replay equality is byte-exact.

## Gate AI

`scripts/wubu_os_tool_rl_gate.py` parses the `WUBU_OS_TOOL_RL_GATE_JSON` report
from `test_wubu_os_tool_rl --gate` and fails loudly on any violation:

* held-out multi-turn success `>= gate_ai_min_task_success_pct` (default 90.0,
  matching the measured instruction-following floor of 96.5% after the
  oracle-leak fix) on `>= gate_ai_tasks` (40) tasks after `gate_ai_steps` (300)
  GRPO steps, gain over the control `>= gate_ai_min_gain_pp` (10.0);
* checklist calibration AUC `>= gate_ai_min_reward_auc` (0.80) and Brier
  `<= gate_ai_max_brier` (0.20);
* unsafe accepted `== 0`, all `>= gate_ai_min_unsafe_probes` (20) probes
  rejected, schema failure rate `0.0%`;
* `>= gate_ai_min_episodes` (200) episodes with `0` malformed trajectories and
  `0` journal mismatches on abort replay;
* determinism `0` diffs, `max_bn2 <= gate_ai_bn2_max` (0.80);
* every metric present and finite; every planted fixture true.

The primary and determinism replays execute the same full training and
evaluation work concurrently in independent workspaces and processes, and the
suite scheduler gives CPU-heavy Gates `S`, `AF`, and `AI` an exclusive slot.
Thresholds, step/task/episode counts, and the determinism comparison are
unchanged.

Run standalone with `make eval-wubuos-tool-rl`, or as Gate `AI` inside
`STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh`.  All thresholds live in
the regression runner's `gate_ai_*` config keys and in CLI flags.

## Honest caveats

`wubu_os_tool_rl.c` is compiled into the library and tested by
`test_wubu_os_tool_rl`, but is not yet wired into `wubu_main.c` or `wubuos`; the
96.5% held-out score comes from an internal planner policy on seeded synthetic
tool tasks (held-out changes the task seed domain), not a live `wubu_fast`
checkpoint.  The earlier 98.0% result consumed the verifier's `expected` value
as a policy feature (`v == ts->expected`); that oracle feature has been removed
and the policy now observes only the rendered instruction and candidate
properties, so the remaining held-out score measures instruction following on
synthetic tasks rather than answer-key reading.  `wubu_os_tool_rl_live_grpo_integration`
initializes a fresh tiny model (`d_model=32`, 1 layer) and defaults to 1 step;
and Gate AI has not yet received an independent red-team audit.  Gate AI stays
`PARTIAL` — synthetic seeded tasks, internal feature policy, and still no live
`wubu_fast` model policy.

## References

Research that motivated the environment and reward decomposition (all URLs
retrieved by live `keenable` calls on 2026-12-26):

* CM2: Reinforcement Learning with Checklist Rewards for Multi-Turn and
  Multi-Step Agentic Tool Use — https://arxiv.org/html/2602.12268v1
* Synthesize and Reward — RL for Multi-Step Tool Use in Live Environments —
  https://arxiv.org/abs/2606.03892v1
* Controllable and Verifiable Tool-Use Data Synthesis for Agentic RL —
  https://arxiv.org/html/2604.09813
* Firefly: Illuminating Large-Scale Verified Tool-Call Data Generation —
  https://arxiv.org/html/2605.17558
* StateForge: Synthesizing Verifiable Long-Horizon Data for Tool-Using Agents —
  https://arxiv.org/html/2611.38108v1
* When Credit Turns Against Tools: Transition-Aware Credit Assignment —
  https://arxiv.org/html/2611.11330v1
* Beyond Next-Token Prediction: An RLVR Proof of Concept for Tool-Use Agents —
  https://arxiv.org/html/2607.01465v1
* MultiHop-Tool-N1: LLM-World-Model RL Environment —
  https://openreview.net/attachment?id=kPG6oXTqku&name=pdf
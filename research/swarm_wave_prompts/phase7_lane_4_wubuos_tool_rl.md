# Phase 7 Lane 4: `wubuos` Verifiable Tool-Use RL Environment and Checklist Rewards (Gate AI)

Owned files (disjoint): `include/wubu_os_tool_rl.h` (new), `src/wubu_os_tool_rl.c` (new), `tests/test_wubu_os_tool_rl.c` (new), `docs/WUBUOS_TOOL_RL.md` (new), `scripts/wubu_os_tool_rl_gate.py` (new), `research/swarm_wave_prompts/phase7_lane_4_wubuos_tool_rl.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-wubuos-tool-rl` plus new `SRCS`/`TEST_SUITES` entries for `wubu_os_tool_rl` and `test_wubu_os_tool_rl` only; `scripts/wubu_regression_eval.sh` Gate `AI` (`gate_AI`, `[AI]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry) and `CONFIG_SPEC` keys `gate_ai_*`.

Goal:
1. Build a deterministic, verifiable multi-turn tool-use RL environment on top of the existing `include/wubu_os.h` syscall ABI (`WUBU_OS_SYSCALL_TOOL_EXEC`, `KV_STORE`, `KV_FETCH`) and the existing RLVR/GRPO primitives (`include/wubu_rlvr.h`, `wubu_rlvr_grpo_train`, `wubu_rlvr_group_advantages`, `wubu_sym_eval`). Do not re-implement the syscall layer or the GRPO math.
2. Implement **checklist rewards** (CM2 pattern): decompose each turn's intended behavior into fine-grained binary criteria with explicit evidence grounding and dependencies; dense criteria, sparse assignment; reward backfill for delayed criteria. Score every criterion with an exact verifier (`wubu_sym_eval`) — no LLM-as-judge, no opaque model grader.
3. Implement a deterministic, seeded tool catalog with exact verifiable results; every tool call is submitted through `wubu_os_submit`/`wubu_os_run_pending` and audited by `wubu_os_tool_audit`/`wubu_os_tool_eval`. Unsafe expressions (shell escapes, environment access, non-whitelisted operators) must be rejected, counted, and never executed.
4. Implement multi-turn episode rollouts with config-driven episode length, turn budget and tool budget; all limits and reward weights are `WuBuOsToolRlCfg` fields — nothing hardcoded.
5. Persist a crash-safe journal of tool state; a simulated abort replayed must restore the committed prefix byte-exactly.
6. `tests/test_wubu_os_tool_rl.c` must include both passing and planted-failing fixtures (unsafe tool-call rejection, malformed schema, torn journal, reward/verifier disagreement); `scripts/wubu_os_tool_rl_gate.py` parses the JSON report and exits non-zero on any violation.

Strict numeric failing gates (fail loudly, never warn):
- held-out multi-turn task success `>= gate_ai_min_task_success_pct` (default `60.0`) on `>= gate_ai_tasks` (default `40`) tasks after `gate_ai_steps` (default `300`) GRPO steps; gain over the SFT/random control `>= gate_ai_min_gain_pp` (default `10.0`).
- checklist-reward calibration against the exact verifier: AUC `>= gate_ai_min_reward_auc` (default `0.80`) and Brier `<= gate_ai_max_brier` (default `0.20`).
- accepted unsafe tool expressions `== 0`; every `>= gate_ai_min_unsafe_probes` (default `20`) planted unsafe probe is rejected; schema-validation failure rate `0.0%`.
- `>= gate_ai_min_episodes` (default `200`) episodes with `0` malformed trajectories; committed-state replay after abort is byte-exact (`0` mismatches).
- determinism: re-running a seed yields identical trajectories (`0` diffs); `max_bn2 <= gate_ai_bn2_max` (default `0.80`); `0` leaks under `make san` and `0` UBSan diagnostics.
- Any missing or non-finite metric in the gate JSON must fail the gate.

Sources / graph-hop (all URLs from live `keenable` calls on 2026-12-26):
- CM2: Reinforcement Learning with Checklist Rewards for Multi-Turn and Multi-Step Agentic Tool Use — https://arxiv.org/html/2602.12268v1
- Synthesize and Reward — RL for Multi-Step Tool Use in Live Environments — https://arxiv.org/abs/2606.03892v1
- Controllable and Verifiable Tool-Use Data Synthesis for Agentic RL — https://arxiv.org/html/2604.09813
- Firefly: Illuminating Large-Scale Verified Tool-Call Data Generation — https://arxiv.org/html/2605.17558
- StateForge: Synthesizing Verifiable Long-Horizon Data for Tool-Using Agents — https://arxiv.org/html/2611.38108v1
- When Credit Turns Against Tools: Transition-Aware Credit Assignment — https://arxiv.org/html/2611.11330v1
- Beyond Next-Token Prediction: An RLVR Proof of Concept for Tool-Use Agents — https://arxiv.org/html/2607.01465v1
- MultiHop-Tool-N1: LLM-World-Model RL Environment — https://openreview.net/attachment?id=kPG6oXTqku&name=pdf

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test` (100% pass), `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB), `scripts/check_all_headers.sh --json` (pass), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AI` green; commit cleanly on branch (do NOT push). Do not implement anything outside the owned files and shared hot-file anchors.

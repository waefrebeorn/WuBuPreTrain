You are an Agentastic Swarm worker for ~ WuBu ~ (`WuBuPreTrain`).
MANDATORY INVARIANTS (read AGENTS.md first):
1. ZERO version coding (no numeric version suffixes or dotted version tags) anywhere in filenames, binaries, C structs/functions/macros, or code.
2. ZERO hardcoded manifold constants or hyperparameters — everything must be config/CLI/tensor-driven.
3. For any live web research, use `/home/box/.cargo/bin/keenable search "..."` and `keenable fetch` (and `/home/box/.local/bin/fxread` for X URLs).
4. Before finishing, run the fast feature gates in this worktree and fix any failure:
   - `make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
   - `./scripts/check_all_headers.sh`
   - only the new/modified tests and the targeted gate for this lane
5. Commit cleanly on this branch (do NOT push to GitHub, do NOT touch `/workspace/WuBuPreTrain` main).

--- TASK ---
# Phase 21 Lane 29: remove oracle-answer leakage from the WuBuOS tool-use RL policy

Work in `/workspace/WuBuPreTrain-phase21-l29` on branch
`feat/phase21-l29-tool-rl-oracle-leak`, starting from `main` at commit
`aee0891`.

Do not touch main, push, or use another lane's worktree. This lane is disjoint
from the running merge train and from the running lanes:
`phase21_l25_locality_ok_fix` (`src/wubu_continual_train.*`),
`phase21_l26_wubuos_agent_session_persist` (`src/wubu_os_agent.*`,
`src/wubu_os_main.c`), and `phase21_l27_wizard_absorb_baseline`
(`src/wubu_wizard_train.*`, `src/wubu_wizard_main.c`). Do not relaunch or
duplicate finished lanes l17-l24. Do not touch `src/wubu_os_agent.*`,
`src/wubu_os_main.c`, `src/wubu_os_resume.*` or the wizard/continual files.
Do not run the full `scripts/wubu_regression_eval.sh`.

## Measured weakness (verified on `aee0891`)

The WuBuOS verifiable tool-use RL environment (Gate AI,
`src/wubu_os_tool_rl.c`) hands its trainable policy the hidden answer key as
an input feature. The policy is a 3-feature softmax whose inputs are computed
from the task oracle, and no task prompt/instruction is ever rendered
(`rg -n "prompt|instruction" src/wubu_os_tool_rl.c` returns 0 hits):

- `src/wubu_os_tool_rl.c:1243-1260` — `trl_policy_features()` sets
  `f[1] = (v == ts->expected)` (the per-turn exact expected value) and
  `f[2] = (tidx == ts->tool_idx)` (the designated tool).
- `include/wubu_os_tool_rl.h:37` — `WUBU_OS_TOOL_RL_FEATURES` is `3u`; the
  policy weight vector `WuBuOsToolRlPolicy.w` (line 214) is exactly these
  three oracle indicators.
- `src/wubu_os_tool_rl.c:1281` and `1638-1644` — both `wubu_os_tool_rl_rollout`
  and the GRPO update path call `trl_policy_features()`, so training and
  held-out evaluation optimise/score the oracle-match feature, not observable
  tool choice.
- `tests/test_wubu_os_tool_rl.c:485-493` — the gate asserts only
  `trained success >= 60%`; the measured result in README.md:323 is
  **`98.0%` held-out vs `5.0%` uniform control (`+93.0 pp`)**, which is the
  policy reading `f[1]`, not learning to use tools.
- README.md:240 and `docs/WUBUOS_TOOL_RL.md:118-128` already record Gate AI as
  `PARTIAL` because the 98.0% score comes from the internal planner policy, not
  a live model.

Reproduce the current numbers on `aee0891`:

```sh
make -j4 test_wubu_os_tool_rl
./test_wubu_os_tool_rl
```

The GRPO test prints `trained success=98.00% control=5.00% ...`.

## Research hop (Keenable primary sources, fetched live)

- **Spurious Tool Use: When RL Agents Learn the Wrong Reason to Act**,
  <https://arxiv.org/abs/2609.16268> — RL amplifies superficial cues that
  correlate with the tool during training; counterfactual evaluation exposes
  shortcut tool selection, and a dense decision-level reward suppresses it.
- **Reward Hacking Benchmark: Measuring Exploits in LLM Agents with Tool
  Use**, <https://arxiv.org/abs/2605.02964> — tool-use RL environments have
  naturalistic shortcut opportunities (metadata, skipped verification,
  tampered evaluation), and environmental hardening removes a large share of
  exploits without lowering task success.
- **Do Agent Benchmarks Measure Capability? Protocol Validity in the Age of
  Agentic AI**, <https://arxiv.org/abs/2607.22368> — a score only supports a
  capability claim when the intended capability is necessary for success;
  oracle exposures inflate the score and must be audited out.

Design lesson for WuBu: the tool-use RL policy must be scored on observable
task evidence, and a held-out score is only meaningful if the policy cannot
read the verifier's answer key.

## Goal

1. **Remove the oracle feature.** Change `trl_policy_features()` so the policy
   never consumes `ts->expected` / `correct_candidate` (the verifier answer).
   Keep the designated-tool indicator only if it is genuinely part of the
   task instruction the policy would observe (document the choice); otherwise
   replace it with an observable feature as well.
2. **Use observable features only** for the policy input, for example:
   candidate expression validity / evaluator success, expression length or
   complexity, candidate index, turn index, designated-tool match (when
   observable). Keep `WUBU_OS_TOOL_RL_FEATURES` and the weight vector in sync
   and still config/tensor-driven — no magic constants in the feature code.
3. **Add a permanent oracle-leak regression** in `tests/test_wubu_os_tool_rl.c`:
   construct two tasks that are identical except for the hidden expected value
   / `correct_candidate` and assert `wubu_os_tool_rl_policy_probs()` is
   unchanged. This is the permanent proof the policy cannot see the answer.
4. **Re-measure honestly.** Run the GRPO training + held-out evaluation on the
   same seeded suite and report the trained-vs-uniform-control held-out success
   honestly. Update `scripts/wubu_os_tool_rl_gate.py` (and the test default
   `min_task_success_pct`, currently `60.0` at
   `tests/test_wubu_os_tool_rl.c:873`) to the honest measured floor rather than
   keeping a threshold that only the oracle feature could clear. If the
   honest policy cannot beat control, say so in the docs and keep Gate AI
   `PARTIAL` / `CONFIRMED_WEAKNESS`; do not inflate the claim.
5. **Keep the reward/verifier path intact.** `wubu_os_tool_rl_reward_verify`,
   checklist rewards (`turn_value_exact`, `turn_tool_match`), unsafe probes and
   the synthetic task verifier are the *verifier's* use of the answer — do not
   remove them from the verifier or the reward; only remove them from the
   policy input.
6. **Keep the CLI surface stable.** Do not edit `src/wubu_os_main.c` or
   `src/wubu_main.c`; keep the `--tool-rl` / `--os-tool-rl` entry points and
   the JSON report field names working.
7. Keep D10/D11/D12 and long-context NIAH (`2/4 = 50%`, one-sided `p = 0.2617`)
   as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance at `p < 0.05`.

## Documentation

Update `docs/WUBUOS_TOOL_RL.md` and `README.md` (the Gate AI entries near
lines 240 and 323) with the observable feature list, the oracle-leak proof,
the new honest held-out numbers, and the explicit caveat that Gate AI remains
`PARTIAL` (synthetic seeded tasks, internal feature policy, still no live
`wubu_fast` model policy) until a real model is measured.

## Required feature verification (fast only)

Run only focused checks; never run `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- `./test_wubu_os_tool_rl` and `make eval-wubuos-tool-rl` (plus the new
  oracle-leak regression and any sanitizer build you modify).
- NEVER run the full `scripts/wubu_regression_eval.sh`.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters — every threshold comes
  from config/CLI.
- Do not edit `src/wubu_os_agent.*`, `src/wubu_os_main.c`,
  `src/wubu_os_resume.*`, `src/wubu_os_shell.*`, `src/wubu_main.c`,
  `src/wubu_wizard_*`, or `src/wubu_continual_train.*`.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary files before committing, inspect
  the staged diff for secrets and unrelated changes, and commit cleanly on
  `feat/phase21-l29-tool-rl-oracle-leak` only.

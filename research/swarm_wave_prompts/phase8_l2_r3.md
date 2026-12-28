You are an Agentastic Swarm worker for ~ WuBu ~ (`WuBuPreTrain`).
MANDATORY INVARIANTS (read AGENTS.md first):
1. ZERO version coding (no numeric version suffixes or dotted version tags) anywhere in filenames, binaries, C structs/functions/macros, or code.
2. ZERO hardcoded manifold constants or hyperparameters — everything must be config/CLI/tensor-driven.
3. For any live web research, use `/home/box/.cargo/bin/keenable search "..."` and `keenable fetch` (and `/home/box/.local/bin/fxread` for X URLs).
4. Use `--subagents` internally if helpful to parallelize edits/tests inside Agentastic's free model.
5. Before finishing, run ALL gates inside this worktree and fix any failure:
   - `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
   - `make -j4 test` (100% pass)
   - `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB)
   - `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
6. Commit cleanly on this branch (do NOT push to GitHub, do NOT touch `/workspace/WuBuPreTrain` main).

--- TASK ---
# Phase 8 Lane 2: NeMo SLERM — Hyperbolic ProRL Gym, Auto-Experimenter & Agent Hardener (Gate AN)

Owned files (disjoint): `include/wubu_nemo_gym.h` (new), `src/wubu_nemo_gym.c` (new), `tests/test_nemo_gym.c` (new), `docs/NEMO_HYPERBOLIC_GYM.md` (new), `research/swarm_wave_prompts/phase8_lane_2_nemo_rl_gym_pro_agent.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` (`test_nemo_gym`, `test_nemo_gym_san`, link `src/wubu_nemo_gym.c` into `wubuos` and `wubuos_fast`); `scripts/wubu_regression_eval.sh` Gate `AN` and `CONFIG_SPEC` keys `gate_an_*`; `scripts/check_all_headers.sh`.

Goal (SLERM NVIDIA-NeMo `RL`, `labs-molt`, `ProRL-Agent-Server`, `Gym`, `labs-agent-experimenter`, `agent-hardener`, `nemo-helix`, `labs-OO-Agents`, `labs-agent-memory-datasets` into pure C11 non-Euclidean `~ WuBu ~`):
1. Build a pure C11 **Hyperbolic Agent Gym & ProRL Loop** (`src/wubu_nemo_gym.c`) with typed C11 OO-Agent tool contracts, multi-turn rollout sandbox, geodesic advantage shaping, and an **Auto-Experimenter** that proposes bounded hyperparameter/ball-nesting mutations, evaluates on strictly **held-out** deterministic tasks (0 overlap with train seeds), and keeps only statistically verified gains.
2. Include an **Agent Hardener** adversarial perturbation pass (prompt injection, tool timeout, partial KV eviction) that logs confirmed failures in Devil's Advocacy JSON schema.
3. Wire into `wubuos` CLI (`--gym-eval` / `--auto-experiment`) so it runs end-to-end on the real binary.
4. Include planted-failing fixtures (in-sample leakage detector, zero-skill policy, runaway curvature) that fail loudly. All knobs configurable; zero version numbers.

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, `scripts/check_all_headers.sh --json`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AN` green; commit cleanly on branch (do NOT push).


RESUME NOTE: previous attempt died on a provider transport timeout; inspect existing uncommitted/committed work in /workspace/WuBuPreTrain-phase8-l2 (git status/diff), keep valid partial work, finish, merge-safe with current main if trivial, and pass all gates. Do NOT push. Write final report to /tmp/wubu_swarm/phase8_l2_r2/final_report.md.


RESUME NOTE (r3): The previous run (r2) died on a transient Agentastic transport timeout after writing include/wubu_nemo_gym.h (uncommitted, in this worktree). Keep and review that header, finish the implementation, tests, Makefile and regression-gate wiring, README/docs updates, and commit on this branch. Do not start over.

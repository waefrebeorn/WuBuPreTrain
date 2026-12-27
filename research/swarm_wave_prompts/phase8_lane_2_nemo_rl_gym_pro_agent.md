# Phase 8 Lane 2: NeMo SLERM — Hyperbolic ProRL Gym, Auto-Experimenter & Agent Hardener (Gate AN)

Owned files (disjoint): `include/wubu_nemo_gym.h` (new), `src/wubu_nemo_gym.c` (new), `tests/test_nemo_gym.c` (new), `docs/NEMO_HYPERBOLIC_GYM.md` (new), `research/swarm_wave_prompts/phase8_lane_2_nemo_rl_gym_pro_agent.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` (`test_nemo_gym`, `test_nemo_gym_san`, link `src/wubu_nemo_gym.c` into `wubuos` and `wubuos_fast`); `scripts/wubu_regression_eval.sh` Gate `AN` and `CONFIG_SPEC` keys `gate_an_*`; `scripts/check_all_headers.sh`.

Goal (SLERM NVIDIA-NeMo `RL`, `labs-molt`, `ProRL-Agent-Server`, `Gym`, `labs-agent-experimenter`, `agent-hardener`, `nemo-helix`, `labs-OO-Agents`, `labs-agent-memory-datasets` into pure C11 non-Euclidean `~ WuBu ~`):
1. Build a pure C11 **Hyperbolic Agent Gym & ProRL Loop** (`src/wubu_nemo_gym.c`) with typed C11 OO-Agent tool contracts, multi-turn rollout sandbox, geodesic advantage shaping, and an **Auto-Experimenter** that proposes bounded hyperparameter/ball-nesting mutations, evaluates on strictly **held-out** deterministic tasks (0 overlap with train seeds), and keeps only statistically verified gains.
2. Include an **Agent Hardener** adversarial perturbation pass (prompt injection, tool timeout, partial KV eviction) that logs confirmed failures in Devil's Advocacy JSON schema.
3. Wire into `wubuos` CLI (`--gym-eval` / `--auto-experiment`) so it runs end-to-end on the real binary.
4. Include planted-failing fixtures (in-sample leakage detector, zero-skill policy, runaway curvature) that fail loudly. All knobs configurable; zero version numbers.

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, `scripts/check_all_headers.sh --json`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AN` green; commit cleanly on branch (do NOT push).

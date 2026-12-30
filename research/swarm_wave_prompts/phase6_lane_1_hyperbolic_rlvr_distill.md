# Phase 6 Lane 1: Sub-1B Reasoning Distillation & Riemannian GRPO/RLVR Reward Shaping (Gate AA)

Owned files (disjoint): `include/wubu_hyper_rl.h` (new), `src/wubu_hyper_rl.c` (new), `tests/test_hyper_rl.c` (new), `docs/HYPER_RL.md` (new), `scripts/wubu_hyper_rl_gate.py` (new), `research/swarm_wave_prompts/phase6_lane_1_hyperbolic_rlvr_distill.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-hyper-rl` plus new `SRCS`/`TEST_SUITES` entries for `wubu_hyper_rl` and `test_hyper_rl` only; `scripts/wubu_regression_eval.sh` Gate `AA` (`gate_AA`, `[AA]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry) and `CONFIG_SPEC` keys `gate_aa_*`.

Goal:
1. Add a Riemannian GRPO/RLVR shaping module over the existing `include/wubu_rlvr.h` (`wubu_rlvr_grpo_train`, `wubu_rlvr_group_advantages`, `wubu_sym_eval`), `include/wubu_riemann_opt.h` (`wubu_riem_project`, `wubu_riem_distance`, `wubu_riem_clip_tangent`, `wubu_riem_adam_step`), and `include/wubu_plato_absorb.h` (`wubu_absorb_dist`, `wubu_absorb_exp0`, `wubu_absorb_log0`).
2. Implement a **geodesic potential dense reward** (LaPha pattern): for each group member compute a node potential from the Poincare geodesic distance of its latent state to the verified-correct state, then add potential differences to the terminal verifiable reward. Every geometry value (`curvature`, `potential_scale`, `reward_clip`) is caller-supplied; no compile-time constants.
3. Implement a **worst-case constrained** group objective so a sub-1B student cannot collapse onto one easy mode: weight the lowest-reward group member by `worst_case_weight` from config and normalize advantages inside the group.
4. Add a compact **on-policy distillation** term (HG-OPSD pattern) consuming a caller-supplied teacher distribution tensor over the same symbolic tasks; teacher supervision is downweighted by a hyperbolic cone margin from config. No teacher file format is hardcoded beyond a pointer + length.
5. Add a **diversity-preserving** guard (beta-Bregman/entropy projection) so RLVR does not over-sharpen the output distribution; use `bregman_beta` and `entropy_project_weight` from config.
6. Add a deterministic synthetic verifiable task set scored only by `wubu_sym_eval` (zero LLM grader). Reject any reward that cannot be reproduced by `wubu_sym_eval`.
7. `scripts/wubu_hyper_rl_gate.py` runs the C test binary, parses its JSON report, and exits non-zero on any violation. `tests/test_hyper_rl.c` must include planted failing fixtures (collapsed group, NaN state, out-of-ball state, non-verifiable reward) that must be rejected.

Strict numeric failing gates (fail loudly, never warn):
- Held-out `pass@1` gain from geodesic shaping + worst-case objective over the flat-GRPO control must be `>= gate_aa_min_pass_gain_pp` (default `3.0` percentage points) after `gate_aa_steps` (default `200`) deterministic steps.
- `max_bn2 <= gate_aa_bn2_max` (default `0.80`) at every step; fail on any NaN or Inf in rewards, states, or gradients.
- Normalized group-advantage standard deviation must be `<= gate_aa_max_adv_std` (default `2.0`); fail if a non-trivial task group collapses to zero variance.
- Reward-shaping wall-clock overhead must be `<= gate_aa_max_overhead_pct` (default `15.0`) versus the flat-GRPO baseline measured in the same run.
- `>= gate_aa_min_tasks` (default `24`) verifiable tasks must be scored; `0` accepted non-verifiable rewards allowed.
- Worst-case-mode improvement over mean-mode control must be `>= gate_aa_min_worst_mode_gain_pp` (default `2.0`) on the hardest quartile.
- Any missing or non-finite gate metric must fail the gate.

Sources / graph-hop (live-verified 2026-12-29 via web search/fetch; requested keenable/fxread binaries are absent in this container):
- LaPha: Latent Poincare Shaping for Agentic RL — https://arxiv.org/abs/2602.09375
- RIPO: Riemannian Isometric Policy Optimization — https://arxiv.org/abs/2607.10169
- LinkEdit: Hyperbolic-Guided On-Policy Self-Distillation — https://arxiv.org/abs/2612.09853
- Diversity-Preserving RLVR via Information Projection — https://arxiv.org/abs/2612.38168
- CIPS: Correct-Incorrect Prefix Score — https://arxiv.org/abs/2612.36549
- Isothermal Policy Gradients — https://arxiv.org/abs/2612.34288

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test` (100% pass), `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AA` green; commit cleanly on branch. Do not implement anything outside the owned files and shared hot-file anchors.

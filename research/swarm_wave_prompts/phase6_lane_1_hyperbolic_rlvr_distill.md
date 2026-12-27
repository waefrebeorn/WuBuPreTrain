# Phase 6 Lane 1: Sub-1B Reasoning Distillation & Riemannian GRPO/RLVR Reward Shaping (Gate AA)

Owned files (disjoint): `include/wubu_hyper_rl.h` (new), `src/wubu_hyper_rl.c` (new), `tests/test_hyper_rl.c` (new), `docs/HYPER_RL.md` (new), `scripts/wubu_hyper_rl_gate.py` (new), `research/swarm_wave_prompts/phase6_lane_1_hyperbolic_rlvr_distill.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-hyper-rl` plus new `SRCS`/`TEST_SUITES` entries for `wubu_hyper_rl` and `test_hyper_rl` only; `scripts/wubu_regression_eval.sh` Gate `AA` (`gate_AA`, `[AA]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry) and `CONFIG_SPEC` keys `gate_aa_*`.

Goal:
1. Add a Riemannian GRPO/RLVR shaping module on top of the existing `include/wubu_rlvr.h` (`wubu_rlvr_grpo_train`, `wubu_rlvr_group_advantages`, `wubu_sym_eval`), `include/wubu_riemann_opt.h` (`wubu_riem_project`, Riemannian AdamW/Muon) and `include/wubu_plato_absorb.h` (`wubu_absorb_dist`, `wubu_absorb_exp0`, `wubu_absorb_log0`).
2. Implement a **geodesic potential dense reward** (LaPha pattern): for each group member, compute a node potential from the Poincare geodesic distance of its latent state to the verified-correct state, then add potential differences to the terminal verifiable reward. All geometry (`curvature`, `potential_scale`, `max_bn2`) is caller supplied; nothing is a compile-time constant.
3. Implement a **worst-case constrained** group objective (Weakest Link pattern) so a sub-1B student cannot collapse to one easy mode: weight the lowest-reward group member with `worst_case_weight` from config and normalize advantages inside the group.
4. Implement a compact **on-policy distillation** term (CoDistill-GRPO pattern) that consumes a caller-supplied teacher distribution tensor over the same symbolic tasks; no teacher file format is hardcoded beyond a config pointer + length.
5. Add a deterministic synthetic verifiable task set (exact-integer arithmetic evaluated by `wubu_sym_eval`, zero LLM grader) so the gate can run offline with a fixed seed. Reject any reward that cannot be reproduced by `wubu_sym_eval`.
6. `scripts/wubu_hyper_rl_gate.py` runs the C test binary, parses the JSON report, and exits non-zero on any violation. `tests/test_hyper_rl.c` must include planted failing fixtures (e.g. a deliberately collapsed group, a NaN state, an out-of-ball state) that must be rejected.

Strict numeric failing gates (fail loudly, never warn):
- Held-out `pass@1` gain from geodesic-shaping + worst-case objective over the flat-GRPO control must be `>= gate_aa_min_pass_gain_pp` (default `3.0` percentage points) after `gate_aa_steps` (default `200`) deterministic steps.
- `max_bn2 <= gate_aa_bn2_max` (default `0.80`) at every step; fail on any NaN or Inf in rewards, states, or gradients.
- Normalized group-advantage standard deviation must be `<= gate_aa_max_adv_std` (default `2.0`); fail if the group collapses to zero variance on a non-trivial task.
- Reward-shaping wall-clock overhead must be `<= gate_aa_max_overhead_pct` (default `15.0`) versus the flat-GRPO baseline measured in the same run.
- `>= gate_aa_min_tasks` (default `24`) verifiable tasks must be scored; fail if any accepted reward fails `wubu_sym_eval` reproduction (`0` non-verifiable rewards allowed).
- Worst-case-mode improvement over mean-mode control must be `>= gate_aa_min_worst_mode_gain_pp` (default `2.0`) on the hardest quartile.
- Any missing or non-finite gate metric must fail the gate.

Sources / graph-hop (all URLs from live `keenable` calls on 2026-12-26):
- Latent Poincare shaping for agentic RL (LaPha) — https://arxiv.org/pdf/2602.09375v1
- CoDistill-GRPO (co-distillation for GRPO on small models) — https://arxiv.org/abs/2605.08873
- The Weakest Link: worst-case constrained reasoning distillation — https://arxiv.org/html/2610.00332
- Self-Supervised On-Policy Distillation — https://arxiv.org/abs/2605.17497
- When and Where to Trust the Teacher (entropy-calibrated credit) — https://arxiv.org/abs/2609.28385
- Beyond the Best Teacher (solution manifold) — https://arxiv.org/html/2607.27770v1
- Reinforcement Learning vs. Distillation — https://arxiv.org/pdf/2505.14216v2.pdf
- Learning to Steer, Steering to See (RLVR geometry) — https://arxiv.org/html/2609.34344

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test` (100% pass), `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AA` green; commit cleanly on branch. Do not implement anything outside the owned files and shared hot-file anchors.

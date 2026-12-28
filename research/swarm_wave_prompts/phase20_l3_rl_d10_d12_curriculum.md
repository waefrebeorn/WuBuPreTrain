# Phase 20 Lane 3: Live `--hyper-rl` Multi-Step Gain & D10/D11/D12 Verifiable Curriculum

You are working in an isolated git worktree on branch `feat/phase20-l3-rl-d10-d12-curriculum` based on `main` (`76f736d`).

## Goal
Earlier `--hyper-rl` one-step smoke exited 0 while held-out pass rate dropped, and D10 (sycophancy), D11 (procedural arithmetic/generalization), and D12 (constraint-revision / reversal-curse) remain `CONFIRMED_WEAKNESS`. Build a real C11 + verifiable curriculum path that:
1. Diagnoses and fixes why live `--hyper-rl` / `--live-rl` on `wubu_fast` dropped held-out pass rate (KL penalty, advantage normalization, step size, rollout sampling, or reward wiring).
2. Adds deterministic, procedural, zero-memorization C11/Python training & verification generators for D10 (wrong-hint resistance), D11 (fresh-seed procedural arithmetic/logic), and D12 (constraint revision + bidirectional A=B / B=A reversal pairs) wired cleanly into WuBu's RLVR/GRPO trainer.
3. Demonstrates real, honest multi-step held-out pass-rate improvement on a live `wubu_fast` RL run (without touching or weakening the Devil's Advocacy D10/D11/D12 gates, which must remain `CONFIRMED_WEAKNESS` until a full trained checkpoint clears them at p < 0.05).

## Rules
- Never touch `main`, never push, never run full `scripts/wubu_regression_eval.sh`.
- Timeless C11 naming only. Use real failing assertions (`check`/`assert`) so the honesty scanner passes cleanly.
- Run targeted checks only: `make -j4 wubu_fast`, `./scripts/check_all_headers.sh`, `test_hyper_rl`, `test_live_rl` (and `_san` builds), plus any new unit/contract test and a live multi-step `--hyper-rl` verification run with exact before/after held-out metrics.
- Update `README.md` and `docs/RL_D10_D12_CURRICULUM.md` with honest measured results and keep D10/D11/D12 documented as `CONFIRMED_WEAKNESS` on the existing checkpoint.
- Remove untracked binaries before committing. Commit cleanly to this branch only.

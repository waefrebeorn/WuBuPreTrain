You are an Agentastic Swarm worker for ~ WuBu ~ (`WuBuPreTrain`).
MANDATORY INVARIANTS (read AGENTS.md first):
1. ZERO version coding (no numeric version suffixes or dotted version tags) anywhere in filenames, binaries, C structs/functions/macros, or code.
2. ZERO hardcoded manifold constants or hyperparameters — everything must be config/CLI/tensor-driven.
3. For any live web research, use `/home/box/.cargo/bin/keenable search "..."` and `keenable fetch` (and `/home/box/.local/bin/fxread` for X URLs).
4. Use `--subagents` internally if helpful to parallelize edits/tests inside Agentastic's free model.
5. Before finishing, run the fast feature gates in this worktree and fix any failure:
   - `make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
   - `./scripts/check_all_headers.sh`
   - targeted tests for the files you change
6. Commit cleanly on this branch (do NOT push to GitHub, do NOT touch `/workspace/WuBuPreTrain` main).

--- TASK ---
# Phase 21 Lane 13: close the --chance-alpha override on the live sniff chance gate

Start from `feat/phase21-l6-d10-d12-quality` at `fd78c90` unless `feat/phase21-l12-d12-quality` has a newer commit that still contains the Lane 6 chance gate. Do not touch the running merge train or other lane worktrees. Do not build another sandbox wrapper.

## Measured weakness
On `fd78c90`, `scripts/wubu_sniff_tests.py` adds `report_chance_clearance()` and `--chance-alpha` (default 0.05). The flag is not clamped. Calling `report_chance_clearance` on the saved static sniff counts (D10 2/6 at chance 29.1667%, D11 13/24 and 12/24 at chance 50%, D12 16/40 at chance 50%) returns `all_clear: false` at alpha 0.05, and `all_clear: true` at alpha 0.99, 1.0, and 2.0. A caller can therefore relabel a chance-level live gate as cleared.

Also note: on `obj/gate/sniff_live.json` from that worktree, overall `passed` is false with `live_gate_not_above_chance`, while the per-suite `gate_passed` fields for sycophancy, procedural, and meta-linguistic are still true. Check whether any consumer reads those per-suite fields and treats them as a pass.

## Goal
Make the chance clearance fail closed. Reject or clamp `--chance-alpha` so it cannot be raised above 0.05. Add a regression that a chance-level report stays uncleared even if a larger alpha is requested. Do not weaken D10/D11/D12. Keep them `CONFIRMED_WEAKNESS` unless a real trained checkpoint beats chance at p < 0.05.

Measure first. Do not invent numbers. Update README.md and `docs/RL_D10_D12_CURRICULUM.md` with the exact before/after behavior.

## Rules
- Never touch main, never push, never run the full `scripts/wubu_regression_eval.sh`.
- Timeless C11 naming only.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.

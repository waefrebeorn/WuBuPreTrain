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
# Phase 21 Lane 15: train on real interactions, not the canned continual-train payload

Work in `/workspace/WuBuPreTrain-phase21-l15` on branch `feat/phase21-l15-continual-live-interaction`, starting from `feat/phase21-l9-interaction-continual-train` at `e5a10f4`.

Do not touch the running merge train or other lane worktrees. Do not build another sandbox wrapper.

## Measured gap
`e5a10f4` adds `wubu_continual_interact()` with fail-closed admission, shadow update, verified-win commit, exact rollback, and guarded grow/shrink. An independent rerun of `./test_continual_train` passed 29/29, and `./wubu_fast --scale tiny --continual-train --seed 42` reproduced the CLI smoke: target BPC `8.203195 -> 5.510485`, canary BPC `8.090128 -> 6.549105`.

That CLI path does not train on a caller-supplied interaction. In `src/wubu_main.c`, `--continual-train` hardcodes:

```
"interaction: teach the sequence alpha beta gamma delta alpha beta gamma delta"
```

and a matching canned response and canary. The docs say a full interactive chat / REPL turn-by-turn hook is still future work. `--interactive` and `--infer-mode chat` exist, but they do not call `wubu_continual_interact`.

The grow/shrink proof forces the decision: the test sets `eff_rank_high = 0.0` to force grow and `eff_rank_low = 1.0` to force shrink. The grow/shrink canary change on that fixture is `0.000000`. Do not describe that as live pressure-driven scaling unless you measure it without forcing the thresholds.

The canary text is built from the same `alpha beta gamma delta` tokens as the taught sequence. Keep that caveat unless you add a genuinely disjoint held-out canary.

## Goal
Wire continual training to real interaction text:
- Add a way for `--continual-train` to take the interaction payload, response, and canary from files or stdin, instead of only the canned strings.
- Hook the same verified-win path into `--interactive` and/or `--infer-mode chat` so each completed turn can be offered to the admission gate, shadow-trained, and committed only on a verified win, otherwise rolled back exactly.
- Keep poison, secret, taint, malformed, and unverified-reward rejection fail-closed.
- Do not commit an update that fails the held-out canary or ball checks.

Measure before and after. Report whether a supplied interaction commits, whether a poisoned supplied interaction is rejected with bit-identical state, and whether chat/interactive turns actually call the trainer. Do not claim every interaction trains the model unless that call is live.

Keep D10/D11/D12 and NIAH as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance at p < 0.05.

Update README.md and `docs/CONTINUAL_INTERACTION_TRAINING.md` with exact numbers and caveats.

## Rules
- Never touch main, never push, never run the full `scripts/wubu_regression_eval.sh`.
- Timeless C11 naming only. No hardcoded manifold constants or hyperparameters.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.

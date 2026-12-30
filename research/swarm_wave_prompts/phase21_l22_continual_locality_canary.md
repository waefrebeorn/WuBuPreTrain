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
# Phase 21 Lane 22: separate acquisition, retention and locality with a disjoint canary

Work in `/workspace/WuBuPreTrain-phase21-l22` on branch
`feat/phase21-l22-continual-locality-canary`, starting from
`feat/phase21-l18-live-safeguard-persist` at `360200a`.

Do not touch main, the running merge train, or other lane worktrees. Do not edit
loss-adaptive scaling (`phase21_l17`), the bare `--live` write barrier
(`phase21_l20`), wizard seed losses (`phase21_l21`), or add another sandbox
wrapper. Do not redo Lane 18's committed chat-save or `--live --continual-train`
gate. Do not run the full `scripts/wubu_regression_eval.sh`.

## Measured weakness (verified in `/workspace/WuBuPreTrain-phase21-l18` at `360200a`)

The continual verified-win gate is the backstop for every live interaction
(chat, interactive, and a future wubuos tool-use stream). It only measures
acquisition (the taught target) and one "held-out" canary that shares the exact
vocabulary of the taught sequence, so it cannot witness preservation of
unrelated behavior.

Code evidence:

- `src/wubu_main.c:122-134`: `k_continual_default_payload` /
  `k_continual_default_response` teach `alpha beta gamma delta`, and
  `k_continual_default_canary` is built from permutations of those same four
  words.
- `tests/test_continual_train.c:20-32`: the test canary `k_canary_text` is also
  made only of `alpha beta gamma delta`.
- `include/wubu_continual_train.h:154-159`: `wubu_continual_interact()` and
  `wubu_continual_scale()` take exactly one canary buffer. There is no second,
  unrelated corpus and no locality budget in `WuBuContinualCfg`.
- `grep -rn "locality" src/ include/ tests/` returns no hits: nothing measures
  whether updates damage unrelated behavior.
- `docs/CONTINUAL_INTERACTION_TRAINING.md:242-244` (and the Lane 15/18 reports)
  record it plainly: "The default canary is built from the same
  `alpha beta gamma delta` token vocabulary as the taught sequence (held-out
  ordering, not a genuinely disjoint corpus). Keep that caveat until a disjoint
  held-out canary is measured."

Fresh measurement on `360200a` (fresh `WUBU_SCALE_TINY`, 107,842 params, seed 42,
`./wubu_fast --scale tiny --continual-train --continual-steps 2 --seed 42`):

| canary supplied | target BPC | canary BPC | canary delta |
|---|---|---|---|
| default (same vocabulary) | `8.203195 -> 5.510485` | `8.090128 -> 6.549105` | `-1.541023` |
| disjoint byte corpus (digits/qwerty/punctuation) | `8.203195 -> 5.510485` | `8.141277 -> 7.861323` | `-0.279954` |

The same-vocabulary canary's gain is ~5.5x the genuinely disjoint corpus's gain
on an identical model update, i.e. the current "held-out canary" mostly
measures vocabulary/ordering overlap rather than retention of unrelated
behavior. Both runs commit, because the gate has no locality term at all.

## Research hop (Keenable primary sources)

Use `/home/box/.cargo/bin/keenable search` / `keenable fetch` for any additional
live research; do not fabricate citations. Already-verified starting points:

- **Beyond Update Counts: A Control Map for Evaluating Test-Time Model
  Updates**, <https://arxiv.org/abs/2610.36109>: evaluates behavioral change,
  immediate learning (acquisition), later recall (retention), and **preservation
  of unrelated behavior (locality)** separately; reports that editors can learn
  an edit while failing locality at every operating point.
- **Beyond Perplexity: A Behavioral Evaluation Framework for Deployment-Memory
  Claims in LLM Test-Time Training**, <https://arxiv.org/pdf/2607.00368v1>:
  local proxy metrics (perplexity/BPC) are weak evidence; asks for later
  recall, retention, and locality instead.
- **Fast Model Editing at Scale** (MEND), <https://arxiv.org/abs/2110.11309>:
  defines a locality input `x_loc` sampled from unrelated data and measures the
  pre-edit vs post-edit disagreement on it, alongside the edit-success metric.

## Goal

Give the continual verified-win gate a second, genuinely disjoint **locality**
canary so acquisition, retention and locality are scored separately and all
three must hold before a live commit.

1. Extend `include/wubu_continual_train.h` / `src/wubu_continual_train.c`:
   - Add a config-driven locality budget to `WuBuContinualCfg` (for example
     `max_locality_regression`), defaulted from
     `wubu_continual_train_default_cfg()` and range-validated in
     `wubu_continual_train_validate_cfg()`. Everything comes from config; no
     hardcoded thresholds.
   - Let `wubu_continual_interact()` and `wubu_continual_scale()` accept an
     optional second, disjoint locality canary (NULL = disabled, preserving the
     current contract). Evaluate it on the shadow before commit.
   - Commit only when the target improves, the taught canary does not regress
     beyond `max_canary_regression`, **and** the locality canary does not
     regress beyond `max_locality_regression`; otherwise roll back bit-for-bit
     and record a distinct reason.
   - Record `locality_bpc_before`, `locality_bpc_after` (and a locality-gate
     verdict) in `WuBuContinualResult` and the JSON report
     (`wubu_continual_write_report`). Preserve existing report fields.
2. Wire `src/wubu_main.c`:
   - Add `--continual-locality-canary <file|->` (same stdin-exclusivity rules as
     `--continual-canary`).
   - Provide a built-in default locality corpus that is genuinely disjoint from
     `alpha beta gamma delta` (different byte alphabet/content), and use it when
     no file is supplied so the default smoke path exercises locality.
   - Add `--continual-locality-report`? No — keep the existing
     `--continual-report`; extend it.
3. Prove it in `tests/test_continual_train.c` (and the gate fixture if you add
   one):
   - A disjoint locality canary that regresses blocks the commit and leaves live
     state bit-identical.
   - The same interaction commits when the locality canary does not regress.
   - The built-in default locality corpus is disjoint from the taught vocabulary.
   - Config validation rejects an invalid locality budget.
   - Update `scripts/wubu_continual_train_gate.py` only where its gate logic
     needs the new fields; keep planted-failure self-tests passing.
4. Measure before and after and report exact numbers (target BPC, taught canary
   BPC, locality canary BPC, committed/rolled back, state hash).

Update `README.md` and `docs/CONTINUAL_INTERACTION_TRAINING.md` with the exact
numbers and remaining caveats. Keep D10/D11/D12 and long-context NIAH as
`CONFIRMED_WEAKNESS` unless a real checkpoint beats chance at p < 0.05. Do not
claim the forced grow/shrink fixture is live pressure-driven scaling (Lane 17
owns calibrated scaling).

## Verification (fast feature only)

- `make -j4 all && make -j4 fast` — 0 warnings under `-Werror`
- `./scripts/check_all_headers.sh`
- `./test_continual_train`, its ASan/UBSan build if you add cases, and
  `make eval-continual-train`
- targeted CLI probe with the built binary only
- NEVER run the full `scripts/wubu_regression_eval.sh`

## Rules

- Never touch main, never push, never use another lane's worktree.
- Timeless C11 naming only. No hardcoded manifold constants or hyperparameters.
- Remove untracked test binaries before committing. Commit cleanly on this
  branch only.

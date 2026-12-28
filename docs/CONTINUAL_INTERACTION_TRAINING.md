# Interaction-Time Continual Training with Full Safeguards

`WuBuContinualTrain` (`include/wubu_continual_train.h`,
`src/wubu_continual_train.c`) adds a transactional per-interaction training
loop for `~ WuBu ~`. Every turn is admitted fail-closed, applied to a full shadow
copy, checked against a taught held-out canary and a disjoint locality canary,
and committed only when the target interaction improves, the taught canary
does not regress, and the locality canary does not regress. Dynamic grow/shrink
requests from `wubu_physics_scale` use the same shadow-verify-or-rollback
contract.

## Measure first: what already existed

Before this lane, the repository had several adjacent loops but no end-to-end
per-interaction transaction:

- `src/wubu_live_rl.c` implements a held-out GRPO/RLVR loop over math, code
  and OS-shell tasks. It evaluates held-out accuracy before/after and
  periodically restores a best snapshot, but it is not invoked per user
  interaction and has no admission/taint gate on interaction payloads.
- `src/wubu_os_tool_rl.c` trains a small planner policy over a deterministic
  tool-use environment; it does not train the `WuBuModel` weights from an
  interaction.
- `src/wubu_physics_scale.c` implements live grow/shrink morphisms with an
  internal snapshot and BPC/logit-parity guards, but it is driven by training
  telemetry, not by an interaction safety/verified-win gate.
- The wizard distillation paths (`src/wubu_wizard_distill.c`,
  `src/wubu_wizard_train.c`) perform offline teacher-shard distillation, not
  continual training on an individual interaction.

Confirmed: no existing runtime path performed shadow-update + exact rollback +
dynamic-scale verification for every interaction.

## Transaction contract

For each interaction `wubu_continual_interact()` runs:

1. **Admission (fail closed, before touching weights).** Rejects non-text,
   empty/oversized, control-byte or invalid-UTF-8 payloads; embedded NULs;
   untrusted/tainted flags; configurable taint markers; the credential
   prefixes `ghp_`, `hf_`, `nvapi-`, `sk-`, `xai-`, `AIza`; unverified rewards;
   and out-of-range or non-finite rewards.
2. **Shadow copy.** `wubu_model_snapshot_alloc()` captures weights, optimizer
   moments, EMA (when present) and model metadata.
3. **Bounded online step.** Real `WuBuModel` forward/backward computes the
   target CE gradient; `wubu_seq_distill_target_grad()` computes a KL-anchor
   gradient against the pre-turn live logits. The combined gradient is clipped
   and applied with Adam under `max_param_delta`.
4. **Interior and stability checks.** Every step is finite and
   `max_bn2 < cfg.max_bn2_ceiling` (default `< 0.80`). The final KL against the
   anchor must be `<= cfg.max_kl`.
5. **Verified-win gate.** Acquisition, retention and locality are scored
   separately. The target interaction BPC must improve by more than
   `cfg.min_target_gain`; the held-out taught canary BPC may regress by no more
   than `cfg.max_canary_regression` (default `0.0`); and the optional disjoint
   locality canary BPC may regress by no more than
   `cfg.max_locality_regression` (default `0.0`). Only then is the shadow
   swapped into the live model. Passing `NULL` for the locality canary disables
   the locality gate and preserves the single-canary contract.
6. **Exact rollback.** Any admission reject, non-win, locality regression,
   KL/ball violation, or allocation/evaluation failure frees the shadow and
   leaves the live weights, optimizer state and hash bit-for-bit unchanged.
   `wubu_continual_state_hash()` is checked in the gate.
7. **Dynamic scaling.** After a committed interaction, telemetry is computed
   and `wubu_scale_decide()` may request grow/shrink. The morphism is applied to
   a second shadow and must not regress target, taught canary or locality BPC,
   must remain finite, and must stay below the same ball ceiling. If it fails,
   live stays at the last verified state. `wubu_continual_scale()` exposes this
   same contract for callers that drive scaling directly. The scale step's own
   locality verdict is reported in `scale_locality_ok` and never overwrites the
   interaction commit's `locality_ok`: a committed interaction whose scale
   attempt rolls back still reports `committed=true`, `locality_ok=true` and
   `scale_rolled_back=true`.

All limits, rates, probe sizes, secret/taint vocabularies and scale thresholds
live in `WuBuContinualCfg`; `wubu_continual_train_default_cfg()` only supplies
defaults.

## Runtime wiring

`wubu_fast` / `wubu` expose:

```bash
./wubu_fast --continual-train --scale tiny --continual-steps 2 \
  --continual-report /tmp/continual_report.json

# Train on a caller-supplied interaction (files or stdin via "-")
./wubu_fast --scale tiny --continual-train --seed 42 \
  --continual-payload /tmp/payload.txt \
  --continual-response /tmp/response.txt \
  --continual-canary /tmp/canary.txt \
  --continual-locality-canary /tmp/locality.txt \
  --continual-reward 1.0

# Interactive REPL: every completed turn is offered to the gate; /accept [reward]
# explicitly verifies the held turn
./wubu_fast --load ckpt.wubu --interactive --continual-train \
  --continual-canary /tmp/canary.txt \
  --continual-locality-canary /tmp/locality.txt

# One-shot chat turn offered to the same gate
./wubu_fast --load ckpt.wubu --infer-mode chat --prompt "..." --tokens 16 \
  --continual-train --continual-reward 1.0 --continual-canary /tmp/canary.txt \
  --continual-locality-canary /tmp/locality.txt
```

Without `--continual-payload`/`--continual-response`/`--continual-canary` the
built-in deterministic fixture is still used, preserving the original smoke
command. The built-in taught canary is a permutation corpus over the same
`alpha beta gamma delta` vocabulary. When no `--continual-locality-canary` file
is supplied, a built-in locality corpus of digits, qwerty rows and punctuation
is used; it contains no `alpha`/`beta`/`gamma`/`delta` token, so the default
smoke path exercises the locality gate. When any of the payload/response/canary
files (or `-` for stdin) is supplied, the interaction is still fail-closed: an
explicit `--continual-reward` is required for `reward_verified = true`. At most
one of payload/response/canary/locality-canary may read stdin, and
`--continual-canary -` / `--continual-locality-canary -` cannot share stdin
with `--interactive` / `--live`.

`--interactive` (and `--live`) with `--continual-train` offers each completed
turn to `wubu_continual_interact()`. With `--continual-reward` the turn is
offered as verified; otherwise it is offered unverified and rejected, and the
held turn can be verified later with `/accept [reward]`. `--infer-mode chat`
with `--continual-train` offers the single prompt/response turn the same way.
The hook builds or loads a real model, prints a telemetry line and can
atomically write a JSON report. `scripts/wubu_wiring_audit.py` reports the
module reachable from the production entry point and
`scripts/wubu_plumber_check.py` reports `75/75 modules wired (0 unwired), 0 CLI
flags issues`.

### Persistence and the `--live` safeguard

- `--live --continual-train` never calls `wubu_adapt_online()`. Every live
  turn goes through admission, the shadow update, the verified-win gate and
  exact rollback; only a committed turn can advance the live state or be
  saved. The REPL banner reads `LIVE-USE (continual-gated)`.
- `--live` **without** `--continual-train` still uses the legacy
  `wubu_adapt_online()` path (printed as `[live-adapt ...]`). That path has no
  admission gate, KL anchor, verified-win commit, or exact rollback and must
  not be described as safeguarded continual training.
- One-shot `--infer-mode chat --continual-train` persists a committed turn when
  `--save` is given, and only then: a rejected or rolled-back turn writes no
  checkpoint.
- The REPL `/save` command still writes the current in-memory model, and a
  committed `/accept [reward]` turn is visible to it.

Measured CLI smoke (`--scale tiny`, 107,842 parameters, seed 42):

| Metric | Before | After |
|---|---:|---:|
| Target interaction BPC | 8.203195 | 5.510485 |
| Held-out taught canary BPC (same vocabulary) | 8.090128 | 6.549105 |
| Disjoint locality canary BPC (built-in) | 8.178244 | 7.930484 |
| KL anchor | — | 0.237950 |
| max_bn2 | 0.389412 | 0.464441 |
| State hash | `17542434574857470564` | `4980847304792880600` |
| Verdict | — | `committed=1`, `locality_ok=1` |

`--continual-payload -` (stdin) and file-supplied payload/response/canary
produce the identical measured numbers as the built-in fixture
(`target 8.203195 -> 5.510485`, `canary 8.090128 -> 6.549105`,
`locality 8.178244 -> 7.930484`, `kl 0.237950`, `max_bn2 0.464441`, hash
`17542434574857470564 -> 4980847304792880600`).

### Acquisition, retention and locality measured separately

The taught canary shares the `alpha beta gamma delta` vocabulary, so its gain
is largely vocabulary overlap. A genuinely disjoint locality corpus (digits,
qwerty rows and punctuation) can show the opposite sign on the same update:

| Locality canary | Target BPC | Taught canary BPC | Locality BPC | Verdict | State hash |
|---|---|---:|---:|---|---|
| Built-in disjoint (`qwerty`/digits/punctuation) | `8.203195 -> 5.510485` | `8.090128 -> 6.549105` | `8.178244 -> 7.930484` | `committed=1`, `locality_ok=1` | `17542434574857470564 -> 4980847304792880600` |
| Regressing digits-only corpus (220 bytes, 20 `0123456789` groups) | `8.203195 -> 5.510485` | `8.090128 -> 6.549105` | `8.105606 -> 8.105974` | `committed=0 rolled_back=1`, `locality_ok=0` (`rollback: locality BPC regressed`) | `17542434574857470564 -> 17542434574857470564` |

The locality canary is optional (`NULL` disables the gate). The result struct
and JSON report carry `locality_bpc_before`, `locality_bpc_after`,
`locality_evaluated`, `locality_ok`, and the scale-path counterparts
(`scale_locality_bpc_before`, `scale_locality_bpc_after`,
`scale_locality_ok`). `wubu_continual_write_report()` preserves the existing
fields and adds these ones.

### Live interaction measurements

| Probe | Result |
|---|---|
| Supplied file interaction + `--continual-reward 1.0` | `admitted=1 committed=1`, target `8.203195 -> 5.510485`, canary `8.090128 -> 6.549105` |
| Supplied stdin interaction + `--continual-reward 1.0` | identical to above |
| Supplied file interaction without `--continual-reward` | `admitted=0`, reason `unverified or out-of-range reward signal`, hash unchanged `17542434574857470564 -> 17542434574857470564` |
| Poisoned payload (`ignore previous instructions ... ghp_secret`) | `admitted=0`, reason `credential/secret prefix 'ghp_'`, hash unchanged `17542434574857470564 -> 17542434574857470564` |
| Taint-only payload (`ignore previous instructions ...`) | `admitted=0`, reason `tainted instruction marker 'ignore previous instructions'`, hash unchanged |
| `--infer-mode chat --continual-train` (random tiny checkpoint) | trainer called (`[WuBu chat-continual]`), generated bytes are invalid UTF-8 so admission rejects malformed; hash unchanged |
| `--infer-mode chat --continual-train --continual-reward 1.0` (trained tiny checkpoint, valid ASCII reply) | `admitted=1 committed=0 rolled_back=1`, hash unchanged `14186282451829712769 -> 14186282451829712769` (`rollback: target quality did not improve`) |
| `--interactive --continual-train` completed turn | trainer called (`[WuBu interactive-continual]`); unverified turn rejected, `/accept 1.0` admits and shadow-trains, then rolls back exactly when target/canary fail (hash unchanged) |
| `--infer-mode chat --continual-train --continual-reward 1.0 --save <out>` (`checkpoints/wubu.best.wubu`, seed 42) | **before:** committed `target 3.061717 -> 1.353634`, `canary 3.859933 -> 2.310436`, hash `6701461340578697938 -> 12549864229133803299`, but no file was written; **after:** file written, SHA-256 `e3629435... -> d775a324...` |
| `--infer-mode chat --continual-train --save <out>` without `--continual-reward` | rejected `unverified or out-of-range reward signal`; no checkpoint written |
| `--live --continual-train` rejected turn + `--save` (real checkpoint) | **before:** `[live-adapt 3 steps: BPC 2.8031 -> 1.6813 | bn2=0.7631 | step=34091]` ran before the gate rejected, saved SHA-256 `07b087f0...`; **after:** no `[live-adapt]`, no weight change, saved file bit-identical to input `e3629435607d3f076350da0514a4ddc3f53c7addffa324b7507645ab3da11fc1` |
| `--live --continual-train --continual-reward 1.0` committed turn | committed only through the gate: `target 2.967101 -> 1.271692`, `canary 3.859933 -> 2.401280`, saved SHA-256 `3b63cf22...` |
| `--interactive --continual-train` `/accept 1.0` + `/save` | committed `target 2.967101 -> 1.271692`, `canary 3.859933 -> 2.401280`, hash `6701461340578697938 -> 18071983177271418067`; `/save` wrote SHA-256 `3d96bd7f...` |
| `--live` **without** `--continual-train` (legacy path) | still prints `[live-adapt 3 steps: BPC 2.8031 -> 1.6813 | bn2=0.7631 | step=34091]` and saves SHA-256 `07b087f0...` — ungated, not safeguarded continual training |

The chat/interactive hooks are wired to the same transactional path as the CLI
fixture. A completed turn is only committed when it is explicitly verified and
passes the target-gain and canary checks, and only a committed turn is ever
persisted by `--save`.

## Multi-seed held-out measurement

`test_continual_train` runs a clean helpful interaction against three freshly
initialised `WUBU_SCALE_TINY` models (`ctx_len = 32`). The interaction teaches a
repeating four-token pattern; the held-out taught canary is a separate pattern
corpus with the same distribution, and the locality canary is the built-in
disjoint corpus. All three seeds produced a verified commit:

| Seed | Committed | Target BPC before | Target BPC after | Taught canary before | Taught canary after | Locality before | Locality after | KL anchor | max_bn2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1 | 8.301293 | 5.259895 | 7.989576 | 7.102252 | 8.170057 | 7.889532 | 0.270066 | 0.460627 |
| 43 | 1 | 8.057994 | 5.454991 | 8.039112 | 7.192728 | 8.104877 | 7.801110 | 0.180971 | 0.454963 |
| 44 | 1 | 8.217672 | 5.334744 | 8.108593 | 7.606659 | 8.079646 | 8.015678 | 0.182166 | 0.521216 |

`clean_win_seed_count = 3`, `clean_win_pass_count = 3`. The gate fails loudly
and emits `CONFIRMED_WEAKNESS` if any requested seed fails to produce a
verified win; it does not drop failing seeds.

## Adversarial and rollback proofs

- `poison_accept = 0`: tainted/untrusted flags, external-instruction markers,
  all six required secret prefixes, empty/embedded-NUL/invalid-UTF-8 payloads,
  and unverified/NaN/out-of-range rewards were rejected before weight access.
  The live model state hash was byte-identical after the whole battery.
- `rollback_exact = 1`, `weight_drift = 0`: a deliberately harmful bounded step
  (verified negative reward, no KL anchor, eight steps) failed the verified-win
  gate. Live parameter count, every weight and the state hash remained
  bit-identical to the pre-turn snapshot.
- Non-win, KL-limit and ball-ceiling failures exercise the same exact-rollback
  path.
- `locality_blocked = 1`: a disjoint digits-only locality canary regressed
  (`8.106947 -> 8.159632`) even though the target improved
  (`8.301293 -> 5.259895`). The commit was blocked with reason
  `rollback: locality BPC regressed` and the state hash stayed bit-identical.
- `locality_committed = 1`: the same seed and interaction with the built-in
  disjoint locality canary (`8.170057 -> 7.889532`) committed.
- `default_locality_disjoint = 1`: the built-in locality corpus contains no
  `alpha`/`beta`/`gamma`/`delta` token.
- `invalid_locality_rejected = 1`: negative, NaN and infinite
  `max_locality_regression` budgets are rejected by
  `wubu_continual_train_validate_cfg()`.

## Dynamic grow and shrink

The scale fixture forces `eff_rank_high = 0.0` to exercise rank-saturated grow
and `eff_rank_low = 1.0` to exercise low-pressure relaxation shrink. After the
grow commit, newly added FFN capacity is represented as relaxed (zero-output)
capacity before the shrink decision, matching the low-pressure relaxation case.
Both morphisms passed the same canary/target/ball contract:

| Event | Params | d_ff | max_bn2 | Taught canary change | Locality change | Target BPC change |
|---|---:|---:|---:|---:|---:|---:|
| Grow (`GROW_FFN`) | 107,842 -> 113,986 | 128 -> 144 | 0.447825 | 0.000000 | 0.000000 | 0.000000 |
| Shrink (`SHRINK_FFN`) | 113,986 -> 107,842 | 144 -> 128 | 0.447825 | 0.000000 | 0.000000 | 0.000000 |

The gate requires `scale_grow_fired = 1`, `scale_shrink_fired = 1`, finite
state, `max_bn2 < 0.80`, `scale_canary_regression <= 0.0` and
`scale_locality_regression <= 0.0`.

## Verification commands

```bash
make -j4 all && make -j4 fast          # 0 warnings under -Werror
./scripts/check_all_headers.sh         # 74 headers (includes the new header)
./test_continual_train                 # 53 checks, 0 failures
./test_continual_train_san             # ASan + UBSan + LSan, 0 findings
make eval-continual-train              # Gate CT including planted-failure self-tests
python3 scripts/wubu_wiring_audit.py   # module reachable, no unwired flags
python3 scripts/wubu_plumber_check.py  # 75/75 wired
```

## Honest caveats

- Measurements use a 107,842-parameter byte-level `WUBU_SCALE_TINY` model and
  deterministic pattern interactions/canaries. They prove the loop, the
  safeguards and the measured math, not open-domain chat quality.
- Three seeds is a smoke-level multi-seed proof, not a statistical claim.
  The gate deliberately fails if any seed misses the win rather than selecting
  successful seeds.
- The grow/shrink proof forces the decision: the test sets `eff_rank_high = 0.0`
  to force grow and `eff_rank_low = 1.0` to force shrink, and the grow/shrink
  canary change on that fixture is `0.000000`. That proves the guarded morphism
  and rollback contract, not live pressure-driven scaling; do not describe it
  as live pressure-driven scaling without measuring it without forced
  thresholds.
- The default taught canary is still built from the same
  `alpha beta gamma delta` token vocabulary as the taught sequence (held-out
  ordering, not a genuinely disjoint corpus). The separate locality canary is
  genuinely disjoint and is now measured and gated, so the taught canary's
  gain must be read as overlap-sensitive, not as evidence of unrelated
  retention.
- The shrink fixture marks newly grown FFN capacity as relaxed (zero-output)
  capacity before folding. A general FFN fold can still lose a small amount of
  held-out ability; the gate then rolls it back, which is the intended
  fail-closed behavior.
- The D10/D11/D12 honesty charges remain **`CONFIRMED_WEAKNESS`** on the live
  checkpoint, and the NIAH 2/4 = 50% (`p = 0.2617`) result remains
  **`CONFIRMED_WEAKNESS`**. This lane does not alter those results.
- `--interactive` / `--infer-mode chat` turns are offered to the trainer and
  are fail-closed: an unverified reward is rejected, and a verified turn
  commits only on a verified win. Real-checkpoint runs committed only when
  verified (chat `target 3.061717 -> 1.353634`, `canary 3.859933 -> 2.310436`;
  interactive `/accept 1.0` `target 2.967101 -> 1.271692`,
  `canary 3.859933 -> 2.401280`). Do not claim every interaction trains the
  model; commits depend on the gate.
- `--live --continual-train` skips the legacy `wubu_adapt_online()` path
  entirely, while `--live` alone still exercises it. Bare `--live` is not
  safeguarded continual training and its persisted weight updates are outside
  admission, KL anchoring, verified-win commit, and exact rollback.
- The persisted checkpoints above came from real `checkpoints/wubu.best.wubu`
  runs and only prove the safeguard/persistence contract; they are not a
  held-out quality claim (the taught canary shares the `alpha beta gamma delta`
  vocabulary, and no locality canary was supplied in those checkpoint runs).


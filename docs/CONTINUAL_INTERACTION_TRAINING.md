# Interaction-Time Continual Training with Full Safeguards

`WuBuContinualTrain` (`include/wubu_continual_train.h`,
`src/wubu_continual_train.c`) adds a transactional per-interaction training
loop for `~ WuBu ~`. Every turn is admitted fail-closed, applied to a full shadow
copy, checked against a held-out canary, and committed only when the target
interaction improves and the canary does not regress. Dynamic grow/shrink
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
5. **Verified-win gate.** The target interaction BPC must improve by more than
   `cfg.min_target_gain`, and the held-out canary BPC may regress by no more
   than `cfg.max_canary_regression` (default `0.0`). Only then is the shadow
   swapped into the live model.
6. **Exact rollback.** Any admission reject, non-win, KL/ball violation, or
   allocation/evaluation failure frees the shadow and leaves the live weights,
   optimizer state and hash bit-for-bit unchanged. `wubu_continual_state_hash()`
   is checked in the gate.
7. **Dynamic scaling.** After a committed interaction, telemetry is computed
   and `wubu_scale_decide()` may request grow/shrink. The morphism is applied to
   a second shadow and must not regress target or canary BPC, must remain
   finite, and must stay below the same ball ceiling. If it fails, live stays
   at the last verified state. `wubu_continual_scale()` exposes this same
   contract for callers that drive scaling directly.

All limits, rates, probe sizes, secret/taint vocabularies and scale thresholds
live in `WuBuContinualCfg`; `wubu_continual_train_default_cfg()` only supplies
defaults.

## Runtime wiring

`wubu_fast` / `wubu` expose:

```bash
./wubu_fast --continual-train --scale tiny --continual-steps 2 \
  --continual-report /tmp/continual_report.json
```

The hook builds or loads a real model, constructs a deterministic admitted
interaction and canary, calls `wubu_continual_interact()` (including the
grow/shrink path), prints a telemetry line and can atomically write a JSON
report. `scripts/wubu_wiring_audit.py` reports the module reachable from the
production entry point and `scripts/wubu_plumber_check.py` reports
`75/75 modules wired (0 unwired), 0 CLI flags issues`.

Measured CLI smoke (`--scale tiny`, 107,842 parameters):

| Metric | Before | After |
|---|---:|---:|
| Target interaction BPC | 8.203195 | 5.510485 |
| Held-out canary BPC | 8.090128 | 6.549105 |
| KL anchor | — | 0.237950 |
| max_bn2 | 0.389412 | 0.464441 |
| State hash | unchanged on rejected turns | committed on a verified win |

## Multi-seed held-out measurement

`test_continual_train` runs a clean helpful interaction against three freshly
initialised `WUBU_SCALE_TINY` models (`ctx_len = 32`). The interaction teaches a
repeating four-token pattern; the held-out canary is a separate pattern corpus
with the same distribution. All three seeds produced a verified commit:

| Seed | Committed | Target BPC before | Target BPC after | Canary BPC before | Canary BPC after | KL anchor | max_bn2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1 | 8.301293 | 5.259895 | 7.989576 | 7.102252 | 0.270066 | 0.460627 |
| 43 | 1 | 8.057994 | 5.454991 | 8.039112 | 7.192728 | 0.180971 | 0.454963 |
| 44 | 1 | 8.217672 | 5.334744 | 8.108593 | 7.606659 | 0.182166 | 0.521216 |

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

## Dynamic grow and shrink

The scale fixture forces `eff_rank_high = 0.0` to exercise rank-saturated grow
and `eff_rank_low = 1.0` to exercise low-pressure relaxation shrink. After the
grow commit, newly added FFN capacity is represented as relaxed (zero-output)
capacity before the shrink decision, matching the low-pressure relaxation case.
Both morphisms passed the same canary/target/ball contract:

| Event | Params | d_ff | max_bn2 | Canary BPC change | Target BPC change |
|---|---:|---:|---:|---:|---:|
| Grow (`GROW_FFN`) | 107,842 -> 113,986 | 128 -> 144 | 0.447825 | 0.000000 | 0.000000 |
| Shrink (`SHRINK_FFN`) | 113,986 -> 107,842 | 144 -> 128 | 0.447825 | 0.000000 | 0.000000 |

The gate requires `scale_grow_fired = 1`, `scale_shrink_fired = 1`, finite
state, `max_bn2 < 0.80`, and `scale_canary_regression <= 0.0`.

## Verification commands

```bash
make -j4 all && make -j4 fast          # 0 warnings under -Werror
./scripts/check_all_headers.sh         # 74 headers (includes the new header)
./test_continual_train                 # 29 checks, 0 failures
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
- The shrink fixture marks newly grown FFN capacity as relaxed (zero-output)
  capacity before folding. A general FFN fold can still lose a small amount of
  held-out ability; the gate then rolls it back, which is the intended
  fail-closed behavior.
- The D10/D11/D12 honesty charges remain **`CONFIRMED_WEAKNESS`** on the live
  checkpoint, and the NIAH 2/4 = 50% (`p = 0.2617`) result remains
  **`CONFIRMED_WEAKNESS`**. This lane does not alter those results.
- `--continual-train` is a real CLI execution path, but a full interactive chat
  REPL turn-by-turn hook is still future work.

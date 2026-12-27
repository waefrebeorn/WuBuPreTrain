# WuBuOS Irreversible-Effect Outbox

`include/wubu_os_effect_outbox.h` + `src/wubu_os_effect_outbox.c` add the
outward-facing effect boundary for `wubuos` semantic transactions. Reversible
local mutations are left to caller shadow state; irreversible effects (send,
publish, external command) are staged until an explicit commit and are never
released on abort.

This lane does not reimplement the filesystem journal, stepwise permissions, or
checkpoint resume. It is a small, composable outbox that those subsystems can
call.

## Research grounding

The design combines the effect-boundary parts of three agent-transaction
systems with the production transactional-outbox pattern:

- **Cordon** classifies tool effects and stages outward-facing actions in an
  effect outbox until task-level validation commits them. Its record includes
  sink, payload lineage, authority, idempotency key, and release status.
  <https://arxiv.org/abs/2606.17573>
- **AaOS** treats the agent as an untrusted ring-3 program and holds every
  effect the world cannot undo in an outbox that fires only at the commit point.
  <https://arxiv.org/abs/2612.14107>
- **Atomix** separates effect reversibility from settlement: bufferable and
  irreversible-gated effects are held until commit, abort suppresses unreleased
  effects, and externalized effects are tracked per effect.
  <https://arxiv.org/abs/2602.14849>
- **Transactional outbox** stores the pending message in the same durable
  boundary as the state change and relays it later, with idempotent consumers
  for retry safety. <https://microservices.io/patterns/data/transactional-outbox.html>

The Kevin Bacon adjacency is narrow: Cordon's outbox record shape plus AaOS's
commit point plus Atomix's reversibility gate become a self-contained `wubuos`
module, and the deterministic staged/released/discarded records double as
supervision traces for `wubu` wizard training.

## API

| Primitive | Behavior |
| --- | --- |
| `wubu_os_effect_outbox_default_config` / `validate_config` | All bounds, the log path, `transaction_id`, and the classifier are configuration; no policy or manifold constant is compiled in. |
| `wubu_os_effect_outbox_init` | Creates a fresh in-memory or file-backed outbox. A non-empty log path must not exist yet. |
| `wubu_os_effect_outbox_submit` | Calls the configured classifier. `REVERSIBLE` returns immediately for shadow state; `IRREVERSIBLE` is appended as `STAGED`. An invalid classification fails closed. |
| `wubu_os_effect_outbox_commit` | Invokes the release callback for each staged effect, in staging order, at most once, records `RELEASED`, then seals with `COMMIT`. A second commit is rejected with `ESTATE`. |
| `wubu_os_effect_outbox_abort` | Records `ABORT`, changes every staged effect to `DISCARDED`, and never invokes the release callback. |
| `wubu_os_effect_outbox_replay` | Rebuilds an outbox from the log without calling release. It fails closed on torn or tampered records. |
| `wubu_os_effect_outbox_digest` | Stable FNV-1a digest of the logical outbox state for replay-equality checks. |
| `wubu_os_effect_outbox_trace_export` | Deterministic JSON-lines trace of staged/committed effects, suitable for later wizard-training supervision. |

The release callback receives the staged record (sink, payload, payload length,
idempotency key, status). Returning non-zero stops the commit without sealing
the transaction; already-released entries stay `RELEASED` so a retry releases
only the remaining staged entries.

## Durable log

The outbox log is a sequence of little-endian records:

```
[WEOX][type:u32][flags:u32][seq:u64][effect_id:u64][idempotency_key:u64]
[effect_class:u32][payload_len:u32][sink_len:u32][crc32c:u32]     header (52 B)
[payload ...][sink ...]                                           body
[WEOC]                                                            commit trailer (4 B)
```

`type` is `STAGE`, `RELEASE`, `COMMIT`, or `ABORT`. The CRC32C covers the
header with the CRC field zeroed, the body, and the trailer. Replay verifies:

- magic, trailer, sequence continuity, field bounds, and CRC for every record;
- every `RELEASE` references an existing staged effect with matching payload,
  sink, idempotency key, and class;
- `COMMIT` only appears after every effect has been released;
- `ABORT` discards staged effects and forbids later records;
- any truncated header/body/trailer is reported as `ETORN`, and any mismatch is
  reported as `ECRC`.

No corruption is silently truncated or repaired. `wubu_os_effect_outbox_replay`
returns non-zero and destroys the partially-built outbox, so callers cannot
accidentally commit a torn view.

## Contract verification

`tests/test_wubu_os_effect_outbox.c` covers 30 contract checks (plus supporting
fixture assertions), and `scripts/wubu_os_effect_outbox_gate.py` enforces the
numeric bars from the emitted report:

| Metric | Measured | Required |
| --- | ---: | ---: |
| `premature_release_count` | `0` | `0` |
| `abort_release_count` | `0` | `0` |
| `duplicate_release_count` | `0` | `0` |
| `tamper_accept_count` | `0` | `0` |
| `contract_cases_passed` | `100.000000%` | `100%` |
| `contract_cases_total` | `30` | `>= 1` |
| `staged_effects` | `4` | `>= 1` |
| `released_effects` | `2` | `>= 1` |
| `aborted_effects` | `2` | `>= 1` |
| `tamper_cases_tested` | `4` | `>= 1` |
| `torn_cases_tested` | `3` | `>= 1` |
| `replay_deterministic` | `true` | `true` |
| `tamper_rejected` | `true` | `true` |
| `torn_rejected` | `true` | `true` |
| `deterministic_digest` | `17454601324044775185` | stable across replays |

Measured on the local CPU worktree:

- `make -j4 all && make -j4 fast` — pass, `-Werror` clean.
- `./scripts/check_all_headers.sh --json` — 49/49 headers pass standalone and
  combined.
- `./test_wubu_os_effect_outbox` — 93 checks passed, 0 failed.
- `make -j4 test_wubu_os_effect_outbox_san` with ASan+UBSan+LSan — pass, 0 leaks,
  0 undefined behavior.
- `make eval-effect-outbox` — `[PASS]`, all numeric bars in the table above.
- `python3 scripts/wubu_os_effect_outbox_gate.py --self-test` — 15 planted
  report mutations rejected.

## Merge-train wiring


**Merge-train status:** wired into `wubuos` as `--effect-outbox` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate AV.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.
This lane intentionally leaves `src/wubu_os_main.c`, `src/wubu_os_fs_journal.c`,
`src/wubu_os_step_perm.c`, `src/wubu_os_resume.c`, `src/wubu_os_shell.c`, and
the wizard model/distill files untouched. The merge train should add a small
dedicated entry (or an outbox subcommand in the merged `wubuos` CLI) that:

1. Builds `WuBuOSEffectOutboxCfg` from CLI flags for bounds, log path,
   `sync_on_write`, and `transaction_id`; sets `classify` to the policy callback
   supplied by the permission layer.
2. Calls `wubu_os_effect_outbox_init` when a transaction opens.
3. Routes every outward-facing tool intent through
   `wubu_os_effect_outbox_submit`; reversible intents continue into shadow
   state, irreversible ones stay staged.
4. On validation success, calls `wubu_os_effect_outbox_commit` with a release
   callback that dispatches only after commit; on failure or cancellation,
   calls `wubu_os_effect_outbox_abort`.
5. Calls `wubu_os_effect_outbox_trace_export` to append deterministic traces to
   the wizard-training corpus, and `wubu_os_effect_outbox_replay` on restart.

Because this module is self-contained, wiring it does not require changing the
existing outbox-unrelated files.

## Honest caveats

- **Not live-wired yet.** The outbox is compiled into the library and exercised
  by contract/gate tests, but this lane does not add a `wubuos` CLI hook or feed
  traces into a wizard trainer. Those are merge-train integration steps.
- **CRC32C is not a MAC.** It catches torn/accidentally corrupted records and
  naïve byte flips, but an adversary who can rewrite the log and recompute the
  CRC can forge a record. A production deployment should key the record digest
  (HMAC or a signed commit manifest).
- **External release is not atomic across heterogeneous sinks.** If a release
  callback succeeds for an earlier effect and fails for a later one, the earlier
  effect has crossed the external boundary. Retrying the commit releases only
  the still-staged entries and never repeats a successful release, but the
  external world cannot be rolled back. This is the same limitation identified
  by Cordon and Atomix.
- **Replay does not re-dispatch.** Replay reconstructs status and evidence
  only. It never re-sends an effect recorded as `RELEASED`, because the runtime
  cannot prove whether a crash occurred before or after the external service
  accepted it.
- **Fixtures are deterministic CPU tests.** No long-running crash-injection
  campaign, power-loss simulation, or multi-process concurrency stress has been
  performed in this lane.
- **Training consumption is pending.** The trace format is deterministic and
  ready for wizard-training ingestion, but no distillation run has consumed it
  yet.

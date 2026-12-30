# Model Distillation Concurrency (`wubu_seq_distill_grad`)

`src/wubu_model.c` implements Plato's Key manifold distillation: a live student
absorbs an attached teacher through `wubu_model_distill_attach` and
`wubu_seq_distill_grad`. The `wubu` hive runs `hive_model_worker` on several
pthreads, and every worker calls `wubu_seq_distill_grad` on the same model.

## Confirmed weakness (before)

`WuBuDistillState` was shared across hive workers with no synchronisation:

- the learned alignment projection `proj` was read to compute `up = P * h_t`
  and rewritten in place for every token of every call;
- the `last_kl` / `last_infonce` / `last_total` telemetry was written by every
  worker (and read by `wubu_model_distill_last_loss`).

Concurrent workers therefore raced on `proj` (torn reads, lost updates) and on
the telemetry doubles.  Measured with the gate's own ThreadSanitizer build of
`tests/test_math_plato_distill.c` (2 hive workers):

```
$ make -j2 test_math_plato_distill_tsan
$ TSAN_OPTIONS=halt_on_error=0 ./test_math_plato_distill_tsan
rc=66, 5 WARNING: ThreadSanitizer: data race
  src/wubu_model.c:7599  read  of ds->proj
  src/wubu_model.c:7643  write of ds->proj
  src/wubu_model.c:7660  write of ds->last_kl
  src/wubu_model.c:7661  write of ds->last_infonce
  src/wubu_model.c:7662  write of ds->last_total
```

`Makefile` carried the matching `WUBU_TSAN_KNOWN_DEFECTS ?= math_plato_distill`
workaround, so the race was reported but never failed the gate.

## Fix

- `WuBuDistillState` owns a `pthread_mutex_t` (initialised in attach, destroyed
  in detach).
- `wubu_seq_distill_grad` snapshots `proj` once under the mutex at the start of
  a call, computes `up = P_snapshot * h_t` from that snapshot, accumulates the
  per-token projection gradient into a local `proj_delta`, and commits the
  additive update under the mutex after the token loop.  Every concurrent call
  is therefore equivalent to a serial commit: the final projection is always
  `P_before + sum(delta_i)` and never a torn interleaving.
- `last_kl` / `last_infonce` / `last_total` are read and written under the same
  mutex (`wubu_model_distill_last_loss` locks before reading).
- Added diagnostic accessors `wubu_model_distill_proj_elems` and
  `wubu_model_distill_proj_read` (read-only, mutex-protected) so the
  projection invariant can be asserted directly.
- Removed the `WUBU_TSAN_KNOWN_DEFECTS ?= math_plato_distill` exception; the
  ThreadSanitizer gate now fails on this race instead of masking it.

## Regression test

`tests/test_wubu_distill_threadsafe.c` (suite `wubu_distill_threadsafe`,
registered in `TEST_SUITES`) builds a student/teacher pair, runs two serial
reference calls to obtain `P0 -> P1 -> P2`, then runs two concurrent
`wubu_seq_distill_grad` calls from `P0`.  With snapshot semantics the result
can only be `P0 + 2*delta(P0)` (both calls saw `P0`) or `P2` (serialized), and
the test asserts one of those two outcomes within `1e-5` relative tolerance.

## Measured before / after

| Measurement | Before | After |
|---|---:|---:|
| `test_math_plato_distill_tsan` (TSan, halt_on_error=1) | rc=66, 5 races | rc=0, 0 races |
| `test_math_plato_distill` (standard) | 436/436 passed | 436/436 passed |
| `test_wubu_distill_threadsafe` (standard) | n/a (new) | 17/17 passed |
| `test_wubu_distill_threadsafe_tsan` | n/a (new) | rc=0, 0 races |

Exact verification commands:

```
make -j2 all && make -j2 fast
./scripts/check_all_headers.sh
make -j2 test_wubu_distill_threadsafe && ./test_wubu_distill_threadsafe
make -j2 test_math_plato_distill_tsan && TSAN_OPTIONS=halt_on_error=1 ./test_math_plato_distill_tsan
make -j2 test_wubu_distill_threadsafe_tsan && TSAN_OPTIONS=halt_on_error=1 ./test_wubu_distill_threadsafe_tsan
```

Caveat: the mutex serialises only the projection commit and the telemetry, not
the forward/backward passes; the added cost is one copy and one projected
gradient accumulation per sequence call.

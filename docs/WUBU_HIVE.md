# WuBuHive — Persistent Elastic Compute Hive (`src/wubu_hive.c`)

`include/wubu_hive.h` + `src/wubu_hive.c` implement the Level-3 WuBuHive:

- **Stable-address store** (`WuBuHiveStore`): linked fixed-capacity blocks + 1-byte
  skipfield + freelist + per-slot generation counters. Emit/drop never relocates a
  surviving cell.
- **Persistent worker pool**: one `pthread` per live worker cell, created once per
  run. A step is an epoch bump (`req_epoch` / `done_epoch`) over condvars — zero
  `pthread_create` per step, O(1) elastic `add_worker` / `drop_worker` mid-training.
- **Deterministic gradient aggregation**: workers return summed local gradients and
  sample counts; the group reducer is an independent oracle-testable formula
  (sample-weighted and sum/total-samples modes, non-finite abort, zero-sample skip).
- **Einstein midpoint sync wrapper** (`wubu_hive_einstein_sync`), DiLoCo /
  Local-SGD outer Nesterov state, worker heartbeats, chunked f32 all-reduce,
  FNV-1a checksummed checkpoint save/load and a canonical little-endian TCP
  frame codec.

## Parallel parameter-slice reduction

Before, `wubu_compute_hive_step` ran the whole parameter reduction serially on the
calling thread, leaving `W-1` persistent workers idle after the compute phase. The
step is now two-phase:

1. **Compute phase** — all `W` workers run `worker_fn` into their own
   `local_grad` buffers (unchanged).
2. **Reduce phase** — the parameter vector is split into `W` disjoint
   contiguous slices and the same workers reduce their slice, writing
   `agg_grad` and a partial `norm_sq`; the caller sums the partial norms in
   `stable_id` order.

The per-element summation order over workers is unchanged, so `agg_grad` is
**bitwise identical** to the previous serial reduction for every `W`. The norm
summation order changes (float rounding only, `< 1e-12` relative).

Hardening in the same change:

- `wubu_compute_hive_add_worker` now rejects growth beyond `WUBU_HIVE_MAX_WORKERS`
  (return `-5`) instead of exceeding the documented 64-worker bound; callers that
  size per-worker telemetry arrays to 64 no longer silently lose ranks.
- The per-step worker pointer array is always stack-resident (bounded by 64),
  removing the heap allocation for `W > 32`.

## Measured gain

`/tmp/bench_hive` (empty worker body — isolates the step's memset + reduction),
same binary loop, interleaved A/B on the 4-core box (container load ~10, so values
are noisy; minima of 3 interleaved trials):

| Workers | Params | Before | After | Speedup |
|---:|---:|---:|---:|---:|
| 4 | 7,823,884 | 57.0 ms/step | 33.7 ms/step | 1.69x |
| 8 | 2,000,000 | 22.4 ms/step | 13.1 ms/step | 1.71x |

The regression test (`tests/test_hive.c`, `make test_hive`) includes the
independent oracle that checks `agg_grad` bitwise equality to the serial formula
across `W ∈ {1,2,4,7}` and both weight modes, elastic drop/join exactness,
zero-sample exclusion, non-finite abort in any reducer slice, the 64-worker bound,
the Einstein midpoint Klein closed form, checkpoint tamper rejection and frame
codec round-trip. `./test_hive --bench` reproduces the timing table.

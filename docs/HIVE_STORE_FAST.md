# WuBuHiveStore fast path (address-sorted index + broadword skip scan)

Status: wired into the live CPU and CUDA trainer paths behind config
(`--hive-store-fast`, default ON; `--no-hive-store-fast` is the matched
control). Goal G3 (efficiency). Deterministic C11 gate green; matched-token GPU
A/B queued under `docs/NOW.md` needs-gpu (no GPU in this worktree).

## What landed

`WuBuHiveStore` (`include/wubu_hive.h`, `src/wubu_hive.c`) now mirrors the
WuBuHIVE `wb_hive` optimizations without touching stable addresses or the
per-slot generation counters:

- **Address-sorted block index + binary search**: `order` is a sorted array of
  `WuBuHiveBlock *` keyed by `(uintptr_t)elems`. `wubu_hive_drop` and
  `wubu_hive_slot_gen` binary-search it (`O(log blocks)`) instead of the
  linear block scan. The control path (`fast=false`) keeps the original linear
  scan for matched A/B. Pointer arithmetic uses `uintptr_t` keys (no
  cross-allocation relational pointer UB).
- **Geometric block growth**: `wubu_hive_store_init_ex(..., max_block_cap, fast)`
  starts the next block at `block_cap` and doubles `next_cap` on each new
  block up to `max_block_cap`. Wired through `WuBuTrainConfig`
  (`hive_store_max_block_cap`, `0` = auto) and `--hive-store-max-block-cap`.
- **Broadword skipfield iteration**: `wubu_hive_next` consumes 8 `skip` bytes
  per word: a SWAR zero-byte mask extracts the live-slot bits and `ctz` jumps
  to the next live slot, so holes cost one instruction per 64 slots. Byte
  order is handled for big-endian (byte swap) and little-endian.
- **Destructor teardown**: `wubu_hive_clear_with(store, fn, ctx)` visits every
  live element before zeroing generation arrays and freeing blocks; the
  compute hive destroy path uses it to stop worker cells.
- **Invariant check**: `wubu_hive_validate` verifies block count/sorted order,
  non-overlapping ranges, `bump <= cap`, `live` equals the zero-skip count,
  `total_live` equals the sum, slot values are 0/1, and the freelist is
  acyclic, in range, and matches the free slots inside `bump`. Returns 0 on
  pass and negative codes otherwise. Not called in the hot path.
- **Wiring**: `wubu_compute_hive_init_ex` is called from the live training
  entry points (`src/wubu_model.c`, both the regular and streaming trainer)
  with `tcfg->hive_store_fast` / `tcfg->hive_store_max_block_cap`;
  `wubu_compute_hive_init` keeps the fast default for other callers
  (`wubu_pretrain`, `wubu_bench`). The store is host-side worker bookkeeping,
  so no CUDA kernel changes are required; the CUDA trainer uses the same host
  store init.

## Design basis

Vigna's broadword/SWAR rank/select work ([Broadword Implementation of
Rank/Select Queries](https://vigna.di.unimi.it/ftp/papers/Broadword.pdf))
establishes the in-register parallel word operation approach used for the
skipfield mask (`0x7F7F...` non-zero-byte detection + multiply-pack of the 8
live bits).

## Measured (CPU, deterministic gate)

`make test_wubu_hive_store` / `tests/test_wubu_hive_store.c` at 100,000 slots,
`block_cap=8`, `max_block_cap=1024`, ELEM_SIZE 16, reverse drops of the upper
half then deterministic pseudo-random drops of a quarter, then reuse emit and
`clear_with` teardown:

- 100,048 checks, 0 failed (addresses unique and stable, markers intact,
  generations unchanged by drops and bumped on reuse, broadword iteration
  visits the exact survivor addresses, `wubu_hive_validate()==0` after every
  phase).
- Drop latency over one full 100,000-slot drop pass (best of 3, same slot
  count): linear control **77.8 ns/drop** -> fast **9.65 ns/drop**, **8.06x
  lower** (gate fails closed if fast is not >= 2x lower).

## Matched-token GPU A/B (queued)

Win threshold: per-domain held-out BPC delta within +0.005 (95% CI includes or
is below zero), mean tok/s improvement >= 5% with 95% CI > 0, resident bytes not
higher, and drop latency at least 2x lower at the same slot count (already
measured 8.06x on CPU).

Arms: `--no-hive-store-fast` (control) vs `--hive-store-fast` (default), seeds
42/43/44, >= 2,000,000 tokens per seed, workers enabled, per-domain val BPC on
`data/wubu_val.txt` and FineWeb plus resident bytes/tok/s via
`scripts/wubu_efficiency_pareto.py`. Exact commands are queued under
`## needs-gpu` in `docs/NOW.md` (implementation commit 30f4fa15). Result:
unmeasured here; no held-out BPC claim is made for this store change because
the store is host-side worker bookkeeping and does not alter the forward math.

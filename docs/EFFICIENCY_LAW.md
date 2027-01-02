# Efficiency Law — WuBu Pareto Measurement

Every WuBu training arm (curriculum, RL, distillation, continuation, …) must
report through one harness so that improvements are compared at matched budget
on the same accuracy / energy / latency / resident-memory surface. Accuracy-only
and efficiency-only headlines are not wins.

- Harness: [`scripts/wubu_efficiency_pareto.py`](../scripts/wubu_efficiency_pareto.py)
- Gate: `Gate DB` (runs `tests/test_efficiency_pareto.py` only; cheap)
- Make target: `make test-efficiency-pareto`
- Model hook: `wubu_fast --bench-json` (raw per-trial prefill/decode timings)

## Method

1. **Read-only checkpoint staging.** The checkpoint is copied into a private temp
   dir, chmod `0444`, and the SHA-256 is verified before and after the copy
   (`checkpoint.read_only_copy = true`). The source file is never written.
2. **Pinned measurement.** `os.sched_setaffinity` pins the harness and its
   children to explicit physical cores. Physical cores are derived from
   `/sys/devices/system/cpu/*/topology/thread_siblings_list` (lowest sibling of
   each set), so SMT siblings are excluded. `pinning.applied` is true only after
   `sched_getaffinity` confirms the requested set. The cpufreq governor is read
   from `/sys/devices/system/cpu/cpu<N>/cpufreq/scaling_governor` when present;
   `governor.applied` stays false unless `--governor NAME` was actually written.
3. **Latency / throughput.** `wubu_fast --bench-json --load <ckpt> --val <val>`
   runs `warmups` (default 10) warm-up iterations plus `trials` (default 50)
   measured iterations. Each iteration times:
   - prefill: one stateful pass over the first `prefill_tokens` bytes of the
     validation file through `wubu_step_token`, **one token at a time**
     (builds the recurrent state; `prefill_ms_per_token = ms / prefill_tokens`).
     There is no batched prefill path, so both the bench JSON and the record
     label this honestly as
     `prefill.mode = "sequential_single_token"` / `prefill.batched = false`;
   - decode: `decode_tokens` successive single-token `wubu_step_token` steps
     after the prefill state (`decode_ms_per_token = ms / decode_tokens`).

   Each trial yields one per-token sample. The harness drops samples more than
   `--outlier-sigma` (default 2.0) sample standard deviations from the trial
   mean and reports the median of the survivors, plus `*_kept` / `*_dropped`.
   `latency_per_token` is the decode median in milliseconds;
   `throughput_tokens_per_sec = 1000 / latency_per_token`.
4. **CPU seconds.** `wubu_fast` reports `CLOCK_PROCESS_CPUTIME_ID` across the
   measured prefill + decode steps; `cpu_seconds_per_token = cpu_seconds /
   (trials * (prefill + decode tokens))`.
5. **Energy.** If `/sys/class/powercap/*/energy_uj` (RAPL) is readable the
   harness uses its delta and sets `energy_source = "rapl"`. On this box no RAPL
   domain is present, so it falls back to
   `energy_per_token = cpu_seconds_per_token * --watts-per-core` (default
   `15.0`) and marks `energy_source = "estimate"`. It never labels an estimate
   as a measurement.
6. **Resident memory / disk.** Peak RSS is `getrusage(RUSAGE_SELF).ru_maxrss`
   from the measured `wubu_fast` process; `disk_footprint_bytes` is checkpoint
   bytes + binary bytes.
7. **Held-out accuracy.** `wubu_fast --eval <ckpt> --val <val>` is parsed for
   `OVERALL val (…): … BPC=…` -> `val_bpc`. The validation file digest and byte
   count are recorded.
8. **Provenance.** `git.commit` / `git.dirty` are captured at measurement time.
   The checkpoint's actual training `tokens_seen` is read from the `.wubu`
   header (or a `.meta.json` sidecar) and recorded as `budget.tokens_seen`; a
   recorded training seed (explicit `train_seed` KV, or a non-zero
   `shuffle_seed` fallback) is recorded as `budget.train_seed`. Both live under
   `checkpoint_meta` with their source; values that were never recorded stay
   `null` rather than being guessed.

### Pareto compare

```bash
python3 scripts/wubu_efficiency_pareto.py compare record_a.json record_b.json
```

- Refuses (exit 2) unless all records have a complete budget block sharing
  `(seed, tokens, params_budget, prefill_tokens, decode_tokens, warmups, trials)`,
  the checkpoint's actual training `tokens_seen`, any recorded training seed,
  and the same validation file `sha256`/size. A missing budget field is refused.
- Refuses (exit 2) unless the comparison protocol also matches: `binary.sha256`,
  `energy_source` (and `energy_watts_per_core` for estimates), `pinning.applied`
  and pinned cores, `governor.applied`/requested, `latency.outlier_sigma`, and
  `prefill.mode`/`prefill.batched`. Missing protocol fields are refused, never
  treated as wildcards, so RAPL-vs-estimate or pinned-vs-unpinned records cannot
  produce a `WIN`.
- Pareto dimensions (all lower-is-better): `val_bpc`, `energy_per_token`,
  `latency_per_token`, `resident_bytes`.
- A candidate is `WIN` **only** by Pareto-dominating the chosen `--baseline`
  record at matched budget (no worse on all four dims, strictly better on at
  least one). Dominating a third arm never makes a WIN, and the baseline itself
  is never a `WIN`.
- Noise tolerance: each record stores robust per-trial relative spreads
  (`1.4826 * MAD / median` of the raw prefill/decode samples; plus the explicit
  `noise.relative` map). Comparison uses `tol = --noise-sigma * max(spread_a,
  spread_b)` (default 2.0, `0` disables) so a rerun of the same checkpoint is
  treated as a tie rather than a spurious WIN or loss.
- A record that only improves accuracy is `NOT A WIN (accuracy-only)`; one that
  only improves efficiency is `NOT A WIN (efficiency-only)`; a mixed tradeoff
  with no dominance is `NOT A WIN (mixed tradeoff …)`; a tie inside tolerance
  is `NOT A WIN (within noise tolerance …)`.

## Measured record — `wubu.best.wubu` (pre-hardening, historical)

> **Pre-hardening record — NOT comparable with current `compare`.** This JSON
> predates the hardened schema: it has no `budget.tokens_seen`,
> `budget.train_seed`, `checkpoint_meta`, `noise`, `prefill`, or
> `binary`/`pinning`/`governor`/`energy_source` provenance fields, so current
> `compare` refuses it (`budget field missing: tokens_seen`). It is kept for
> history only; any new comparison needs a fresh `measure` run.

- Command:

```bash
python3 scripts/wubu_efficiency_pareto.py measure \
  --checkpoint /workspace/wubu-live/checkpoints/wubu.best.wubu \
  --bin ./wubu_fast --val /workspace/wubu-live/data/wubu_val.txt \
  --seed 42 --tokens 64 --prefill-tokens 64 --warmups 10 --trials 50 \
  --out /tmp/wubu_efficiency_record_final.json
```

- Headline numbers (from the JSON below):
  - params: `1,201,224`, checkpoint: `16,796,610` bytes,
    disk footprint: `23,252,258` bytes
  - val BPC: `1.9082` (local 197,594-byte validation text)
  - peak resident RSS: `39,239,680` bytes
  - prefill latency: `0.872531` ms/token
    (`1146.1` tok/s)
  - decode latency: `0.877405` ms/token
    (`1139.7` tok/s)
  - CPU: `5.672894` s over `6,400` tokens
    -> `0.000886390` s/token
  - energy/token: `0.013295846` J (`energy_source = "estimate"`,
    15.0 W/core assumed)
  - pinning: applied `True` on cores `[0]`
    (SMT siblings excluded: `True`)
  - governor: readable `False`, value `None`,
    applied `False`
  - git: `deec9671f8d46d534cf5854019ea563a31769f66` (dirty `False`)

```json
{
  "binary": {
    "bytes": 6455648,
    "path": "/workspace/WuBuPreTrain-grokbot_efficiency_pareto/wubu_fast",
    "sha256": "8d46a74b89d0809c5c4fe4a49b8e251f7ae2b1d0e723681e2dfbb0843522b68c"
  },
  "budget": {
    "decode_tokens": 64,
    "params_budget": null,
    "prefill_tokens": 64,
    "seed": 42,
    "tokens": 64,
    "trials": 50,
    "warmups": 10
  },
  "checkpoint": {
    "bytes": 16796610,
    "read_only_copy": true,
    "sha256": "c1f0461ff21d090094bbe9e58c065e9cf8dde7b4e86f737cd3d73400e12b636d",
    "source_path": "/workspace/wubu-live/checkpoints/wubu.best.wubu"
  },
  "cpu_seconds": 5.672894111,
  "cpu_seconds_per_token": 0.00088638970484375,
  "disk_footprint_bytes": 23252258,
  "energy_joules": 85.09341166499999,
  "energy_per_token": 0.01329584557265625,
  "energy_rapl_files": null,
  "energy_source": "estimate",
  "energy_watts_per_core": 15.0,
  "git": {
    "commit": "deec9671f8d46d534cf5854019ea563a31769f66",
    "dirty": false
  },
  "governor": {
    "applied": false,
    "core": 0,
    "error": null,
    "readable": false,
    "value": null
  },
  "label": "wubu.best.wubu",
  "latency": {
    "decode_dropped": 2,
    "decode_kept": 48,
    "decode_ms_per_token": 0.877405,
    "decode_ms_per_token_raw": [
      0.934276,
      0.896777,
      0.879241,
      1.025879,
      1.03418,
      0.886809,
      0.881845,
      0.934824,
      0.882478,
      0.876356,
      0.876353,
      0.877815,
      0.881655,
      0.883393,
      0.918719,
      0.876541,
      0.878061,
      0.879164,
      0.876046,
      0.876552,
      0.879029,
      0.877338,
      0.878378,
      0.876737,
      0.877947,
      0.88585,
      0.876056,
      0.876498,
      0.880115,
      0.875638,
      0.875367,
      0.87495,
      0.87784,
      0.876742,
      0.875693,
      0.875301,
      0.943535,
      0.877472,
      0.878133,
      0.876356,
      0.877048,
      0.877553,
      0.876121,
      0.931408,
      0.876462,
      0.877186,
      0.875439,
      0.876389,
      0.876517,
      0.876062
    ],
    "outlier_sigma": 2.0,
    "prefill_dropped": 2,
    "prefill_kept": 48,
    "prefill_ms_per_token": 0.872531,
    "prefill_ms_per_token_raw": [
      0.879507,
      0.880979,
      0.874862,
      0.87408,
      1.060963,
      1.110332,
      0.874962,
      0.873321,
      0.8777,
      0.880108,
      0.879319,
      0.872188,
      0.878281,
      0.881302,
      0.872639,
      0.877014,
      0.875001,
      0.873699,
      0.872563,
      0.875044,
      0.874941,
      0.871314,
      0.871089,
      0.871174,
      0.872828,
      0.87134,
      0.871224,
      0.871635,
      0.871865,
      0.917067,
      0.870069,
      0.880919,
      0.870106,
      0.871344,
      0.869824,
      0.870497,
      0.870843,
      0.872499,
      0.873307,
      0.871865,
      0.872109,
      0.871607,
      0.871716,
      0.871585,
      0.871539,
      0.872169,
      0.871234,
      0.872627,
      0.870776,
      0.873378
    ],
    "trials": 50,
    "units": "ms_per_token",
    "warmups": 10
  },
  "latency_per_token": 0.877405,
  "params": 1201224,
  "pinning": {
    "applied": true,
    "cores": [
      0
    ],
    "reason": null,
    "requested_cores": 1,
    "smt_siblings_excluded": true,
    "source": "thread_siblings_list"
  },
  "prefill_latency_per_token": 0.872531,
  "prefill_throughput_tokens_per_sec": 1146.0910844428452,
  "process_cpu_seconds": 7.049813,
  "resident_bytes": 39239680,
  "schema": "wubu.efficiency_pareto.record/1",
  "throughput_tokens_per_sec": 1139.724528581442,
  "timestamp_utc": "2026-12-30T05:36:32Z",
  "tokens_measured": 6400,
  "val": {
    "bytes": 197594,
    "path": "/workspace/wubu-live/data/wubu_val.txt",
    "sha256": "a455efb1f118583c75fe37cdb4cb0c308c973f0758e80b685f649dd775e26ddf"
  },
  "val_bpc": 1.9082
}
```

## Caveats

- **Energy is an estimate on this box.** No `/sys/class/powercap` RAPL domain
  exists here; `energy_source` is `"estimate"` and the number is
  `cpu_seconds_per_token * 15.0 W/core`. Do not present it as a measured wall
  power. On a machine with RAPL the harness switches to `energy_source = "rapl"`.
- **Governor was not readable** (no `/sys/devices/system/cpu/cpu0/cpufreq`);
  `governor.readable = false`, `governor.applied = false`. Pinning is applied and
  verified to physical core 0, with SMT siblings excluded (this CPU has 4
  physical cores and `thread_siblings_list = 0`).
- **Noise during measurement.** The box had other load (load average ~1.9 at
  measurement time); the 2-sigma outlier filter and 50-trial median are used for
  this reason, and the raw per-trial arrays are retained in the record.
- **Hardware-specific.** Measured on an Intel Xeon (4 vCPU) at commit
  `deec9671f8d46d534cf5854019ea563a31769f66` with `-O3 -march=native` `wubu_fast`
  (`sha256 8d46a74b89d0809c…`). Latency/energy are only
  comparable on the same machine and flags.
- **Val BPC is local.** `val_bpc = 1.9082` is the byte-level BPC on
  `/workspace/wubu-live/data/wubu_val.txt` (`sha256
  a455efb1f118583c…`), not a public benchmark. The live checkpoint
  is not part of this tree; its SHA-256 is
  `c1f0461ff21d090094bbe9e58c065e9cf8dde7b4e86f737cd3d73400e12b636d`.
- **Silicon noise.** Per-trial samples are 2-sigma filtered and medianed; the
  record keeps the raw arrays so the filter can be audited. Small arms should be
  compared only at matched budget (the compare mode enforces seed, tokens and
  params budget).
- **Scope.** This harness adds measurement only; it does not change any gate.
  D10/D11/D12 remain **CONFIRMED_WEAKNESS**.

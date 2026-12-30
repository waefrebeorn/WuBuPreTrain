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
   - prefill: one `wubu_seq_logits` forward over the first `prefill_tokens` bytes
     of the validation file (`prefill_ms_per_token = ms / prefill_tokens`);
   - decode: `decode_tokens` successive single-token `wubu_step_token` steps
     after state warm-up (`decode_ms_per_token = ms / decode_tokens`).

   Each trial yields one per-token sample. The harness drops samples more than
   `--outlier-sigma` (default 2.0) sample standard deviations from the trial
   mean and reports the median of the survivors, plus `*_kept` / `*_dropped`.
   `latency_per_token` is the decode median in milliseconds;
   `throughput_tokens_per_sec = 1000 / latency_per_token`.
4. **CPU seconds.** `wubu_fast` reports `CLOCK_PROCESS_CPUTIME_ID` across the
   measured trials; `cpu_seconds_per_token = cpu_seconds / (trials * (prefill +
   decode tokens))`.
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

### Pareto compare

```bash
python3 scripts/wubu_efficiency_pareto.py compare record_a.json record_b.json
```

- Refuses (exit 2) unless all records share the same budget tuple
  `(seed, tokens, params_budget, prefill_tokens, decode_tokens, warmups, trials)`.
- Pareto dimensions (all lower-is-better): `val_bpc`, `energy_per_token`,
  `latency_per_token`, `resident_bytes`.
- A record is `WIN` only if it Pareto-dominates at least one other record at
  matched budget (no worse on all four dims, strictly better on at least one).
- A record that only improves accuracy is `NOT A WIN (accuracy-only)`; one that
  only improves efficiency is `NOT A WIN (efficiency-only)`; a mixed tradeoff
  with no dominance is `NOT A WIN (mixed tradeoff …)`.

## Measured record — `wubu.best.wubu` (live checkpoint, read-only copy)

- Command:

```bash
python3 scripts/wubu_efficiency_pareto.py measure \
  --checkpoint /workspace/wubu-live/checkpoints/wubu.best.wubu \
  --bin ./wubu_fast --val /workspace/wubu-live/data/wubu_val.txt \
  --seed 42 --tokens 64 --prefill-tokens 64 --warmups 10 --trials 50 \
  --out /tmp/wubu_efficiency_record_clean.json
```

- Headline numbers (from the JSON below):
  - params: `1,201,224`, checkpoint: `16,796,610` bytes,
    disk footprint: `23,252,258` bytes
  - val BPC: `1.9082` (local 197,594-byte validation text)
  - peak resident RSS: `39,333,888` bytes
  - prefill latency: `0.194710` ms/token
    (`5135.8` tok/s)
  - decode latency: `0.884132` ms/token
    (`1131.1` tok/s)
  - CPU: `6.329423` s over `6,400` tokens
    -> `0.000988972` s/token
  - energy/token: `0.014834585` J (`energy_source = "estimate"`,
    15.0 W/core assumed)
  - pinning: applied `True` on cores `[0]`
    (SMT siblings excluded: `True`)
  - governor: readable `False`, value `None`,
    applied `False`
  - git: `234d449a6718c11a4c1a83180f70b6d61a672134` (dirty `False`)

```json
{
  "binary": {
    "bytes": 6455648,
    "path": "/workspace/WuBuPreTrain-grokbot_efficiency_pareto/wubu_fast",
    "sha256": "6cbdb5fbcfba718e75fc00ff54b1b43e9a4ab9ba352f984e7ee2b653ebcc0438"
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
  "cpu_seconds": 6.329422953,
  "cpu_seconds_per_token": 0.00098897233640625,
  "disk_footprint_bytes": 23252258,
  "energy_joules": 94.941344295,
  "energy_per_token": 0.01483458504609375,
  "energy_rapl_files": null,
  "energy_source": "estimate",
  "energy_watts_per_core": 15.0,
  "git": {
    "commit": "234d449a6718c11a4c1a83180f70b6d61a672134",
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
    "decode_dropped": 4,
    "decode_kept": 46,
    "decode_ms_per_token": 0.8841319999999999,
    "decode_ms_per_token_raw": [
      0.879419,
      0.890939,
      0.884494,
      0.963312,
      0.913343,
      0.912197,
      0.894858,
      0.891137,
      0.894148,
      0.901358,
      0.886418,
      0.897293,
      0.885311,
      0.891076,
      0.95496,
      0.881744,
      0.904211,
      0.972977,
      0.875075,
      0.875392,
      0.891678,
      0.911218,
      0.88007,
      0.929898,
      0.880096,
      0.892599,
      0.883283,
      0.877105,
      0.884597,
      0.88377,
      0.87498,
      0.870857,
      0.883411,
      0.880416,
      0.885482,
      0.882552,
      0.948946,
      0.887313,
      0.883434,
      0.94148,
      0.86962,
      0.891942,
      0.882096,
      0.908198,
      0.870554,
      0.869035,
      0.86962,
      0.869199,
      0.868164,
      0.869099
    ],
    "outlier_sigma": 2.0,
    "prefill_dropped": 1,
    "prefill_kept": 49,
    "prefill_ms_per_token": 0.19471,
    "prefill_ms_per_token_raw": [
      0.194796,
      0.194644,
      0.193599,
      0.211339,
      0.221066,
      0.194803,
      0.194716,
      0.199182,
      0.205482,
      0.195176,
      0.193176,
      0.193222,
      0.196494,
      0.195552,
      0.207135,
      0.194869,
      0.198428,
      0.202764,
      0.192463,
      0.192764,
      0.203923,
      0.196337,
      0.193237,
      0.193909,
      0.193278,
      0.214433,
      0.196961,
      0.200949,
      0.206041,
      0.193229,
      0.193772,
      0.193969,
      0.193582,
      0.206965,
      0.195443,
      0.193541,
      0.193802,
      0.204594,
      0.193904,
      0.193437,
      0.192825,
      0.197053,
      0.192801,
      0.19471,
      0.192664,
      0.193616,
      0.192689,
      0.193802,
      0.194066,
      0.271134
    ],
    "trials": 50,
    "units": "ms_per_token",
    "warmups": 10
  },
  "latency_per_token": 0.8841319999999999,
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
  "prefill_latency_per_token": 0.19471,
  "prefill_throughput_tokens_per_sec": 5135.843048636434,
  "process_cpu_seconds": 7.740998,
  "resident_bytes": 39333888,
  "schema": "wubu.efficiency_pareto.record/1",
  "throughput_tokens_per_sec": 1131.052829215547,
  "timestamp_utc": "2026-12-30T05:30:02Z",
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
- **Hardware-specific.** Measured on an Intel Xeon (4 vCPU) at commit
  `234d449a6718c11a4c1a83180f70b6d61a672134` with `-O3 -march=native` `wubu_fast`
  (`sha256 6cbdb5fbcfba718e…`). Latency/energy are only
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

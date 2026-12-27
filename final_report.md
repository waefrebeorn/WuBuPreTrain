# Merge Lane `merge/phase7-l2` — Final Report

## Commits on `merge/phase7-l2` (not pushed; `main` untouched)

| Commit | Message |
|---|---|
| `4e49c92` | Merge Gate AG paged KV recall (phase7_l2) |
| `7c0e3bf` | Merge Gate AH fastpath kernel fusion (phase7_l3) |
| `bf96c54` | Merge Gate AI wubuos tool-use RL environment (phase7_l4) |
| `0231fdf` | Update README gate counts and honest caveats for Gates AG/AH/AI |
| `HEAD` | Add final_report.md |

`main` (`5691e68`) is an ancestor of the branch head (clean fast-forward from main).
The merge was resumed from the in-progress merge of `c5d856c` (Gate AH) and then
merged `main` (`5691e68`, Gate AI) on top; all four conflict files were resolved
by strict union.

## Conflict resolution (strict union)

- `Makefile` — kept `kv_recall` + `fastpath` + `wubu_os_tool_rl` test suites,
  and `eval-kv-recall` / `eval-fastpath` / `eval-wubuos-tool-rl` targets.
- `scripts/wubu_regression_eval.sh` — kept all `gate_ag_*`, `gate_ah_*`,
  `gate_ai_*` config keys, `gate_AG` / `gate_AH` / `gate_AI` functions, and
  merged `GATE_DEPS` / `GATE_ORDER` / `SCHEDULE_ORDER` (38 gates, no collisions).
- `scripts/check_all_headers.sh` — union gate manifest `AG`, `AH`, `AI`
  (38 regression gates total).
- `README.md` — union subsystem bullets, docs table, caveats; gate counts
  updated to 38; Gate AG / AH / AI headline numbers completed with measured values.

## Gate verification (this worktree)

| Gate | Result |
|---|---|
| `make clean && make -j4 all && make -j4 fast` | PASS — 0 warnings (`-Werror`) |
| `make -j4 test` | PASS — 1450 passed, 0 failed; all suites incl. `test_kv_recall`, `test_fastpath`, `test_wubu_os_tool_rl` |
| `make -j4 san` (ASan+UBSan+LSan) | PASS — 1450 passed, 0 failed, 0 leaks, 0 UB |
| `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` | PASS — **38 passed, 0 failed** (elapsed 735.0s; digest `03b93b6c2b2e24d51c2a9580b14c00717c52b170488aed0f5930d2b5084170a3`) |
| `scripts/check_all_headers.sh --json` | PASS — `ok: true`, 42/42 headers, 0 failures |

### Measured Gate AG / AH / AI numbers

- **Gate AG**: `evicted_paged_recall = 1.000`, `resident_recall = 1.000`,
  `depth_gap_pp = 0.00`, `disk_reads = 19`, `page_read_bytes = 360448`,
  `kv_bytes_ratio = 0.34375`, `heldout_bpc_resident = 1.1150`,
  `heldout_bpc_paged = 1.0508`, `heldout_bpc_delta = -0.0642`,
  `max_bn2 = 0.0311`, `nan_inf = 0`, haystack gzip `0.580`, unique 5-gram `1.000`.
- **Gate AH** (AVX-512F+FMA box, CPU-only): RMSNorm `10.9x`, online softmax `8.5x`,
  parity `1.41e-7` over 14 shapes, 0 scalar exp/log on the hot path,
  full-model `162,821 tok/s` vs `102,409 tok/s` scalar (`1.59x`),
  BPC delta `3.3e-9`, 4-worker scaling `3.99x` (per-core drop `0.19%`).
- **Gate AI**: held-out success `98.0%` vs `5.0%` control (`+93.0 pp`) over
  40 held-out tasks / 300 GRPO steps, AUC `1.000`, Brier `0.003`,
  `unsafe_accepted = 0` (24/24 rejected), `malformed = 0`,
  `journal_mismatches = 0`, `determinism_diffs = 0`, `max_bn2 = 0.002`,
  2,880 episodes.

## Caveats (honest, unchanged)

- Gate AG: deterministic synthetic high-entropy haystack fixtures, CPU-only,
  not a trained long-context checkpoint; `wubu_kv_recall` is not wired into
  `wubu_main.c` (KV paging disabled preserves the prior inference path);
  not yet red-team audited.
- Gate AH: speedups are CPU-only and hardware-specific (AVX-512F+FMA here);
  wired behind `WuBuConfig.fastpath` (default `0`) with no CLI switch; not yet
  red-team audited.
- Gate AI: internal planner policy on seeded synthetic tool tasks (held-out
  changes the task seed domain), not a live `wubu_fast` checkpoint; not wired
  into `wubu_main.c`/`wubuos`; not yet red-team audited.
- Binaries committed: none (untracked test binaries removed). Not pushed to GitHub;
  `/workspace/WuBuPreTrain` main untouched.

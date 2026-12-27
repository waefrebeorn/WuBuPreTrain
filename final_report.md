# Merge Lane `merge/phase7-l2` — Final Report

## Result

`merge/phase7-l2` is fast-forwardable onto local `main` (`e194283`, Gate AF):
`git merge-base --is-ancestor main HEAD` succeeds.

- Head SHA: `26dcc4598f9489f33e956dcea5326e9a114509a4`
- Branch commits added in this pass:
  - `6035165` — Merge main (Gate AM) into merge/phase7-l2
  - `26dcc45` — Merge main (Gate AF) into merge/phase7-l2

`main` was at `e5fe3c7` (Gate AM) when the task started, then advanced to
`e194283` (Gate AF) while gates were running. Both `main` tips were merged in
strict union so no gate, file, or test from either side was dropped.

## Conflict resolution (strict union)

- `Makefile` — kept `kv_recall` and `nemo_opt` test suites plus both sets of eval targets.
- `scripts/wubu_regression_eval.sh` — kept `gate_AF`, `gate_AG`, `gate_AH`, `gate_AI`,
  `gate_AM` functions and unioned `GATE_DEPS` / `GATE_ORDER` / `SCHEDULE_ORDER` (40 gates).
- `scripts/check_all_headers.sh` — union gate manifest `AF`, `AG`, `AH`, `AI`, `AM`.
- `README.md` — union subsystem bullets, docs table, caveats; gate counts updated to 40.
- `src/wubu_main.c` — clean auto-merge (Gate AM `--nemo-opt` wiring preserved; no Gate AG wiring existed to conflict).

## Gate verification (this worktree, head `26dcc45`)

| Gate | Result |
|---|---|
| `make clean && make -j4 all && make -j4 fast` | PASS — 0 warnings (`-Werror`) |
| `make -j4 test` | PASS — 37/37 suites (`gate_report_test.json`), 1450 assertions passed, 0 failed |
| `make -j4 san` (ASan+UBSan+LSan) | PASS — 37/37 suites (`gate_report_san.json`), 1450 assertions passed, 0 findings |
| `scripts/check_all_headers.sh --json` | PASS — `ok: true`, 43/43 headers, 0 failures |
| `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` | PASS — **40 passed, 0 failed** (elapsed 822.1s, digest `8475b65f1daac5e4a91aeb46459c24fa342d5339b002ef3190cb9605aed2d228`) |

## Caveats

- One earlier regression attempt failed Gate F1 on `wubu_qwen_eval.py --self-test`
  (rc=256) because another agent's regression run in `/workspace/WuBuPreTrain`
  collided on fixed `/tmp` paths. After that run exited, the rerun passed
  `test_standards_gate` 38/38 and the full harness 40/40.
- `main` advanced mid-task; after the final `26dcc45` merge, `main` remains an
  ancestor of HEAD. If `main` advances again, another union merge is required.
- Gates remain honest but limited: Gate AM (`wubu_nemo_opt.c`) is wired via
  `--nemo-opt` with tiny-model BPC evidence and AdamW still beats Riemannian Muon
  at 24 steps; Gate AG (`wubu_kv_recall.c`) uses synthetic fixtures and is not wired
  into `wubu_main.c`; Gate AI (`wubu_os_tool_rl.c`) uses seeded synthetic tasks;
  Gate AF (`scripts/wubu_skill_curriculum.py`) is a standalone Python harness.
- Nothing was pushed; `/workspace/WuBuPreTrain` (`main`) was not touched.

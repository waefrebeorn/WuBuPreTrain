# Merge Gate AL anti-LARP (`3858e2d`) without dropping the in-flight merge train

Work in `/workspace/WuBuPreTrain-phase10-merge-gate-al` on branch `merge/phase10-gate-al`.

Finished feature commit, not yet on `main`:
- `3858e2d` on `feat/anti-larp-gate-al` (worktree `/workspace/WuBuPreTrain-anti-larp-al`)
- Gate AL: held-out hyper-RL, GPU main-loop step, KV bytes/token + recall, tuned baselines, lossless parity, Euclidean/Poincare ablation, D10/D11/D12 honesty lock, external harness adapter.
- Worker report claimed `make test` 40/40, `make san` 40/40, regression 44 passed / 0 failed. Treat that as a claim. Re-run the gates yourself.
- `3858e2d` does not update `README.md`. The merge commit MUST update `README.md` and the relevant docs.

Base selection:
1. If `main` already contains the merge-train result from `merge/train-p8-p3` (Gates AN, AP, AO, and Phase 3 L6), branch from that `main` and `git merge --no-ff 3858e2d`.
2. If `merge/train-p8-p3` has a finished verified commit but is not yet on `main`, branch from `merge/train-p8-p3` and merge `3858e2d` there, so Gate AL is unioned with AN/AP/AO/Phase 3 L6 instead of racing it.
3. If the merge train is still unverified or still running, branch from current `main` and merge `3858e2d` (this merge is clean against `ca71960`). Do not modify `/workspace/WuBuPreTrain` main and do not modify the merge-train worktree.

Known conflicts if Gate AL is merged with `merge/train-p8-p3`:
- `docs/DEVILS_ADVOCACY_REPORT.md`
- `research/devils_advocacy_docket.json`
- `scripts/check_all_headers.sh`
- `scripts/wubu_regression_eval.sh`
Resolve every conflict as a strict UNION. Keep every existing gate. Keep D10/D11/D12 explicitly `CONFIRMED_WEAKNESS`.

Verification, through `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh`:
- `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
- `./scripts/check_all_headers.sh --json`
- `make -j4 test`
- `make -j4 san`
- `env STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh`
- Confirm Gate AL is actually executed by the regression script, not merely present as a file.

Restore ephemeral docket diffs if regression dirties them. Remove untracked test binaries before the final commit. Check `git diff main...HEAD` for secrets. Commit on `merge/phase10-gate-al`. Do NOT push. Do NOT touch `main`.

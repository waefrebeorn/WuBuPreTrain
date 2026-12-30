# Phase 21 Lane 25b — BLT Compute-Matched Quality Gate Verification & Fail-Closed Mode

Base commit: `30e5a70` (`feat/phase21-l19-blt-compute-matched`). Work only in this worktree. Do NOT push, do NOT touch `main`, do NOT run the full `wubu_regression_eval.sh` (only run fast targeted build/tests).

## Goal
1. Independently run the matched-budget BLT evaluation (`make -j4 fast` then the deterministic matched-budget BLT comparison in `scripts/wubu_blt_eval.py` / `scripts/wubu_blt_gate.py`) and record the exact measured raw vs entropy wall-clock bps and held-out BPC numbers on this host.
2. Tighten the BLT quality gate so matched-budget `CONFIRMED_WEAKNESS` cannot silently pass under strict quality enforcement:
   - Add an explicit `--strict-quality` flag (and wire its self-test) so a matched-budget `CONFIRMED_WEAKNESS` (or BPC regression exceeding `max_bpc_regression`) exits non-zero.
   - Keep default behavior compatible with Gate R if Gate R expects wall-clock + companion verdict, OR document exact exit-code contract clearly and test both default and `--strict-quality` modes with planted regressions (negative BPC gain, unmatched budget, NaN/Inf).
   - Ensure `WUBU_BLT_MAX_BPC_REGRESSION` rejects NaN/Inf/negative values fail-closed.
3. Add/extend fast deterministic tests (`--self-test` / `tests/test_blt_*.py` or C test if applicable), update `README.md` and the BLT doc with exact measured numbers and honest verdict (never claim a win that did not measure positive).
4. Commit cleanly on `feat/phase21-l25b-blt-matched-failclosed` with a clean working tree (`git status --short` empty).

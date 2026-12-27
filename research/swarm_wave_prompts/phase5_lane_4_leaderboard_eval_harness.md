# Phase 5 Lane 4: Qwen3-0.6B / E4B Unified Live Leaderboard Eval & Hot-Resume Readiness
Owned files (disjoint): `scripts/wubu_leaderboard_eval.py` (new), `tests/test_leaderboard_eval.py` (new), `research/leaderboard_targets.json` (new), `Makefile` (append-only phony target `eval-leaderboard`).
Goal:
1. Build `scripts/wubu_leaderboard_eval.py` to evaluate any live `wubu_fast` `.wubu` checkpoint (including warm-start / hot-resume from `checkpoints/wubu.wubu`) across unified 2026 intelligence standards modeled on Qwen3-0.6B and Gemma-4-E4B:
   - Held-out BPC & perplexity on deterministic Parquet/byte slices
   - Procedural arithmetic (GSM-style seeded, anti-memorization)
   - Code completion / syntax-verified C11 & Python micro-bench
   - Multiple-choice reasoning (MMLU-Pro / ARC style log-likelihood scoring)
   - Long-context resident + evicted NIAH probe & peak RSS measurement
   - Live D10/D11/D12 sniff test pass-through
2. Record structured benchmark targets for Qwen2.5-0.5B, Qwen3-0.6B, and Gemma-4-E4B in `research/leaderboard_targets.json` (citing real published sources via `keenable`, never fabricated numbers; mark any unavailable metric as `null` rather than guessing).
3. Verify hot-resume compatibility with `checkpoints/wubu.wubu` (if present on disk, non-destructive read-only eval copy) and fresh Gate O checkpoint, emitting a machine-readable JSON scorecard + markdown summary.
4. Add `tests/test_leaderboard_eval.py` with end-to-end live `wubu_fast` checkpoint evaluation + planted-corrupt-checkpoint negative test.
Strict numeric failing gates (fail loudly, never warn):
- `tests/test_leaderboard_eval.py` must pass 100% against a real `wubu_fast` checkpoint (zero mocked scores).
- Scorecard JSON must validate schema: finite BPC, non-empty per-suite scores, explicit `live_model_scored: true`, and zero fabricated reference numbers.
Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch (keep untracked test binaries out of git).

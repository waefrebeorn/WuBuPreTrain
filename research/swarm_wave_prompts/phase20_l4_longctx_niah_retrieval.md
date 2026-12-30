# Phase 20 Lane 4: Long-Context Hyperbolic RoPE/YaRN & Paged-KV NIAH Retrieval Fix

You are working in an isolated git worktree on branch `feat/phase20-l4-longctx-niah-retrieval` based on `main` (`76f736d`).

## Goal
Live long-context NIAH (`scripts/wubu_longctx_1m_live.py`) currently gets 2/4 = 50% (`p = 0.2617`, `CONFIRMED_WEAKNESS`). Diagnose the C11 paged-KV / attention / positional-encoding retrieval path and implement real C11 improvements toward 1M-context needle retrieval:
1. Audit `scripts/wubu_longctx_1m_live.py`, `src/wubu_kv_recall.c` / `include/wubu_kv_recall.h`, and paged-KV / hyperbolic positional encoding in `wubu_model.c` to find every lossy eviction, precision, or attention-scaling bug hurting needle recall.
2. Implement real C11 hyperbolic YaRN / NTK-aware positional scaling + salience-preserving paged-KV retention (protecting rare/high-surprise needle tokens from premature eviction while keeping KV bytes/token bounded and measured).
3. Add strict C11 unit + sanitizer tests (`test_kv_recall` / new focused test) covering multi-depth needle placement (10%, 50%, 90% context), distractor needles, and exact KV bytes/token accounting.

## Rules
- Never touch `main`, never push, never run full `scripts/wubu_regression_eval.sh`.
- Timeless C11 naming only. Use real failing assertions (`check`/`assert`).
- Never fake NIAH by hardcoding needle strings or bypassing model forward/KV cache. Keep live checkpoint NIAH caveat strictly honest in `README.md`.
- Run targeted checks only: `make -j4 wubu_fast`, `./scripts/check_all_headers.sh`, `test_kv_recall` (+ `_san`), your new/updated tests, and `scripts/wubu_longctx_1m_live.py` self-test/eval.
- Update `README.md` and `docs/LONGCTX_NIAH_RETRIEVAL.md` with exact measured metrics.
- Remove untracked binaries before committing. Commit cleanly to this branch only.

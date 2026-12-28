# Phase 11 Lane 3: Live 1M-Context Paged-KV + 512K Output & Real-Checkpoint D10/D11/D12 Verification

Goal: Wire live 1M-context paged-KV (`Gate AG` + WuBuKVFS) and 512K long-output streaming generation into `wubu_fast` with real checkpoint evaluation on multi-needle NIAH / RULER and live D10/D11/D12 sniff tests (keeping them honestly marked `CONFIRMED_WEAKNESS` until a real trained `.wubu` checkpoint clears chance at `p < 0.05`).
Deliverables:
- Live long-context benchmark runner, KV bytes/token vs. recall curve generator, and `docs/LONGCTX_1M_LIVE.md`.
- FAST FEATURE VERIFICATION: `make -j4 all && make -j4 fast`, `./scripts/check_all_headers.sh --json`, targeted tests + ASan/UBSan.
- Commit cleanly on your feature branch. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output path.

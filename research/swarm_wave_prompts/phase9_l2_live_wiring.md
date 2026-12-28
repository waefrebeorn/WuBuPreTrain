# Phase 9 Lane 2: Wire High-Value Phase 7/8 Subsystems into Live `wubu_main.c` / `wubu_fast`

Work in `/workspace/WuBuPreTrain-phase9-l2-wiring` on branch `feat/phase9-l2-live-wiring` (off `ca71960`).
Goal: Turn library-only Phase 7/8 modules into real, tested, live `wubu_fast` CLI capabilities:
  1. Add `--fastpath` / `--no-fastpath` CLI switch in `src/wubu_main.c` wiring `WuBuConfig.fastpath` (Gate AH AVX-512F+FMA kernel fusion) with a live BPC/logit parity test against `--no-fastpath` on real text.
  2. Add `--kv-recall` CLI switch in `src/wubu_main.c` wiring `wubu_kv_recall` (Gate AG two-regime paged-KV recall) into live generation/eval with real KV bytes/token + needle recall reporting.
  3. Add `--wizard-distill` CLI switch in `src/wubu_main.c` wiring `wubu_wizard_distill` (Gate AJ) into live training/distillation so it runs on real checkpoints instead of only unit tests.
  4. Document every wired flag in `docs/LIVE_CLI_WIRING.md` and `README.md` with exact measured `wubu_fast` numbers and honest caveats.

FAST FEATURE VERIFICATION (do NOT burn 20 min running all 43 unrelated gates):
- Run `make -j4 all && make -j4 fast` (0 warnings under `-Werror`).
- Run `./scripts/check_all_headers.sh --json`.
- Run your new live CLI end-to-end tests + ASan/UBSan on the modified binaries/tests.
- Commit cleanly on `feat/phase9-l2-live-wiring`. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output file.

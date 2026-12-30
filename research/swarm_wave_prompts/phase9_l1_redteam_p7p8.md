# Phase 9 Lane 1: Independent Adversarial Red-Team Audit of Phase 7 + Phase 8 Gates (AF, AG, AH, AI, AJ, AM, AQ, AR)

Work in `/workspace/WuBuPreTrain-phase9-l1-redteam` on branch `audit/phase9-redteam-p7p8` (off `ca71960`).
Philosophy: "Loud is not music." Never trust self-reported worker numbers. Independently audit Gates AF, AG, AH, AI, AJ, AM, AQ, and AR for:
  1. Toy/tautological assertions, in-sample shortcuts, or hardcoded pass paths.
  2. Unwired modules vs. real `wubu_main.c` / `wubu_fast` / `wubuos` integration (exact call-graph audit).
  3. Real runtime/numeric claims reproduced from scratch on this CPU (no mocked shortcuts hiding bugs).
  4. Missing planted-failure rejections (NaN, out-of-ball `bn2 >= 1`, corrupt files, zero-gain degeneracies, secret leaks).

Deliverables:
- Write `docs/PHASE7_8_REDTEAM_AUDIT.md` with an honest Critic -> Defender -> Judge verdict table (`PASS`, `PARTIAL`, or `CONFIRMED_WEAKNESS`) and exact measured numbers for every audited gate.
- Add concrete fail-closed regression checks or tests for every confirmed gap you find (without breaking any existing gate).
- FAST FEATURE VERIFICATION (do NOT burn 20 min running unrelated gates): run `make -j4 all && make -j4 fast`, `./scripts/check_all_headers.sh --json`, and ONLY your new/modified tests & gates (with ASan/UBSan on modified C tests).
- Commit cleanly on `audit/phase9-redteam-p7p8`. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output file.

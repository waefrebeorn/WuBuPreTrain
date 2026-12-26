# Phase 2 Lane 1: Close Gate S Charges D32, D33, D34 (Mega-Catalog Schema, Row Counts, Live Probe)
Owned files (disjoint): `scripts/build_hf_mega_catalog.py`, `scripts/stream_parquet.py`, `scripts/devils_advocacy_board.py`, `docs/HF_PARQUET_MEGA_2000.md`.
Goal:
1. D32 (`CONFIRMED_WEAKNESS`): Record/derive the text column name per catalog entry in `research/hf_parquet_mega_2000.json` and add a deterministic runtime column-name fallback probe (`text`, `content`, `code`, `prompt`, `body`, etc.) in `scripts/stream_parquet.py` with unit tests.
2. D33 (`NEEDS_STRONGER_GATE`): Store parquet-footer row counts in the catalog schema and reject `< 10`-row S-tier toy/mirror entries.
3. D34 (`NEEDS_STRONGER_GATE`): Add an opt-in live streaming bytes/sec + 13-gram decontamination probe (cleanly skipped when HF is unreachable) and record schema/probe proof so `scripts/devils_advocacy_board.py` upgrades D32, D33, D34 to `REBUTTED_WITH_PROOF` with real evidence.
Exit criteria: `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch.

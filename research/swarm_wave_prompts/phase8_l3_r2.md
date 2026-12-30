# Phase 8 Lane 3: NeMo SLERM — Hyperbolic Curator, DataDesigner, PGM-SDG, Anonymizer & UserSim (Gate AO)

Owned files (disjoint): `include/wubu_nemo_data.h` (new), `src/wubu_nemo_data.c` (new), `tests/test_nemo_data.c` (new), `docs/NEMO_HYPERBOLIC_DATA.md` (new), `research/swarm_wave_prompts/phase8_lane_3_nemo_curator_sdg_privacy.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` (`test_nemo_data`, `test_nemo_data_san`, link `src/wubu_nemo_data.c` into `wubu` and `wubu_fast`); `scripts/wubu_regression_eval.sh` Gate `AO` and `CONFIG_SPEC` keys `gate_ao_*`; `scripts/check_all_headers.sh`.

Goal (SLERM NVIDIA-NeMo `Curator`, `DataDesigner`, `DataDesignerPlugins`, `SDG-PGMs`, `Safe-Synthesizer`, `Anonymizer`, `UserSim` into pure C11 non-Euclidean `~ WuBu ~`):
1. Build streaming C11 **Hyperbolic Semantic Dedup & Quality Curation** (Poincaré distance clustering, recall >= 0.98, FPR <= 0.02), **Pluggable DataDesigner + Hyperbolic PGM Synthetic Generator**, **Context-Aware PII Anonymizer** (emails, phones, keys, tokens, SSNs with 100% redaction on planted PII suite), **Differentially Private Safe-Synthesizer** (bounded Riemannian sensitivity), and **Population-Grounded UserSim** personas on `B_c^d`.
2. Wire streaming filter/anonymizer hook into `wubu_fast` stdin stream ingestion (`--nemo-curate`).
3. Include planted-failing fixtures (leaked PII, duplicate flood, collapsed synthetic diversity) that fail loudly. All knobs configurable; zero version numbers.

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, `scripts/check_all_headers.sh --json`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AO` green; commit cleanly on branch (do NOT push).


RESUME NOTE: previous attempt died on provider rate-limit ("stream disconnected"). Inspect existing uncommitted/committed work in /workspace/WuBuPreTrain-phase8-l3 (git status/diff), keep valid partial work, finish the task, merge current main (e194283) into this branch if needed (union-resolve shared hot files, never drop gates), update README.md and relevant docs/ for the new module, and pass all gates. Do NOT push. Write final report to /tmp/wubu_swarm/phase8_l3_r2/final_report.md.

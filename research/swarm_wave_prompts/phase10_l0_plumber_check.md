# Phase 10 Plumber Check: Full-System Wiring Audit + End-to-End Unified Pipeline Gate (NO PARTIAL WORK)

Goal: Zero slacking, zero orphan/library-only modules, zero side-probe toys. Every `src/*.c` module in `WuBuPreTrain` must be genuinely plumbed into `wubu_fast` (`src/wubu_main.c` / `src/wubu_model.c`) or `wubuos` (`src/wubu_os_main.c`) and proven to work TOGETHER in one unified end-to-end integration test.

Mandatory deliverables (ALL, NOT SOME):
1. **Permanent Fail-Closed Plumber Check (`scripts/wubu_plumber_check.py`)**:
   - Parses `Makefile` `SRCS` and `src/*.c`, builds the real `#include` + symbol call graph across production binaries (`wubu_fast`, `wubuos`), and FAILS NON-ZERO if any production `src/*.c` module is only referenced by `tests/` or dead code.
   - Verifies every CLI flag in `wubu_main.c` and `wubu_os_main.c` exercises a real production execution path (no stub/side-probe shortcuts).
2. **Plumb Every Unwired Module In**:
   - Inspect every module flagged as unwired on `main` (e.g., `wubu_kv_recall.c`, `wubu_nemo_speech.c`, `wubu_wizard_distill.c`, `wubu_os_tool_rl.c`, `wubu_hyper_rl.c`, and any others found by `wubu_plumber_check.py`) and wire them cleanly into `wubu_main.c`, `wubu_model.c`, or `wubu_os_main.c` with real CLI switches and real runtime execution.
3. **Unified End-to-End "Everything Together" Integration Test (`tests/test_plumber_e2e.c`)**:
   - Runs ONE continuous end-to-end pipeline exercising the full `~ WuBu ~` stack together: real text tokenization/patch → forward/backward with `--fastpath` → Riemannian optimizer step → bidirectional physics scale check → paged-KV recall → checkpoint save/reload (bit-exact provenance, `max_bn2 < 0.85`, zero NaN) → `wubuos` tool-use + voice/speech turn!
4. **Wire into `Makefile` (`eval-plumber`) + `docs/PLUMBER_CHECK.md` + `README.md`** with exact before/after wired module counts.

FAST FEATURE VERIFICATION:
- `make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `./scripts/check_all_headers.sh --json`, `python3 scripts/wubu_plumber_check.py` (0 unwired modules!), and `test_plumber_e2e` under both normal and ASan/UBSan builds.
- Commit cleanly on `feat/phase10-plumber-check`. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output path.

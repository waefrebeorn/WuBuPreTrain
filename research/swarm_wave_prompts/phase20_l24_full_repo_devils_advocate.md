# Phase 20 Lane 24: Whole-Repo Devil's Advocacy Audit of All Work So Far ("Be Better")

Work in `/workspace/WuBuPreTrain-phase20-l24` on branch `feat/phase20-l24-full-repo-devils-advocate`, based on `ba6c37d`.

## Mission
The owner explicitly ordered: **"devils advocate all work so far and be better"**.
Act as the most ruthless, honest, inference-engineering Devil's Advocate (Ayaan Gazali / Opus 5.5 skeptic standard). Do NOT flatter WuBu, do NOT pad with boilerplate, and do NOT invent findings — every finding must be backed by exact `file:line` citations, reproduced commands, or quantitative measurements.

## Required Audit Pillars (all 5)
1. **Claim-vs-Reality & Honesty Audit (`README.md`, `docs/`, `scripts/wubu_devils_advocate.py`, `scripts/wubu_sniff_tests.py`)**:
   - Inspect every bold performance, scaling, geometry, RL, NIAH, Dory, and benchmark claim on `ba6c37d` and compare against what is actually proven by live measurements.
   - Audit `scripts/wubu_sniff_tests.py` and `scripts/wubu_devils_advocate.py` themselves: where do our own honesty scanners fail open or miss tautological tests?
2. **Plumber / Wiring / Dead-Code Audit (`scripts/wubu_wiring_audit.py`, `Makefile`, `src/`)**:
   - Inspect `DEFAULT_GATE_ONLY_MODULES` and every `src/wubu_*.c` file. Quantify how many modules are genuinely wired into production CLI execution (`wubu`, `wubu_fast`, `wubuos`, `wubu_wizard_train`) vs. library-only / test-only / dead.
   - Identify any `wubu_os_*` or model module that is registered as gate-only or only lightly stubbed rather than actually enforcing behavior on the real runtime path.
3. **Tautological & Weak-Gate Test Audit (`tests/`, `scripts/`)**:
   - Scan `tests/` and `scripts/` for tests that skip silently (`skipTest` / early `return 0`), assert invariants true by construction, duplicate math instead of calling production functions, or use loose thresholds that hide regressions.
   - Cite exact `file:line` for every real weakness found.
4. **Core Intelligence & Performance Bottleneck Audit (Poincaré, BLT, MLA, MoE, RL, NIAH, Dory, GPU)**:
   - Measure and verify the actual live state of `wubu_fast` (checkpoint metrics if present, Poincaré vs Euclidean wall-clock overhead, BLT entropy-vs-raw BPC trade-off where entropy is faster in bytes/sec but worse in BPC, D10/D11/D12, NIAH 2/4 = 50% p=0.2617, GPU backend / AetherHub readiness).
   - Rank the **top 10 highest-leverage concrete engineering fixes** that actually move real BPC, throughput, long-context recall, and benchmark accuracy — calling out where the swarm has been over-investing in low-leverage sandbox wrappers instead of model quality and GPU pretraining.
5. **Cross-Lane Unmerged Audit (read-only inspection)**:
   - Read-only inspect `f09f694` (`feat/phase20-l23-shell-exec-confine`) for shell-parser confinement bypasses (e.g., quotes, `$IFS`, subshells, pipes, newlines, command substitution, implicit default policy when unattached) and note any concrete bypasses without modifying that worktree.

## Required Deliverables (committed on this branch)
1. **`docs/FULL_DEVILS_ADVOCACY_AUDIT.md`**: crisp, evidence-backed adversarial audit covering all 5 pillars with exact `file:line` citations, reproduced numbers, severity ratings (CRITICAL / HIGH / MEDIUM), and the prioritized Top-10 "Be Better" Engineering Plan.
2. **Strict Regressions & Direct Fixes**:
   - Fix any confirmed fail-open bug you find in `scripts/wubu_sniff_tests.py`, `scripts/wubu_wiring_audit.py`, or `scripts/wubu_devils_advocate.py` (without weakening any existing gate or breaking `make all`/`make fast`).
   - Add a strict regression test `tests/test_full_devils_advocate.py` (and wire a Makefile target `eval-full-devils-advocate` so it runs cleanly) that enforces the honesty/wiring/anti-tautology invariants you established.
3. **Update `README.md` and `docs/DEVILS_ADVOCACY_REPORT.md`** to link and summarize the audit honestly. Keep D10/D11/D12 and NIAH (2/4 = 50%, `p = 0.2617`) explicitly marked `CONFIRMED_WEAKNESS`.

## Verification (fast feature gates only — do NOT run full regression)
- `make -j4 all && make -j4 fast` (clean under `-Werror`)
- `./scripts/check_all_headers.sh`
- `python3 tests/test_full_devils_advocate.py -v` and `make eval-full-devils-advocate`
- `python3 scripts/wubu_wiring_audit.py` and `python3 scripts/wubu_sniff_tests.py` (if modified)
- Remove any untracked test binaries before committing.

## Rules
- Never touch `main`, never push, never touch other worktrees, never run full `scripts/wubu_regression_eval.sh` or full `make test` / `make san`.
- Use `/home/box/.cargo/bin/keenable search` only if an external reference is needed. Never fabricate citations or numbers.
- Commit cleanly on `feat/phase20-l24-full-repo-devils-advocate` with a clear commit message.

# Phase 10 Lane 4: Close All Confirmed Red-Team Weaknesses (Phase 6–8) into Permanent Fail-Closed Gates

Goal: Read `docs/PHASE7_8_REDTEAM_AUDIT.md`, `docs/DEVILS_ADVOCACY_REPORT.md`, and Gate AL findings, and fix EVERY `CONFIRMED_WEAKNESS` and `PARTIAL` code/test weakness (tautological checks, in-sample shortcuts, missing planted-failure rejections, unwired paths) with real C11/Python fixes and strict numeric assertions.
Deliverables:
- Real fixes (not loosened thresholds!) + updated `docs/PHASE7_8_REDTEAM_AUDIT.md` showing before/after reproduced numbers.
- FAST FEATURE VERIFICATION: `make -j4 all && make -j4 fast`, `./scripts/check_all_headers.sh --json`, and targeted test + ASan/UBSan suites for every touched module.
- Commit cleanly on your feature branch. Do NOT push; do NOT touch `main`; do NOT write directly to the `-o` output path.

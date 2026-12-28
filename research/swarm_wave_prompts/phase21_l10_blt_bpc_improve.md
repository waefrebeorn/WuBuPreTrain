# Phase 21 Lane 10: improve BLT held-out BPC without weakening Gate R

Work in /workspace/WuBuPreTrain-phase21-l10 on branch feat/phase21-l10-blt-bpc-improve, starting from feat/phase21-l8-blt-quality-gate at 438a7cd.

Do not build another sandbox wrapper. Do not touch the running merge train or other lane worktrees.

## Goal
Phase 21 Lane 8 added a quality companion to Gate R and recorded that entropy patching wins bytes/sec while losing held-out BPC. Its reruns included entropy BPC worse than raw by about +1.5782, +0.1666, +1.2583, and +0.1178. Treat those as claims and remeasure.

Keep Gate R strict: median-of-3 alternating runs, entropy bytes/sec strictly greater than raw bytes/sec, no tolerance restored.

Then try to reduce the held-out BPC regression of entropy patching. Measure first, change one real mechanism, and report before/after raw BPC, entropy BPC, and bytes/sec. Do not claim the quality weakness is closed unless entropy BPC is no worse than raw BPC on your rerun. If it remains worse, keep BLT_QUALITY=CONFIRMED_WEAKNESS.

Do not make the quality companion pass by raising WUBU_BLT_MAX_BPC_REGRESSION or by skipping the check.

Use Keenable for live research if needed: /home/box/.cargo/bin/keenable search and keenable fetch. Do not fabricate sources.

## Rules
- Never touch main, never push, never run the full scripts/wubu_regression_eval.sh.
- Timeless C11 naming only. No hardcoded manifold constants or hyperparameters.
- Keep D10/D11/D12 and long-context NIAH as CONFIRMED_WEAKNESS unless you measure otherwise.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified tests plus the targeted gate.
- Update README.md and docs/WAVE10B_BYTE_PATCH.md with exact before/after numbers and honest caveats.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.

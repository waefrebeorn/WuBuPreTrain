# Phase 21 Lane 8: gate BLT on held-out quality, not throughput alone

Work in /workspace/WuBuPreTrain-phase21-l8 on branch feat/phase21-l8-blt-quality-gate, starting from current main ba6c37d.

Do not build another sandbox wrapper. Do not touch the running merge train merge/train-p20-p21 or any other lane worktree.

## Goal
The devil's advocacy audit (0a63690, docs/FULL_DEVILS_ADVOCACY_AUDIT.md) item 7: gate BLT on quality as well as speed. Keep the measured bytes/sec gain, but add a held-out BPC ceiling or report a cost-adjusted score so a BPC regression cannot be hidden behind throughput.

Known recorded comparison on main: Gate R is the strict entropy bytes/sec > raw bytes/sec check, median of three alternating timed runs. Recorded numbers were about raw_bpc=4.8523, entropy_bpc=5.6856, raw_bps=19023.7, entropy_bps=29369.6. Entropy patching can win throughput while losing BPC.

Measure first. Reproduce the current Gate R comparison if the command is available, and record raw vs entropy BPC and bytes/sec. Do not weaken Gate R: entropy bytes/sec must remain strictly greater than raw bytes/sec, with no tolerance restored.

Then add a strict quality companion check that fails or explicitly reports CONFIRMED_WEAKNESS when entropy BPC is worse than raw BPC by the measured margin. Do not claim a BPC win unless your rerun measures one. If you improve BLT BPC, report before/after held-out BPC and throughput.

Use Keenable for live research if needed: /home/box/.cargo/bin/keenable search and keenable fetch. Do not fabricate sources.

## Rules
- Never touch main, never push, never run the full scripts/wubu_regression_eval.sh.
- Timeless C11 naming only. No hardcoded manifold constants or hyperparameters.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS unless you measure otherwise.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified tests plus the targeted gate.
- Update README.md and relevant docs with exact before/after numbers and honest caveats.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.

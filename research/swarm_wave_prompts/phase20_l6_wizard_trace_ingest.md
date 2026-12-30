# Phase 20 Lane 6: Ingest Verified WuBuOS Wizard Traces into Wizard Training

You are working in an isolated git worktree on branch `feat/phase20-l6-wizard-trace-ingest` based on `main` (`76f736d`).

## Goal
Lily-pad from the verified WuBuOS resume/provenance export into wizard training. `src/wubu_os_resume.c` already exports canonical JSON Lines wizard-training traces (`schema: "wubu_wizard_trace"`), but wizard training does not consume them. Build the missing ingestion path so a verified trace can become training data, and a forged, torn, or schema-mismatched trace is rejected.

Research first with `/home/box/.cargo/bin/keenable search` on durable agent trajectory export and verified replay before training. Do not copy papers verbatim.

Implement in C11, preferably in new files (`include/wubu_wizard_trace_ingest.h`, `src/wubu_wizard_trace_ingest.c`) so this lane stays disjoint from the running privileged self-teacher lane:
1. Parse and verify a `wubu_wizard_trace` JSONL export, including hash-chain / digest checks already defined by resume provenance.
2. Convert accepted records into a deterministic training corpus or shard input that `wubu_wizard_train` or `wubu_fast --wizard-distill` can actually read.
3. Fail closed on tampered, truncated, cross-task, or wrong-schema traces.
4. Wire a CLI flag on the wizard trainer or `wubuos` so the path is live, not library-only.
5. Measure a short live ingest + train/eval and report exact accepted/rejected counts and held-out BPC. Do not claim a quality win unless the number shows it.

## Rules
- Never touch `main`, never push, never run full `scripts/wubu_regression_eval.sh`.
- Do not redo Phase 20 lanes already running or finished: Poincaré ablation, GPU/Dory readiness, D10/D11/D12 curriculum, long-context NIAH, or privileged self-teacher distillation.
- Do not depend on unmerged Phase 16 Lane 3 through Phase 19 branches.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- Add a strict unit + sanitizer test that fails if a tampered trace is accepted or if a valid trace is not ingested.
- Targeted checks only: build with `-Werror`, `./scripts/check_all_headers.sh`, and your new/modified unit + sanitizer tests plus the short live ingest command.
- Update `README.md` and a docs file for this path with exact measured numbers.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.

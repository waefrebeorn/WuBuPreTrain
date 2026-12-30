# Phase 13 Lane 4: fetched-content lifecycle for wubuos

Goal: Leap from the running effect-outbox and capability-delegation lanes to the next compounding wubuos subsystem: a fetched-content lifecycle. Fetched content gets an owner, a size limit, and an expiry, and is cleared after use. Untrusted formats are not treated as instructions. Lifecycle records can later become wizard-training traces. Do not reimplement the effect outbox, capability delegation, resume provenance, filesystem journal, or stepwise permissions.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on agent fetched-content lifecycle, ownership, expiry, and prompt-injection boundaries. Adjacent source already found: Agents as Operating Systems, https://arxiv.org/html/2610.33753v1 (fetched content has no owner, size limit, or expiry; notes written without review can load later as instructions). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase13-l4 on branch feat/phase13-l4-wubuos-fetched-content, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase13_l2_wubuos_effect_outbox (include/wubu_os_effect_outbox.h, src/wubu_os_effect_outbox.c)
- phase13_l3_wubuos_capability_delegation (include/wubu_os_cap_delegate.h, src/wubu_os_cap_delegate.c)
- finished unmerged commits 3c256af, 6e42573, 0e6e6e9, 4f2adc0, e047b85, 22d60b2, 42b15c7, b2ced31, a2d80cd, and 834220c; do not merge them

Prefer new files: include/wubu_os_fetched.h, src/wubu_os_fetched.c, tests/test_wubu_os_fetched.c, scripts/wubu_os_fetched_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Fetched-content store with owner, size limit, expiry, clear-after-use, and fail-closed rejection of oversized, expired, cross-owner, or instruction-like untrusted content.
- Contract tests for each rejection and for deterministic cleanup.
- docs/WUBUOS_FETCHED_CONTENT.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted fetched-content gate

Numeric bars: oversized_accept_count == 0; expired_accept_count == 0; cross_owner_accept_count == 0; instruction_injection_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase13-l4-wubuos-fetched-content. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

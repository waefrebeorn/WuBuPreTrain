# Phase 15 Lane 4: structured error channel for wubuos

Goal: Leap to the next compounding wubuos subsystem: an error channel that returns structured codes instead of natural-language text the caller can use to steer the next action. Untrusted error text is stored as data and is never treated as an instruction. Error-channel decisions are usable later as wizard-training traces. Do not reimplement the taint log, fetched-content lifecycle, trusted clock, or task stop.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on structured error channels for agent operating systems. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (an error channel of natural-language text lets whoever controls error text influence what agents do next). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase15-l4 on branch feat/phase15-l4-wubuos-error-channel, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase15_l2_wubuos_trusted_clock (include/wubu_os_trusted_clock.h, src/wubu_os_trusted_clock.c)
- phase15_l3_wubuos_task_stop (include/wubu_os_task_stop.h, src/wubu_os_task_stop.c)
- finished unmerged commits; do not merge them

Prefer new files: include/wubu_os_error_channel.h, src/wubu_os_error_channel.c, tests/test_wubu_os_error_channel.c, scripts/wubu_os_error_channel_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Structured error codes for tool and process failures. Natural-language error text is retained only as untrusted payload and cannot change the code or authorize a follow-up effect.
- Contract tests: known failure maps to a stable code; injected instruction text inside an error does not change the code; injected text does not authorize a follow-up effect; deterministic decision trace.
- docs/WUBUOS_ERROR_CHANNEL.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted error-channel gate

Numeric bars: error_text_instruction_accept_count == 0; error_text_effect_authorize_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase15-l4-wubuos-error-channel. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

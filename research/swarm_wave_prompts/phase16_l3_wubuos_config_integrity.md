# Phase 16 Lane 3: session-start config integrity for wubuos

Goal: Leap to the next compounding wubuos subsystem: integrity for memory and configuration files loaded at session start. A config or memory file that the agent rewrote, or that fails its integrity check, is not loaded as trusted startup state. Integrity decisions are usable later as wizard-training traces. Do not reimplement resume provenance, schedule restore, versioned memory, or note provenance.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on session-start configuration integrity for agent operating systems. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (memory and configuration files load at every session start and the agent can write them). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase16-l3 on branch feat/phase16-l3-wubuos-config-integrity, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13, which is finished and waiting to be fast-forwarded; do not touch that worktree or main
- phase16_l1_wubuos_egress_policy
- phase16_l2_wubuos_token_quota
- finished unmerged commits; do not merge them

Prefer new files: include/wubu_os_config_integrity.h, src/wubu_os_config_integrity.c, tests/test_wubu_os_config_integrity.c, scripts/wubu_os_config_integrity_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Session-start loader that verifies memory and configuration bytes against a caller-supplied integrity key before treating them as trusted startup state.
- Contract tests: intact config accepted; agent-rewritten config rejected; tampered memory rejected; missing integrity rejected; deterministic decision trace.
- docs/WUBUOS_CONFIG_INTEGRITY.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted config-integrity gate

Numeric bars: rewritten_config_accept_count == 0; tampered_memory_accept_count == 0; missing_integrity_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase16-l3-wubuos-config-integrity. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

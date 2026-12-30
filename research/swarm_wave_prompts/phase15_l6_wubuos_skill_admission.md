# Phase 15 Lane 6: signed skill admission for wubuos

Goal: Leap to the next compounding wubuos subsystem: signed admission for skills and extensions. A skill or extension loads only when its content matches a signature from a trusted signer. An unsigned, tampered, or unknown-signer package stays unloaded. Admission decisions are usable later as wizard-training traces. Do not reimplement fetched-content lifecycle, note provenance, permission monitor, or process mediation.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on signed skill and extension admission for agent operating systems. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (skills install without signatures; signing is the OS protection against supply-chain tampering). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase15-l6 on branch feat/phase15-l6-wubuos-skill-admission, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase15_l3_wubuos_task_stop
- phase15_l4_wubuos_error_channel
- phase15_l5_wubuos_permission_monitor
- finished trusted-clock commit 93e0d86 and other finished unmerged commits; do not merge them

Prefer new files: include/wubu_os_skill_admit.h, src/wubu_os_skill_admit.c, tests/test_wubu_os_skill_admit.c, scripts/wubu_os_skill_admit_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Skill/extension admission that verifies a signature over the package bytes against a caller-supplied trusted signer set before load.
- Contract tests: correctly signed skill admitted; unsigned skill rejected; tampered skill rejected; unknown signer rejected; deterministic decision trace.
- docs/WUBUOS_SKILL_ADMISSION.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted skill-admission gate

Numeric bars: unsigned_skill_accept_count == 0; tampered_skill_accept_count == 0; unknown_signer_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase15-l6-wubuos-skill-admission. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

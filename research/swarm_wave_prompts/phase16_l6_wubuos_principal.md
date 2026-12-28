# Phase 16 Lane 6: agent principal identity for wubuos

Goal: Leap to the next compounding wubuos subsystem: a principal of the agent's own. Effects are attributed to a caller-supplied principal, and an effect that claims a different principal, or has no principal, fails closed. Principal decisions are usable later as wizard-training traces. Do not reimplement capability delegation, permission monitor, sender authentication, or skill admission.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on agent principal identity. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (the agent has no principal of its own). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase16-l6 on branch feat/phase16-l6-wubuos-principal, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase16_l3_wubuos_config_integrity
- phase16_l4_wubuos_sender_auth
- phase16_l5_wubuos_effect_txn
- finished unmerged commits being merged by the train; do not merge them

Prefer new files: include/wubu_os_principal.h, src/wubu_os_principal.c, tests/test_wubu_os_principal.c, scripts/wubu_os_principal_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Principal binding for effects. Missing principal, mismatched principal, and forged principal fail closed.
- Contract tests: matching principal allowed; missing principal denied; mismatched principal denied; forged principal denied; deterministic decision trace.
- docs/WUBUOS_PRINCIPAL.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted principal gate

Numeric bars: missing_principal_accept_count == 0; mismatched_principal_accept_count == 0; forged_principal_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase16-l6-wubuos-principal. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

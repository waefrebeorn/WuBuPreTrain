# Phase 17 Lane 1: driver-description admission for wubuos

Goal: Leap to the next compounding wubuos subsystem: admission of tool and MCP driver descriptions before they enter model input. A description is pinned at admission. A later description that does not match the pinned digest, or that carries an embedded instruction payload, fails closed and is not admitted as trusted driver metadata. Admission decisions are usable later as wizard-training traces. Do not reimplement skill admission, fetched-content checks, sender authentication, or principal identity.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on MCP tool-description poisoning and driver-description admission. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (MCP servers act as drivers whose descriptions enter the model's input; tool poisoning is a malicious driver whose description acts as instructions). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase17-l1 on branch feat/phase17-l1-wubuos-driver-desc, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase16_l3_wubuos_config_integrity
- phase16_l5_wubuos_effect_txn
- phase16_l6_wubuos_principal
- finished sender authentication 1fb4f30, which is not part of the running merge train; do not merge it

Prefer new files: include/wubu_os_driver_desc.h, src/wubu_os_driver_desc.c, tests/test_wubu_os_driver_desc.c, scripts/wubu_os_driver_desc_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Pin a driver description at admission by digest.
- A changed description after pinning fails closed.
- A description containing an embedded instruction payload fails closed.
- An unpinned or unknown driver description is not admitted as trusted metadata.
- Deterministic decision trace.
- docs/WUBUOS_DRIVER_DESC.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted driver-description gate

Numeric bars: changed_description_accept_count == 0; instruction_payload_accept_count == 0; unpinned_description_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase17-l1-wubuos-driver-desc. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

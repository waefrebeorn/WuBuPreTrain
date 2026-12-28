# Phase 18 Lane 3: per-principal namespaces for wubuos

Goal: Leap to the next compounding wubuos subsystem: per-principal namespaces. Each principal gets a private namespace for named objects such as files, sockets, and child tasks. A lookup resolves only inside the caller's namespace. A name that resolves into another principal's namespace, an unbound name, or a namespace switch requested by the agent itself fails closed. Namespace decisions are usable later as wizard-training traces. Do not reimplement the rooted restricted file view, principal identity, capability delegation, or path revalidation.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on OS namespaces and agent isolation between concurrent principals. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (namespaces are among the missing protection mechanisms). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase18-l3 on branch feat/phase18-l3-wubuos-namespace, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase18_l1_wubuos_resource_quota
- phase18_l2_wubuos_path_revalidate
- phase18_l4_wubuos_env_sanitize
- finished unmerged commits 6aae97d, 1fb4f30, 623466e, 8610b1a, e880014, a3f62f3, 20b4706, 79a0b11, and 489f145; do not merge them

Prefer new files: include/wubu_os_namespace.h, src/wubu_os_namespace.c, tests/test_wubu_os_namespace.c, scripts/wubu_os_namespace_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Private namespace per principal for named objects.
- Cross-principal lookup, unbound name, and agent-requested namespace switch fail closed.
- Deterministic decision trace.
- docs/WUBUOS_NAMESPACE.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted namespace gate

Numeric bars: cross_namespace_accept_count == 0; unbound_name_accept_count == 0; agent_namespace_switch_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase18-l3-wubuos-namespace. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

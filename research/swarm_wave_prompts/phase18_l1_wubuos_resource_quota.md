# Phase 18 Lane 1: non-token resource quotas for wubuos

Goal: Leap to the next compounding wubuos subsystem: resource accounting quotas other than tokens. A task carries caller-supplied budgets for child-process count, wall-clock time, bytes written, and output bytes. A request that would exceed any of those budgets is refused before the resource is consumed, and exhaustion stays refused until an explicit reset. Quota decisions are usable later as wizard-training traces. Do not reimplement the per-task token quota, the scalar effect quota inside capability delegation, or the descriptor table.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on agent resource quotas and ulimit-style accounting. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (resource accounting is a subsystem whose mechanisms are missing, and tokens are a billed resource). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase18-l1 on branch feat/phase18-l1-wubuos-resource-quota, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase17_l4_wubuos_secret_isolation
- phase17_l5_wubuos_approval_bind
- phase18_l2_wubuos_path_revalidate
- finished unmerged commits 6aae97d, 1fb4f30, 623466e, 8610b1a, e880014, a3f62f3, and 20b4706; do not merge them

Prefer new files: include/wubu_os_resource_quota.h, src/wubu_os_resource_quota.c, tests/test_wubu_os_resource_quota.c, scripts/wubu_os_resource_quota_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Per-task budgets for child-process count, wall-clock time, bytes written, and output bytes.
- Refuse a charge that would exceed a budget before the resource is consumed, with no partial debit.
- Sticky exhaustion until an explicit reset.
- Deterministic decision trace.
- docs/WUBUOS_RESOURCE_QUOTA.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted resource-quota gate

Numeric bars: over_budget_accept_count == 0; partial_debit_on_refusal_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase18-l1-wubuos-resource-quota. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

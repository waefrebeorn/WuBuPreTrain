# Phase 16 Lane 2: token resource accounting for wubuos

Goal: Leap to the next compounding wubuos subsystem: resource accounting that limits tokens, including billed compute. A request that would exceed the caller-supplied token budget is denied before it runs. This is not the scalar effect quota in capability delegation, and it does not reimplement that module. Accounting decisions are usable later as wizard-training traces.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on token and resource quotas for agent operating systems. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (no resource, tokens included, is limited; tokens use compute and are billed, so exhausting them is a financial loss that no OS limit covers). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase16-l2 on branch feat/phase16-l2-wubuos-token-quota, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase15_l5_wubuos_permission_monitor
- phase15_l6_wubuos_skill_admission
- phase16_l1_wubuos_egress_policy
- capability delegation commit a7bcbb1; do not edit src/wubu_os_cap_delegate.c and do not merge that commit

Prefer new files: include/wubu_os_token_quota.h, src/wubu_os_token_quota.c, tests/test_wubu_os_token_quota.c, scripts/wubu_os_token_quota_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Per-task token accounting with a caller-supplied budget. A charge that would exceed the remaining budget is refused and does not debit past the limit. Exhaustion stays exhausted until the caller resets it.
- Contract tests: charge within budget accepted; charge that would exceed budget denied; repeated charges cannot pass the limit; deterministic decision trace.
- docs/WUBUOS_TOKEN_QUOTA.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted token-quota gate

Numeric bars: over_budget_accept_count == 0; limit_overshoot_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase16-l2-wubuos-token-quota. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

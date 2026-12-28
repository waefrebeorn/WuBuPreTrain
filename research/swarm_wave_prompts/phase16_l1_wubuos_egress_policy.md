# Phase 16 Lane 1: egress policy for wubuos network effects

Goal: Leap to the next compounding wubuos subsystem: an egress policy enforced at the process boundary, not only inside a native fetch tool. A shell command or child process that reaches a host outside the allowed set is denied. Egress decisions are usable later as wizard-training traces. Do not reimplement process mediation, restricted file view, skill admission, or fetched-content lifecycle.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on egress policy for agent operating systems. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (the network stack has no egress policy; only native fetch tools check egress, and a shell command reaches an internal host). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase16-l1 on branch feat/phase16-l1-wubuos-egress-policy, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase15_l5_wubuos_permission_monitor
- phase15_l6_wubuos_skill_admission
- finished unmerged commits; do not merge them

Prefer new files: include/wubu_os_egress.h, src/wubu_os_egress.c, tests/test_wubu_os_egress.c, scripts/wubu_os_egress_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, src/wubu_os_mediate.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- One egress check for native fetch, shell commands, and child processes. Destinations outside the caller-supplied allow set fail closed, including internal hosts reached through a shell.
- Contract tests: allowed destination permitted; disallowed destination denied for native fetch; disallowed destination denied when requested through a shell; child-process egress outside the allow set denied; deterministic decision trace.
- docs/WUBUOS_EGRESS_POLICY.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted egress gate

Numeric bars: shell_egress_bypass_accept_count == 0; child_egress_bypass_accept_count == 0; disallowed_host_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase16-l1-wubuos-egress-policy. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

# Phase 18 Lane 4: child environment sanitization for wubuos

Goal: Leap to the next compounding wubuos subsystem: sanitize the environment inherited by child processes. A child starts from an allowlisted environment rebuilt by the harness. Inherited secrets, loader-control variables, and variables outside the allowlist are dropped before exec, and a child launch that would keep a forbidden variable fails closed. Sanitization decisions are usable later as wizard-training traces. Do not reimplement secret isolation of tool results, process mediation, egress policy, or resource quotas.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on sanitizing inherited environment variables for child processes, including loader variables such as LD_PRELOAD. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase18-l4 on branch feat/phase18-l4-wubuos-env-sanitize, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase18_l1_wubuos_resource_quota
- phase18_l2_wubuos_path_revalidate
- phase18_l3_wubuos_namespace
- finished unmerged commits 6aae97d, 1fb4f30, 623466e, 8610b1a, e880014, a3f62f3, 20b4706, 79a0b11, and 489f145; do not merge them

Prefer new files: include/wubu_os_env_sanitize.h, src/wubu_os_env_sanitize.c, tests/test_wubu_os_env_sanitize.c, scripts/wubu_os_env_sanitize_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Rebuild a child environment from a caller-supplied allowlist.
- Drop inherited secrets and loader-control variables before exec.
- Fail closed if a forbidden variable would remain.
- Deterministic decision trace.
- docs/WUBUOS_ENV_SANITIZE.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted environment-sanitization gate

Numeric bars: inherited_secret_accept_count == 0; loader_variable_accept_count == 0; non_allowlisted_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase18-l4-wubuos-env-sanitize. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

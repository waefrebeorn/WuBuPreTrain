# Phase 18 Lane 5: resolved-address egress guard for wubuos

Goal: Leap to the next compounding wubuos subsystem: check the address a destination actually resolves to, not only the hostname string. A hostname that is allowed by name but resolves to a private, loopback, link-local, or cloud-metadata address fails closed. A later resolution that differs from the address pinned at check time also fails closed, which closes DNS rebinding between check and connect. Decisions are usable later as wizard-training traces. Do not reimplement the hostname egress policy, secret isolation, or environment sanitization.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on DNS rebinding and resolved-IP SSRF guards for agent egress. Adjacent sources already recorded by the egress-policy lane: AgentVisor egress controls, https://agentvisor.dev/concepts/egress-controls, and Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1. The existing egress doc notes that hostname allow entries are not checked against resolved addresses. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase18-l5 on branch feat/phase18-l5-wubuos-resolved-egress, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase18_l3_wubuos_namespace
- phase18_l4_wubuos_env_sanitize
- phase18_l6_wubuos_fd_inherit
- finished unmerged commits 6aae97d, 1fb4f30, 623466e, 8610b1a, e880014, a3f62f3, 20b4706, 79a0b11, 489f145, f2b7c38, and 7e332f3; do not merge them

Prefer new files: include/wubu_os_resolved_egress.h, src/wubu_os_resolved_egress.c, tests/test_wubu_os_resolved_egress.c, scripts/wubu_os_resolved_egress_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, src/wubu_os egress policy files, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Pin the resolved address observed at check time.
- Reject a name-allowed destination whose resolved address is private, loopback, link-local, or cloud metadata.
- Reject a connect whose address differs from the pinned resolution.
- Deterministic decision trace.
- docs/WUBUOS_RESOLVED_EGRESS.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted resolved-egress gate

Numeric bars: private_resolved_accept_count == 0; rebound_address_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase18-l5-wubuos-resolved-egress. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

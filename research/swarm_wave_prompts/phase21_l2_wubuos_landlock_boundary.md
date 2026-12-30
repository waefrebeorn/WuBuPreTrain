# Phase 21 Lane 2: wubuos Landlock filesystem path boundary

Work in /workspace/WuBuPreTrain-phase21-l2 on branch feat/phase21-l2-wubuos-landlock-boundary, starting from main ba6c37d.

## Goal
Give wubuos child processes a kernel-enforced filesystem path boundary. Build an unprivileged Landlock ruleset from a config-driven anchor: allow read (and optionally read-write) under the configured root(s), deny the rest of the filesystem, install it before exec, and let the kernel enforce it for every descendant (including an interpreter the userspace exec-allow list cannot see into). Fail closed and report Landlock availability honestly if the kernel does not support it.

Measure first: show on the current tree that a confined child can read a file outside the allowed root (for example /etc/passwd or a sibling directory), and record whether Landlock is available on this host.

Prefer new files: include/wubu_os_landlock.h, src/wubu_os_landlock.c, tests/test_wubu_os_landlock.c, scripts/wubu_os_landlock_gate.py, docs/WUBUOS_LANDLOCK.md. Do not reimplement the userspace anchored fd walk in wubu_os_exec_allow, the seccomp-BPF syscall surface (phase21_l1), umask, cwd confinement, or process-group signal confinement. This lane is the kernel filesystem path surface only. Do not edit src/wubu_os_main.c or src/wubu_main.c; document any live CLI hook as merge-train wiring.

Before designing, check the primary sources with /home/box/.cargo/bin/keenable search and keenable fetch:
- Landlock kernel documentation — https://docs.kernel.org/userspace-api/landlock.html
- Landlock project — https://landlock.io
- Sandlock — https://arxiv.org/html/2605.26298v1
Do not fabricate sources. Note honestly that Landlock does not restrict already-open descriptors or peer Unix sockets.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train or the running lanes phase20_l20, phase20_l21, phase20_l24.
- Do not edit any phase20 worktree.
- Timeless C11 naming only. No hardcoded manifold constants; the allow-list and access rights are config/CLI driven.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new unit + sanitizer tests plus your targeted gate. Never full regression.
- Update README.md and docs/WUBUOS_LANDLOCK.md with exact before/after measurements, the Landlock-availability result, and honest caveats (inherited domain, no network/namespace rules in this lane).
- Remove untracked test binaries before committing. Commit cleanly on this branch only.

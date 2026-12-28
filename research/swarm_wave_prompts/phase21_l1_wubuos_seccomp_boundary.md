# Phase 21 Lane 1: wubuos seccomp-BPF syscall boundary

Work in /workspace/WuBuPreTrain-phase21-l1 on branch feat/phase21-l1-wubuos-seccomp-boundary, starting from main ba6c37d.

## Goal
Give wubuos child processes a kernel-enforced syscall surface. Compile a config-driven default-deny seccomp-BPF filter and install it in a child before exec (PR_SET_NO_NEW_PRIVS plus SECCOMP_SET_MODE_FILTER), so a confined agent cannot reach ptrace, process_vm_readv/writev, bpf, mount/umount, namespace creation/setns, or io_uring, while a named baseline of file/process/IO syscalls stays allowed. This is the kernel boundary that Lane 23 documented as missing.

Measure first: show on the current tree that no seccomp filter is installed on a wubuos child, and that a child can issue ptrace/io_uring (or that its syscall surface is unrestricted). Record whether seccomp is available on this host and the exact kernel version.

Prefer new files: include/wubu_os_seccomp.h, src/wubu_os_seccomp.c, tests/test_wubu_os_seccomp.c, scripts/wubu_os_seccomp_gate.py, docs/WUBUOS_SECCOMP.md. Do not reimplement process-group signal confinement (running phase20_l21), the userspace exec allow list (phase20_l16/l19/l23), umask (phase20_l12), or cwd confinement; this lane is the syscall surface only. Do not edit src/wubu_os_main.c or src/wubu_main.c; document any live CLI hook as merge-train wiring.

Before designing, check the primary sources with /home/box/.cargo/bin/keenable search and keenable fetch:
- seccomp(2) — https://kernel.org/doc/man-pages/online/pages/man2/seccomp.2.html
- Seccomp BPF — https://kernel.org/doc/html/v5.0/userspace-api/seccomp_filter.html
- Sandlock (Landlock + seccomp-bpf + user notification) — https://arxiv.org/html/2605.26298v1
- Decide on a Copy, Act on Behalf (SBX) — https://arxiv.org/html/2612.20339
Do not fabricate sources. seccomp-bpf is not a complete sandbox; say so.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train or the running lanes phase20_l20, phase20_l21, phase20_l24.
- Do not edit any phase20 worktree.
- Timeless C11 naming only. No hardcoded manifold constants; the allow/deny policy is config/CLI driven.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new unit + sanitizer tests plus your targeted gate. Never full regression.
- Update README.md and docs/WUBUOS_SECCOMP.md with exact before/after measurements, the seccomp-availability result, and honest caveats (no user-notification supervisor in this lane; filter is inherited, not removable).
- Remove untracked test binaries before committing. Commit cleanly on this branch only.

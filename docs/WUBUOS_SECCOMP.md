# WuBuOS Seccomp-BPF Syscall Boundary

`include/wubu_os_seccomp.h` / `src/wubu_os_seccomp.c` add a kernel-enforced
syscall surface for `wubuos` child processes. A caller configures a default-deny
seccomp-BPF program, then installs it in the child after `fork()` and before
`execve()` (`prctl(PR_SET_NO_NEW_PRIVS, 1)` followed by
`seccomp(SECCOMP_SET_MODE_FILTER, ...)` / `prctl(PR_SET_SECCOMP,
SECCOMP_MODE_FILTER, ...)`). Every descendant inherits the filter and cannot
remove it.

This closes the missing kernel boundary documented by the process-mediation
lane: a confined agent cannot reach `ptrace`, `process_vm_readv`,
`process_vm_writev`, `bpf`, `mount`/`umount`/`umount2`, namespace creation
(`unshare`, `setns`, `clone` with `CLONE_NEW*`), or `io_uring`.

## What this lane does and does not do

- **Does:** compile a config-driven default-deny BPF filter, verify the syscall
  ABI architecture, reject the x86-64 x32 ABI, reject namespace-creating `clone`
  flags (including `CLONE_NEWTIME`), apply deny-wins precedence, install the
  filter before `execve`, validate `deny_errno` to 1..4095 so a denied syscall
  can never silently return 0, and keep a named FILE / PROCESS / IO baseline
  usable.
- **Does not:** reimplement process-group/signal confinement (phase20_l21), the
  userspace exec allow list (phase20_l16/l19/l23), `umask` (phase20_l12), cwd
  confinement, or any filesystem/network path policy. There is no
  user-notification supervisor in this lane.

## Policy model

`WuBuOSSeccompCfg` carries the whole policy surface; nothing is compiled in as a
manifold constant.

| Field | Meaning |
| --- | --- |
| `max_allow`, `max_deny` | caller bounds on extra entries |
| `default_action` | action for unlisted syscalls (`ERRNO` by default) |
| `deny_errno` | errno returned by deny actions, validated to 1..4095 (`EPERM` by default) |
| `include_file` | add the named FILE allow group |
| `include_process` | add the named PROCESS allow group |
| `include_io` | add the named IO allow group |
| `include_dangerous` | add the named DANGEROUS deny group |
| `guard_clone_namespaces` | reject `clone()` with `CLONE_NEW*` flags |
| `deny_wins` | evaluate the deny list before the allow list |

`wubu_os_seccomp_default_config()` selects a default-deny policy:
`ERRNO(EPERM)`, the three named allow groups, the named DANGEROUS deny group,
the `clone` namespace-flag guard, and deny-wins.

Policy additions are caller-driven through:

- `wubu_os_seccomp_allow_name()` / `wubu_os_seccomp_allow_nr()`
- `wubu_os_seccomp_deny_name()` / `wubu_os_seccomp_deny_name_errno()` /
  `wubu_os_seccomp_deny_nr()`
- `wubu_os_seccomp_add_group()` for the named groups
- `wubu_os_seccomp_name_to_nr()` for CLI-driven name resolution

The named groups are ordinary syscall baselines, not policy baked into the
filter:

- **FILE** — `open*`, `stat*`, `access*`, `readlink*`, `mkdir`, `unlink`,
  `rename`, `link`, `chmod`, `truncate`, `fsync`, `getdents64`, `fcntl`,
  `flock`, `utimensat`, `umask`, `statfs`, …
- **PROCESS** — `clone`, `fork`/`vfork`, `execve*`, `exit*`, `wait4`/`waitid`,
  identity queries, signal plumbing, `prctl`, `seccomp`, memory management
  (`mmap`/`mprotect`/`munmap`/`brk`/`madvise`), `arch_prctl`, `rseq`, …
- **IO** — `read`/`write` vectors, `lseek`, `dup*`, `pipe*`, `poll`/`select`/
  `epoll*`, `eventfd*`, `timerfd*`, clocks, `futex`, `getrandom`, `ioctl`,
  `sendfile`, `copy_file_range`, `splice`, `tee`, `memfd_create`, …
- **DANGEROUS** (deny) — `ptrace`, `process_vm_readv`/`writev`,
  `process_madvise`, `pidfd_getfd`, `bpf`, `mount`/`umount`/`umount2`,
  `pivot_root`, `chroot`, `unshare`, `setns`, `clone3` (returns `ENOSYS` so
  glibc falls back to `clone`), `io_uring_setup`/`enter`/`register`,
  `userfaultfd`, `perf_event_open`, `kexec*`, `reboot`, `swapon`/`swapoff`,
  module loading, keys, hostname/domainname, new mount API, …

Network syscalls (`socket`, `connect`, `bind`, `listen`, `accept`, …) are not
in the baseline, so default-deny blocks them. That is independent of the
userspace egress allow-list boundary in `wubu_os_egress.c`.

## Compiled filter shape

The default policy compiles to **452 BPF instructions**:

- 3 instructions: load `seccomp_data.arch`, compare to the host `AUDIT_ARCH_*`
  (mismatch returns `SECCOMP_RET_KILL_PROCESS`)
- 5 instructions (x86-64): reject `nr & __X32_SYSCALL_BIT`
- 7 instructions: reject `clone()` when `args[0] & CLONE_NEW*` is non-zero
  (all eight namespace bits: `CLONE_NEWTIME`, `NEWNS`, `NEWCGROUP`, `NEWUTS`,
  `NEWIPC`, `NEWUSER`, `NEWPID`, `NEWNET`)
- 2 × 49 = 98 instructions: explicit deny entries
- 2 × 169 = 338 instructions: allowed syscall entries
- 1 instruction: configured default action (`SECCOMP_RET_ERRNO | EPERM`)

The program is verified against `WUBU_OS_SECCOMP_MAX_PROG` (640) at compile
time; a short caller buffer fails with `WUBU_OS_SECCOMP_EFULL`.

## Before / after measurement (this host)

Host facts recorded before the change:

- Kernel: `Linux grok-bot-vm-51594201 6.12.115+ #1 SMP PREEMPT_DYNAMIC Thu Dec 3 10:58:39 UTC 2026 x86_64 GNU/Linux`
- seccomp availability: **available**. `prctl(PR_GET_SECCOMP)` succeeds and
  `/proc/sys/kernel/seccomp/actions_avail` reports
  `kill_process kill_thread trap errno user_notif trace log allow`.

### Before (current tree, no filter)

A probe binary placed in the shell sandbox root and run as the real `wubuos`
shell child (`./wubuos --shell-cmd './probe'`) reported:

| Observation | Value |
| --- | --- |
| `/proc/self/status` | `Seccomp: 0` (no filter installed) |
| `ptrace(PTRACE_TRACEME)` | `rc=0` (succeeds) |
| `io_uring_setup(4)` | returned a valid fd (`5`) |
| `process_vm_readv` (self) | `rc=8` (succeeds) |
| `bpf(BPF_MAP_CREATE)` | `errno=22 EINVAL` (syscall reached; not seccomp) |
| `unshare(CLONE_NEWNS)` | `errno=1 EPERM` (host capability policy, not seccomp) |
| `mount` / `umount2` | `errno=2 ENOENT` (syscall reached) |
| allowed `write` / `getpid` | succeeded |

The same probe run directly outside `wubuos` produced the same unrestricted
surface, confirming the child does not receive any seccomp filter from the
current spawn path.

### After (default filter installed in a child before exec)

`./test_wubu_os_seccomp` (default policy) reports:

| Observation | Value |
| --- | --- |
| `/proc/self/status` | `Seccomp: 2`, `Seccomp_filters: 1` |
| `ptrace`, `process_vm_readv`, `process_vm_writev` | `EPERM` |
| `bpf`, `mount`, `umount2` | `EPERM` |
| `unshare`, `setns`, `clone(CLONE_NEWNS)` | `EPERM` |
| `io_uring_setup`, `io_uring_enter`, `io_uring_register` | `EPERM` |
| unlisted `getpriority` | `EPERM` (default deny) |
| baseline `getpid`, pipe, file round-trip, `fork` + `wait4` | succeed |
| `execve` then `/bin/sh -c 'grep Seccomp /proc/self/status'` | `Seccomp: 2` |
| explicit allow of `ptrace` with deny-wins | still `EPERM` |
| contract cases | `28/28` (`100.00%`), `denied_accept_count=0` |

`make eval-wubuos-seccomp` passes with the same numbers and emits
`obj/gate/wubuos_seccomp_gate.json`.

## Hardening regression (deny_errno validation + CLONE_NEWTIME)

Two confirmed fail-open gaps were measured on this host before the fix:

| Observation (before) | Value |
| --- | --- |
| `wubu_os_seccomp_init` with `deny_errno = 0` | `rc = 0` (accepted) |
| confined child with `deny_errno = 0`: `ptrace(PTRACE_TRACEME)` | `rc = 0`, `errno = 0` (denied syscall reported success) |
| default-policy child: `clone(CLONE_NEWTIME \| SIGCHLD)` | returned a child pid (allowed) |
| default-policy child: `clone(CLONE_NEWNS \| SIGCHLD)` | `EPERM` |
| `test_wubu_os_seccomp_hardening` vs pre-fix object | `8 passed, 12 failed` |

`SECCOMP_RET_ERRNO` passes the low 16 bits of the return value to userspace as
the errno, and data `0` makes the kernel return `0` (success) without executing
the syscall. `deny_errno` was previously unvalidated, so `--seccomp-errno 0`
(or any value that truncates to 0) silently turned every denial into a
successful no-op. Separately, the `clone()` namespace mask omitted
`CLONE_NEWTIME` (`0x80`), so a confined child could still create a time
namespace via `clone()`, even though `unshare(CLONE_NEWTIME)` was denied.

After the fix:

| Observation (after) | Value |
| --- | --- |
| `wubu_os_seccomp_init` with `deny_errno` in `{0, 4096, 65536, 0xFFFFFFFF}` | `WUBU_OS_SECCOMP_EINVAL` (4/4) |
| `wubu_os_seccomp_deny_name_errno` with 4096 or 65536 | `WUBU_OS_SECCOMP_EINVAL` (0 still means cfg default) |
| `wubu_os_seccomp_compile` / `install` on a poisoned `deny_errno = 0` policy | `WUBU_OS_SECCOMP_EINVAL` |
| `wubu_os_seccomp_compile` with `allow_count = MAX_ALLOW + 1` | `WUBU_OS_SECCOMP_EINVAL` |
| default-policy child: `clone(CLONE_NEWTIME \| SIGCHLD)` | `EPERM` (seccomp) |
| default-policy child: plain `clone(SIGCHLD)` | allowed (fork baseline intact) |
| `test_wubu_os_seccomp_hardening` | `20 passed, 0 failed` |
| `test_wubu_os_seccomp` (existing contract suite) | `28/28` cases, gate `CY` pass |

The new dedicated binary `tests/test_wubu_os_seccomp_hardening.c` encodes both
gaps as strict numeric regression checks (20 checks, exit non-zero on any
failure) and `make eval-wubuos-seccomp` runs it before the Gate `CY` contract
gate.

## Live CLI wiring (wired by the merge train)

The module itself does not edit `src/wubu_os_main.c`.  The merge train wired
the boundary into the live `wubuos` shell child path:

1. `wubuos` accepts `--seccomp`, repeatable `--seccomp-allow NAME`,
   repeatable `--seccomp-deny NAME`, `--seccomp-default-action ACTION`,
   `--seccomp-errno N`, and `--no-seccomp-baseline`.  It builds a
   `WuBuOSSeccompPolicy` and attaches it with
   `wubu_os_shell_session_attach_seccomp()`.
2. In `shell_exec_command()` the child installs the filter immediately before
   `fexecve()`; a non-zero return exits with `_exit(126)` and never falls
   back to an unfiltered exec.
3. Process-group/signal, exec-allow-list, umask, and cwd-confine lanes remain
   separate modules.)
4. Gate `CY` (`gate_wubuos_run CY`) runs the seccomp contract suite in
   `scripts/wubu_regression_eval.sh` and is registered in
   `MANIFEST["regression_gates"]` in `scripts/check_all_headers.sh`.

## Honest caveats

- **seccomp-bpf is not a complete sandbox.** Per the kernel Seccomp BPF
  documentation, it filters syscall numbers and scalar arguments only; it
  cannot dereference pointers, inspect paths, or express filesystem/network
  policy. It is one layer to combine with Landlock, path confinement, and the
  existing WuBuOS boundaries.
- **No user-notification supervisor in this lane.** Denials are `ERRNO`/`ENOSYS`
  (or the configured action). There is no `SECCOMP_RET_USER_NOTIF` listener,
  no on-behalf syscall execution, and no TOCTOU-sensitive userspace decision
  path. The Sandlock/SBX papers discuss why a notification supervisor must
  decide on a supervisor-owned copy and act on behalf of the worker; that is out
  of scope here.
- **Inherited and not removable.** Once installed, the filter follows the
  process across `fork`/`clone` and `execve`. That is intentional, but it also
  means an allowed syscall (for example `execve` of a binary that needs a
  syscall missing from the baseline) fails closed; extend the baseline through
  configuration rather than disabling the filter.
- **Host policy still matters.** On this host, unprivileged `unshare(CLONE_NEWNS)`
  already returned `EPERM` and `mount` reached the kernel path (`ENOENT`
  before the filter). The seccomp layer makes the denial deterministic and
  independent of the host's capability/namespace policy rather than relying on
  it.
- **The shell is not fully confined.** The merge train wires the filter into
  the `wubuos` shell child path before `fexecve()`, and Phase 21 Lane 5 (merged
  in this train) closes the quoted `trap '...' EXIT` deferred-execution
  bypass in the shell policy. This seccomp layer does not replace that policy,
  and an allow-listed interpreter can still perform in-process operations.
- **Network is default-denied by omission.** The FILE / PROCESS / IO baseline
  does not include socket syscalls. This is deliberate for the syscall boundary,
  but the separate egress allow-list policy is still required for any intended
  network access.
- **`clone3` is denied with `ENOSYS`** so glibc's `fork()` falls back to
  `clone()`, whose namespace flags are filtered by the BPF guard. A caller that
  directly relies on `clone3` will see `ENOSYS` by design.
- **`deny_wins=false` is a policy escape hatch.** With it, allow entries can
  shadow deny entries with the same number; the default and the tests require
  `deny_wins=true`.
- **`deny_errno` is validated to 1..4095 (kernel `MAX_ERRNO`).** The kernel
  passes `SECCOMP_RET_ERRNO` data straight to userspace and data `0` makes the
  syscall return `0` (success) without running it, so `0` and out-of-range
  values are rejected at `init`, per-rule add, and compile time instead of
  being masked into a fake success.

## Tests and gate

- `tests/test_wubu_os_seccomp.c` — 28 contract cases covering filter install,
  `Seccomp: 2`, every forbidden probe, default deny, the FILE/PROCESS/IO
  baseline, inheritance across `execve`, deny-wins, a caller-built minimal
  policy, arch/x32 guards, compile bounds, and config validation.
- `tests/test_wubu_os_seccomp_hardening.c` — 20 regression checks that
  `deny_errno` is validated to 1..4095 (0 and truncating values fail closed),
  that compile/install reject a poisoned policy, and that the `clone()`
  namespace guard denies `CLONE_NEWTIME` while plain `clone(SIGCHLD)` still
  works.
- `scripts/wubu_os_seccomp_gate.py` — runs the contract binary with `--gate`,
  validates the `WUBU_OS_SECCOMP_GATE_JSON` report, and has a planted-failure
  self-test (`--self-test`).
- `make eval-wubuos-seccomp` — runs the hardening regression binary, then the
  gate, and writes `obj/gate/wubuos_seccomp_gate.json`.

## Primary sources

- `seccomp(2)` — Linux man-pages,
  <https://kernel.org/doc/man-pages/online/pages/man2/seccomp.2.html>
  (SECCOMP_SET_MODE_FILTER, PR_SET_NO_NEW_PRIVS, inherited filters, arch /
  x32 caveats, return actions).
- Seccomp BPF — Linux kernel userspace API,
  <https://kernel.org/doc/html/v5.0/userspace-api/seccomp_filter.html>
  (“system call filtering isn't a sandbox”; arch check pitfall; userspace
  notification and the warning that seccomp sandboxes must not allow `ptrace`).
- Sandlock — *Confining AI Agent Code with Unprivileged Linux Primitives*,
  arXiv:2605.26298, <https://arxiv.org/html/2605.26298v1> (Landlock +
  seccomp-bpf + user notification; static kernel rules vs runtime supervisor).
- SBX — *Decide on a Copy, Act on Behalf: What a Process Sandbox Can and Cannot
  Guarantee for Self-Evolving Agents*, arXiv:2612.20339,
  <https://arxiv.org/html/2612.20339> (filters installed before exec are
  inherited and cannot be removed; block list includes ptrace,
  process_vm_writev, bpf, mount, namespace calls, io_uring; notification
  mediation discipline).

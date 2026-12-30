# WuBuOS Process-Group Signal Confinement

`include/wubu_os_proc_group.h` + `src/wubu_os_proc_group.c` add the next
`wubuos` process-confinement primitive after executable launch confinement: an
agent child may signal only processes in its own task process group. A signal
to a process outside that group, a `setpgid` that joins another task's group,
or a broadcast `kill(-1, sig)` fails closed, and every decision is recorded as
a deterministic wizard-training trace.

The module is a standalone C11 library. It does not re-implement executable
allow lists, the umask ceiling, cwd confinement, process mediation, task stop,
or the shell session's process reaping; those remain in their own layers.

## Why a process-group boundary

POSIX `kill(2)` [1] resolves its target by number:

| `pid` | Target |
| --- | --- |
| `> 0` | the single process `pid` |
| `0` | every process in the caller's process group |
| `-1` | every process the caller is permitted to signal (except init) |
| `< -1` | every process in process group `-pid` (`killpg(pgid, sig)` is the same) |

A sandboxed child that shares its caller's process group can therefore call
`kill(0, SIGKILL)` and affect processes outside the sandbox: Flatpak's
bubblewrap launch path puts each child in its own process group for exactly
this reason [2]. The complementary escape is `setpgid`/`setsid`: a child that
moves itself out of the task's group is no longer reachable by a group kill,
and `setsid()`/`setpgid()` is the classic daemonization escape from
`killpg()` [3], [4]. `setpgid(2)` also restricts group membership to the same
session and forbids moving a session leader [5], which is why a task's group
must be established at spawn time and enforced as the only legal destination.

This module confines the *signaling* side: the task's own group is the only
legal target for `kill`, `killpg` and `setpgid`. A future cgroup/PID-namespace
layer remains the right mechanism if a descendant must be prevented from
leaving the group entirely at the kernel level [4]; this module fails closed at
the mediation boundary and records why.

## Contract

The confinement table binds each enrolled `task_id` to the process group id
(`pgid`) it owns and to the member pids registered in that group. By POSIX
definition the group leader's pid equals its group id, so enrollment registers
`pgid` as the first member.

| Operation | Outcome |
| --- | --- |
| `kill(pid, sig)` where `pid` is a member of the actor task's group | allowed |
| `kill(0, sig)` (POSIX "my own process group") | allowed for an enrolled actor |
| `kill(-pgid, sig)` / `killpg(pgid, sig)` where `pgid` is the actor's own group | allowed |
| signal to a pid in another task's group | denied `FOREIGN_TARGET` |
| signal to a pid not registered anywhere | denied `UNKNOWN_TARGET` |
| signal to any group other than the actor's own (owned or unowned) | denied `FOREIGN_GROUP` |
| `kill(-1, sig)` | always denied `BROADCAST` |
| signal to pid 1 | denied `PROTECTED_TARGET` |
| negative or above-`max_signal` signal number | denied `INVALID_SIGNAL` |
| signal from a task that is not enrolled | denied `UNENROLLED_ACTOR` |
| `setpgid(pid, pgid)` keeping `pid` in the actor's own group | allowed |
| `setpgid(pid, 0)` / new group id / unowned group (leaving the task group) | denied `GROUP_ESCAPE` |
| `setpgid` joining another task's group | denied `FOREIGN_GROUP_JOIN` |
| `setpgid` on a pid owned by another task | denied `FOREIGN_TARGET` |
| `setpgid` with unresolved pid 0, negative pgid, or pid 1 | denied (`UNRESOLVED_TARGET` / `INVALID_PGID` / `PROTECTED_TARGET`) |

A `setpgid` is only allowed when both the target process and the resolved
target group are inside the actor's own task group. The caller must resolve
`pid == 0` to the actual process before calling; an unresolved `0` fails
closed. The `kill(0, sig)` policy decision is allowed, but the enforcing helper
refuses to call `kill(0, ...)` unless `getpgrp()` equals the actor task's group,
because a mediator calling `kill(0, ...)` from another process group would
otherwise address its own group.

## API

`WuBuOSProcGroupCfg` carries every bound (`max_tasks`, `max_members_per_task`,
`trace_capacity`, `max_signal`, `seed`); nothing is a compiled-in tuning
constant. `wubu_os_proc_group_default_config()` fills a starting configuration
that callers override.

* `wubu_os_proc_group_default_config` / `_validate_config` / `_init` / `_destroy`
* `wubu_os_proc_group_enroll_task` — enroll `(task_id, pgid)`; duplicate task
  ids and duplicate group ids conflict
* `wubu_os_proc_group_add_member` / `_remove_member` — register a child pid in
  the task's own group (pid 1 / pid <= 0 rejected; a pid owned by another task
  conflicts; duplicate add is idempotent)
* `wubu_os_proc_group_release_task` — free the task row and its members
* `wubu_os_proc_group_task_count` / `_member_count`
* `wubu_os_proc_group_check_signal` — pure policy decision (returns `OK` with a
  recorded decision; inspect `decision.allowed`)
* `wubu_os_proc_group_check_killpg` — the `killpg(pgid, sig)` form of the same
  policy
* `wubu_os_proc_group_check_setpgid` — pure `setpgid` policy decision
* `wubu_os_proc_group_signal` / `_killpg` / `_setpgid` — check first, then call
  the kernel only when allowed; returns `OK` only when the syscall succeeded,
  `EDENY` for a policy denial (no syscall), `ESYSCALL` for a failed syscall
* `wubu_os_proc_group_trace_count` / `_trace_get` / `_trace_seq` /
  `_trace_digest` / `_stats`
* `wubu_os_proc_group_op_name` / `_reason_name`

### Wizard-training traces

Every recorded decision is one `WuBuOSProcGroupTraceEntry`:

```
seq, actor_task_id, actor_pgid, target, aux, target_group,
op, reason, allowed, digest, chain_hash
```

`digest` folds the seed, sequence, operation, actor, target, resolved group,
reason and verdict. Each entry's `chain_hash` extends the previous chain
(`chain_hash = FNV(chain, digest)`), and `wubu_os_proc_group_trace_digest`
folds the chain head with the decision count. Two independent instances fed
the same request sequence therefore produce the same digest; a different
`cfg.seed` produces a different digest. The trace ring is bounded by
`cfg.trace_capacity`, and overwritten entries are counted in
`stats.trace_dropped`.

## Merge-train wiring

The merge train wired the module into the live `wubuos` shell path:

1. `wubuos --proc-group [--proc-group-task N]` builds a `WuBuOSProcGroup` and
   attaches it to the shell session (`WuBuOSShellSession` / `wubu_os_shell_session_attach_proc_group`).
2. `src/wubu_os_shell.c` establishes each command child's process group with
   `setpgid(child, child)` and enrolls `(task_id, child_pid)` before execution;
   the task is released after reaping.
3. Manager cleanup signals (timeout, cancellation, owner exit and orphan
   reaping) route through `wubu_os_proc_group_killpg()`, so a denied request
   never reaches `kill(2)`.
4. `scripts/wubu_regression_eval.sh` runs the contract as Gate `CZ` and
   `scripts/check_all_headers.sh` lists `CZ` in `MANIFEST["regression_gates"]`
   (123 gates total).

**Honest scope:** shell-internal `kill` builtins executed inside an
allow-listed interpreter are not intercepted by this C hook; the module
governs the spawn/cleanup boundary and every direct call to its API. The
standalone CLI entry remains available for request-level checks:

```
wubu_os_proc_group_cli --task 101:1000 --member 101:1001 --task 202:2000 \
  --signal 101:1001:15 --killpg 101:2000:9 --setpgid 101:1001:0
```

The entry is registered as its own `ENTRY_MODULES` root in
`scripts/wubu_plumber_check.py`, and the module is listed in
`DEFAULT_GATE_ONLY_MODULES` in `scripts/wubu_wiring_audit.py` (the same pattern
used by `wubu_os_restricted_view`).

**Still open for a future lane:** registering every forked descendant pid with
`wubu_os_proc_group_add_member` as it is discovered, routing agent-initiated
`kill`/`killpg`/`setpgid` requests that happen inside a shell interpreter
through the module, reporting `setsid()` escapes to process mediation, and
appending the trace entries to the wizard-training JSONL. Gate `CZ` covers the
module contract, not those interpreter-internal paths.

## Measured results (this worktree)

Fast feature verification only; the full strict regression belongs to the
single merge train.

```
make clean && make -j4 all && make -j4 fast   # pass, -Werror, 0 warnings
./scripts/check_all_headers.sh --json         # ok=true, 74/74 headers, combined_tu_ok=true
./test_wubu_os_proc_group                      # 20 checks passed, 0 failed (21/21 cases)
make eval-wubuos-proc-group                    # proc-group gate PASS
python3 scripts/wubu_os_proc_group_gate.py --self-test
                                               # self-test PASS
make -j4 test_wubu_os_proc_group_san           # ASan+UBSan+LSan pass, 0 leaks
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
                                               # 67 gates passed, 0 failed
                                               # (Gate N: 70/70 test, 70/70 san suites)
```

Gate report (`obj/gate/wubuos_proc_group_gate.json`):

| Metric | Value | Bar |
| --- | --- | --- |
| `contract_cases_passed` / `_total` | `21 / 21` (`100.0%`) | `100%` |
| `broadcast_accept_count` | `0` | `== 0` |
| `protected_target_accept_count` | `0` | `== 0` |
| `foreign_target_accept_count` | `0` | `== 0` |
| `foreign_group_accept_count` | `0` | `== 0` |
| `foreign_group_join_accept_count` | `0` | `== 0` |
| `group_escape_accept_count` | `0` | `== 0` |
| `deterministic_trace_diffs` | `0` | `== 0` |

## Honest caveats

* **Not a kernel escape boundary by itself.** A descendant that can call
  `setsid()` directly can still leave its process group; the mediation layer
  must deny `setsid`/`setpgid` syscalls (e.g. via seccomp) or use cgroups/PID
  namespaces. This module fails closed on every operation it mediates and
  records it, but it cannot stop an unmediated syscall [3], [4].
* **Membership must be maintained.** A pid is signallable only while it is
  registered in its task's group. A child that is forked but not registered is
  an `UNKNOWN_TARGET` denial; the wiring must add members at spawn and remove
  them when reaped.
* **`kill(0, sig)` is context-sensitive.** The pure policy allows it because
  POSIX limits the syscall to the caller's group. The enforcing helper only
  calls it when the current process group equals the actor's group; a broker
  should prefer `killpg(actor_pgid, sig)` (the `-pgid` form) instead.
* **`setpgid(pid == 0)` must be resolved by the caller.** The module accepts a
  resolved pid only; an unresolved 0 fails closed as `UNRESOLVED_TARGET`.
* **Pid reuse.** The table tracks pids, not `(pid, start_ticks, boot_id)`
  identities. Reusing a pid for an unrelated process after a member is reaped
  is the task-stop lane's concern; remove members promptly and compose with
  `wubu_os_task_stop` where identity matters.
* **Signals are not delivered by the pure checks.** `check_*` records a
  decision only; `signal` / `killpg` / `setpgid` are the enforcing wrappers.
  A policy-allowed decision followed by a kernel failure returns `ESYSCALL`,
  while the trace keeps the policy verdict and the wire must not treat
  `ESYSCALL` as a confinement escape.

## Sources

1. `kill(2)` — Linux manual page: <https://man7.org/linux/man-pages/man2/kill.2.html>
2. Flatpak commit `a3cf27b`: put each bubblewrap child in its own process
   group so a sandboxed process cannot `kill(0, SIGNAL)` outside the sandbox:
   <https://github.com/flatpak/flatpak/commit/a3cf27b5d6f365777259bd26ffa0d369c5ed7874>
3. WEP `core:process` — running host programs without extending authority
   (refuses `setsid`/`setpgid`, discusses `killpg`/group confinement):
   <https://wado-lang.org/docs/wep-2026-10-21-core-process.html>
4. Process-tree cleanup for agent-spawned subprocesses — process-group escape
   (`setsid`/`setpgid`) and `killpg` limits:
   <https://zylos.ai/research/2026-09-25-process-tree-cleanup-agent-tools>
5. `setpgid(2)` — Linux manual page (same-session rule, leader restriction):
   <https://man7.org/linux/man-pages/man2/setpgid.2.html>

# WuBuOS Descriptor-Inheritance Control (Phase 18 Lane 6)

`include/wubu_os_fd_inherit.h` + `src/wubu_os_fd_inherit.c` implement explicit
file-descriptor inheritance control for `wubuos` child launches.  A child
process starts with only the descriptors the harness explicitly places in its
**pass list**.  Every other open descriptor -- including descriptors opened by
another task in the same process -- is classified as forbidden and closed
before `execve()`.  If a forbidden descriptor would remain open, or a
pass-list entry crosses a task ownership boundary, the launch fails closed and
no child is executed.  Every plan, close and verification decision is written
to an ordered, chained decision trace (optionally mirrored to an NDJSON
journal) that can be consumed later as a wizard-training signal.

The module is composed with, and does not reimplement, the per-task descriptor
cap, environment sanitization, process mediation or namespace lanes.

## Catalog mapping

| Requirement (Phase 18 Lane 6) | Where |
| --- | --- |
| Pass only explicitly allowed descriptors to a child | `wubu_os_fd_inherit_plan_compile`, `wubu_os_fd_inherit_plan_allows`, `wubu_os_fd_inherit_spawn` |
| Close descriptors outside the pass list before exec, including descriptors owned by another task | `wubu_os_fd_inherit_enforce_inventory`, `wubu_os_fd_inherit_enforce_process` |
| A launch that would keep a forbidden descriptor fails closed | `wubu_os_fd_inherit_enforce_*` -> `WUBU_OS_FD_INHERIT_ELEAK`; `_spawn` aborts before `execve` |
| Deterministic decision trace usable as wizard-training traces | `WuBuOSFdInheritTrace` ring + chained digest + optional NDJSON `journal_path` |
| Contract gate | `tests/test_wubu_os_fd_inherit.c`, `scripts/wubu_os_fd_inherit_gate.py`, `make eval-wubuos-fd-inherit` |
| Docs with measured results, sources and caveats | this document |

## Research basis

Live web research was performed with `keenable search` / `keenable fetch`
(after the Phase 18 prompt):

- **Linux `close_range(2)` manual page** --
  <https://man7.org/linux/man-pages/man2/close_range.2.html>
  - Describes closing a descriptor range before `execve()` and the
    `CLOSE_RANGE_CLOEXEC` / `CLOSE_RANGE_UNSHARE` flags; notes that errors
    closing individual descriptors are ignored, so a fail-closed controller
    must verify the result rather than trust the bulk close.
- **Fedora Security Team -- Preventing file descriptor leaks to child
  processes** --
  <https://docs.fedoraproject.org/en-US/Fedora_Security_Team/1/html/Defensive_Coding/sect-Defensive_Coding-Tasks-Descriptors-Child_Processes.html>
  - Two complementary defenses: mark new descriptors close-on-exec, or close
    every descriptor the child does not need between `fork()` and `execve()`.
    The second approach is what a harness can enforce for descriptors it did
    not create itself (including descriptors opened by another task).
- **PEP 433 -- Easier suppression of file descriptor inheritance** --
  <https://peps.python.org/pep-0433>
  - Explains the `FD_CLOEXEC` flag, the parent/child descriptor table copy on
    `fork()`, and that the flag only takes effect at `exec()` -- a prefork
    child that never `exec`s still receives every descriptor.
- **PEP 446 -- Make newly created file descriptors non-inheritable** --
  <https://peps.python.org/pep-0446>
  - Frames leaked descriptors as a security issue and documents that Unix
    creates descriptors inheritable by default.
- **Python `subprocess` documentation (`close_fds` / `pass_fds`)** --
  <https://docs.python.org/3.10/library/subprocess.html>
  - The pass-list model: with `close_fds` enabled every descriptor except the
    explicit `pass_fds` is closed before the child runs; an explicit pass list
    is the allow-list the harness controls.
- **Apple `posix_spawn` manual page (`posix_spawn_file_actions_addinherit_np` /
  `POSIX_SPAWN_CLOEXEC_DEFAULT`)** --
  <https://opensource.apple.com/source/xnu/xnu-2422.1.72/bsd/man/man3/posix_spawn_file_actions_addclose.3.auto.html>
  - Shows the alternative "close everything by default, then explicitly
    inherit" model.  Used as design precedent; this module does not depend on
    the non-portable spawn extensions.
- **Ring-0 by Default: Agents as Operating Systems (AaOS)** --
  <https://arxiv.org/html/2610.33753v1>
  - Why this compounds into wizard training / wubuos: it maps agent tasks and
    sub-agents onto OS responsibilities and observes that sub-agents inherit
    their parent's permissions and that protection must live in a reference
    monitor outside the model.  Descriptor inheritance is the same failure
    mode at the process-resource level: a descriptor opened by one task is
    ambient authority for every child unless a controller removes it.  The
    per-decision trace gives a later wizard-training policy an explicit
    (task, fd, owner, decision, reason) record to learn from.
- **The Agent Runs in Ring 3: An Operating System Kernel for LLM Agents
  (AaOS)** -- <https://arxiv.org/pdf/2612.14107>
  - Process-level mediation confines typed tools, shells, and child processes
    to one kernel-controlled boundary, and capabilities only shrink under
    delegation.  A spawn helper that returns only after the child exits (or
    that trusts the child's exit status as the launch result) cannot mediate
    long-lived shells; the launch must be asynchronous and fail closed at
    `execve()`.
- **fork() in Multithreaded Programs** --
  <https://wanglong.cv/articles/fork-multithread-risks>
  - After `fork()` in a multithreaded process the child may only perform
    async-signal-safe operations before `exec`; a hand-written `fork` + `exec`
    path should hand off to `execve()` as soon as enforcement is done and must
    not block on child lifetime.  This is the source of the asynchronous-spawn
    regression below.

Techniques kept for WuBuOS (compounding into wizard training):

- Explicit pass list -> immutable compiled plan whose decisions are verified
  again at launch time.
- Fail-closed verification after close (the `close_range(2)` caveat: closing is
  not proof; the controller probes every forbidden descriptor).
- Ownership-aware classification (`cross_task_attempts` / `cross_task_pass_rejected`)
  so a task can never arm another task's descriptor into its child.
- Deterministic per-descriptor trace with a chained digest and NDJSON journal,
  usable as a wizard-training trace.

Techniques deliberately not imported:

- A live reviewer model or permission monitor (would add model dependence and
  nondeterminism).
- A kernel/container sandbox, namespaces, environment sanitization, or a
  per-task descriptor cap (owned by other lanes).
- Non-portable `posix_spawn` descriptor extensions (`addclosefrom_np`,
  `addinherit_np`) as a hard dependency.

## Design

### Configuration

`WuBuOSFdInheritCfg` carries every bound:

- `max_pass_fds` -- upper bound on explicit pass-list entries;
- `trace_capacity` -- retained ring of decision records;
- `max_scan_fds` -- bound on the runtime `/proc/self/fd` scan;
- `task_id` -- the launching task identity;
- `journal_path` / `journal_enabled` / `sync_on_write` -- optional NDJSON
  journal of every decision;
- optional `close_hook` / `probe_hook` + `hook_ctx` for deterministic
  fail-closed fixtures (NULL means real syscalls).

### Plan compilation

`wubu_os_fd_inherit_plan_compile()` takes a `WuBuOSFdInheritSpec`:

- `pass`: `WuBuOSFdPassEntry { fd, owner_task, label }` -- the explicit
  allow-list for the child;
- `open`: optional `WuBuOSFdOpenEntry { fd, owner_task }` inventory snapshot of
  descriptors the harness knows are open (including another task's).

Compile-time validation and fail-closed rejections:

| Condition | Code |
| --- | --- |
| launch task id differs from engine task id | `WUBU_OS_FD_INHERIT_EDENIED` |
| pass list longer than `max_pass_fds` | `WUBU_OS_FD_INHERIT_EBOUND` |
| negative descriptor | `WUBU_OS_FD_INHERIT_EINVAL` |
| duplicate descriptor in pass list | `WUBU_OS_FD_INHERIT_EDUP` |
| pass entry owned by another task | `WUBU_OS_FD_INHERIT_EDENIED` |
| pass entry absent from the inventory snapshot | `WUBU_OS_FD_INHERIT_EMISSING` |

When an inventory snapshot is supplied, each inventory entry is classified:

- in the pass list (and same owner) -> `ALLOW` / `passed`;
- not in the pass list, same owner -> `CLOSE` / `unlisted`;
- not in the pass list, different owner -> `CLOSE` / `cross_task`.

The compiled plan is immutable (`pass` and `decisions` sorted by descriptor,
plus a 64-bit digest) and is re-checked against the launch task before use.

### Enforcement and fail-closed behaviour

- `wubu_os_fd_inherit_enforce_inventory()` applies the compiled inventory
  decisions: clears `FD_CLOEXEC` on allowed descriptors, closes every forbidden
  descriptor, then **probes** each forbidden descriptor.  Any descriptor still
  open returns `WUBU_OS_FD_INHERIT_ELEAK` (fail closed) after recording a
  `VERIFY`/`DENY`/`leak` trace record.
- `wubu_os_fd_inherit_enforce_process()` scans the live descriptor table
  (`/proc/self/fd`, bounded by `max_scan_fds`, with a probe fallback), closes
  everything not in the pass list -- including descriptors opened by another
  task and descriptors the inventory did not know about -- and verifies.
- `wubu_os_fd_inherit_spawn()` forks, runs the process-level enforcement in the
  child, and only then `execve()`s the caller's `path`/`argv`/`envp`.  If
  enforcement fails, the child exits with code 126 before `execve()` and the
  parent returns `WUBU_OS_FD_INHERIT_ELEAK`.  The spawn is **asynchronous**:
  the status pipe is `FD_CLOEXEC`, so a successful `execve()` closes it and
  the parent returns `WUBU_OS_FD_INHERIT_OK` immediately without waiting for
  the new image to terminate.  `*out_pid` is the live child pid and the caller
  owns reaping it (`*out_status` is 0).  On a fail-closed error the aborted
  child is reaped before returning, `*out_pid` is the reaped pid and
  `*out_status` holds its wait status (exit 126).

The four mandated numeric bars are:

- `forbidden_inherit_accept_count == 0`
- `cross_task_inherit_accept_count == 0`
- `contract_cases_passed == 100%` (52/52)
- deterministic trace (`determinism_diffs == 0`)

### Decision trace / wizard-training signal

Each `WuBuOSFdInheritTrace` record carries `seq`, `fd`, `owner_task`, `stage`
(`plan` / `enforce` / `verify` / `spawn`), `action` (`allow` / `close` / `deny`)
and `reason` (`passed` / `unlisted` / `cross_task` / `leak` / `invalid`).
The ring is bounded by `trace_capacity` and a chained 64-bit digest covers all
records ever emitted.  With `journal_enabled`, every record is appended as one
NDJSON line (`seq`, `fd`, `owner`, `stage`, `action`, `reason`, `chain`),
matching the style of the other `wubuos` decision-trace modules.

## Measured results

Measured on this worktree (x86-64 Linux, gcc, `-O2` and ASan+UBSan builds):

```
$ make -j4 test_wubu_os_fd_inherit && ./test_wubu_os_fd_inherit --gate
fd_inherit contract: passed=52/52 (100.0%) checks=52 failures=0
fd_inherit isolation: forbidden_attempts=12 closed=3 leak_detected=2 accepted=0
  cross_task_attempts=5 cross_task_closed=2 cross_task_accepted=0
  cross_task_pass_rejected=2 fail_closed=4
fd_inherit child: launches=1 allowed_present=1 leaks=0 trace_records=7
  trace_digest=1845fb0a9522f18b determinism_diffs=0 journal=3/3

$ python3 scripts/wubu_os_fd_inherit_gate.py --binary ./test_wubu_os_fd_inherit
gate-fd-inherit PASS: cases=52/52 forbidden_accept=0 cross_task_accept=0
  fail_closed=4 child_leaks=0
```

Additional verification:

- `make -j4 all && make -j4 fast` -- 0 warnings under `-Werror`.
- `make -j4 test_wubu_os_fd_inherit_san` + the same `--gate` run under
  ASan+UBSan+LSan -- 52/52, 0 leaks, 0 UB.
- `./scripts/check_all_headers.sh --json` -- 56/56 headers, combined TU OK.
- `python3 scripts/wubu_os_fd_inherit_gate.py --self-test` -- 20/20 planted
  failures rejected.

### Asynchronous spawn regression (measured before/after)

`wubu_os_fd_inherit_spawn()` previously called `waitpid(pid, &status, 0)`
unconditionally after reading the `CLOEXEC` status pipe, so every launch blocked
until the child terminated.  A timing probe against `sleep 2` measured:

```
before: spawn_ms=2002.2  child_alive_after_spawn=0
after:  spawn_ms=0.419   child_alive_after_spawn=1
```

The regression is locked in by `tests/test_wubu_os_fd_inherit_spawn.c` (a
dedicated numeric suite, 15 cases): it launches `/bin/sleep <child-sleep-ms>`
and requires `spawn_ms <= max_spawn_ms` while the child is still alive, then
verifies the success path returns a caller-reapable pid and the fail-closed
leak path still reaps the aborted child (exit 126) with no zombie left behind.

```
$ make -j2 test_wubu_os_fd_inherit_spawn && ./test_wubu_os_fd_inherit_spawn --gate
fd_inherit spawn: passed=15/15 failures=0 spawn_ms=0.4 max_spawn_ms=1000 child_alive_after_spawn=1
WUBU_OS_FD_INHERIT_SPAWN_GATE_JSON {"schema":"wubu.os_fd_inherit_spawn_gate/1","metrics":{"cases_total":15,"cases_failed":0,"spawn_ms":0.419,"max_spawn_ms":1000,"child_sleep_ms":2000,"child_alive_after_spawn":1},"passed":true}
```

The real-child fixture opens a file owned by the launching task, a file owned
by a second task, and a pipe whose write end is marked `FD_CLOEXEC`, passes
only the pipe write end, then forks/executes the test binary in report mode.
The child reports `ALLOWED_FD=1`, `SECRET_CLOSED=1`,
`OTHER_TASK_CLOSED=1` and an `OPEN_FDS` list that contains only the passed
descriptor.  A second spawn installs a close hook that refuses to close one
descriptor and confirms the parent gets `WUBU_OS_FD_INHERIT_ELEAK` and the
child exits 126 without `execve()`.

## Caveats (honest)

- This is a userspace library + dedicated spawn helper, **not** a kernel or
  container sandbox.  It does not implement a per-task descriptor cap,
  environment sanitization, process mediation or namespaces; those belong to
  the adjacent lanes and must be composed by the caller.
- `wubu_os_fd_inherit_spawn()` is asynchronous on success: it returns once
  `execve()` has closed the status pipe and does not wait for the child.  The
  caller must reap `*out_pid`; `out_status` is only meaningful for a
  fail-closed launch, which is reaped before the call returns.
- The real-launch path forks and then scans `/proc/self/fd` in the child.  The
  module assumes the launching thread can serialize descriptor creation during
  the launch window (single-threaded harness, or a lock held across the fork /
  exec).  A concurrent thread that opens a descriptor between the scan and
  `execve()` can still race it; on Linux, `close_range(CLOSE_RANGE_UNSHARE)`
  or `posix_spawn` file actions are the race-free alternatives and are noted
  for a later hardening lane.
- `/proc/self/fd` is Linux-specific; on hosts without procfs the module falls
  back to probing `0 .. max_scan_fds - 1`, which is bounded by configuration.
- The `close_hook` / `probe_hook` configuration exists for deterministic
  fail-closed fixtures; with hooks set, the process scan uses probe-hook
  semantics instead of procfs.
- The child side of `spawn` performs only the inheritance enforcement; `envp`
  is passed through unchanged (environment sanitization is a separate lane).
- The C contract suite uses synthetic descriptors and a real fork/exec child,
  not a trained wizard policy.  The trace is designed as a training signal and
  has not been fed through a wizard-training run yet.
- The module is not yet wired into the live `wubuos` CLI (`src/wubu_os_main.c`
  and the shell session manager were intentionally left untouched to stay
  disjoint from the other Phase 18 lanes).  See the wiring note below.

## Merge-train wiring note

The merge train can wire this without reimplementing any of it:

1. When a task launches a tool child, build a `WuBuOSFdInheritSpec` with
   `task_id` = the launching task, `pass` = only the descriptors the harness
   deliberately hands to the child, and `open` = the harness's open-descriptor
   inventory for the process (owner-tagging descriptors opened by other tasks).
2. Call `wubu_os_fd_inherit_plan_compile()`; on any non-`OK` return, refuse the
   launch (the plan already recorded a fail-closed trace).
3. In `wubu_os_shell.c` (or any `fork`/`exec` path), replace the bare

   ```c
   execve(path, argv, envp);
   ```

   with `wubu_os_fd_inherit_enforce_process(&engine, &plan)` in the child
   before `execve()` (or call `wubu_os_fd_inherit_spawn()` instead of
   `fork()`/`execve()`).  `wubu_os_shell.c`, `wubu_os_main.c` and `wubu_main.c`
   are disjoint from this lane and should not be edited here.
4. Read `wubu_os_fd_inherit_stats()` / the trace / the NDJSON journal as the
   wizard-training signal for descriptor-inheritance decisions.

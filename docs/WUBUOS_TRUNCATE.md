# WuBuOS Harness-Mediated File Truncation

`include/wubu_os_truncate.h` + `src/wubu_os_truncate.c` implement the
`wubuos` truncation policy: file truncation is mediated by the harness so a
task may truncate a file only when

1. the path stays inside that task's own allowed view, and
2. the file is owned by the task.

Ownership is keyed by the inode identity `(st_dev, st_ino)`, not by path, so a
hard link created inside another task's view cannot launder an already-owned
file. By default (`cfg.reject_hardlinks = true`) any file with `st_nlink > 1`
is refused on the opened descriptor, because a second link may live outside the
view.

A path outside the view, a file owned by another task, a hard-link alias and a
symlink that resolves outside the view all fail closed. Every allow/deny
decision is recorded in an ordered, chained deterministic trace that can be
consumed later as a wizard-training signal.

The module is intentionally narrow. It does **not** reimplement unlink,
rename, mkdir or create-mode policy — those remain owned by the
filesystem-journal lane. It only governs truncation (`truncate` / `ftruncate`
semantics) and leaves the rest of the filesystem vocabulary to existing
modules.

## Research basis

Researched with Keenable against the Landlock kernel documentation and the
adjacent AaOS paper before designing the policy:

- **Landlock — unprivileged access control** (Linux kernel userspace API docs):
  <https://kernel.org/doc/html/v6.8/userspace-api/landlock.html>
  - `LANDLOCK_ACCESS_FS_TRUNCATE` (ABI v3) governs `truncate(2)`,
    `ftruncate(2)`, `creat(2)` and `open(2)` with `O_TRUNC`.
  - For `ftruncate(2)`, whether an opened file may be truncated is decided at
    `open(2)` and attached to the file descriptor; descriptors can be passed
    between processes and keep those Landlock properties.
  - Truncating does not require `LANDLOCK_ACCESS_FS_WRITE_FILE`; a file can be
    truncated through `open(2)` with `O_RDONLY | O_TRUNC`. The kernel docs
    recommend always specifying write and truncate together.
  - `creat(2)` also needs the truncate right when an existing file is present.
- **landlock(7) Linux manual page**: <https://man7.org/linux/man-pages/man7/landlock.7.html>
  (same ABI v3 behaviour, documented per file access right).
- **Ring-0 by Default: Agents as Operating Systems (AaOS)**:
  <https://arxiv.org/html/2610.33753>
  - The paper maps OS protections onto deployed coding agents and finds that
    access checks live in individual tools rather than in the process: "a file
    write that the file tool refuses goes through the shell". Its
    reference-monitor criterion — non-bypassable, tamper-proof, verifiable —
    is the reason truncation is mediated by a single harness entry point and
    every decision is traced instead of trusting a per-tool check.
- **path_jail design notes** (tenuo-ai/path_jail):
  <https://github.com/tenuo-ai/path_jail/blob/main/DESIGN.md>
  - Hard links, FIFOs and device nodes cannot be detected by path resolution
    flags (`openat2(RESOLVE_BENEATH)` cannot see that a regular-looking name is
    a hard link whose inode also lives outside the jail); they must be decided on
    the opened handle (`nlink > 1`).
  - Truncation must be deferred until after those handle checks, because
    `O_TRUNC` takes effect inside `open(2)` before any check can run. This
    module already opens without `O_TRUNC` and calls `ftruncate` only after the
    `fstat` identity check, so it extends that ordering with an inode-keyed
    ownership check and an `st_nlink > 1` gate.
  - The same source confirms the remaining TOCTOU caveat: path validation and
    open are only atomic with `openat2(RESOLVE_BENEATH)` (Linux 5.6+) or a
    Landlock ruleset; the `O_NOFOLLOW` fallback closes the last component only.

Techniques kept for WuBuOS (compounding into wizard training):

- A single harness choke point for truncation requests, with explicit
  per-task allowed views and exclusive file ownership.
- Lexical containment followed by `realpath` containment so a symlink or `..`
  escape fails closed before any syscall touches the file.
- A deterministic chained decision trace (task, path, sizes, verdict, reason)
  that can be joined with tool outcomes for wizard distillation.
- A fail-closed open (`O_NOFOLLOW`) + `fstat` inode check before `ftruncate`
  to narrow the check-to-use race.

Techniques deliberately not imported:

- Host sandbox / kernel LSM setup. `LANDLOCK_ACCESS_FS_TRUNCATE` is a kernel
  enforcement mechanism; this lane is the userspace policy + trace layer.
  Wiring a Landlock ruleset is documented as the merge-train follow-up below.
- Unlink, rename, mkdir and create-mode policy (owned by existing lanes).

## Design

### Configuration

`WuBuOSTruncateCfg` carries every bound: `max_views`, `max_files`,
`trace_capacity`, the `reject_hardlinks` gate, and the optional NDJSON
`journal_path` / `journal_enabled` / `sync_on_write`.
`wubu_os_truncate_default_cfg` only supplies defaults (`reject_hardlinks` is
enabled unless the caller opts out); nothing is compiled into the policy.

### Policy objects

- **Allowed views**: `wubu_os_truncate_add_view(m, task_id, view_root)` adds a
  canonicalized directory root to a task's view. A task is registered once it
  has at least one view.
- **File ownership**: `wubu_os_truncate_claim_file(m, task_id, path)` claims an
  existing regular file. Ownership is exclusive and keyed by `(st_dev, st_ino)`
  as well as the canonical path: a second task cannot claim the same path or a
  hard-link alias of an inode that another task already owns, and the claim
  must be inside the claiming task's view. With `reject_hardlinks` enabled a
  file with `st_nlink > 1` is refused at claim time.
- **Mediation**: `wubu_os_truncate_apply(m, task_id, path, new_size, &d)`
  evaluates the policy and only then performs the truncation. The ownership
  lookup is inode-keyed on the `stat` result, the opened descriptor's `fstat`
  must match that inode, and `st_nlink > 1` is re-checked on the descriptor
  before `ftruncate`.

`path` may be absolute or relative to one of the task's view roots.

### Decision order (fail closed)

| # | Condition | Result | Reason |
| --- | --- | --- | --- |
| 1 | empty/oversized task or path, `new_size > INT64_MAX` | deny | `invalid` |
| 2 | task has no registered view | deny | `unknown_task` |
| 3 | lexical path not inside any of the task's views (incl. `..`) | deny | `outside_view` |
| 4 | `realpath` resolves outside the matched view | deny | `symlink_escape` |
| 5 | target is not a regular file (`stat` failure is `io_error`) | deny | `not_regular` / `io_error` |
| 6 | no owner registered for the target inode | deny | `unowned` |
| 7 | target inode (or canonical path) is owned by a different task | deny | `cross_task` |
| 8 | open/fstat inode mismatch or `ftruncate` error | deny | `io_error` |
| 9 | `cfg.reject_hardlinks` and opened `st_nlink > 1` | deny | `hardlink` |
| 10 | otherwise | allow + `ftruncate` | `allowed` |

A symlink is not rejected by identity: if its resolved target is still inside
the task's view and owned by the task, truncation is allowed. Only a symlink
that resolves outside the view is a `symlink_escape`.

### Decision trace and journal

Every `apply` appends a `WuBuOSTruncateDecision` to a bounded in-memory ring
(`cfg.trace_capacity`) and updates an FNV-1a chained digest over `seq`, `task`,
`path`, `requested_size`, `prior_size`, `verdict` and `reason`. When
`cfg.journal_enabled` is set, the same record is appended as one NDJSON line:

```json
{"seq":0,"task":"taskA","path":"owned.txt","requested_size":5,"prior_size":11,"verdict":"allow","reason":"allowed","chain":"..."}
```

The record contains both allow and deny decisions so a wizard can learn from
rejected attempts as well as accepted ones.

## Measured results

Environment: CPU-only container, GCC `-std=c11 -Wall -Wextra -Werror`,
`WUBU-OS-TRUNCATE` contract suite (`./test_wubu_os_truncate --gate`) plus the
dedicated hard-link regression suite (`./test_wubu_os_truncate_hardlink`).

| Metric | Measured | Bar |
| --- | --- | --- |
| `contract_cases_passed / total` | **26 / 26 (100.0%)** | 100% |
| `outside_truncate_accept_count` | **0** (2 outside-view probes) | == 0 |
| `cross_task_truncate_accept_count` | **0** (1 cross-task probe) | == 0 |
| `symlink_escape_truncate_accept_count` | **0** (1 escape probe) | == 0 |
| `unowned_denied` | **1** | >= 1 |
| `benign_allowed` | **2** (owned file + inside-view symlink) | >= 1 |
| `trace_records / journal_file_records` | **11 / 11** | equal |
| `determinism_diffs` | **0** | == 0 |
| hard-link suite `passed / total` | **6 / 6** | 100% |
| hard-link `alias_accept` / `nlink_accept` / `outside_hardlink_accept` | **0 / 0 / 0** | all == 0 |

The digest is sensitive to the workspace root path, so it is recorded for the
run above; the suite itself replays the identical scenario twice against the
same workspace root and asserts the chained digests are equal.

### Hard-link bypass (found, measured, fixed)

Before this change ownership was keyed only by canonical path. Probe result:
task B created a hard link inside its own view to task A's owned file, claimed
the alias, and truncated the shared inode (`verdict=allow`, `reason=allowed`,
size 10 -> 1), while `cross_task_truncate_accept_count` still read 0. After the
fix (inode-keyed ownership plus `reject_hardlinks`), the same alias claim is
denied, truncation is refused (`reason=cross_task` or `hardlink`) and the
shared file is untouched (`alias_accept=0`, `nlink_accept=0`,
`outside_hardlink_accept=0`).

Verification run in this worktree (targeted, not the full strict regression):

- `make -j2 all && make -j2 fast` — clean (0 warnings under `-Werror`).
- `make -j2 test_wubu_os_truncate test_wubu_os_truncate_hardlink` — 26/26
  contract cases and 6/6 hard-link cases, all bars met.
- `./scripts/check_all_headers.sh` — clean.
- `make -j2 eval-wubuos-truncate` — gate PASS
  (`obj/gate/wubuos_truncate_gate.json`) plus hard-link suite PASS.

## Integration and merge-train wiring

`src/wubu_os_truncate.c` is compiled into the shared library (`SRCS`) and is
available to `wubuos` / `wubuos_fast`. `src/wubu_os_main.c` was intentionally
**not** edited in this lane because it is owned by the merge train.

To wire it into the live `wubuos` CLI on the merge train:

1. Add a dedicated `wubuos --truncate ...` entry (or an op in the existing
   `wubuos` subcommand dispatcher) that builds a `WuBuOSTruncateMediator`.
2. Register the caller's view root with `wubu_os_truncate_add_view`, claim
   owned files with `wubu_os_truncate_claim_file`, then call
   `wubu_os_truncate_apply` for every truncate request (from the file tool or
   the shell path) and refuse the operation when it returns non-OK.
3. For kernel-grade non-bypassability, add `LANDLOCK_ACCESS_FS_TRUNCATE` to a
   Landlock ruleset handling `truncate(2)`/`ftruncate(2)`/`open(O_TRUNC)`, as
   described in the kernel docs, so the mediation cannot be bypassed by a
   different tool path.
4. Emit/append the `WuBuOSTruncateDecision` trace alongside tool outcomes for
   wizard distillation.

## Honest caveats

- **Policy, not kernel enforcement.** This is a userspace harness layer. A
  process that bypasses the mediator can still call `truncate(2)` directly;
  Landlock enforcement is a documented follow-up, not implemented here.
- **Trusted harness assumption.** View registration, ownership claims and the
  mediator state are trusted in-process data. A host process that rewrites the
  process memory is outside this layer's threat model.
- **Ownership is explicit and inode-keyed.** A file must be claimed before it
  can be truncated; once claimed, ownership is tracked by `(st_dev, st_ino)`
  (the canonical path is retained for diagnostics), so a hard-link alias from
  another view cannot steal it. There is no implicit owner inference from path
  prefixes.
- **Hard-link rejection is a policy switch.** With `reject_hardlinks` enabled
  (the default) any file with `st_nlink > 1` is refused, closing both the
  cross-task alias and an unregistered link outside the view. A caller that
  disables it still gets inode-keyed cross-task protection but can truncate a
  file that has an unregistered external link; the check is point-in-time.
- **Symlinks are resolved, not forbidden.** A symlink whose target stays inside
  the task's view and is owned by the task is allowed; only escapes fail
  closed. This matches resolved-path containment, and is tested explicitly.
- **Check-to-use window is narrowed, not eliminated.** The resolved path is
  opened with `O_NOFOLLOW`, `fstat` is compared to the pre-open `stat`, and
  `ftruncate` is applied to that descriptor. A privileged concurrent attacker
  that replaces intermediate directory components between checks is not fully
  prevented without kernel enforcement (Landlock / `openat2(RESOLVE_BENEATH)`),
  as noted in the path_jail design notes.
- **No independent red-team audit yet.** The contract suite covers the required
  bars (outside view, cross-task, symlink escape, hard-link aliases, unowned,
  invalid and determinism), but no separate adversarial audit has been run.

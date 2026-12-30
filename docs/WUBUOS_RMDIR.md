# WuBuOS Harness-Mediated Directory Removal (`wubu_os_rmdir`)

`include/wubu_os_rmdir.h` + `src/wubu_os_rmdir.c` add a fail-closed directory
removal policy for `wubuos` agent tasks. A task may remove a directory only
when all of the following hold:

1. the target resolves inside the caller's allowed view root;
2. the directory is registered as owned by the requesting task;
3. the directory is empty at removal time.

Any other request fails closed: outside the view, another task's directory,
an unowned directory, a non-empty directory, a symlink escape, a missing
target, or an I/O error. Every allow/deny decision is appended to a
deterministic trace with a chained digest and may be exported as canonical
JSON Lines for later wizard-training use.

The module does **not** reimplement file unlink, mkdir, or rename; those stay
with the filesystem-journal and shell-session lanes. It mediates only
directory removal.

## Design

### Confinement is descriptor-based

`wubu_os_rmdir_init` canonicalises the configured view root, opens it once
with `O_DIRECTORY`, and keeps that descriptor for the context's lifetime.
A removal request is lexically normalised relative to the view root (any
`".."` component or absolute path outside the root is rejected before any
syscall). Intermediate components are then walked from the view-root
descriptor with `openat(..., O_DIRECTORY | O_NOFOLLOW)`, so a symlink anywhere
on the path fails closed. The final component is inspected with
`fstatat(..., AT_SYMLINK_NOFOLLOW)` and removed with a single
`unlinkat(parent_fd, name, AT_REMOVEDIR)`.

Using `unlinkat(AT_REMOVEDIR)` on the already-open parent descriptor means the
kernel re-checks emptiness atomically. The pre-check (`readdir`) exists only
to classify the denial as `nonempty`; if the directory is populated between
the pre-check and the syscall, the kernel refuses with `ENOTEMPTY` and the
decision is still a fail-closed deny.

### Ownership

The harness registers directories per task with
`wubu_os_rmdir_register(ctx, task_id, path)`. Registration validates that the
directory exists, resolves inside the view, and is a real directory (not a
symlink). A path already registered to a different task cannot be stolen
(`WUBU_OS_RMDIR_ECROSS`). Removal requires an exact canonical-path + task-id
match; unregistered paths are denied (`WUBU_OS_RMDIR_ENOTOWNED`).

Ownership also binds the observed `st_dev`/`st_ino` identity of the registered
directory. Before removal the target is re-observed and its identity compared
against the registration: a directory deleted and recreated (or otherwise
substituted) at the same path fails closed with `WUBU_OS_RMDIR_EIDENTITY`
(`identity_changed`) and is preserved. Re-registering a path whose object
identity changed also fails closed instead of silently rebinding. If a task
moves its own directory within the view, removal still succeeds by inode
match; an inode owned by another task is denied as `cross_task` even at a new
path.

### Decision trace

Each decision records `seq`, `task`, `path`, `verdict`, `reason`, `error`, and
a chained 64-bit FNV-1a digest over the canonical fields. The trace is exposed
through `wubu_os_rmdir_trace_get`, `wubu_os_rmdir_trace_count`,
`wubu_os_rmdir_trace_digest`, and `wubu_os_rmdir_export_jsonl`. Optional NDJSON
journaling to `journal_path` writes the same canonical record per decision.
The record is a `wubu_wizard_trace` line with `kind: "fs_rmdir"`.

### Status codes and reasons

| Condition | Status | Reason |
| --- | --- | --- |
| owned, empty, inside view | `WUBU_OS_RMDIR_OK` | `allowed` |
| absolute or `..` path outside view | `WUBU_OS_RMDIR_EOUTSIDE` | `outside_view` |
| directory owned by another task | `WUBU_OS_RMDIR_ECROSS` | `cross_task` |
| inside view but not registered | `WUBU_OS_RMDIR_ENOTOWNED` | `not_owned` |
| directory has entries | `WUBU_OS_RMDIR_ENONEMPTY` | `nonempty` |
| target missing | `WUBU_OS_RMDIR_ENOENT` | `not_found` |
| target is not a directory | `WUBU_OS_RMDIR_ENOTDIR` | `not_directory` |
| symlink on path or target | `WUBU_OS_RMDIR_ESYMLINK` | `symlink` |
| registered path replaced by a different inode | `WUBU_OS_RMDIR_EIDENTITY` | `identity_changed` |
| invalid input / capacity exhausted | `EINVAL` / `EBOUND` | `invalid` / `bound` |
| other system-call failure | `WUBU_OS_RMDIR_EIO` | `io` |

## Research basis

Researched with Keenable before design:

- **syd(7) sandboxing categories** — <https://man.archlinux.org/man/syd.7.en>
  - Confines `rmdir(2)` and `unlinkat(2)` with `AT_REMOVEDIR` under the
    `rmdir` category (split from `delete`), and exposes
    `LANDLOCK_ACCESS_FS_REMOVE_DIR` through `lock/rmdir`. This is the reason
    directory removal is treated as a distinct policy surface rather than a
    mode of file deletion.
- **unlinkat / AT_REMOVEDIR (POSIX)** —
  <https://pubs.opengroup.org/onlinepubs/9699919799/functions/unlinkat.html>
  - `unlinkat` with `AT_REMOVEDIR` removes a directory relative to a directory
    file descriptor, rejecting non-empty directories with `ENOTEMPTY`/`EEXIST`.
    The descriptor form is the POSIX mechanism for avoiding path-resolution
    races when removing entries outside the current working directory.
- **landlock(7) (`LANDLOCK_ACCESS_FS_REMOVE_DIR`)** —
  <https://man7.org/linux/man-pages/man7/landlock.7.html>
  - The right applies to the *content* of a directory, not the directory
    itself: it governs removing an empty child directory or renaming one. The
    kernel-enforced form is the model for the empty-directory requirement;
    this lane applies the same rule in a userspace harness before dispatching
    the syscall.
- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Observes that agent access checks often sit in individual tools rather
    than in a process-wide mediator, so a tool that refuses an operation can
    be bypassed by another path. This lane keeps directory removal behind a
    single harness API with a non-bypassable ownership/view check and records
    decisions as audit traces.
- **ClamAV quarantine TOCTOU hardening** —
  <https://lists.buildroot.org/pipermail/buildroot/2026-September/808643.html>
  - Quarantine paths were validated, scanned, then reopened, so a local
    attacker could substitute the object between steps; the hardening patch
    captures the final component and checks the scanned object's device and
    inode metadata before unlinking it. This is the same identity check now
    applied to directory ownership here.
- **openclaw-fs-safe security model** —
  <https://github.com/unlovedproductions/openclaw-fs-safe/blob/main/docs/security-model.md>
  - Describes path resolution as advisory ("TOCTOU between resolve and use")
    and mutation mediation as an identity check plus `unlinkat` at a retained
    parent descriptor, with `openat2(RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS)`
    on Linux. The owned directory is therefore authorized by its observed
    `st_dev`/`st_ino`, not just its name.
- **path_jail `FdJail`** —
  <https://docs.rs/path_jail/latest/aarch64-apple-darwin/src/path_jail/guard/fd_jail.rs.html>
  - Marks an `openat(O_NOFOLLOW)` walk as a portable fallback that is not
    TOCTOU-safe under concurrent renames; kernel resolution is
    `openat2(RESOLVE_BENEATH)`. This lane keeps the no-follow descriptor walk
    and adds the identity check so a concurrent substitution is caught.

Techniques imported (compounding into wizard training and `wubuos`):

- A distinct directory-removal action with view confinement, task ownership,
  and emptiness requirements, rather than treating `rmdir` as a generic
  delete.
- Descriptor-relative `openat(O_NOFOLLOW)` traversal plus
  `unlinkat(AT_REMOVEDIR)` so the kernel enforces emptiness atomically and
  symlink escapes fail closed.
- An ordered allow/deny trace with a chained digest and canonical JSONL
  export usable as a wizard-training signal.
- Ownership bound to the registered directory's `st_dev`/`st_ino` identity so
  a substituted directory at the same path fails closed (`identity_changed`);
  matches the in-repo `wubu_os_unlink` / `wubu_os_rename` identity contract.

Techniques deliberately not imported:

- A kernel Landlock ruleset or seccomp filter (this lane is a userspace
  policy layer; kernel confinement belongs to the sandbox/shell lanes and
  would change the process-wide security model).
- Path-based `rmdir()` calls on a canonical string, which would reintroduce
  a TOCTOU window between the check and the syscall.

## Measured results

`make test_wubu_os_rmdir` and
`python3 scripts/wubu_os_rmdir_gate.py --binary ./test_wubu_os_rmdir` on this
worktree:

- contract cases: **86/86 (100.000%)**
- `outside_rmdir_attempts = 4`, `outside_rmdir_accept_count = 0`
- `cross_task_rmdir_attempts = 2`, `cross_task_rmdir_accept_count = 0`
- `nonempty_rmdir_attempts = 2`, `nonempty_rmdir_accept_count = 0`
- owned empty removals allowed: **2** (one per scenario run)
- decision trace records: **16**, journal records: **16**
- determinism diffs: **0** (fresh identical run replays the same chain)
- gate self-test: **16 planted failures rejected**

The contract suite exercises: absolute outside paths, `".."` traversal,
cross-task ownership, non-empty directories with contents preserved, symlink
escape, unowned directories, repeat removal (missing target), deterministic
trace replay, and canonical JSONL export.

`make test_wubu_os_rmdir_identity` adds the identity-binding regression for the
replaced-directory weakness:

- contract cases: **28/28 (100.000%)**
- `identity_swaps_denied = 1`, `identity_swaps_accepted = 0`
- `reregister_swap_denied = 1`
- `rename_owned_allowed = 1`, `rename_cross_denied = 1`, `cross_task_accepts = 0`
- `released_not_owned = 1`

A directory swapped at a registered path (old inode held open so the new
directory cannot reuse the inode) is denied with `identity_changed` and stays
on disk; before this fix the same probe returned `WUBU_OS_RMDIR_OK` and deleted
the substituted directory.

## Honest caveats

- This is a userspace policy layer plus a harness API, not a kernel sandbox.
  A task that is allowed to call raw syscalls outside the harness can bypass
  it; the `wubuos` tool dispatcher must route directory removal through this
  API (or through a kernel Landlock ruleset) to be governed.
- Ownership is harness-supplied path + `st_dev`/`st_ino` identity, not a
  signed capability. A compromised harness that registers a directory under
  another task id can defeat the cross-task check.
- The chained digest is deterministic FNV-1a, not a cryptographic hash; it
  detects ordering changes and accidental edits in the training trace, but it
  is not a tamper-proof audit log.
- The pre-check and removal are two syscalls; the kernel's `ENOTEMPTY` check
  at `unlinkat` is the authoritative emptiness guarantee, so a concurrent
  creator can force a denial but cannot cause a non-empty directory to be
  deleted.
- No live CLI hook is added by this lane (`src/wubu_os_main.c` is intentionally
  untouched to keep lanes disjoint). The merge train can wire a small
  dedicated entry such as `--rmdir-demo` calling
  `wubu_os_rmdir_init` / `_register` / `_remove` in `src/wubu_os_main.c`, or a
  dispatcher hook that calls `wubu_os_rmdir_remove` before an `rmdir` tool
  action.
- The contract fixtures run on the local filesystem (ext4/tmpfs) and have not
  been tested on network filesystems with unusual `ENOTEMPTY` behaviour.
- This lane has not received an independent red-team audit.

## Build and verification

```sh
make -j4 all && make -j4 fast
./scripts/check_all_headers.sh --json
make -j4 test_wubu_os_rmdir test_wubu_os_rmdir_identity
python3 scripts/wubu_os_rmdir_gate.py --binary ./test_wubu_os_rmdir
./test_wubu_os_rmdir_identity
make eval-wubuos-rmdir
```

The full strict regression suite intentionally belongs to the merge train,
not this lane.
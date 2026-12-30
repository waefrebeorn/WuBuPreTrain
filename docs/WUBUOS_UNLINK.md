# WuBuOS Harness-Mediated Unlink and File-Deletion Policy

`include/wubu_os_unlink.h` + `src/wubu_os_unlink.c` implement the `wubuos`
unlink policy subsystem. File deletion is mediated by the harness: a task may
unlink a name only when the name resolves inside that task's own allowed view
and the target is a regular file the same task owns. An outside path, another
task's file, an identity-swapped file, a directory, or a path that traverses
an escaping symlink fails closed and leaves the filesystem untouched. Every
allow/deny decision is appended to an ordered, chained decision trace that can
be consumed later as a wizard-training signal.

A check-then-unlink sequence is not atomic: a writer in the leaf's parent
directory can swap a different object into the name between the identity check
and the `unlinkat(2)`. With a harness-owned private capture directory
configured (`cfg.quarantine_enabled`) the leaf is moved into that directory by
an atomic `renameat(2)`, re-verified there, and only then unlinked inside the
private directory, which closes that window.

The module is self-contained and deliberately does not re-implement rename
policy, symlink creation, hard-link policy, temporary-file creation, or general
path revalidation. Those live in their own lanes.

## Deliverables

| Deliverable | Where |
| --- | --- |
| Allow unlink only for an owned regular file inside the caller's view | `wubu_os_unlink_execute`, `wubu_os_unlink_check` |
| Reject outside paths, cross-task files and escaping symlinks (fail closed) | anchored `openat`/`fstatat` walk + ownership table |
| Close the leaf-swap race with a private capture directory | `cfg.quarantine_path`, `capture_unlink`, `renameat(2)` + identity re-check |
| Deterministic decision trace | `WuBuOSUnlinkDecision`, `wubu_os_unlink_trace_get`, chained `trace_digest` |
| Optional NDJSON wizard-training trace | `WuBuOSUnlinkCfg.journal_path` / `journal_enabled` |
| Contract suite + numeric gate | `tests/test_wubu_os_unlink.c`, `scripts/wubu_os_unlink_gate.py`, `make eval-wubuos-unlink` |
| Leaf-swap race regression | `tests/test_wubu_os_unlink_capture.c`, `make test_wubu_os_unlink_capture` |
| Measured results and caveats | this document |

## Research basis

Researched with Keenable (`/home/box/.cargo/bin/keenable search` / `fetch`):

- **syd(7) — sandboxing overview** — <https://man.archlinux.org/man/syd.7.en>
  - Separates the `delete` category (`unlink(2)`, `unlinkat(2)` without
    `AT_REMOVEDIR`) from the `rmdir` category (`rmdir(2)`, `unlinkat(2)` with
    `AT_REMOVEDIR`). This is why the lane rejects directories outright and
    calls `unlinkat(..., 0)` only.
  - Documents `lock/delete`, which maps to Landlock's
    `LANDLOCK_ACCESS_FS_REMOVE_FILE`, showing that confinement is expressed on
    the containing directory's content, not on the file itself.
- **Landlock — `LANDLOCK_ACCESS_FS_REMOVE_FILE`** —
  <https://man7.org/linux/man-pages/man7/landlock.7.html> and
  <https://docs.kernel.org/userspace-api/landlock.html>
  - `REMOVE_FILE` governs "unlink (or rename) a file" and is granted on the
    directory that contains the entry. Confinement is therefore directory
    anchored; a policy that only checks the leaf path string is insufficient.
- **openat2(2) — `RESOLVE_BENEATH` / `RESOLVE_IN_ROOT`** —
  <https://man7.org/linux/man-pages/man2/openat2.2.html>
  - Kernel path resolution can be confined beneath a starting directory
    descriptor. We adopt the anchored-descriptor idea directly with portable
    `openat(..., O_NOFOLLOW)` per-component walks rather than relying on a
    newer syscall being available or honored.
- **FreeBSD-SA-26:42.unlinkat / CVE-2026-49421** —
  <https://freebsd.org/security/advisories/FreeBSD-SA-26%3A42.unlinkat.asc>
  - `AT_RESOLVE_BENEATH` was accepted by `unlinkat(2)`/`funlinkat(2)` but
    silently dropped before the path lookup, letting a caller delete above the
    starting directory. This is the direct motivation for walking and
    `lstat`-checking each component ourselves instead of trusting a single
    containment flag.
- **Sticky-directory deletion semantics** —
  <https://en.wikipedia.org/wiki/Sticky_bit> and
  <https://novasafe.io/blog/linux-sticky-bit-and-shared-directory-security>
  - In a sticky directory only the file owner, directory owner, or a
    privileged process (`CAP_FOWNER`, root) may unlink an entry. We keep the
    same ownership-shaped rule at the harness level but make it explicit and
    per-task (`task_id` + claimed device/inode) instead of relying on host UID
    collisions between agent tasks.
- **ClamAV quarantine TOCTOU hardening (Buildroot patch review)** —
  <https://lists.buildroot.org/pipermail/buildroot/2026-September/808643.html>
  - Describes the private-capture pattern adopted here: "remove captures the
    final path component into a private directory before deleting it. Device
    and inode metadata from the scanned file are checked before unlinking",
    and "Mismatched private captures are restored only when the platform
    supports no-replace rename. That conservative behavior avoids hiding a
    replacement object when a writable directory races the action path."
    The capture directory is opened and pinned once so later operations are
    relative to the validated descriptor.
- **Secure-File-Shredder** — <https://github.com/osmankaankars/Secure-File-Shredder>
  - A worked example of the same sequence: "atomically moves it into the
    pinned quarantine directory, verifies the moved identity, then unlinks it
    inside that directory", with the quarantine directory's own identity
    checked against the opened descriptor before use.
- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Argues that deployed agents behave as operating systems but lack the
    protections, and that a defense must be a reference monitor outside the
    model (non-bypassable, tamper-proof, verifiable). The harness-owned
    ownership table, fail-closed decision trace and explicit unlink entry point
    are designed to sit at that boundary.

Techniques kept (compounding into wizard training and `wubuos`):

- Directory-anchored resolution with an `O_NOFOLLOW` per-component walk.
- The sticky-bit ownership spirit: a task may only delete entries it owns.
- A deterministic, chained allow/deny trace (also emitted as NDJSON) that pairs
  with tool outcomes for wizard-training data.
- A strict separation between file unlink and directory removal.

Techniques deliberately not imported:

- Kernel Landlock/seccomp enforcement (owned by the host sandbox / shell
  session lane; this module is a userspace policy layer).
- A syscall-intercept daemon or FUSE mount.
- Rename, symlink creation, hard-link and temp-file policy (separate lanes).

## Design

### Configuration and limits

`WuBuOSUnlinkCfg` carries every structural limit:

| Field | Meaning |
| --- | --- |
| `max_tasks` | maximum registered task views |
| `max_owned_files` | maximum live ownership claims |
| `trace_capacity` | retained decision-trace ring slots |
| `journal_path` | optional NDJSON destination for training traces |
| `journal_enabled` | mirror decisions to `journal_path` |
| `sync_on_write` | `fsync` after each journal record |
| `quarantine_path` | optional private capture directory (same filesystem) |
| `quarantine_enabled` | route allowed unlinks through the capture directory |

No threshold or policy limit is compiled into the engine. The default config is
a convenience only; every field is caller-overridable.

### Allowed view

`wubu_os_unlink_task_register(engine, task_id, view_root)` canonicalizes the
view root with `realpath(3)` and opens it once with
`O_RDONLY | O_DIRECTORY | O_CLOEXEC`. That descriptor anchors every later
resolution. Inputs may be absolute (must land inside the view) or relative
(rooted at the view). Paths are lexically normalized first; `..` may not ascend
above the view root, and an absolute path outside the view is denied with
`WUBU_OS_UNLINK_EOUTSIDE`.

### Symlink policy

Resolution never follows a symlink:

- Each intermediate component is `fstatat(..., AT_SYMLINK_NOFOLLOW)`-checked
  and opened with `O_NOFOLLOW | O_DIRECTORY`. A symlink component yields
  `WUBU_OS_UNLINK_ESYMLINK` (`symlink_escape`).
- The leaf is inspected with `AT_SYMLINK_NOFOLLOW`. A leaf symlink whose target
  resolves outside the view is denied as `symlink_escape`; a leaf symlink whose
  target stays inside the view is denied as `not_regular`.

This is stricter than strictly necessary for the leaf (unlink never follows the
leaf), but it is fail-closed and keeps the behavior deterministic.

### Ownership and identity

The harness records ownership with
`wubu_os_unlink_task_claim(engine, task_id, path)`:

- the path must resolve inside the task's view to an existing regular file;
- the claim binds the task id, normalized absolute path, and the observed
  `st_dev`/`st_ino` identity;
- a path already claimed by another task fails with `EOWNED`; a duplicate claim
  fails with `EDUP`.

Before an unlink is allowed the leaf is re-observed and its identity is compared
against the claim. A swapped file at the same path fails with
`WUBU_OS_UNLINK_ECHANGED` (`identity_changed`). A path owned by another task is
denied with `WUBU_OS_UNLINK_ECROSS` (`cross_task`), including hard-link aliases
of another task's inode. A file inside the view that no task owns is denied with
`WUBU_OS_UNLINK_ENOTOWNED` (`not_owned`).

### Leaf-swap race and the private capture directory

The decision and the unlink are two separate steps, so without help a writer in
the leaf's parent directory can swap a different object into the name between
the `fstatat(..., AT_SYMLINK_NOFOLLOW)` identity check and the
`unlinkat(2)` call. That window is real and reproducible: a fork-based
exchanger (`renameat2(..., RENAME_EXCHANGE)`) swapping the claimed leaf with an
unclaimed neighbour caused the unclaimed inode to be deleted in **5 of 5** runs
of the baseline harness.

`wubu_os_unlink_execute` closes it when `cfg.quarantine_enabled` is set:

1. `wubu_os_unlink_init` opens `cfg.quarantine_path` with
   `O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW` and verifies the opened
   descriptor is the configured directory (`st_dev`/`st_ino` against `stat`).
   A missing directory, a regular file or a symlink fails closed with
   `WUBU_OS_UNLINK_EQUARANTINE`.
2. An allowed leaf is moved into the private directory with
   `renameat(parent_fd, leaf, quarantine_fd, token)`.
3. The captured object is `fstatat`-checked *there* for `S_ISREG` and the
   claimed `(st_dev, st_ino)` before it is unlinked inside the private
   directory.
4. A captured object that does not match is put back with
   `renameat2(..., RENAME_NOREPLACE)` and the decision is denied as
   `identity_changed`. On platforms without a no-replace rename the captured
   object is left in the private directory rather than risk clobbering an
   object that raced into the leaf name.

The token is derived from the engine's monotonic decision sequence
(`wubu.<seq>`), so the trace stays deterministic. The quarantine directory must
be on the same filesystem as the views; a cross-device capture fails closed
with `WUBU_OS_UNLINK_EIO`. Stats `capture_unlinks`, `capture_mismatches` and
`capture_restores` expose the capture path.

### Trace

Every `check`/`execute` call records one `WuBuOSUnlinkDecision`:

- monotonic `seq`, `task_id`, known `owner_task`, `verdict`, `reason`,
  `applied`, normalized `path`, view-relative path, and `chain_digest`;
- `chain_digest` is an FNV-1a chain over the decision fields and relative path;
- the ring buffer is bounded by `trace_capacity`; evicted records increment
  `trace_dropped`;
- when journaling is enabled, one JSON object per line is appended to
  `journal_path` with the same fields.

No timestamps, random values, or pointer addresses enter the trace, so two runs
over the same fixture produce the same digest.

## Measured results

Measured on this worktree with `make test_wubu_os_unlink` and the ASan+UBSan+LSan
build (`test_wubu_os_unlink_san`):

| Metric | Result |
| --- | --- |
| contract cases | **34/34 (100.0%)** |
| `outside_unlink_accept_count` | **0** (2 outside attempts denied) |
| `cross_task_unlink_accept_count` | **0** (1 cross-task attempt denied) |
| `symlink_escape_unlink_accept_count` | **0** (2 symlink-escape attempts denied) |
| benign owned unlink | 1 allowed, 1 removed from disk |
| trace records / journal records | 14 / 14 |
| `determinism_diffs` | **0** |

Leaf-swap race before/after (200-cycle fork-based `RENAME_EXCHANGE` harness,
claimed leaf swapped with an unclaimed decoy):

| Metric | Before (`quarantine_enabled=false`) | After (`quarantine_enabled=true`) |
| --- | --- | --- |
| unclaimed decoy inodes unlinked | **1 per run, 5/5 runs** | **0** (5/5 runs) |
| race attempts per run | — | 90k–310k |
| captured objects rejected by identity check | — | 24–61 per run |
| `race_decoy_unlinks` gate metric | n/a | **0** |

Covered by `tests/test_wubu_os_unlink_capture.c`: **25/25** contract cases
including capture configuration validation, capture-path fail-closed init,
benign capture unlink, check-only no-move, identity swap, outside/cross-task/
symlink-escape/directory denials, determinism and the race regression above.

Re-run the gates with:

```sh
make -j4 test_wubu_os_unlink
python3 scripts/wubu_os_unlink_gate.py --binary ./test_wubu_os_unlink
make eval-wubuos-unlink
make -j4 test_wubu_os_unlink_capture
./test_wubu_os_unlink_capture --gate
```

## Merge-train wiring note

This lane deliberately does **not** edit `src/wubu_os_main.c`, `src/wubu_main.c`,
or the running symlink/rename lanes. The merge train can wire a small live CLI
hook in `wubu_os_main.c` if desired:

1. Parse a dedicated flag (for example `--unlink-policy-dir <dir>` and
   `--unlink-policy-own <task>:<relpath>`).
2. Build a `WuBuOSUnlinkCfg` from the existing CLI/config plumbing (no literal
   limits) and call `wubu_os_unlink_init`.
3. Register a task view with `wubu_os_unlink_task_register`, claim the files the
   harness created for that task with `wubu_os_unlink_task_claim`, and route
   every task deletion request through `wubu_os_unlink_execute`.
4. Print the decision trace digest and record counts as JSON in the same style
   as the other `wubuos` gate JSON reports.

Until such a hook exists, agents must call the library API (or the C contract
binary) for the policy to apply.

## Honest caveats

- **Userspace policy layer, not a kernel sandbox.** The module is a reference
  monitor only if a dispatcher actually routes every unlink through it. A tool
  that calls `unlink(2)` directly bypasses it; kernel enforcement (Landlock,
  seccomp, mount namespaces) remains the host's responsibility.
- **Leaf-swap race only closed with a capture directory.** Without
  `cfg.quarantine_enabled` the leaf is still `fstatat`-checked and then unlinked
  via the anchored parent descriptor, leaving the check-then-unlink window
  against a writer in the same parent directory. With the capture directory
  enabled the object is moved and re-verified before the unlink; the capture
  directory must be a private, harness-owned directory on the same filesystem
  as the views, and a cross-device capture fails closed.
- **Capture token collisions after a crash.** Capture tokens are derived from
  the per-engine decision sequence so the trace stays deterministic; a stale
  capture left in the private directory by a crash is replaced by the next
  capture that reuses the same sequence number.
- **Local filesystems assumed.** Identity binding uses `st_dev`/`st_ino`. On
  filesystems with unstable inode numbers or network reconnects, claims may need
  to be re-established by the harness.
- **Leaf symlinks are always refused.** This lane does not implement symlink
  deletion inside a view; the symlink-creation lane owns symlink semantics.
- **Directory removal is out of scope.** `unlinkat(2)` is always called without
  `AT_REMOVEDIR`; a directory target is denied with `WUBU_OS_UNLINK_EDIR`.
- **Ownership is harness state.** A task cannot claim files on its own; the
  harness must call `wubu_os_unlink_task_claim` when it creates a file for that
  task. Replacing a claimed file with a new inode requires an explicit
  re-claim, which is intentional fail-closed behavior.
- **No independent red-team audit yet.** The contract suite exercises outside,
  cross-task, symlink-escape, identity-swap, directory and invalid-input
  fixtures, but the module has not received an adversarial audit.
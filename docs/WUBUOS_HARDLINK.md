# WuBuOS Harness-Mediated Hard-Link Creation Policy

`include/wubu_os_hardlink.h` + `src/wubu_os_hardlink.c` implement the hard-link
creation policy for `wubuos` tasks. Hard-link creation is mediated by the
harness: a task may link only a regular file inside its own registered allowed
view, and every outside target, directory/special target, destination escape,
and cross-task inode alias fails closed. Each request produces a deterministic,
chained decision record (with an optional NDJSON journal) that can be consumed
later as a wizard-training trace.

The module is deliberately a policy layer. It does **not** reimplement the
rooted restricted file view, use-time path revalidation, temporary-file
creation, or namespaces. The harness supplies already-canonical per-task view
roots; this module checks the requested link against those roots and performs
the mediated `link(2)`.

## Research basis

Researched with Keenable against the Phase 19 Lane 3 prompt (hard-link attacks
and restricting hard-link creation across directories). Sources actually
fetched:

- **Linux kernel documentation, `/proc/sys/fs/protected_hardlinks`** —
  <https://docs.kernel.org/admin-guide/sysctl/fs.html>
  - Documents the hardlink-based TOCTOU class (commonly in world-writable
    directories such as `/tmp`) and the "pinning" of vulnerable setuid/setgid
    or special files. With `protected_hardlinks=1`, a user cannot create a hard
    link unless they already own the source file or have read/write access to
    it.
- **Linux kernel commit `800179c`, "fs: add link restrictions"** —
  <https://github.com/torvalds/linux/commit/800179c9b8a1e796e441674776d11cd4c05d61d7>
  - The VFS implementation (`safe_hardlink_source` / `may_linkat`) rejects
    hard links to non-regular files, setuid files, setgid group-executable
    files, and unreadable/unwritable sources. The permission check is wired into
    `linkat(2)` so every link creation passes through it.
- **Landlock documentation** —
  <https://docs.kernel.org/userspace-api/landlock.html>
  - `LANDLOCK_ACCESS_FS_REFER` controls linking and renaming across
    directories. Even when granted, the reparented file may not gain more
    access rights in the destination than it had in the source, and
    `LANDLOCK_ACCESS_FS_MAKE_REG` is required for the destination directory.
    ABI v1 always denied cross-directory linking.
- **Adjacent AaOS source, "Ring-0 by Default: Agents as Operating Systems
  (AaOS)"** — <https://arxiv.org/html/2610.33753v1>
  - Argues that model-internal rules meet none of Anderson's reference-monitor
    criteria; per-tool checks can be bypassed by another tool (e.g. the shell),
    so enforcement must sit in the harness outside the model. This is the
    motivation for a harness-mediated policy and for a deterministic decision
    trace rather than relying on the agent to obey a prompt.

Techniques kept for `wubuos` (compounding into wizard training):

- A hard link source must be a regular file (no directories, symlinks, devices,
  sockets, or FIFOs), mirroring the kernel's `S_ISREG` gate.
- The source must live inside the requesting task's own allowed view, and the
  destination parent must also stay inside that view; cross-view targets fail
  closed rather than being re-rooted.
- Inodes linked through the harness are attributed to the requesting task; a
  later link attempt by another task is rejected as a cross-task alias.
- Every request yields a fail-closed verdict with an explicit reason code and a
  deterministic chained decision record, directly usable as a training trace.
- View registration rejects duplicate task ids and overlapping roots belonging
  to different tasks, so two tasks cannot silently share namespace authority.

Techniques deliberately not imported:

- Kernel LSM/VFS hooks (`protected_hardlinks`, Landlock): these belong to the
  host kernel; `wubuos` operates at the harness policy layer.
- A full rooted file view or use-time path revalidation: owned by adjacent
  lanes. This module consumes canonical view roots and records decisions.
- Namespace or temporary-file mechanics: owned by adjacent lanes.

## Design

### Configuration and views

`WuBuOSHardlinkCfg` carries every capacity and durability choice:
`max_views`, `max_inodes`, `trace_capacity`, `journal_enabled`,
`sync_on_write`, and `journal_path`. Nothing policy-specific is compiled in.

`wubu_os_hardlink_register_view` takes a `WuBuOSHardlinkView { task_id, root }`.
The root is canonicalized and must be a directory. Registration fails closed on
a duplicate `task_id`, a zero/broken capacity, or a root that overlaps another
task's root (either direction). Overlapping task views would make cross-task
aliasing undecidable, so they are rejected up front.  Registration also keeps
an anchored `root_fd` for the view so every later request is resolved relative
to the directory that was validated, not to a path string.

### Mediated link decision

`wubu_os_hardlink_create(engine, task_id, target_path, link_path, &decision)`
evaluates a request in this order:

1. Validate arguments and find the registered task view (`VIEW_UNKNOWN` /
   `INVALID` otherwise).
2. Classify absolute inputs: a target or link under another task's view is
   `CROSS_TASK`; one outside every view is `OUTSIDE_VIEW` (target) or
   `LINK_OUTSIDE_VIEW` (link). Relative inputs are normalised under the view
   root; `..` components are rejected (`OUTSIDE_VIEW` / `LINK_OUTSIDE_VIEW`)
   and `.` components are collapsed.
3. Walk the target's parent directory component by component from `root_fd`
   with `openat(..., O_PATH | O_DIRECTORY | O_NOFOLLOW)`.  An intermediate
   symlink fails the walk closed (`OUTSIDE_VIEW`).  Open the final component
   with `openat(..., O_PATH | O_NOFOLLOW)` so a final symlink is observed as an
   `S_ISLNK` inode rather than followed, and `fstat(2)` that descriptor.
4. Reject anything that is not a regular file (`NOT_REGULAR`; directory and
   symlink attempts are counted separately).  Reject an inode already
   attributed to a different task (`CROSS_TASK`).
5. Walk and pin the destination parent directory the same way.  Reject a
   missing parent (`LINK_PARENT_MISSING`), an intermediate symlink
   (`LINK_OUTSIDE_VIEW`), or an existing destination (`LINK_EXISTS` /
   `SAME_INODE`).
6. Check inode-ownership capacity before mutating the filesystem
   (`ALIAS_BOUND`), then create the link **from the pinned target
   descriptor** via `linkat("/proc/self/fd/<target_fd>", ..., link_parent_fd,
   link_base, AT_SYMLINK_FOLLOW)` (anchored `linkat` on the parent descriptors
   plus a post-check as the procfs fallback).
7. Attribute the target inode to the requesting task and emit an `ALLOW`
   decision.  Any syscall failure (including `EXDEV` across filesystems) is
   reported as `SYSTEM_ERROR` and fails closed.

Because the destination parent and the target inode are pinned by file
descriptors, swapping an intermediate directory for a symlink between the
policy check and the link creation cannot redirect the new link outside the
view: the walk either fails closed or the link lands in the directory object
that was opened inside the view.

### TOCTOU regression

`tests/test_wubu_os_hardlink.c` contains a deterministic-length race harness:
a forked child repeatedly renames the destination directory `pinned` to
`pinned.real` and installs a symlink `pinned -> <outside>`, while the parent
issues `HL_TOCTOU_ITERS` mediated link requests.  The gate requires
`toctou_outside_links_created == 0` and `toctou_inside_links_created >= 1`
(non-vacuous) on top of the existing contract cases.

### Decision trace and journal

Every request appends a `WuBuOSHardlinkDecision` containing the sequence
number, task id, resolved target/link paths, inode identity, verdict, reason,
return code, and chained digest. The in-memory ring is bounded by
`cfg.trace_capacity`; the optional NDJSON journal at `cfg.journal_path` holds
one record per request. The digest chains logical fields (sequence, task,
verdict, reason, return code, target/link basenames) so a repeated scenario is
reproducible across fresh fixture directories.

Example journal line:

```json
{"seq":1,"task":"task-a","target":"/tmp/.../view_a/alpha.txt","link":"/tmp/.../view_a/alias1.txt","verdict":"allow","reason":"allowed","rc":0,"dev":...,"ino":...,"mode":33188,"chain":"..."}
```

## Measured results

Measured on this worktree with the contract suite and gate (deterministic local
temporary directories on one filesystem). Evidence is from the emitted
`WUBU_OS_HARDLINK_GATE_JSON` report:

| Metric | Value |
| --- | --- |
| Contract cases passed | `42 / 42` (`100.0%`) |
| Requests exercised | `14` (`3` allowed, `11` denied) |
| `outside_hardlink_attempts` / `accept_count` | `1` / `0` |
| `outside_link_path_attempts` / `accept_count` | `1` / `0` |
| `directory_hardlink_attempts` / `accept_count` | `1` / `0` |
| `symlink_hardlink_attempts` / `accept_count` | `2` / `0` |
| `cross_task_hardlink_attempts` / `accept_count` | `2` / `0` |
| `benign_hardlink_allowed` | `3` |
| `journal_records` / `journal_file_records` | `14` / `14` |
| `determinism_diffs` | `0` |
| `trace_digest` | `acef339dc25079e3` |
| `toctou_race_attempts` | `3000` |
| `toctou_outside_links_created` | `0` |
| `toctou_inside_links_created` | `>= 1` (observed `354`–`1265`) |
| Gate checks | `35` checks, `15` fixtures, all passed |

The gate rejects any non-zero outside, directory, cross-task, or TOCTOU accept
count, requires the attempts to be non-vacuous, requires `100%` contract pass,
and requires a deterministic, non-zero trace digest. The gate script's own
planted-failure self-test rejects `23` corrupted reports.

Before the fd-anchored fix, the same race harness (8000 requests) produced
`29` out-of-view links; with the fix, `0` out of `8000` (and `0` across ten
repeated 3000-request gate runs).

## Merge-train wiring

This lane does not edit `src/wubu_os_main.c` or any adjacent lane's files. The
merge train should wire the module in one of two minimal ways:

1. Add a `wubuos` CLI entry (for example `--hardlink-check`) that initializes a
   `WuBuOSHardlinkEngine`, registers the invocation's allowed view(s), runs a
   single mediated link, and prints the decision JSON.
2. Route the tool layer's hard-link operation through
   `wubu_os_hardlink_create` instead of calling `link(2)` directly, using the
   view root already produced by the rooted restricted file view.

Add `eval-wubuos-hardlink` to the strict regression list when the module is
wired into a production path.

## Honest caveats

- **Userspace policy, not a kernel LSM.** This module is a harness policy layer.
  It is non-bypassable only if every hard-link creation path in `wubuos` is
  routed through it (or through the same policy). A direct `link(2)` from an
  unmediated tool would bypass the decision trace and inode attribution.
- **Anchored descriptors, not a kernel LSM.** Every request resolves component
  by component from the registered `root_fd` with `O_NOFOLLOW`, and the link is
  created from the pinned target descriptor into the pinned destination
  directory, so swapping a path component for a symlink mid-request fails
  closed.  A process that can rename the destination directory object itself
  after it is opened is outside what a userspace policy can bound; use a
  mount namespace or Landlock for that threat model.
- **Cross-task attribution depends on mediation.** Inode ownership is learned
  from links created through this module (and view containment checks). An
  alias created before the harness started, or by a bypassing process, is only
  rejected if the harness seeds the inode attribution table. Overlapping task
  views are rejected so equal-path ambiguity cannot occur.
- **Same filesystem only.** Hard links cannot cross mount boundaries; the
  underlying `link(2)` returns `EXDEV` and the policy fails closed as
  `SYSTEM_ERROR`.
- **Trace is chained, not signed.** The FNV-1a chained digest gives
  deterministic ordering and tamper evidence for training traces; it is not a
  cryptographic signature. Downstream consumers should treat it accordingly.
- **Fast verification scope.** This lane ran the focused build, header gate,
  contract/sanitizer suites, and `eval-wubuos-hardlink`. The full strict
  regression belongs on the single merge train.

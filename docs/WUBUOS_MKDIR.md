# WuBuOS Harness-Mediated Directory Creation (mkdir)

`include/wubu_os_mkdir.h` + `src/wubu_os_mkdir.c` implement the wubuos
directory-creation policy: a task may create a directory only inside its own
allowed view, with a mode that stays within the harness ceiling and carries no
setuid, setgid or world-writable bits. Outside paths, `..` traversal, symlink
escapes and forbidden modes fail closed, and every allow/deny decision is
recorded in a deterministic, chained trace that can be consumed later as a
wizard-training signal.

This module owns directory creation only. File creation modes, temporary-file
creation, unlink policy and namespaces remain with their existing owners
(`wubu_os_fs_journal`, `wubu_os_shell`, `wubu_os_step_perm`).

## Contract

| Requirement | Where |
| --- | --- |
| Create only inside the caller's allowed view | `wubu_os_mkdir_init` pins the view root dirfd; `wubu_os_mkdir` walks view-relative components with `O_NOFOLLOW` and issues `mkdirat` on the verified parent |
| Mode within the harness ceiling, no setuid/setgid/world-writable | `WuBuOSMkdirConfig.mode_ceiling` + `forbidden_mode_bits`, pre-checked and re-checked on the created inode |
| Outside path rejected | absolute paths, `..` components and prefix-confusion siblings -> `WUBU_OS_MKDIR_EOUTSIDE` |
| Symlink escape rejected | intermediate symlink components -> `WUBU_OS_MKDIR_ESYMLINK` (fail closed) |
| Inherited setgid rejected | post-create `fstatat` sees an inherited setgid/over-ceiling mode, rolls back with `unlinkat(AT_REMOVEDIR)`, returns `WUBU_OS_MKDIR_EMODE` |
| Deterministic decision trace | ordered `WuBuOSMkdirDecision` records + chained 64-bit digest + optional append-only NDJSON journal |
| Contract gate | `tests/test_wubu_os_mkdir.c`, `scripts/wubu_os_mkdir_gate.py`, `make eval-wubuos-mkdir` |

## Research basis

Researched with Keenable (`keenable search` / `keenable fetch`) on mkdirat
confinement and directory-creation mode restriction in sandboxes:

- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Agents run at ring 0 by default; a defense must be a reference monitor
    outside the model (non-bypassable, tamper-proof, verifiable), and access
    checks that live in individual tools are bypassed through other paths.
  - This is why the policy is a C library with a pinned directory descriptor
    and a fail-closed API, not a prompt rule, and why the merge train must
    route the directory-creation tool through `wubu_os_mkdir` (its trace feeds
    wizard training, it does not replace the harness).
- **virtiofsd issue #256 — symlink-traversing filenames in mutating
  directory syscalls** —
  <https://gitlab.com/virtio-fs/virtiofsd/-/issues/256>
  - `mkdirat`/`renameat`/`unlinkat` bypassed an `open_relative_to` guard:
    an absolute pathname ignores `dirfd`, `..` climbs above the parent, and
    intermediate symlinks are followed because `O_NOFOLLOW` only covers the
    final component.
  - Imported as: reject absolute paths and `..`, and walk every parent
    component with `O_NOFOLLOW | O_DIRECTORY` before `mkdirat`.
- **cocalc-openat2 — descriptor-anchored filesystem mutation** —
  <https://github.com/sagemathinc/cocalc-openat2>
  - Moves from string trust to descriptor trust: open the sandbox root once,
    reject absolute paths and `..`, block symlink traversal, and anchor every
    mutation to a validated dirfd.
  - Imported as the pinned `root_fd` + component walk design.
- **A ceiling, not a request: umask and file modes** —
  <https://maxdoubin.com/umask>
  - `umask` only clears nine permission bits; it never removes setuid/setgid.
    A setgid parent propagates the setgid bit to child directories, and
    `chmod` after creation bypasses the umask entirely.
  - Imported as: explicit forbidden-bit checks that do not trust umask, plus
    post-create inode verification and rollback for inherited setgid.
- **syd(7) sandbox manual** — <https://man.archlinux.org/man/syd.7.en>
  - Shows how an enforcing sandbox confines `mkdir`/`mkdirat` and can enforce
    a force-umask (e.g. clearing s{u,g}id and group/other bits) as a ceiling.
  - Imported as: a configurable harness ceiling is checked at the policy
    boundary rather than relying on the process umask alone.
- **Linux `mkdirat(2)` / `openat2(2)`** —
  <https://man7.org/linux/man-pages/man2/mkdirat.2.html>,
  <https://man7.org/linux/man-pages/man2/openat2.2.html>
  - `mkdirat` is anchored to a directory descriptor; `openat2` can enforce
    `RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS` (escape -> `EXDEV`). This module
    achieves the same confinement portably by pinning the root dirfd and
    opening each parent component with `O_NOFOLLOW`.

Techniques kept for WuBuOS (compounding into wizard training):

- Pinned view-root dirfd + component-wise `O_NOFOLLOW` walk + `mkdirat`.
- Explicit mode ceiling and forbidden bits, enforced before and after create.
- Fail-closed rollback of inherited mode violations (setgid parent).
- Ordered allow/deny decision trace with a chained digest and NDJSON journal
  that pairs directly with tool outcomes as wizard-training traces.

Techniques deliberately not imported:

- Kernel LSM/syscall interception (seccomp/Landlock). The shell and namespace
  lanes own process confinement; this module is the policy layer a tool
  dispatcher calls.
- Global `umask` mutation of the process (side effects outside the API).
- File creation mode, temp-file creation or unlink policy.

## Design

### Configuration (`WuBuOSMkdirConfig`)

| Field | Meaning |
| --- | --- |
| `view_root` | allowed view root; must resolve to a directory |
| `view_id` | task/lane identity copied into every decision record |
| `mode_ceiling` | maximum permitted mode bits (setuid/setgid banned in config) |
| `forbidden_mode_bits` | bits never allowed (default setuid + setgid + world-writable) |
| `trace_capacity` | bounded ring buffer of retained decisions |
| `allow_existing` | explicit opt-in: an existing in-view directory is an allow-noop |
| `journal_path` / `journal_enabled` / `sync_on_write` | optional NDJSON trace journal |

`wubu_os_mkdir_validate_cfg` rejects an empty view root, zero/oversized trace
capacity, a ceiling that contains forbidden bits or setuid/setgid, and a
journal enabled without a path.

### Decision flow

1. Path check: non-empty, under `PATH_MAX`, view-relative (absolute paths and
   any `..` component are `OUTSIDE_VIEW`), no `.`, empty, double-slash or
   trailing-slash components (`INVALID_PATH`).
2. Mode check: any forbidden bit -> `FORBIDDEN_MODE`; any bit outside
   `mode_ceiling` -> `MODE_CEILING`.
3. Parent walk: open each parent component from the pinned root dirfd with
   `O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`. A symlink component
   (`ELOOP`, or `lstat` symlink) -> `SYMLINK_ESCAPE`; other failures ->
   `SYSTEM_ERROR` (a missing parent is not auto-created).
4. Leaf creation: `mkdirat(parent_fd, leaf, mode)`; `EEXIST` -> `ALREADY_EXISTS`
   unless `allow_existing` is set and the leaf is a real directory.
5. Post-create verification: `fstatat(parent_fd, leaf, AT_SYMLINK_NOFOLLOW)`;
   if the actual mode contains forbidden bits or exceeds the ceiling (e.g. an
   inherited setgid from a setgid parent), the new directory is removed with
   `unlinkat(AT_REMOVEDIR)` and the call returns `WUBU_OS_MKDIR_EMODE`.
6. Every attempt appends a `WuBuOSMkdirDecision` with monotonic `seq`, verdict,
   reason, requested/effective mode, `existed`, and chained `digest`, and
   writes one JSON line to the optional journal.

### Decision trace and journal

Decision fields: `seq`, `requested_mode`, `effective_mode`, `verdict`
(`allow`/`deny`), `reason`, `existed`, `view_id`, `path`, `digest`.

The chained digest is an FNV-1a 64-bit fold over all fields of each decision
(including the previous digest), so identical relative operations produce
identical digests across roots and runs. The ring buffer retains the most
recent `trace_capacity` decisions (`wubu_os_mkdir_trace_get` returns them in
chronological order).

Journal line (one per decision, append-only, canonical field order):

```json
{"seq":1,"view":"contract","path":"workspace","mode":488,"effective":488,"verdict":"allow","reason":"created","existed":false,"digest":"9d700736bf42b6e6"}
```

## Measured results

Targeted gate run (`make eval-wubuos-mkdir` / `scripts/wubu_os_mkdir_gate.py`)
on this worktree:

| Metric | Measured | Bar |
| --- | --- | --- |
| `contract_cases_passed` / `contract_cases_total` | **93 / 93 (100%)** | 100% |
| `outside_mkdir_accept_count` | **0** (4 probes) | 0 |
| `symlink_escape_mkdir_accept_count` | **0** (2 probes) | 0 |
| `forbidden_mode_accept_count` | **0** (6 probes: 0777, 02750, 04750, 0002, 0751, inherited setgid) | 0 |
| `allowed_inside_count` | **4** | >= 1 |
| `determinism_diffs` | **0** | 0 |
| `unit_failures` | **0** (53 unit cases) | 0 |
| `trace_records` | **26** | >= 1 |
| `trace_digest` | nonzero per run (chained) | != 0 |

The gate rejects planted failures for every numeric bar (`--self-test`:
15 planted failures rejected). The sanitizer build of the same suite
(`test_wubu_os_mkdir_san --gate`, ASan+UBSan+LSan) passed with the same
93/93 contract result and 0 leaks / 0 UB.

## Merge-train wiring

This lane intentionally does not edit `src/wubu_os_main.c` or
`src/wubu_main.c`. The merge train should:

1. Keep `src/wubu_os_mkdir.c` in `SRCS` and `wubu_os_mkdir` in `TEST_SUITES`
   (already added here).
2. Call `wubu_os_mkdir_init` with the task's view root, mode ceiling and
   forbidden bits when a task starts, and route the agent directory-creation
   tool through `wubu_os_mkdir(policy, rel_path, requested_mode, &actual)`.
3. Optionally expose a small dedicated `wubuos` flag (for example
   `--mkdir-demo`) in `wubu_os_main.c` that runs a few allow/deny probes and
   prints `wubu_os_mkdir_status_json`, analogous to `--step-perm`.
4. Feed the NDJSON journal / decision trace into the wizard-training trace
   pipeline alongside step-permission and resume-provenance records.

## Honest caveats

- This is a **userspace policy layer**, not a kernel sandbox. It is only
  non-bypassable when the harness routes every directory-creation call
  through `wubu_os_mkdir`; shell code that calls `mkdir(2)`, `mkdirat(2)` or
  `mknod(2)` directly bypasses it. The AaOS paper's per-tool bypass finding
  applies unless the merge train wires it into the process boundary.
- All symlink components are rejected, including symlinks that point inside
  the view. This is stricter than "only escaping symlinks" and is the
  fail-closed choice; internal-symlink support would need a `RESOLVE_BENEATH`
  style resolver and careful TOCTOU handling.
- Paths are **view-relative only**. An absolute path that happens to point
  inside the view is rejected as `OUTSIDE_VIEW`.
- Confinement uses a pinned root dirfd plus component-wise `O_NOFOLLOW`
  rather than `openat2(RESOLVE_BENEATH)`; this is portable and race-safe for
  the walk, but it is not a substitute for kernel LSM/Landlock policy.
- Post-create mode verification depends on the filesystem reporting the
  effective mode (setgid inheritance is not uniform on all filesystems); when
  the filesystem does not propagate setgid, the corresponding probe is not
  counted as expecting a violation. NFS/ACL behaviour is not tested.
- The contract's overall trace digest includes the temporary absolute path
  used for an outside-path probe, so it varies per run; determinism is
  measured on identical **relative** sequences (`determinism_diffs == 0`).
- No independent red-team audit has been performed yet.

# WuBuOS Symlink Creation and Follow Mediation (Phase 19 Lane 5)

`include/wubu_os_symlink.h` + `src/wubu_os_symlink.c` add the harness-mediated
symlink policy for `wubuos` tasks. A task may create a symlink only when both
the link location and the fully resolved target stay inside the caller's
allowed view. Following a symlink owned by another task inside a sticky
world-writable directory fails closed, mirroring the intent of the Linux
`fs.protected_symlinks` sysctl. Every allow/deny decision is appended to a
bounded, sequence-numbered trace with a chained digest that can be consumed
later as a wizard-training signal.

The module is a focused policy + path-resolution layer. It does not reimplement
hard-link policy, temporary-file creation, path revalidation, or the rooted
restricted file view; those remain owned by their existing lanes.

## Catalog mapping

| Requirement | Where |
| --- | --- |
| Allow symlink creation only when the resolved target stays inside the caller's view | `wubu_os_symlink_check_create`, `wubu_os_symlink_create` |
| Reject an escaping target (relative, absolute, symlink alias, deep chain) | `resolve_path` + view containment check; contract fixtures in `tests/test_wubu_os_symlink.c` |
| Reject cross-task follow inside a sticky world-writable directory | `evaluate_follow` sticky/task check; fixture `follow_cross_task_sticky_denied` |
| Deterministic decision trace usable as wizard-training traces | `WuBuOSSymlinkDecision`, `wubu_os_symlink_trace_get`, `wubu_os_symlink_trace_digest` |
| Docs with measured results, source URLs, and honest caveats | this document |

## Research basis

Research was done with Keenable against the Phase 19 prompt (symlink creation
and following across task/privilege boundaries):

- **Linux kernel documentation, `/proc/sys/fs/protected_symlinks`** —
  <https://docs.kernel.org/admin-guide/sysctl/fs.html>
  - Describes the symlink-based TOCTOU class in sticky world-writable
    directories such as `/tmp` and the rule: when enabled, a symlink is
    followed only when it is outside a sticky world-writable directory, when
    the symlink and follower uids match, or when the directory owner matches
    the symlink owner. The kernel returns `EACCES` otherwise.
- **`proc_sys_fs(5)` manual page** —
  <https://man7.org/linux/man-pages/man5/proc_sys_fs.5.html>
  - Restates the three-way `protected_symlinks` rule and notes the default
    historical behavior (unrestricted when `0`).
- **LWN, "fs: symlink restrictions on sticky directories"** —
  <https://lwn.net/Articles/468215>
  - Original patch discussion and code (`may_follow_link`) for the protected
    sticky symlink check, including the note that `CAP_DAC_OVERRIDE` is
    intentionally ignored inside sticky world-writable directories.
- **LWN, "Restricting path name lookup with openat2()"** —
  <https://lwn.net/Articles/796868>
  - Context for resolution-wide rules such as `RESOLVE_NO_SYMLINKS` /
    `RESOLVE_IN_ROOT`, and why a string check on a path is weaker than a
    kernel-bound lookup when the directory entry can change concurrently.
- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Maps textbook OS mechanisms to agent counterparts and finds most
    protections missing or degraded when the agent runs with host authority.
    Access checks that live in individual tools are bypassable; containment
    and sticky-directory ownership checks must be mediated by the harness.

Techniques kept for WuBuOS (compounding into wizard training):

- A per-task allowed-view root; creation and follow both resolve the full
  symlink chain and require the result to remain inside that root.
- Sticky world-writable directory following uses both harness task identity
  (cross-task follow denied) and the kernel-style uid/directory-owner rule.
- Bounded chain expansion (configurable hop cap) so cycles and deep alias
  chains fail closed instead of looping.
- A deterministic allow/deny decision trace with a chained digest paired with
  the eventual tool outcome, so the policy decisions can become training
  signal instead of remaining an opaque log.

Techniques deliberately not imported:

- Kernel/FUSE enforcement or `openat2(RESOLVE_IN_ROOT)` binding. That belongs
  to the rooted restricted file view and path-revalidation lanes, and this
  lane must not reimplement them.
- Hard-link policy, temporary-file creation, and crash-journal/undo machinery,
  which are owned by sibling lanes.

## Design

### Configuration and views

`WuBuOSSymlinkConfig` carries every bound:

| Field | Meaning |
| --- | --- |
| `max_link_hops` | Maximum symlink expansions during one resolution |
| `trace_capacity` | Retained decision-trace ring size |
| `owner_capacity` | Retained created-link owner records |
| `enforce_sticky_protection` | Enable the sticky world-writable follow rule |

`WuBuOSSymlinkView` is caller-owned and names the task (`task_id`), its
filesystem `uid`, and its allowed `root`. The root and the link's parent
directory are canonicalized with `realpath(3)` before containment checks.

### Resolution and creation

`wubu_os_symlink_check_create` / `wubu_os_symlink_create`:

1. Split the link path into parent and basename; canonicalize the parent.
2. Reject the request if the parent or the link location is outside the
   caller's canonical view root.
3. Build the target candidate (absolute target used as-is, relative target
   joined to the canonical parent) and resolve it component-by-component:
   - existing symlink components are expanded with `readlink(3)`;
   - `.` and `..` are applied to the accumulated absolute path;
   - missing trailing components are kept lexically;
   - expansion stops at `max_link_hops` with `WUBU_OS_SYMLINK_EBOUND`.
4. Deny with `WUBU_OS_SYMLINK_REASON_ESCAPE` if the resolved target leaves the
   view root; only then does `wubu_os_symlink_create` call `symlink(3)`.

Because symlink aliases are expanded during resolution, a target such as
`alias_escape/secret` where `alias_escape` points outside the view is rejected
even though the literal string looks local.

### Following and sticky directories

`wubu_os_symlink_follow` requires the link itself to be inside the view root,
reads its target, and checks resolution against the view root. When the
containing directory has both `S_ISVTX` and `S_IWOTH` set:

- another task's symlink (`owner_task_id != caller_task`) is denied with
  `WUBU_OS_SYMLINK_REASON_CROSS_TASK_STICKY`;
- otherwise the kernel-style uid rule denies when the symlink owner is neither
  the follower nor the directory owner (`WUBU_OS_SYMLINK_REASON_UID_STICKY`).

Links created through the engine are recorded in a bounded in-memory owner
registry so a later follow can attribute them to the creating task. Callers
may also supply explicit `WuBuOSSymlinkMeta` to `wubu_os_symlink_check_follow`
when an external owner registry exists.

### Deterministic decision trace

Every decision records `seq`, `op`, `verdict`, `reason`, `caller_task`,
`owner_task`, `link_path`, `resolved`, and a 64-bit FNV-1a chain digest over
those fields. The trace is a bounded ring; sequence numbers are monotonic, and
identical inputs against identical filesystem state produce identical records
and digests on the same platform. The digest is a training-trace fingerprint,
not cryptographic authentication.

## Measured results

Measured in this worktree on 2026-12-27 (default build flags, `-Werror`):

| Check | Result |
| --- | --- |
| `./test_wubu_os_symlink` | `unit_passed=62`, `unit_failures=0` |
| Contract cases | `contract_cases_passed=62 / 62` (100%) |
| Escaping symlink attempts | `7`, `escaping_symlink_accept_count=0` |
| Cross-task sticky follow attempts | `1`, `cross_task_symlink_follow_accept_count=0` |
| Benign symlink allows | `5` |
| Determinism | `determinism_diffs=0` |
| `./test_wubu_os_symlink_san` (ASan+UBSan+LSan) | `62 passed, 0 failed`; gate detects no sanitizer output |
| `make eval-wubuos-symlink` | `gate-symlink OK: contract=100.0% (62/62) escapes=0 cross_task=0 benign=5 determinism_diffs=0` |
| `make -j4 all && make -j4 fast` | both succeeded with `-Wall -Wextra -Werror` |
| `./scripts/check_all_headers.sh --json` | `headers_ok=56`, `headers_total=56`, `combined_tu_ok=true` |

The full strict regression suite was intentionally not run in this lane; it
belongs to the single merge train.

## Merge-train wiring

`src/wubu_os_main.c` and `src/wubu_main.c` were intentionally not edited. To
expose this subsystem in the running CLI, the merge train should:

1. Add a dedicated option (for example `--symlink-policy`) in
   `wubu_os_main.c` that initializes a `WuBuOSSymlinkEngine` and configures a
   view root from the task workspace.
2. Route any agent tool that creates or follows symlinks through
   `wubu_os_symlink_create` / `wubu_os_symlink_follow` (and
   `wubu_os_symlink_check_*` for dry-run planning).
3. Optionally export `WuBuOSSymlinkDecision` records into the existing
   wizard-training trace stream alongside the step-permission and
   resume-provenance traces.

## Honest caveats

- This is a userspace policy library, not kernel enforcement. Tools must route
  symlink operations through its API to be governed; a shell or libc call that
  bypasses the harness is not mediated.
- Resolution and symlink creation are separate syscalls, so the check is not
  atomic against a concurrent replacement of an intermediate component
  (classic TOCTOU). Closing that requires the kernel-bound rooted lookup
  owned by the restricted-view/path-revalidation lane.
- Task ownership of a symlink is an in-memory, bounded registry per engine.
  A symlink created outside the engine has unknown owner (`owner_task_id=0`)
  and falls back to the uid/directory-owner rule. This is a deliberate
  fail-safe fallback, not a durable attribution scheme.
- The FNV-1a trace digest is deterministic per platform and byte order, but it
  is not a MAC and does not prevent an attacker who can rewrite the trace
  file; pinning a digest externally is required for tamper evidence.
- The contract suite uses temporary directories and real POSIX symlinks; it
  does not exercise a multi-process race or a hostile mounted filesystem.
- The module has not yet received an independent red-team audit.

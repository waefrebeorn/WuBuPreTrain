# WuBuOS Harness-Mediated Rename and Replace Policy

`include/wubu_os_rename.h` + `src/wubu_os_rename.c` add the rename/replace
policy layer for `wubuos`. A task may rename a file only when both the source
and the destination stay inside that task's allowed view. The harness refuses
an escaping rename, refuses to replace another task's file, and refuses a
destination whose identity changed between the policy check and the atomic
commit. Every check and commit decision is recorded in an ordered, chained
trace that can be exported as deterministic JSONL for later wizard-training.

This layer is deliberately narrow. Symlink policy, hard-link policy,
temporary-file creation and path revalidation are owned by the neighbouring
`wubuos` lanes and are not reimplemented here. There is no fallback to a
non-atomic `rename(2)`: if the kernel or filesystem does not support the
required atomic flag, the operation fails closed.

## Research basis

Researched with Keenable (`keenable search` / `keenable fetch`) on atomic
rename, `renameat2`, and TOCTOU replacement of destination files:

- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Maps agent host-side file operations onto OS mechanisms and finds the
    protections mostly missing. Its concurrent-edit experiment shows a
    stale-read write silently overwriting another writer's change in the
    deployed coding CLIs, and its task-control experiments show that a task id
    names a wrapper rather than a process and that sub-agents inherit the
    parent's permissions. It argues the reference monitor must sit outside the
    model (the harness), not in prompt rules. This is the motivation for a
    harness-mediated rename policy with an explicit decision trace.
- **Linux `renameat2` Makes Path-Replacement Policy Atomic** —
  <https://nalar.dev/linux-renameat2-makes-path-replacement-policy-atomic>
  - Explains that a userspace "stat destination, then `rename()`" sequence is
    racy: another process can create or replace the destination between the
    test and the rename. `RENAME_NOREPLACE` makes the destination-absent
    condition one kernel-mediated operation (`EEXIST` instead of replacing).
- **Linux `renameat2`: No-Replace Publication and Atomic Namespace Changes** —
  <https://danielcosenza.com/posts/lx-renameat2-namespace-operations>
  - Notes that `RENAME_NOREPLACE` is filesystem/kernel dependent (`EINVAL`
    when unsupported) and must not be emulated with a check-then-`rename()`
    that reopens the window.
- **Add `std::fs::rename_noreplace` (rust-lang/libs-team#131)** —
  <https://github.com/rust-lang/libs-team/issues/131>
  - Documents the same TOCTTOU hazard across platforms and why a fallback via
    `link()`+`unlink()` is not equivalent to an atomic no-replace rename.
- **`renameat2(2)`: atomic file swap without a race window** —
  <https://rodhat.com/tips/2026-10-19-renameat2-atomic-rename-exchange>
  - Describes `RENAME_EXCHANGE`, which swaps two existing directory entries in
    one operation and preserves both named objects.

### Techniques kept for WuBuOS (compounding into wizard training)

- Two-phase mediation (`check` returns a bound ticket; `commit` re-verifies
  and performs the namespace mutation).
- Destination identity captured at check (`st_dev`, `st_ino`, `st_mode`,
  `st_size`, `st_mtim`, `st_ctim`) and re-verified immediately before, and
  after, the atomic operation.
- `RENAME_NOREPLACE` when the destination was absent at check; a destination
  that appears afterwards fails closed (`EEXIST` -> `dest_appeared`).
- `RENAME_EXCHANGE` for an authorised own-file replacement, followed by an
  atomic identity comparison of the displaced entry; a mismatch is swapped back
  and denied (`identity_changed`).
- Explicit per-task allowed-view roots and a canonical path-owner map; an
  unowned destination is treated as foreign and denied.
- An ordered decision trace with a chained digest plus deterministic NDJSON
  export usable as a wizard-training trace.

### Techniques deliberately not imported

- A model-based permission reviewer (nondeterministic and bypassable; the
  policy is data supplied by the harness).
- A second symlink/hard-link policy engine, temporary-file staging, or a
  second path revalidator (owned by sibling `wubuos` lanes).
- A hard-link check (`st_nlink`) or directory rename support (out of scope;
  only task-owned regular files are renamed).
- Kernel/FUSE enforcement (this is a userspace mediation API).

## Design

### Configuration and state

`WuBuOSRenameCfg` supplies `max_roots`, `max_owners`, `trace_capacity`, and an
optional NDJSON `journal_path` (with `journal_enabled` / `sync_on_write`).
Nothing about a task, view, owner or trace bound is compiled into the module.

`WuBuOSRenameEngine` owns:

- a table of canonical allowed-view roots keyed by `task_id`;
- a table of canonical path owners `(task_id, path, dev, ino)`;
- a bounded ring of `WuBuOSRenameDecision` records and a 64-bit FNV-1a chain.

### Allowed-view containment

Both the source and destination are canonicalised as
`realpath(parent) + "/" + leaf` (the leaf itself is never followed). This
resolves lexical `..` segments and symlinked parent directories, then checks
that the canonical path lies strictly inside a root registered for the calling
task. A symlinked leaf is rejected (`WUBU_OS_RENAME_ESYMLINK`). A path outside
the task's view is denied (`EVIEW`, reason `view_escape_source` /
`view_escape_dest`).

### Ownership and replacement

A task registers its files with `wubu_os_rename_register_owner()`. At check
time:

- the source must be a task-owned regular file whose live identity matches the
  registered owner identity;
- an existing destination must be owned by the caller (an unowned destination
  counts as foreign and fails closed) and the request must carry
  `WUBU_OS_RENAME_F_REPLACE`;
- the destination's current identity is captured in the ticket.

### Check/commit and TOCTOU closure

`wubu_os_rename_check()` decides and returns a ticket. The ticket binds the
canonical paths, both identities, the replace flag, the check sequence and a
chain digest with an FNV-1a token; `wubu_os_rename_commit()` recomputes the
token (`ETICKET` on tamper) and then:

1. re-stat source and destination; a missing/changed source or a symlink is
   denied;
2. if the destination was absent at check, finish with
   `renameat2(RENAME_NOREPLACE)` — a late destination yields `EEXIST` and a
   fail-closed `dest_appeared` denial;
3. if the destination was owned by the caller and replace was requested,
   finish with `renameat2(RENAME_EXCHANGE)`, verify that the displaced object
   matches the captured destination identity, and only then `unlink()` the
   displaced old destination. On any mismatch the exchange is swapped back and
   the commit is denied.

`renameat2` is invoked via `syscall(SYS_renameat2, ...)` with the kernel
flags. `ENOSYS`, `EINVAL` and `EOPNOTSUPP` become
`WUBU_OS_RENAME_REASON_ATOMIC_UNSUPPORTED` — there is no unsafe fallback.

### Decision trace

Every check and commit appends a `WuBuOSRenameDecision`:

```c
{ seq, stage, verdict, reason, dst_present, replaced, task_id, src, dst, chain }
```

The chain hashes `(seq, stage, verdict, reason, dst_present, replaced, task,
src, dst)` only — never raw inode metadata — so identical policy sequences
produce identical digests across fresh workspaces. The ring is bounded by
`trace_capacity`; the optional NDJSON journal and
`wubu_os_rename_trace_export_jsonl()` emit the same record with schema
`"wubu_rename_trace"`.

### Merge-train wiring

This lane does not touch `src/wubu_os_main.c` or `src/wubu_main.c`. The
Makefile adds `src/wubu_os_rename.c`, the `test_wubu_os_rename` suite and the
`eval-wubuos-rename` gate target. `wubu_os_rename_status_json()` and
`wubu_os_rename_trace_export_jsonl()` are ready for a small dedicated CLI
entry (`--rename-demo`) when the merge train wires it.

## Measured results

Environment: Linux 6.12.115+, GCC, `-Wall -Wextra -Werror`, `/tmp` workspace.

| Check | Command | Result |
| --- | --- | --- |
| Build `all` | `make -j4 all` | PASS, 0 warnings |
| Build `fast` | `make -j4 fast` | PASS, 0 warnings |
| Contract suite | `./test_wubu_os_rename --gate` | 71 unit passed / 0 failed; contract 25/25 (100%) |
| Rename gate | `python3 scripts/wubu_os_rename_gate.py --binary ./test_wubu_os_rename` | PASS |
| Sanitizer gate | `python3 scripts/wubu_os_rename_gate.py --binary ./test_wubu_os_rename_san` | PASS (ASan+UBSan+LSan, 0 findings) |
| Gate self-test | `python3 scripts/wubu_os_rename_gate.py --self-test` | PASS, 15 planted failures rejected |
| Header isolation | `./scripts/check_all_headers.sh --json` | PASS, 56/56 headers |

Numeric bars from the gate report:

| Metric | Value | Bar |
| --- | --- | --- |
| `escaping_rename_accept_count` | 0 (of 6 attempts) | == 0 |
| `foreign_replace_accept_count` | 0 (of 2 attempts) | == 0 |
| `replaced_destination_accept_count` | 0 (of 2 attempts) | == 0 |
| `contract_cases_passed` | 25 / 25 = 100% | == 100% |
| `determinism_diffs` | 0 | == 0 |
| `unit_failures` | 0 | == 0 |
| `journal_lines` | 2 (one check, one commit) | >= 2 |

Contract cases exercised: benign in-view rename; lexical `..` source escape;
direct outside source; lexical `..` destination escape; cross-task view
escape; symlinked destination parent; symlink leaf; foreign-task replacement;
unowned destination; own replacement without/with the replace flag;
destination identity change between check and commit; destination created
between check and commit; tampered ticket; relative path / missing source /
unknown flag; deterministic trace and JSONL export; NDJSON journal; library
accept counters zero.

## Honest caveats

- **Userspace mediation only.** A file operation is governed only when the
  agent tool routes it through this API. A shell that calls `rename(2)`
  directly is not mediated; this module is a policy layer, not a kernel hook or
  FUSE filesystem, and it has not yet received an independent red-team audit.
- **Filesystem support.** `RENAME_NOREPLACE` / `RENAME_EXCHANGE` depend on the
  kernel and filesystem. Unsupported combinations fail closed
  (`atomic_unsupported`); they are never emulated with a race-prone fallback.
- **Rollback edge.** On a post-exchange identity mismatch the module swaps the
  entries back. If that rollback call itself fails (for example, the namespace
  was concurrently destroyed), the entries can remain swapped; the decision is
  still recorded as a denial. This is best-effort recovery, not a transaction.
- **Conservative identity.** Identity includes size and nanosecond
  mtime/ctime, so an external metadata-only change (for example a concurrent
  `chmod` or hard link) between check and commit causes a fail-closed denial
  rather than a replacement.
- **Delegation boundaries.** Leaf symlinks are rejected, but hard-link policy
  (`st_nlink`) and symlink traversal policy outside the containment check are
  left to the dedicated lanes. Directory renames, cross-filesystem moves, and
  in-place content freshness (read-modify-write) are out of scope.
- **Trusted caller.** The ticket token is an integrity binding against stale
  or modified tickets, not cryptographic authentication against a malicious
  caller who can call the API directly.
- **Trace bounds.** The in-memory trace is a bounded ring (`trace_dropped`
  counts overwrites); the NDJSON journal is observational telemetry and a write
  failure is counted, not retried.
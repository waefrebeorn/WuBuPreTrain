# WuBuOS Agent-Native Filesystem Journal

`wubuos` now ships a userspace agent-native filesystem journal
([`include/wubu_os_fs_journal.h`](../include/wubu_os_fs_journal.h),
[`src/wubu_os_fs_journal.c`](../src/wubu_os_fs_journal.c)) wired into the live
`wubuos` / `wubuos_fast` CLI. It implements the three primitives identified by
the YoloFS SOSP 2026 work on agent-native filesystems:

1. **Staging** — agent mutations go to a private overlay and are invisible on
   the base filesystem until an explicit `commit`.
2. **Snapshots and undo** — intermediate staged states are captured and can be
   traveled back to, restoring prior bytes byte-exactly.
3. **Fail-closed permission gate** — every read, write, and delete is checked
   against config/CLI rules; unmatched, `ASK`, escaping, or symlink-outside
   accesses are denied and audited.

The journal is deliberately **not** a reimplementation of the persistent shell
session manager. It is a narrow, composable filesystem contract that the shell
or other `wubuos` tools can call, and its structured traces are the raw material
for wizard distillation.

## Why this is the Lily Pad after shell sessions

A persistent shell session gives an agent continuity; the filesystem journal
gives that continuity *information and control*:

- **Introspect effects**: staged mutations are listed with path (redacted when
  secret), kind, byte lengths, and before/after SHA-256 digests.
- **Undo mutations**: an agent can detect an unexpected side effect, travel to a
  snapshot, and retry before the user sees a changed workspace.
- **Gate accesses**: policy is per path and per access bit, adapting at runtime
  via `wubu_os_fs_journal_add_rule` without a full upfront policy.
- **Training traces**: every allow/deny/stage/snapshot/undo/commit/recover event
  is appended to a deterministic `journal.log` with no raw secret bytes.

## API and data model

| API | Purpose |
|---|---|
| `wubu_os_fs_journal_default_config` | Config defaults (4 MiB max value, 256 mutations, 64 snapshots, secret patterns); all overridable. |
| `wubu_os_fs_journal_init` / `destroy` | Open workspace + journal directory, run crash recovery on open. |
| `wubu_os_fs_journal_add_rule` | Progressive permission rule (`ALLOW`, `DENY`, or fail-closed `ASK`). Exact or directory-prefix. |
| `wubu_os_fs_journal_check` | Evaluate the gate for read/write/delete and audit the decision. |
| `wubu_os_fs_journal_stage_write` / `stage_delete` | Gate then record a staged mutation (captures base snapshot on first touch). |
| `wubu_os_fs_journal_view_read` | Gated read of the staged overlay, falling back to the base file. |
| `wubu_os_fs_journal_snapshot` / `undo` | Capture the current staged state; travel to snapshot `id` (`0` = pristine staged state). |
| `wubu_os_fs_journal_commit` / `commit_ex` | Crash-atomic commit; `commit_ex` supports deterministic fault injection. |
| `wubu_os_fs_journal_abort` | Discard staged mutations and snapshots; base files were never touched. |
| `wubu_os_fs_journal_recover` | Roll back a `PREPARED` commit from an earlier crash, or finish cleanup of a `COMMITTED` one. |
| `wubu_os_fs_journal_run_contract` | Built-in five-case contract runner shared by the test binary and CLI. |

All paths are normalized workspace-relative paths. Absolute paths must resolve
inside the workspace root; `..` components, control characters, and symlinks that
resolve outside the root are denied as escapes. The workspace root and journal
directory are canonicalized with `realpath` at open.

### Permission semantics

- No matching rule means **DENY** (fail-closed). There is no implicit allow.
- An explicit `DENY` rule wins over any matching `ALLOW` rule.
- `ASK` is never treated as an allow; callers can only grant `ALLOW` after an
  out-of-band user decision.
- Prefix rules respect path-component boundaries (`dir` matches `dir/x` but not
  `directory/x`).
- For secret paths, only an exact-match `ALLOW` rule can unlock access; a broad
  prefix allow is ignored. This keeps `.ssh/id_rsa`, `.env`, etc. fail-closed by
  default while still allowing a deliberate one-path approval.
- The gate is re-evaluated at commit time, so a permission added only for a
  short staging window cannot silently commit later.

### Commit protocol and crash atomicity

1. Verify every staged target still matches its captured base hash
   (`ECONFLICT` if an external writer changed it).
2. Re-check the permission gate for every mutation.
3. Write all replacement temp files and rollback backups, fsync them.
4. Write `commit.plan`, fsync, then write `commit.marker` = `PREPARED`.
5. Apply renames/unlinks and fsync each target directory.
6. Write `commit.marker` = `COMMITTED` atomically, then clean up backups/plan.

If the process dies before `COMMITTED`, the next open sees `PREPARED` and
rolls every target back from the private backups, so a crash can never leave a
half-applied multi-file commit. A crash after `COMMITTED` only needs cleanup.

`commit.plan` is read after a crash by a process that did not write it, so
recovery treats it as untrusted input: every recorded path is normalized against
the canonical workspace root, every existing path component is checked with
`lstat` and any symbolic link or non-regular target is refused, and temp names
must be a single bare component. A malformed, escaped, or symlinked plan fails
closed — `wubu_os_fs_journal_recover` returns `WUBU_OS_FS_EIO`, leaves the
offending plan and marker in place, and increments `stats.recovery_rejections`
without touching any target. Recovery writes also use `O_NOFOLLOW` on the
temporary file create to avoid following a pre-planted symlink.

### Audit journal and secret redaction

`<journal_dir>/journal.log` is the human- and training-readable trace. It
records the operation, access decision, byte counts, and SHA-256 digests — never
raw file bytes. When a path matches a configured secret pattern (defaults:
`.ssh`, `id_rsa`, `id_ed25519`, `.env`, `secret`, `token`, `credential`,
`password`, configurable via `--fs-secret-pattern`), the path is replaced with
`<redacted>` in the audit journal, status JSON, CLI output, and staged mutation
list. Secret file bytes are never written to the audit journal.

## Live `wubuos` / `wubuos_fast` CLI

The CLI hook lives in `src/wubu_os_main.c`; no other binary or the shell-session
manager is edited.

```bash
# Run the deterministic five-case contract in one process (the fast gate path)
./wubuos_fast --fs-journal --fs-op contract

# Single-operation API on a workspace root
./wubuos_fast --fs-journal --fs-op stage-write \
  --fs-root /tmp/ws --fs-allow safe.txt --fs-path safe.txt --fs-content hello
./wubuos_fast --fs-journal --fs-op status --fs-root /tmp/ws
```

Options: `--fs-root`, `--fs-journal-dir`, `--fs-path`, `--fs-content`,
`--fs-snapshot`, `--fs-allow` (exact, or prefix when the argument ends in `/`),
`--fs-secret-pattern` (repeatable), and `--fs-fault-after` (crash injection for
`commit`). `--fs-op` accepts `stage-write`, `stage-delete`, `read`, `snapshot`,
`undo`, `commit`, `abort`, `status`, and `contract`.

Note: staged state and progressive permission rules are in-memory for the
lifetime of the process. Multi-step flows (stage → snapshot → undo → commit) run
in one process through the library or the built-in `contract` op; separate CLI
invocations do not reload staged mutations or rules, though they do run crash
recovery on open. Pass `--fs-allow` on each CLI invocation that needs a rule.

## Measured results

Environment: CPU-only, Linux, strict C11 build (`-Wall -Wextra -Werror`).

| Measurement | Result |
|---|---|
| Build: `make clean && make -j4 all && make -j4 fast` | 0 warnings under `-Werror`; all artifacts non-empty |
| Header isolation: `./scripts/check_all_headers.sh --json` | `headers_ok = 49/49`, `combined_tu_ok = true` |
| Contract suite: `./test_wubu_os_fs_journal` | 92 unit assertions passed, 0 failed; 5/5 contract cases |
| `denied_escape_count` | **0** (dotdot, absolute-outside, and symlink-outside attempts all denied) |
| `undo_mismatch_count` | **0** (binary snapshot/undo restored exact byte sequence and length) |
| `partial_commit_count` | **0** (fault after first apply; recovery restored both files) |
| `secret_redaction_failures` | **0** (`.ssh/id_rsa` path and secret bytes absent from `journal.log`) |
| `contract_cases_passed` | **5 / 5 = 100%** |
| Targeted gate: `make eval-wubuos-fs-journal` | PASS (`obj/gate/wubuos_fs_journal_gate.json`) |
| ASan+UBSan+LSan: `make test_wubu_os_fs_journal_san` | 92/92 passed, 0 leaks, 0 UB |
| Built-in contract wall time | ~0.035 s (test binary), ~0.013 s (`wubuos_fast` CLI) on this box |

The contract cases cover: fail-closed gate + three escape vectors; staged writes
invisible until commit; snapshot/undo byte-exactness including binary data and
travel-forward; simulated mid-commit crash + recovery; and secret redaction.
The unit suite additionally covers untrusted `commit.plan` recovery: dotdot and
symlinked-component plan entries are rejected with `WUBU_OS_FS_EIO` and the
outside file is byte-unchanged (`stats.recovery_rejections == 2`).

## Honest caveats

- **Userspace, not a kernel filesystem.** There is no FUSE/VFS mount or syscall
  interception. Agent tools must call this API (or a future harness shim) for
  their filesystem accesses to be journaled and gated; arbitrary processes can
  still bypass it.
- **No cross-process locking.** The commit protocol is crash-atomic for a single
  journal process, but external writers are detected via base hashes rather than
  serialized. Concurrent commits from two processes can race.
- **Audit journal vs recovery metadata.** Secret paths/bytes are redacted from
  `journal.log`, status JSON, and CLI output. The private `commit.plan` and
  `commit_backup.*` files inside the 0700 journal directory necessarily contain
  target paths (not file bytes) so crash recovery can restore them; they are not
  encrypted. Do not point the journal directory at shared storage. Recovery now
  validates every plan path (normalization, `lstat` symlink refusal, bare temp
  names) and fails closed on a poisoned plan, but a raced link between the check
  and the rename remains possible without `openat`/`renameat` on directory fds.
- **Staged state and runtime rules are not durable across process restart.** If
  a process exits without committing, the base filesystem is untouched and
  staged mutations, snapshots, and progressive rules are lost. Snapshots live
  in memory for the session; config-file rules are rebuilt on each open.
- **Scope is regular files.** Directory creation, renames, hard links, and
  extended attributes are out of scope; directory targets are rejected. Files
  larger than `max_value_bytes` (default 4 MiB) are refused.
- **Fast feature verification only.** Per the Phase 12 Lane 3 instruction, the
  full 43+ gate regression was not run in this worktree. The targeted journal
  gate, header gate, build, and sanitizer suite were run.
- **Not wired into `wubu_main.c` or the shell-session manager.** The hook is
  confined to `src/wubu_os_main.c` (`wubuos` / `wubuos_fast`), keeping the shell
  lane and main training binary untouched.
- **No independent red-team audit yet.** The contract is deterministic synthetic
  fixtures on CPU, not an adversarial evaluation against a real agent workload.
- **Performance claims are contract timings only.** No large-tree or large-file
  throughput benchmark was performed; the commit path intentionally fsyncs per
  file for durability.

## Sources

- Shawn (Wanxiang) Zhong, Junxuan Liao, Jing Liu, Mai Zheng, Andrea C.
  Arpaci-Dusseau, Remzi H. Arpaci-Dusseau. *Don't Let AI Agents YOLO Your Files:
  Information and Control in Agent-Native Filesystems.* SOSP '26.
  <https://research.cs.wisc.edu/wind/Publications/yolofs-sosp26.pdf>
- Same work (HTML edition): *Don't Let AI Agents YOLO Your Files: Shifting
  Information and Control to Filesystems for Agent Safety and Autonomy.*
  <https://arxiv.org/html/2604.13536v2>
- noxid-semantic-transactions, `repair_journal` module documentation — recovery
  treats the on-disk journal as untrusted input (`O_NOFOLLOW` containment,
  fail-closed refusal, poisoned-journal inspection).
  <https://docs.rs/noxid-semantic-transactions/latest/noxid_semantic_transactions/repair_journal>

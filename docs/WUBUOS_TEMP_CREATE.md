# `wubuos` Exclusive Temporary-File Creation

`include/wubu_os_temp_create.h` + `src/wubu_os_temp_create.c` implement the
harness-owned temporary-file primitive for `wubuos`: an agent task asks the
harness to create a temporary file, and the harness — not the model — chooses
the syscall and the path semantics.

This is a Phase 19 Lane 1 compounding subsystem. It deliberately does **not**
re-implement path revalidation, the rooted restricted file view, namespaces,
or the filesystem journal. Those layers stay in their own modules; this module
owns only the exclusive create/open decision, the task binding, and the
decision trace.

## What the contract guarantees

| Contract | Mechanism |
| --- | --- |
| Exclusive creation | `openat(dir_fd, name, O_RDWR\|O_CREAT\|O_EXCL\|O_NOFOLLOW\|O_CLOEXEC, mode)` |
| Do not follow a symlink | `O_EXCL` makes a pre-existing final symlink fail; `O_NOFOLLOW` also refuses to traverse a final symlink on re-open |
| Pre-existing path fails closed | `O_EXCL` returns `EEXIST`; the module classifies it as `preexisting` and never opens or truncates the existing file |
| Planted symlink fails closed | The existing final component is `lstat`-classified (`AT_SYMLINK_NOFOLLOW`) and reported as `symlink`; the target is untouched |
| Bind the file to the creating task | An in-memory record stores `task_id` + `(st_dev, st_ino)` after `fstat` on the newly created descriptor |
| Recreated name is rebound | If a tracked name is unlinked and recreated exclusively, the stale record is replaced in place by the new owner and inode, so capacity is reused and the old owner is refused |
| Cross-task open fails closed | `wubu_os_temp_open` compares the requesting `task_id` with the record owner before touching the path; mismatch is `cross_task` |
| Replaced file fails closed | Same-task re-open verifies `S_ISREG` and `(st_dev, st_ino)` after an `O_NONBLOCK` + `O_NOCTTY` open; a swapped regular file or special file is `replaced` |
| Deterministic decision trace | Every attempt is an ordered `WuBuOSTempDecision` with monotonic `seq`, verdict, reason, errno, attempts, task id, name, identity |
| Wizard-training signal | Trace digest is a deterministic FNV-1a chain over stable fields (identity/device excluded); an optional NDJSON journal records the same stream with buffer size derived from the configured task/name maxima |

## API

```c
WuBuOSTempCfg cfg;
wubu_os_temp_default_cfg(&cfg);
snprintf(cfg.root_dir, sizeof(cfg.root_dir), "%s", temp_root);
snprintf(cfg.name_prefix, sizeof(cfg.name_prefix), "wubu-tmp-");
cfg.file_mode = 0600;
cfg.max_files = 1024;
cfg.trace_capacity = 4096;
cfg.seed = 0x5eed;

WuBuOSTempCreator creator;
wubu_os_temp_init(&creator, &cfg);

int fd = -1;
WuBuOSTempDecision decision;
wubu_os_temp_create(&creator, "task-42", "scratch.tmp", &fd, &decision);
/* fd is owned by the caller and is O_CLOEXEC; write through it, never reopen by name. */

int reopen_fd = -1;
wubu_os_temp_open(&creator, "task-42", "scratch.tmp", &reopen_fd, &decision);
/* Another task id is refused with WUBU_OS_TEMP_EDENIED / cross_task. */
```

`wubu_os_temp_create_auto` derives a name deterministically from
`(seed, task_id, ordinal)` and skips collisions up to `max_name_attempts`; each
skipped collision is itself recorded as a denial. `wubu_os_temp_name_preview`
exposes the deterministic name for tests and traces.

Config is the sole source of bounds and permissions: `root_dir`, `name_prefix`,
`file_mode`, `max_files`, `max_name_attempts`, `trace_capacity`, `seed`, and
the optional journal path. No manifold/hyperparameter constant is compiled in.

## Measured results

Run on the phase 19 lane 1 worktree:

- `make -j4 all && make -j4 fast` — clean under `-Werror`.
- `make -j4 test_wubu_os_temp_create` — **103/103 contract cases passed**.
- `make -j4 test_wubu_os_temp_create_bind` — **38/38 regression cases passed** (same-name external-unlink rebinding, capacity reuse, special-file replacement, long escaped journal fields).
- `make -j4 test_wubu_os_temp_create_san` — ASan + UBSan + LSan clean (0 leaks, 0 UB).
- `python3 scripts/wubu_os_temp_create_gate.py --binary ./test_wubu_os_temp_create`
  — PASS, deterministic rerun match.
- `make eval-wubuos-temp-create-bind` — PASS, 0 stale-owner accepts, 0 capacity-overflow accepts, 0 journal losses.

Numeric bars:

| Bar | Measured |
| --- | --- |
| `preexisting_path_accept_count` | 0 |
| `planted_symlink_accept_count` | 0 |
| `cross_task_open_accept_count` | 0 |
| `rebind_stale_owner_accept_count` | 0 |
| `rebind_new_owner_open_accept_count` | 1 |
| `journal_long_loss_count` | 0 |
| `contract_cases_passed` | 100% (103/103 + 38/38) |

The contract suite exercises: config validation and lifecycle; exclusive
creation and permission bits; pre-existing regular file refusal; planted
symlink refusal with victim content untouched; cross-task open refusal;
same-task open; unknown name; symlink replacement; inode replacement; invalid
names and task ids; record-bound enforcement; trace ring bound; deterministic
auto-name and collision skip; attempt-budget exhaustion; trace-journal
determinism across two directories; and NDJSON journal content.
The dedicated bind suite additionally covers external-unlink same-name
rebinding, capacity reuse at `max_files`, FIFO replacement denial, and
maximum-length escaped journal fields.

## Sources

- Ring-0 by Default: Agents as Operating Systems (AaOS) — agent-as-OS framing
  for harness-owned protections and missing agent reference monitors:
  https://arxiv.org/html/2610.33753v1
- `open(2)` — `O_EXCL` with `O_CREAT` fails with `EEXIST` and does not follow a
  final symlink; `O_NOFOLLOW` semantics:
  https://man7.org/linux/man-pages/man2/open.2.html
- `openat2(2)` — `RESOLVE_NO_SYMLINKS` / `RESOLVE_BENEATH` for stronger path
  containment (Linux/version dependent; deferred to the rooted-view layer):
  https://man7.org/linux/man-pages/man2/openat2.2.html
- `mkstemp(3)` — unique temporary-file creation and the requirement to keep the
  returned descriptor instead of reopening by name:
  https://man7.org/linux/man-pages/man3/mkstemp.3.html
- path_jail design — handle checks (`fstat` file type), `O_NONBLOCK` for FIFO
  safety, `O_NOCTTY`, and the limit of path resolution flags against special
  files:
  https://github.com/tenuo-ai/path_jail/blob/main/DESIGN.md

## Honest caveats

- This is a userspace library contract, not kernel enforcement. Any agent path
  that bypasses the module (for example a shell command) is not governed.
- `O_NOFOLLOW` applies to the final path component. Symlinked parent
  directories are out of scope for this lane and are intentionally left to the
  rooted restricted view / path-revalidation modules.
- Directory anchors are established once at init via an `O_DIRECTORY` file
  descriptor; the harness must keep its own root trusted.
- Concurrent deletions and recreation are detected by the `(st_dev, st_ino)`
  identity check on re-open, but the file is not locked and the module does not
  attempt to preserve content after an external unlink. A same-name recreate
  performed through `wubu_os_temp_create` replaces the stale record in place;
  a recreate performed outside the module is never trusted.
- The re-open path adds `O_NONBLOCK` + `O_NOCTTY` and checks the opened handle
  with `fstat(S_ISREG)` before returning it. A device-node replacement can still
  trigger driver open side effects before the handle check, so the temp root
  must be trusted against privileged node creation.
- Hard links to a created inode remain reachable through other names; this
  module protects only the harness-created temporary name and its tracked
  identity.
- The decision trace is deterministic across runs for stable inputs, but the
  optional NDJSON journal append is not synchronized across processes.
- The module has not yet received an independent red-team audit.

## Merge-train wiring notes

No live CLI hook was added by this lane (the task prohibited edits to
`src/wubu_os_main.c`, `src/wubu_main.c`, and running-lane files). The merge
train should:

1. Create a `WuBuOSTempCfg` from a configured temp root at daemon/session start
   and keep one `WuBuOSTempCreator` per trust domain.
2. Route agent temp-file requests through `wubu_os_temp_create` /
   `wubu_os_temp_create_auto`, passing the task id from the session record.
3. Route later reads through `wubu_os_temp_open` with the same task id; treat
   `WUBU_OS_TEMP_EDENIED` as a fail-closed tool error.
4. Forward the decision trace (`wubu_os_temp_trace_get`) or the NDJSON journal
   into the wizard-training trace pipeline.
5. Add a dedicated CLI entry if a live demo is desired; do not widen the
   existing `wubuos` demo flags in this lane.

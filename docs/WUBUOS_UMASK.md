# WuBuOS Creation-Mode Ceiling with Task Umask

`include/wubu_os_umask.h` + `src/wubu_os_umask.c` implement the creation-mode
ceiling that `wubuos` agent creates (`open(2)` for files, `mkdir(2)` for
directories) must consult. A task may create a file or directory only with
mode bits that are a subset of its configured ceiling **after** the task umask
is applied. A create that would leave group/other write, setuid, setgid,
sticky, or any other unapproved permission bit outside the ceiling fails
closed; an out-of-range requested mode, umask, or ceiling also fails closed
rather than being silently truncated.

Every allow/deny decision is recorded in an ordered, chained decision trace
with optional NDJSON journaling, usable later as a wizard-training trace. The
module is a policy layer only: it does not duplicate the create-mode checks
delivered by the create-mode, chmod, temp-create, cwd-confinement, namespace,
or rooted-file-view lanes — those creates call this policy before issuing the
syscall.

## Research basis

Researched with Keenable against the Phase 20 prompt (POSIX umask + open/mkdir
mode masking + sandbox setuid rejection):

- **POSIX `umask()`** — <https://pubs.opengroup.org/onlinepubs/9699919799/functions/umask.html>
  - Only the file permission bits of `cmask` are used; bit positions set in
    `cmask` are cleared in the mode of the created file. Applies to `open()`,
    `openat()`, `creat()`, `mkdir()`, `mkdirat()`, `mkfifo()` and `mkfifoat()`.
- **Linux `umask(2)`** — <https://man7.org/linux/man-pages/man2/umask.2.html>
  - `umask()` sets the process file mode creation mask to `mask & 0777` and
    "permissions in the umask are turned off from the mode argument to open(2)
    and mkdir(2)". The typical default is `022`; `0666 & ~022 = 0644`.
- **Linux `open(2)`** — <https://man7.org/linux/man-pages/man2/open.2.html>
  - The mode argument is applied when a new file is created (with `O_CREAT` or
    `O_TMPFILE`); the kernel computes `(mode & ~umask)` absent a default ACL.
- **Linux `mkdir(2)`** — <https://man7.org/linux/man-pages/man2/mkdir.2.html>
  - The directory mode is `(mode & ~umask & 0777)`; on Linux the `S_ISVTX`
    (sticky) bit is also honored.
- **Linux No New Privileges Flag** — <https://kernel.org/doc/html/latest/userspace-api/no_new_privs.html>
  - `no_new_privs` makes `execve()` promise not to grant privilege via
    setuid/setgid bits or file capabilities. The kernel documentation notes
    that it does not stop privilege changes that do not involve `execve()`,
    which is why creation-mode policy must also refuse to *produce* setuid /
    setgid / sticky artifacts instead of relying on exec-time mitigation alone.

Techniques kept for WuBuOS (compounding into wizard training and `wubuos`):

- Mirror kernel semantics exactly: compute `effective = requested & ~umask`,
  never subtract, and never strip the special bits with the umask (POSIX umask
  only masks permission bits).
- Fail closed instead of truncating: any bit outside the ceiling after umask
  (group write, other write, setuid, setgid, sticky, or any permission bit)
  is a denial, not a silent reduction.
- Fail closed on out-of-range values: requested mode, umask, or ceiling with
  bits above `07777` / `0777` are rejected with `WUBU_OS_UMASK_ERANGE`, and an
  unknown creation kind is rejected with `WUBU_OS_UMASK_EINVAL`.
- Special bits are opt-in: setuid/setgid/sticky are allowed only when the
  ceiling explicitly includes them; any bit not granted is denied.
- Deterministic, ordered, chained decision trace with optional NDJSON journal
  (kind, requested/umask/ceiling/effective/masked/offending bits, category
  bitmask, verdict, reason, chain digest) for later wizard-trace ingestion.

Techniques deliberately not imported:

- Kernel/LSM/seccomp enforcement (`no_new_privs`, seccomp BPF) — owned by the
  shell-session and code-execution sandboxes; this lane is the policy consulted
  by the file-creation paths.
- A live reviewer LLM — would add a model dependency and nondeterminism; the
  umask and ceiling are supplied by caller config.

## Design

### Configuration

`WuBuOSUmaskCfg` carries every value; nothing is compiled into the module:

| Field | Meaning |
| --- | --- |
| `umask_bits` | Task umask; only permission bits (`00777`) accepted |
| `ceiling_bits` | Allowed ceiling; `07777` permission + special bits |
| `journal_capacity` | Retained in-memory decision-trace records |
| `journal_path` | Optional NDJSON journal path |
| `journal_enabled` / `sync_on_write` | Persistence toggle / `fsync` per record |

Defaults from `wubu_os_umask_default_cfg`: `umask_bits=0022`,
`ceiling_bits=0755`, `journal_capacity=1024` (all overridable).

### Evaluation

`wubu_os_umask_evaluate(cfg, kind, requested_mode, &decision)` is pure and
reusable by any create path:

1. Validate `umask_bits` (`& ~00777 == 0`) and `ceiling_bits`
   (`& ~07777 == 0`); otherwise deny `WUBU_OS_UMASK_ERANGE`.
2. Validate `kind` is `WUBU_OS_UMASK_KIND_FILE` or `WUBU_OS_UMASK_KIND_DIR`;
   otherwise deny `WUBU_OS_UMASK_EINVAL`.
3. Validate `requested_mode` fits in `07777`; otherwise deny
   `WUBU_OS_UMASK_ERANGE` (fail closed, no truncation).
4. Compute `masked = requested & umask`, `effective = requested & ~umask`, and
   `outside = effective & ~ceiling`.
5. If `outside != 0`, deny with
   `WUBU_OS_UMASK_EDENIED` and classify every offending bit into
   `WUBU_OS_UMASK_CAT_*` (group write, other write, setuid, setgid, sticky,
   permission) with a deterministic primary reason.
6. Otherwise allow and report the `effective_mode` to pass to `open()` /
   `mkdir()`.

`wubu_os_umask_effective_mode` is the one-call wrapper that returns the
effective mode only on allow and `0` on any denial.

### Decision trace and journal

`wubu_os_umask_decide` wraps evaluation with a monotonic sequence number, a
bounded ring of `WuBuOSUmaskDecision` records, and an FNV-1a chained digest
over all decision fields. When `journal_enabled` is set, each decision is
appended as one NDJSON line:

```json
{"seq":0,"kind":"file","requested":"0666","umask":"0022","ceiling":"0755","effective":"0644","masked":"0022","offending":"0000","cats":0,"verdict":"allow","reason":"allowed","chain":"..."}
```

Denials are journaled too (e.g. `"verdict":"deny","reason":"setuid"`), so a
wizard-training trace contains both the rejected attempts and the accepted
creates. Journal write failures return `WUBU_OS_UMASK_EJOURNAL` (fail closed).

## Measured results

Environment: CPU-only container, GCC `-std=c11 -Wall -Wextra -Werror`.
FAST FEATURE VERIFICATION only (no full strict regression run in this lane).

| Command | Result |
| --- | --- |
| `make -j4 test_wubu_os_umask` | **100 / 100 contract cases passed**, `ceiling_violations_allowed=0`, `out_of_range_accepted=0`, `determinism_diffs=0` |
| `make -j4 eval-wubuos-umask` | gate **PASS**: `cases=100/100 ceiling_violations=0 special_bits=0 out_of_range=0 masked=2 trace=2` |
| `make -j4 test_wubu_os_umask_san` | ASan + UBSan + LSan clean (0 leaks, 0 UB) |
| `./scripts/wubu_os_umask_gate.py --binary ./test_wubu_os_umask_san` | gate **PASS** against the sanitizer binary |
| `make -j4 all && make -j4 fast` | clean build (0 warnings under `-Werror`) |
| `./scripts/check_all_headers.sh --json` | `ok: true`, 56/56 public headers standalone + combined |

Example gate output:

```
gate-umask PASS: cases=100/100 ceiling_violations=0 special_bits=0 out_of_range=0 masked=2 trace=2
```

## Integration and merge-train wiring

`src/wubu_os_umask.c` is compiled into the shared library (`SRCS`) and is
available to `wubuos` / `wubuos_fast`. `src/wubu_os_main.c` was intentionally
**not** edited in this lane.

To wire it into the live `wubuos` CLI / create paths on the merge train:

1. Initialize one `WuBuOSUmaskEngine` per task with the task's `umask_bits`,
   `ceiling_bits`, trace capacity, and optional journal path.
2. Before every `open(..., O_CREAT, mode)` or `mkdir(path, mode)`, call
   `wubu_os_umask_decide(engine, kind, requested_mode, &d)`.
3. Proceed only when it returns `WUBU_OS_UMASK_OK`; pass
   `d.effective_mode` as the mode argument (note that the kernel applies the
   process umask again, so set the process umask to the same task umask or
   pass the pre-umask requested mode after approval — keep both consistent).
4. On denial, record the `WuBuOSUmaskDecision` in the tool result and refuse
   the create; export the trace for wizard distillation.
5. If a live CLI flag is desired, add a small dedicated `--umask-demo` entry
   (or `--umask-policy`) in the merge-train pass rather than editing other
   lanes' files here.

## Honest caveats

- **Policy, not enforcement.** This module computes and records the decision;
  it does not intercept kernel syscalls. Create paths (create-mode, temp
  create, chmod, cwd confinement, rooted file view) must actually consult it,
  or nothing is enforced. The shell/seccomp sandbox remains the kernel-level
  boundary.
- **Double-umask subtlety.** `effective_mode` is the post-umask mode. If a
  caller then passes it to `open`/`mkdir` while the process umask is still
  set, the kernel masks it a second time. You should derive the syscall mode
  from the pre-umask requested mode (after approval) or ensure the process
  umask does not over-mask; this lane does not mutate the process umask.
- **No default ACL modeling.** POSIX/Linux ignore the umask when the parent
  has a default ACL. This policy models the common umask path only; an ACL
  would need to be folded into the ceiling by the caller.
- **No implicit `S_ISGID` directory inheritance.** On Linux, a new entry may
  inherit the parent directory's setgid bit; parent-directory inheritance is
  out of scope here and should be part of the create path's ceiling.
- **Special bits are not merely disabled — they are policy failures.** A
  legitimate privileged workflow that needs setuid/setgid/sticky must grant it
  explicitly in `ceiling_bits`; it is never silently stripped.
- **Directional parity with `open`/`mkdir`.** Only mode-bit semantics are
  modeled; owner/group assignment, `umask` per-thread behavior, and LP64
  `mode_t` width are left to the OS.
- **Not yet independently red-teamed.** Contract tests exercise the required
  bars, but no separate adversarial red-team pass has been run on this module.
- **D10/D11/D12 and long-context NIAH** remain `CONFIRMED_WEAKNESS`
  (`NIAH 2/4 = 50%`, one-sided `p = 0.2617`); this lane does not address them.

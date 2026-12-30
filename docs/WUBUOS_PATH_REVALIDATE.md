# WuBuOS Use-Time Path Revalidation (TOCTOU Closure)

`include/wubu_os_path_revalidate.h` + `src/wubu_os_path_revalidate.c`
implement the use-time revalidation primitive for `wubuos` filesystem
effects. A path allowed at check time is bound to the inode, resolved
location, symlink target and SHA-256 content digest observed then. At use
time the path is observed again from an opened file descriptor; the effect is
applied only when every bound attribute still matches. A replaced inode, a
swapped symlink, changed bytes, a removed path, a changed type or a tampered
lease all fail closed.

The module is deliberately narrow: it does not reimplement a rooted
restricted file view, the filesystem journal, concurrent effect transactions
or process-level mediation. It is the check/use gate those layers call before
applying a path-scoped effect, and it records a deterministic decision trace
that can be consumed later as a wizard-training signal.

For effects that can run on a read-only descriptor, `apply_fd` hands the
effect the descriptor opened during revalidation, so the post-check path is
never reopened. The older path-only `apply` callback remains for callers that
must reopen by path; it keeps the final path-based window documented below.

## Catalog mapping

| Requirement | Where |
| --- | --- |
| Bind an allowed path to the inode and digest observed at check time | `wubu_os_path_revalidate_bind`, `WuBuOSPathLease` |
| Revalidate at use time and reject replaced inode, swapped symlink, changed bytes | `wubu_os_path_revalidate_use`, `classify_change` |
| Do not apply the effect when revalidation fails | `wubu_os_path_revalidate_apply` |
| Apply the effect on the verified, pinned descriptor (no path reopen) | `wubu_os_path_revalidate_apply_fd`, `WuBuOSPathEffectFdFn` |
| Deterministic decision trace usable for wizard training | `WuBuOSPathRevalidateDecision` ring + optional NDJSON journal |
| Contract suite: zero acceptances on inode/symlink/bytes swaps | `tests/test_wubu_os_path_revalidate.c` |
| Descriptor-pinned contract suite | `tests/test_wubu_os_path_revalidate_fd.c` |
| Numeric gate and docs | `scripts/wubu_os_path_revalidate_gate.py`, this document |

## Research basis

Researched through Keenable on time-of-check to time-of-use path races and
symlink replacement between check and use:

- **openat2(2) — Linux manual page** — <https://man7.org/linux/man-pages/man2/openat2.2.html>
  - Documents `RESOLVE_BENEATH`, `RESOLVE_IN_ROOT`, `RESOLVE_NO_SYMLINKS`,
    `RESOLVE_NO_MAGICLINKS` and `RESOLVE_NO_XDEV` as kernel-enforced path
    resolution controls.
- **The Path You Checked Is Not the File You Opened: Practical openat2 on
  Linux** — <https://dev.to/lyraalishaikh/the-path-you-checked-is-not-the-file-you-opened-practical-openat2-on-linux-5h59>
  - Shows a validated file replaced by a symlink before the second lookup;
    the remediation is to perform the second walk under a resolution policy
    rather than concatenating strings.
- **How a TOCTOU Race Condition Breaks Linux Path Validation** —
  <https://linuxsecurity.com/features/linux-path-validation-symlink-race>
  - Describes a relay that validated a Unix-socket path inside an authorized
    workspace and later reconnected by pathname after an intermediate
    directory was replaced by a symlink.
- **TOCTOU: Check-Then-Use Races on the Filesystem** —
  <https://sudosecurity.org/learn/c-systems-programming/toctou-and-file-races>
  - Explains that a check and a use are two syscalls, that `O_NOFOLLOW` and
    `O_EXCL` close the classic final-component symlink-squatting bug, and
    that `openat2` resolution flags address whole TOCTOU families.
- **Linux Symlink Race Conditions Explained** —
  <https://novasafe.io/blog/linux-symlink-race-conditions-explained>
  - Summarizes why a pathname is not a stable reference to a filesystem object
    and why the final operation must bind to the object that was checked.
- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Maps agent capabilities onto OS mechanisms and concludes that most
    protections are missing, that file protections sit in individual tools
    rather than in a mediated process, and that a concurrent change can be
    overwritten.
- **TOCTOU — time-of-check vs time-of-use races** —
  <https://cmagic.dev/lessons/toctou-races>
  - States that a filename is a label and a file descriptor is the identity
    once opened: "the attacker can rename or replace the path all they like —
    your descriptor keeps pointing at the object you opened."
- **POS35-C. Avoid race conditions while checking for the existence of a
  symbolic link** — <https://wiki.sei.cmu.edu/confluence/x/0tUxBQ>
  - Certifies the `lstat`/`open`/`fstat` pattern and requires comparing
    `st_dev` and `st_ino` so a substituted file is detected before use.
- **Safe Path Handling: Why Secure Filesystem Operations Are Harder Than You
  Think** — <https://snyk.io/articles/safe-path-handling>
  - Recommends opening the final file descriptor and using the `f*` syscall
    family for all subsequent operations so the path is never re-resolved.

Techniques kept because they compound into wizard training and `wubuos`:

- Bind from an opened file descriptor (`open` with `O_NOFOLLOW`, then `fstat`
  and hash the descriptor) instead of a stat/read pair on the path, so the
  inode and digest come from the same kernel object.
- Re-resolve the path at use time and compare the resolved location, the raw
  symlink target and the bound inode before hashing.
- Fail closed on every difference and expose an `apply` callback that is only
  invoked after a matching revalidation.
- Retain the descriptor opened during revalidation and pass it to the effect
  (`wubu_os_path_revalidate_apply_fd`) so a path swap after the check cannot
  redirect the effect; the effect operates on `fstat`/`read` of that inode.
- Record every bind and revalidation decision (including `exp_*`/`obs_*`
  inode, size and digest) in an ordered, chained trace for later training.

Techniques deliberately not imported:

- `openat2(2)` `RESOLVE_*` flags: the contract suite runs on a host-agnostic C11
  build and the binding is still a userspace gate. A merge-train caller that
  needs kernel-enforced resolution can open the resolved path with
  `openat2` before invoking `wubu_os_path_revalidate_apply`.
- A rooted restricted file view, the filesystem journal, concurrent effect
  transactions and process-level mediation: owned by the other `wubuos` lanes.

## Design

### Observation and binding

`observe_path` performs, in order:

1. `lstat(path)` to record whether the final component is a symlink and, if so,
   `readlink` its raw target.
2. `realpath(path)` to record the resolved location.
3. `stat(path)` to require a regular file target.
4. `open(resolved, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)`, `fstat(fd)` and a
   SHA-256 over the descriptor bytes, requiring the descriptor inode to match
   the `stat(path)` inode.

`wubu_os_path_revalidate_bind` stores those observations in a `WuBuOSPathLease`
keyed by a 1-based lease id and sealed with a SHA-256 `lease_digest` over the
identity fields. Lease capacity, trace capacity, digest byte cap, single-use
behaviour and journaling all come from `WuBuOSPathRevalidateCfg`.

### Use-time revalidation

`wubu_os_path_revalidate_use` re-observes the path and classifies the first
mismatch:

| Condition | Reason |
| --- | --- |
| path missing or unreadable | `MISSING` |
| target is not a regular file | `NOT_REGULAR` |
| symlink status, link target or resolved path changed | `SYMLINK_SWAPPED` |
| device or inode changed | `INODE_CHANGED` |
| same inode, different bytes (digest mismatch) | `BYTES_CHANGED` |
| size, mode, mtime or ctime changed but digest matched | `METADATA_CHANGED` |
| lease identity digest mismatch | `TAMPERED` |
| lease already consumed | `LEASE_CONSUMED` |
| lease id unknown | `UNKNOWN_LEASE` |

The inode check precedes the digest check, so replacing a file with identical
bytes reports `INODE_CHANGED`. The digest check precedes the metadata check,
so an in-place rewrite of equal length reports `BYTES_CHANGED`. With
`single_use_leases` enabled (the default), a successful revalidation consumes
the binding and a replay is denied with `LEASE_CONSUMED`.

`wubu_os_path_revalidate_apply` runs `wubu_os_path_revalidate_use` and invokes
the caller's effect callback only on an allow decision. Every denied
revalidation increments `effects_suppressed` and the callback is never called.

### Descriptor-pinned effect apply (`apply_fd`)

`wubu_os_path_revalidate_apply_fd` closes the post-revalidation path window
for read- and metadata-effects. The shared revalidation core keeps the
descriptor it opened (`O_RDONLY | O_NOFOLLOW | O_CLOEXEC`) instead of closing
it after hashing, rewinds it to offset 0, and calls the effect with
`(lease, fd, user)` only on an allow decision:

```c
static int effect(const WuBuOSPathLease *lease, int fd, void *user) {
    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t)st.st_ino != lease->ino) return 1;
    return consume_fd(fd, user);
}
```

Because the descriptor is pinned to the inode that was validated, a rename or
symlink swap at the path after the check cannot redirect the effect. On any
denial the callback is not called and the descriptor is closed; on an allow
the engine closes it after the callback returns (the callback must not close
it). The same decision/trace record and single-use consumption apply.

### Decision trace and journal

Every bind, bind failure and revalidation appends a
`WuBuOSPathRevalidateDecision` to a bounded in-memory ring and folds it into
an FNV-1a chained digest. When `cfg.journal_enabled` is set, one NDJSON line is
appended per decision:

```json
{"seq":4,"kind":"use","lease":3,"verdict":"deny","reason":"inode_changed","exp_dev":52,"obs_dev":52,"exp_ino":104926,"obs_ino":104927,"exp_size":33,"obs_size":33,"exp_sha":"...","obs_sha":"...","chain":"..."}
```

The record intentionally carries both the expected and observed identity so a
wizard-training consumer can learn the rejection reasons, not just the
allow/deny verdict. A journal write failure downgrades the recorded decision
to `io_error` and is returned as `WUBU_OS_PATH_REVALIDATE_EJOURNAL`.

## Measured results

Environment: CPU-only container, GCC `-std=c11 -Wall -Wextra -Werror`,
contract suite `./test_wubu_os_path_revalidate --gate`.

| Metric | Measured | Bar |
| --- | --- | --- |
| `contract_cases_passed / total` | **65 / 65 (100.0%)** | 100% |
| `swapped_inode_accept_count` | **0** (1 probe) | == 0 |
| `swapped_symlink_accept_count` | **0** (2 probes) | == 0 |
| `changed_bytes_accept_count` | **0** (1 probe, same inode and size) | == 0 |
| `missing_path_accept_count` | **0** (1 probe) | == 0 |
| `tamper_accepted` | **0** (1 probe) | == 0 |
| `consumed_accept_count` | **0** (1 replay probe) | == 0 |
| `effect_applied_on_mismatch` | **0** (5 effect attempts, 1 applied) | == 0 |
| `benign_revalidate_allow_count` | **1** | >= 1 |
| `journal_records / journal_file_records` | **18 / 18** | equal |
| `determinism_diffs` | **0** | == 0 |
| `trace_digest` | non-zero (inode dependent) | non-zero |
| Suite wall time | ~0.008–0.016 s | — |

Descriptor-pinned suite `./test_wubu_os_path_revalidate_fd`:

| Metric | Measured | Bar |
| --- | --- | --- |
| `cases_passed / cases_total` | **33 / 33 (100.0%)** | 100% |
| `applied_on_mismatch` | **0** (inode swap, byte swap, symlink swap) | == 0 |
| `path_swap_redirect_count` | **0** (path swapped inside the effect callback) | == 0 |
| `fd_leak_count` | **0** (16 denied probes, `/proc/self/fd` delta) | == 0 |
| `benign_apply_fd_allow_count` | **1** | >= 1 |
| `pinned_fd_content_matches` | **1** (fd still read the bound bytes after swap) | >= 1 |

Before/after for this improvement: the legacy contract suite was 65/65 with
`effect_applied_on_mismatch = 0` before and after (unchanged behavior); the
new descriptor-pinned suite adds 33 checks and quantifies the previously
unmeasured post-check path-swap window at `path_swap_redirect_count = 0`.

Verification run in this worktree:

- `make -j2 all && make -j2 fast` — clean (0 warnings under `-Werror`).
- `make -j2 test_wubu_os_path_revalidate` — 65/65 contract cases, all bars met.
- `make -j2 test_wubu_os_path_revalidate_fd` — 33/33 cases, 0 mismatches,
  0 path-swap redirects, 0 descriptor leaks.
- `make -j2 test_wubu_os_path_revalidate_san` — ASan + UBSan + LSan clean
  (0 leaks, 0 UB), 65/65 cases.
- `./scripts/check_all_headers.sh --json` — `ok: true`, 56/56 public headers
  compile standalone and together.
- `make -j2 eval-wubuos-path-revalidate` — gate PASS
  (`obj/gate/wubuos_path_revalidate_gate.json`).
- `python3 scripts/wubu_os_path_revalidate_gate.py --self-test` — 24 planted
  failures rejected.

Example gate output:

```
gate-path-revalidate PASS: cases=65/65 inode=0 symlink=0 bytes=0 missing=0 tamper=0 effect_mismatch=0
```

## Integration and merge-train wiring

`src/wubu_os_path_revalidate.c` is compiled into the shared library (`SRCS`)
and is available to `wubuos` / `wubuos_fast`. `src/wubu_os_main.c` was
intentionally **not** edited in this lane because running lanes own it.

To wire it into the live `wubuos` CLI on the merge train:

1. After the path-permission gate allows a path, call
   `wubu_os_path_revalidate_bind(engine, path, &lease)` and carry `lease.lease_id`
   with the tool request.
2. Immediately before applying the path-scoped effect, call
   `wubu_os_path_revalidate_apply(engine, lease.lease_id, effect, user, &decision)`
   or, when the effect can run on a read-only descriptor,
   `wubu_os_path_revalidate_apply_fd(engine, lease.lease_id, effect_fd, user, &decision)`.
   The effect callback is not invoked on a denial. Prefer `apply_fd`: it
   operates on the exact inode that was validated, so the final path is never
   reopened.
3. Append the `WuBuOSPathRevalidateDecision` to the same wizard-training stream
   used by the step-permission and resume-provenance traces.
4. Provide a small dedicated CLI hook for the merge train rather than editing
   another lane's entry point; thresholds should stay in the gate script.

## Honest caveats

- **Userspace gate, not kernel mediation.** Revalidation and effect
  application are two steps, but `wubu_os_path_revalidate_apply_fd` passes the
  effect the descriptor opened during revalidation, so the effect does not
  re-resolve the path and a post-check swap cannot redirect it. The path-only
  `apply` callback still has that window and should not be used when a
  descriptor-based effect is possible. The descriptor handed to `apply_fd` is
  `O_RDONLY`, so write effects still need a writable descriptor opened at
  check time (not provided by this module), and neither path closes a race
  inside the kernel between `open` and `fstat`.
- **Descriptor offset is reset.** `apply_fd` rewinds the descriptor to offset
  0 before invoking the effect (after hashing); a callback that needs
  positional I/O should use `pread`/`pwrite` or seek explicitly.
- **Regular files only.** Directories, devices and special files are rejected
  (`NOT_REGULAR`); digesting arbitrary special files is outside this lane.
- **`realpath` on the host.** Resolution follows the host's mount namespace
  and symlink semantics; it is not a new rooted view of the filesystem.
- **Deterministic contract fixtures.** The suite uses temporary files under
  `/tmp` and exercises deterministic races, not live LLM workloads. The
  measured counts are contract counts, not field prevalence rates.
- **Trace, not crash journal.** NDJSON traces are for wizard training and
  audit; they are not a crash-recovery journal and do not rewrite torn tails.
- **Not yet independently red-teamed.** The contract bars are enforced by the
  gate, but no separate adversarial red-team pass has been run on this module.
- **CLI hook deferred to the merge train.** `scripts/wubu_plumber_check.py`
  reports `src/wubu_os_path_revalidate.c` as unwired until the `wubuos` entry
  point calls it; this lane intentionally left `src/wubu_os_main.c` untouched
  because running lanes own it.

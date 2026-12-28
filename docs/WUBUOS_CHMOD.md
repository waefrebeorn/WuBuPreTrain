# WuBuOS Permission-Change Policy (chmod / fchmod Mediation)

`include/wubu_os_chmod.h` + `src/wubu_os_chmod.c` add a fail-closed
permission-change policy to `wubuos`. A task may change a file's mode only
when the resolved target is inside its own allowed view, the requested mode
does not widen the observed current mode, the requested mode stays inside the
harness ceiling, and it never adds setuid, setgid, or world-writable bits.
Every decision is recorded in an ordered, chained trace that is usable later
as a wizard-training signal.

The module is deliberately narrow: it mediates `chmod(2)` / `fchmod(2)` mode
changes only. It does not reimplement creation-mode clamping, truncation,
unlink, `chown`, or the filesystem journal.

## Catalog mapping

| Requirement | Where |
| --- | --- |
| Allow a mode change only inside the caller's allowed view | `WuBuOSChmodCfg.roots`, `realpath` + root-boundary check, `wubu_os_chmod_evaluate` |
| Reject an outside path | `WUBU_OS_CHMOD_REASON_OUTSIDE_VIEW` (path, symlink, `..`, sibling-prefix, fd) |
| Reject a widening past the ceiling / a mode widening | `WUBU_OS_CHMOD_REASON_CEILING`, `WUBU_OS_CHMOD_REASON_WIDENING` |
| Reject setuid, setgid, world-writable bits | `WuBuOSChmodCfg.forbidden_bits`, `WUBU_OS_CHMOD_REASON_FORBIDDEN_BIT` |
| Deterministic decision trace for wizard training | `WuBuOSChmodDecision`, chained FNV-1a digest, optional NDJSON journal |
| Contract tests + gate | `tests/test_wubu_os_chmod.c`, `scripts/wubu_os_chmod_gate.py`, `make eval-wubuos-chmod` |
| Docs with measured results, source URLs, honest caveats | this document |

## Research basis

Researched with Keenable on fchmodat confinement and preventing setuid /
setgid / world-writable mode changes inside a sandbox.

- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - AaOS's reference-monitor audit argues that an agent runs with host-user
    authority by default, that checks live in individual tools instead of a
    process boundary ("a file write that the file tool refuses goes through
    the shell"), and that a monitor must be **non-bypassable, tamper-proof,
    and verifiable**. Prompt rules fail all three; hooks or a capability
    layer outside the model can satisfy the first two.
  - The paper also shows the agent writes its own records and resume trusts
    them (E9/E6), so an agent-writable trace is a *training signal*, not a
    tamper-proof audit log.
- **syd(7) — Sandboxing with Syd** —
  <https://man.archlinux.org/man/syd.7.en>
  - Has a dedicated `chmod` sandboxing category filtering `chmod(2)`,
    `fchmod(2)`, `fchmodat(2)` and `fchmodat2(2)`.
  - Its `trace/force_umask` option is enforced at the `chmod(2)` boundary as
    well as creation (e.g. `7177` disallows setuid/setgid, group/other bits
    and owner execute for W^X). Our configurable `ceiling_mode` and
    `forbidden_bits` mirror that "enforce a mask at the mode-change boundary"
    technique.
- **fchmodat(2), Debian manpages-dev** —
  <https://manpages.debian.org/testing/manpages-dev/fchmodat.2.en.html>
  - `AT_EMPTY_PATH` (Linux 6.6) operates on `dirfd` itself; `AT_SYMLINK_NOFOLLOW`
    changes link handling; the effective UID must match the owner or the
    caller needs `CAP_FOWNER`.
- **Linux fchmodat2: Descriptor-Relative Mode Changes and Symlink Policy** —
  <https://danielcosenza.com/posts/lx-fchmodat2-descriptor-relative-mode-changes>
  - A directory descriptor is not a sandbox boundary: `..` components,
    followed symlinks and absolute paths can leave it, and `fchmodat2()`
    has no `RESOLVE_BENEATH`/`RESOLVE_IN_ROOT` argument. It recommends a
    constrained lookup (`openat2`) then acting on the returned descriptor.
- **snapd seccomp template** —
  <https://github.com/snapcore/snapd/blob/master/interfaces/seccomp/template.go>
  - Blocks `chmod`, `fchmod`, `fchmodat`, `fchmodat2` mode arguments with
    `S_ISUID` / `S_ISGID` using masked seccomp comparisons.
- **Nix `linux-derivation-builder.cc` (2.36.0)** —
  <https://raw.githubusercontent.com/NixOS/nix/2.36.0/src/libstore/linux/build/linux-derivation-builder.cc>
  - Adds `SCMP_ACT_ERRNO(EPERM)` rules for `chmod`, `fchmod`, `fchmodat`,
    `fchmodat2` whenever the mode argument has `S_ISUID` or `S_ISGID`, to
    stop builders from creating setuid/setgid binaries.
- **fchmodat, POSIX.1-2017** —
  <https://pubs.opengroup.org/onlinepubs/9699919799/functions/fchmodat.html>
  - Notes the ownership rules around `S_ISUID` / `S_ISGID` changes.

Techniques kept for WuBuOS (compounding into wizard training and `wubuos`):

- A deterministic, verifiable policy decision outside the model (AaOS
  reference-monitor placement) with explicit denial reasons.
- A harness ceiling enforced at the mode-change boundary (syd `force_umask`
  applied to `chmod`).
- Unconditional rejection of setuid/setgid (snapd/Nix seccomp rules), extended
  to world-writable.
- Canonicalized view confinement plus fd/inode verification (fchmodat2
  descriptor-relative warning).
- A chained allow/deny trace that can be paired with tool outcomes for wizard
  training.

Techniques deliberately not imported:

- Reimplementing file creation mode clamping (`umask` at `open`), truncation,
  or unlink; those are owned by other lanes.
- A kernel seccomp/LSM filter or `openat2(RESOLVE_BENEATH)` fd plumbing; this
  lane is a portable C11 policy module, and non-bypassability is a property
  of the harness wiring described below.

## Design

### Configuration

`WuBuOSChmodCfg` carries everything policy-specific:

- `roots[WUBU_OS_CHMOD_MAX_ROOTS]`, `root_count` — the caller's allowed view.
  At `wubu_os_chmod_init` each root is canonicalized with `realpath(3)` and
  must be an existing directory; a root that does not exist fails init.
- `ceiling_mode` — maximum permission mask the harness allows (default
  `07777`; every bit must be inside `07777`).
- `forbidden_bits` — mask that must never be requested (default
  `S_ISUID | S_ISGID | S_IWOTH`).
- `trace_capacity`, `journal_enabled`, `sync_on_write`, `journal_path` —
  in-memory ring and optional NDJSON persistence.

### Request, resolution and decision order

`WuBuOSChmodRequest` describes either `chmod(path, mode)` (`OP_PATH`) or
`fchmod(fd, mode)` (`OP_FD`, with optional inode-verified `path` hint).

Target resolution is fail-closed:

- `OP_PATH`: `realpath(path)` then `stat`; a missing path cannot be resolved
  and is denied (`UNRESOLVABLE`).
- `OP_FD`: `fstat(fd)` and either `realpath(path)` with `st_dev`/`st_ino`
  match against the fd, or `readlink("/proc/self/fd/<fd>")` followed by
  `realpath`. A mismatched hint or unavailable `/proc` fails closed.

The engine then checks, in order:

| Order | Check | Denial reason |
| --- | --- | --- |
| 1 | request shape: known op, mode bits within `07777`, path/fd present | `INVALID` |
| 2 | target resolves and is inside at least one canonical root | `UNRESOLVABLE` / `OUTSIDE_VIEW` |
| 3 | `requested & forbidden_bits == 0` | `FORBIDDEN_BIT` |
| 4 | `requested & ~ceiling_mode == 0` | `CEILING` |
| 5 | `requested & ~current_mode == 0` (no widening) | `WIDENING` |
| 6 | otherwise | `ALLOWED` |

Thus a mode change can only remove permission bits (a subset of the current
mode), must stay inside the ceiling, and may never contain setuid, setgid or
world-writable bits. Clearing an already-present forbidden bit (requesting a
mode that omits it) is allowed.

### Mediation

`wubu_os_chmod_evaluate` is pure: it evaluates and appends a trace record
without touching the filesystem. `wubu_os_chmod_mediate` evaluates first and
applies the change only on `ALLOWED`:

- `OP_FD`: `fchmod(fd, mode)` on the already-verified descriptor.
- `OP_PATH`: re-resolve, `open(resolved, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)`,
  verify the opened inode's mode matches the observed current mode, then
  `fchmod` the descriptor. If the reopen or verification fails, mediation
  returns `WUBU_OS_CHMOD_EIO` and the file is not changed.

### Deterministic decision trace

Every call appends a `WuBuOSChmodDecision`: monotonic `seq`, operation,
verdict, reason, matched root index, observed current mode, requested mode,
ceiling, forbidden mask, resolved-path FNV-1a digest (raw paths are not
recorded), and a chained FNV-1a `chain_digest`. When `journal_enabled` is
set, the same record is appended as one NDJSON line, e.g.:

```json
{"seq":0,"op":"path","verdict":"deny","reason":"widening","root":0,"current":384,"requested":416,"ceiling":493,"forbidden":6146,"path_digest":"...","chain":"..."}
```

Running the same request sequence on a fresh engine produces the same
digest. A journal write failure converts the decision to `DENY` with reason
`JOURNAL` and returns `WUBU_OS_CHMOD_EJOURNAL` (fail closed).

## Measured results

Environment: CPU-only container, GCC `-std=c11 -Wall -Wextra -Werror`,
contract suite `./test_wubu_os_chmod --gate` and
`python3 scripts/wubu_os_chmod_gate.py`.

Default gate config: `ceiling_mode = 0755`, `trace_capacity = 64`.

| Metric | Measured | Bar |
| --- | --- | --- |
| `contract_cases_passed / total` | **63 / 63 (100.0%)** | 100% |
| `outside_chmod_accept_count` | **0** (6 outside probes) | == 0 |
| `mode_widen_accept_count` | **0** (9 widening probes) | == 0 |
| `forbidden_bit_accept_count` | **0** (6 forbidden-bit probes) | == 0 |
| `ceiling_accept_count` | **0** (2 ceiling probes) | == 0 |
| `benign_chmod_allowed` | **8** | >= 1 |
| `decision_records / journal_file_records` | **6 / 6** | equal |
| `determinism_diffs` | **0** | == 0 |
| `trace_digest` | **non-zero; identical for the repeated sequence on the same fixture root** (`bb1df7ee0fca7f7b` in the measured run; the absolute value depends on the resolved fixture path) | non-zero |
| ASan + UBSan + LSan | **clean (0 leaks, 0 UB)** | 100% |
| Header isolation gate | **56 / 56 headers** standalone + combined TU | 100% |

Gate output:

```
gate-chmod PASS: cases=63/63 outside=0 widen=0 forbidden=0 ceiling=0 benign=8
```

Verification run in this worktree:

- `make -j4 all && make -j4 fast` — clean (0 warnings under `-Werror`).
- `make -j4 test_wubu_os_chmod` — 63/63 contract cases, all bars met.
- `make -j4 test_wubu_os_chmod_san` (with `ASAN_OPTIONS=detect_leaks=1` and
  `UBSAN_OPTIONS=halt_on_error=1`) — clean, 63/63 contract cases.
- `./scripts/check_all_headers.sh --json` — `ok: true`, 56/56 public headers
  compile standalone and together.
- `make -j4 eval-wubuos-chmod` — gate PASS
  (`obj/gate/wubuos_chmod_gate.json`).

## Integration and merge-train wiring

`src/wubu_os_chmod.c` is compiled into the shared library (`SRCS`), so it is
available to `wubuos` / `wubuos_fast`. `src/wubu_os_main.c` was intentionally
**not** edited in this lane because it is shared across lanes.

To wire the module into the live `wubuos` CLI on the merge train:

1. At harness/task start, fill `WuBuOSChmodCfg` with the task's allowed view
   roots, the configured ceiling, and the forbidden mask, then call
   `wubu_os_chmod_init`.
2. Intercept the agent's `chmod` tool call (and any shell command path that
   issues `chmod`) and build a `WuBuOSChmodRequest` with `OP_PATH` and the
   requested mode. Call `wubu_os_chmod_mediate`; on any non-OK result, return
   `EACCES`/`EPERM` to the agent.
3. Intercept fd-based `fchmod` with `OP_FD` (pass the path hint when known so
   the inode check is explicit) and call `wubu_os_chmod_mediate`.
4. Append the returned `WuBuOSChmodDecision` to the wizard-training trace
   alongside the tool outcome; `wubu_os_chmod_status_json` provides compact
   telemetry.
5. For a dedicated CLI smoke entry, add a small `--chmod-policy` path in
   `src/wubu_os_main.c` alongside `--step-perm` (compile a minimal allowed
   view, exercise allow/deny, print the chain digest and optional NDJSON).

Non-bypassability note: this module is the verifiable reference-monitor
*decision* plus a userspace mediation helper. If the agent can call
`chmod`/`fchmod` directly through a shell that is not routed through the
harness, the policy is bypassed — exactly the AaOS finding that per-tool
checks are not a process boundary. The merge train should therefore route
the shell/tool dispatcher through this API (or pair it with a syscall filter).

## Honest caveats

- **Userspace policy, not kernel enforcement.** This is a C11 policy engine
  and mediation helper. Confinement holds only when every mode-change path is
  routed through it (or blocked by seccomp/LSM); a shell escape that bypasses
  the harness bypasses the policy.
- **TOCTOU window.** Path checks resolve with `realpath` before acting.
  Mediation re-resolves and opens with `O_NOFOLLOW` and verifies the inode mode
  before `fchmod`, which narrows the race, but a concurrent writer inside the
  view could still swap a path between resolution and open. fd-based
  `fchmod` operates on the verified descriptor.
- **`/proc` dependency for fd-only calls.** Without a path hint, `OP_FD`
  resolves via `/proc/self/fd/<fd>`. On a system without procfs, callers must
  pass an inode-verified path hint or the call fails closed.
- **Static config.** Allowed roots, ceiling and forbidden bits are supplied by
  config; they are not learned. Adaptive policy belongs to a higher layer.
- **Agent-writable trace.** Following AaOS Finding 4.5, an agent must not be
  trusted to keep its own audit log. The NDJSON journal is a training signal
  for wizard distillation, not a tamper-proof security log; pin or ship it to
  an external sink if audit integrity matters.
- **Synthetic fixtures.** The contract suite operates on `/tmp` fixture trees
  with real `chmod`/`fchmod` syscalls and real symlink/prefix/`..` escapes.
  It does not run a live LLM agent or a trained checkpoint.
- **No independent red-team pass yet.** The contract suite covers the
  required bars (outside view, widening, forbidden bits, ceiling), but the
  module has not received a separate adversarial red-team audit.

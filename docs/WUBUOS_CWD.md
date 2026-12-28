# WuBuOS Harness-Mediated Working-Directory Confinement

`wubuos` now ships a working-directory confinement layer
([`include/wubu_os_cwd.h`](../include/wubu_os_cwd.h),
[`src/wubu_os_cwd.c`](../src/wubu_os_cwd.c)) for agent children. The harness
owns the allowed view, mediates every `chdir`, and validates the working
directory of every child launch:

1. **Inside-only `chdir`** — a task may change directory only to a directory
   inside its own allowed view.
2. **Fail-closed escapes** — a `chdir` outside the view, a `chdir` through a
   symlink that escapes the view, and a launch whose working directory is
   outside the view are denied and leave the current directory untouched.
3. **Deterministic decision trace** — every allow/deny decision is recorded
   with a monotonic sequence number and a chained digest, and can be exported
   as NDJSON for wizard-training traces.

This lane deliberately does **not** re-implement namespaces, path revalidation,
or the rooted restricted file view. The view root and every candidate
directory are canonicalized by the OS resolver (`realpath`) and checked with a
path-component boundary comparison; the rooted restricted file view stays in
`wubu_os_fs_journal`, the shell sandbox stays in `wubu_os_shell`, and no
mount/pid namespace logic lives here.

## Why confine the working directory

An agent that can `chdir` anywhere implicitly controls every relative path its
children resolve. A task restricted to a view can trivially escape by walking a
parent component or by following a symlink that points out of the view. The
kernel's `chroot` is not a substitute: it requires privilege and does not close
open directory descriptors, so an inherited or pre-opened descriptor can
`fchdir` back out of the jail ([chroot(2)][chroot],
[Chroot Confines Path Resolution, Not the Process][chroot-not-process],
[Filesystem and Process Isolation Boundaries][isolation-boundaries]). The
modern per-call analogue is `openat2(2)` with `RESOLVE_BENEATH` /
`RESOLVE_NO_SYMLINKS`, which rejects escaping resolutions with `EXDEV`
([openat2(2)][openat2]).

This module is the userspace harness-level counterpart for `chdir` and launch
working directories: it decides at the tool boundary, records the decision,
and fails closed. It composes with the other `wubuos` layers and produces
wizard-training traces (the same design pattern as the step-permission engine
and the filesystem journal).

## API and data model

| API | Purpose |
|---|---|
| `wubu_os_cwd_default_config` | Default `trace_capacity`, journal disabled; all overridable. |
| `wubu_os_cwd_validate_config` | Reject zero capacity or an enabled journal without a path. |
| `wubu_os_cwd_init` / `destroy` | Canonicalize `allowed_view`, require a directory, open the optional NDJSON journal, start at the view root. |
| `wubu_os_cwd_view_root` / `getcwd` | Read the canonical view root and the current canonical directory. |
| `wubu_os_cwd_chdir` | Mediate one `chdir`; returns `WUBU_OS_CWD_OK` only when the target is a directory inside the view, otherwise fails closed and leaves the cwd unchanged. |
| `wubu_os_cwd_launch_check` | Validate a child launch's working directory without mutating the session cwd; `NULL`/empty inherits the current directory. |
| `wubu_os_cwd_trace_get` / `trace_count` / `trace_digest` | Ordered, bounded ring trace and chained digest. |
| `wubu_os_cwd_export_trace_jsonl` | Write the retained trace as NDJSON. |
| `wubu_os_cwd_status_json` | Emit session state and counters as one JSON line. |
| `wubu_os_cwd_run_contract` | Built-in contract runner shared by the test binary and the gate. |

`WuBuOSCwdDecision` carries `seq`, `op` (`chdir` / `launch`), `verdict`
(`allow` / `deny`), a `reason`, the raw `requested` path, the canonical
`resolved` path, and the per-record `chain_digest`. Reasons distinguish
`inside`, `outside`, `symlink_escape`, `missing`, `not_directory`, and
`invalid`, so a training trace can learn the difference between a benign
attempt and an active escape.

### Resolution and classification

1. The requested path is joined against the session's canonical cwd (or used
   as-is when absolute) and validated for length and control characters.
2. A lexical copy is normalized (collapsing `.` and `..` without consulting
   symlinks) for classification only.
3. The OS `realpath` resolver canonicalizes the candidate.
4. If the resolved path is outside the canonical view root:
   - if the lexical path was inside the view, the denial is classified as
     `symlink_escape`;
   - otherwise it is classified as `outside`.
5. The target must exist and be a directory; missing targets and non-directory
   targets are denied with their own reasons.

An in-view symlink that resolves to another directory inside the view is
allowed (the restriction is on the resolved target, not on the symlink bit).
Every deny leaves `session->cwd` unchanged.

## Deterministic decision trace and wizard training

`chain_digest` is an FNV-1a chain over `(prev_digest, seq, op, verdict, reason,
requested, resolved)`. Replaying the same operation sequence against the same
directories yields the same digest, so the trace can be used as a
reward/verification signal for wizard training without storing a full text
trajectory. With `journal_enabled`, each decision is appended as a single JSON
line to `cfg.journal_path`; `wubu_os_cwd_export_trace_jsonl` dumps the
retained ring buffer.

## Relation to nearby `wubuos` work

- **AaOS / "Ring-0 by Default"** maps agent capabilities onto OS subsystems and
  argues that protections must be reference monitors outside the model rather
  than prompt text ([arXiv:2610.33753v1][aaos]). Working-directory confinement
  is one such reference-monitor decision: the harness, not the model, decides
  whether a child can move.
- **`wubu_os_fs_journal`** owns the rooted restricted file view and per-path
  permission gate. This module only decides directory moves; the two compose
  (a task's view root is typically the filesystem journal workspace root).
- **`wubu_os_shell`** owns the persistent shell session and its sandbox. A
  future shell `cd`/launch path can call `wubu_os_cwd_chdir` and
  `wubu_os_cwd_launch_check` instead of re-deriving containment.
- **`wubu_os_step_perm`** and **`wubu_os_resume`** already show the same
  decision-trace and chained-digest pattern that makes the trace usable for
  wizard training.

## Merge-train wiring note (no live CLI edit in this lane)

This lane intentionally does not edit `src/wubu_os_main.c` or
`src/wubu_main.c`. If the merge train wants a live `wubuos` demo, add a small
dedicated handler (for example `--cwd-view <root> --cwd-chdir <path>` and
`--cwd-launch <cwd>` calling `wubu_os_cwd_init`, `wubu_os_cwd_chdir`, and
`wubu_os_cwd_launch_check`, then printing `wubu_os_cwd_status_json`). The
library and its contract runner are already usable without any CLI hook.

## Measured results

Environment: CPU-only, Linux, strict C11 build (`-Wall -Wextra -Werror`).

| Measurement | Result |
|---|---|
| Build: `make -j4 all && make -j4 fast` | 0 warnings under `-Werror`; all artifacts non-empty |
| Header isolation: `./scripts/check_all_headers.sh --json` | `headers_ok = 56/56`, `combined_tu_ok = true` |
| Contract suite: `./test_wubu_os_cwd` | 79 assertions passed, 0 failed; 79/79 contract cases |
| `outside_cwd_accept_count` | **0** (parent climb, absolute outside, and nested climb denied) |
| `symlink_escape_cwd_accept_count` | **0** (in-view symlink allowed; escaping symlink denied) |
| `outside_launch_cwd_accept_count` | **0** (outside and symlink-escape launch cwd denied) |
| `determinism_diffs` | **0** (same sequence on fresh sessions gives the same chain digest) |
| `contract_cases_passed` | **79 / 79 = 100%** |
| Targeted gate: `make eval-wubuos-cwd` | PASS (`obj/gate/wubuos_cwd_gate.json`, 7 checks) |
| ASan+UBSan+LSan: `make -j4 test_wubu_os_cwd_san` | 79/79 passed, 0 leaks, 0 UB |
| Wall time | ~0.005 s (test), ~0.032 s (sanitizer), ~0.034 s (gate) on this box |

## Sources

- [openat2(2) — Linux manual page](https://man7.org/linux/man-pages/man2/openat2.2.html):
  `RESOLVE_BENEATH` rejects escaping path resolutions with `EXDEV`;
  `RESOLVE_NO_SYMLINKS` and `RESOLVE_NO_MAGICLINKS` restrict symlink tricks.
- [chroot(2) — Linux manual page](https://kernel.org/doc/man-pages/online/pages/man2/chroot.2.html):
  `chroot` is not a security boundary on its own.
- [Chroot Confines Path Resolution, Not the Process](https://mercemay.com/articles/operating-systems/isolation-and-namespaces/chroot-path-resolution-escapes):
  open directory descriptors and `fchdir` bypass `chroot`'s path walk.
- [Filesystem and Process Isolation Boundaries](https://blackhat.uz/research/filesystem-and-process-isolation-boundaries):
  the classic `fchdir` breakout and why namespaces/pivot_root are required at
  the kernel boundary.
- [Ring-0 by Default: Agents as Operating Systems (AaOS)](https://arxiv.org/html/2610.33753v1):
  OS-subsystem map of deployed agents and the reference-monitor argument.
- [Securing agents](https://gowind.github.io/blog/securing_agents): practical
  agent confinement discussion (`chroot` escape via `fchdir`, Landlock).

## Honest caveats

- **Userspace, not a kernel sandbox.** No FUSE, mount namespace, or syscall
  interception is added here. Only code paths that call this API (or a future
  harness shim) are mediated; an arbitrary child process can still call
  `chdir`/`fchdir` directly. Kernel enforcement remains the job of
  namespaces/Landlock/`openat2` as discussed in the sources above.
- **`realpath`-at-decision-time (TOCTOU).** The decision resolves the target at
  mediation time. An adversarial process that can rename/swap a directory
  between the check and the harness's actual `chdir` can race the decision.
  Callers that need race-free confinement should pin a directory file
  descriptor or perform the final move on the already-canonicalized path (or
  use `openat2` with `RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS`).
- **Canonical path, not a pinned descriptor.** `view_root` and `cwd` are stored
  as canonical strings. If the view root itself is moved or replaced after
  `init`, subsequent comparisons use the old canonical path.
- **Path length bound.** Requests must fit in `WUBU_OS_CWD_PATH_MAX` (1024
  bytes); longer paths are denied rather than truncated.
- **No privilege drop and no file-content policy.** This layer only constrains
  directory selection. File read/write permissions, secret redaction, and
  staging remain owned by `wubu_os_fs_journal`; shell command policy remains
  owned by `wubu_os_shell`.
- **Not red-team audited.** The contract suite and gate cover the stated
  escape vectors (outside, symlink escape, outside launch) but the module has
  not yet received an independent adversarial audit.
- **No live CLI hook in this lane.** The module is a new library path plus
  contract runner; wiring into `wubuos` is left to the merge train so this lane
  stays disjoint from `src/wubu_os_main.c`.

[chroot]: https://kernel.org/doc/man-pages/online/pages/man2/chroot.2.html
[chroot-not-process]: https://mercemay.com/articles/operating-systems/isolation-and-namespaces/chroot-path-resolution-escapes
[isolation-boundaries]: https://blackhat.uz/research/filesystem-and-process-isolation-boundaries
[openat2]: https://man7.org/linux/man-pages/man2/openat2.2.html
[aaos]: https://arxiv.org/html/2610.33753v1
# WuBuOS Executable Launch Confinement

`include/wubu_os_exec_allow.h` + `src/wubu_os_exec_allow.c` confine a `wubuos`
agent child to executing only an executable that is **both** inside its
anchored allowed view **and** on an explicit caller-supplied allow list.
A `#!` script is confined as well: the interpreter named on its shebang line
must itself be an in-view, non-script regular executable on the same allow
list, otherwise the launch is denied `EINTERP`.
It is a standalone C11 library module (plus `fexecve()` launch helper) and
does **not** re-implement cwd confinement, the umask ceiling, path
revalidation, namespaces, or the rooted restricted file view
(`wubu_os_restricted_view`).

## Contract

| Request | Outcome |
| --- | --- |
| `bin/ok` (regular, executable, in view, allow-listed) | allowed; canonical relative + resolved path recorded |
| root-prefixed absolute path to an allow-listed in-view file | allowed when `cfg.allow_absolute_inside_root` is true |
| normalized request (`bin//./ok`, `bin/ok/`) | allowed, normalized to the same allow-list entry |
| in-view executable not on the allow list (`bin/other`) | denied `ENOTALLOWED` |
| `..` component (relative, nested, sibling escape, or inside an absolute root prefix) | denied `ETRAVERSAL` |
| absolute path outside the view (`/bin/sh`, outside root, prefix-confusable sibling) | denied `EOUTSIDE` |
| any symlink component (relative escape, absolute escape, directory escape, nested, or in-view link) | denied `ESYMLINK` |
| non-regular target (directory, FIFO, …) | denied `ENOTREG` |
| regular file without any execute bit (e.g. mode `0644`, even if allow-listed) | denied `ENOTEXEC` |
| `#!` script whose interpreter is outside the view, not allow-listed, a symlink, or itself a script | denied `EINTERP` |
| `#!` script whose interpreter is an in-view allow-listed non-script regular executable | allowed (script + interpreter both confined) |
| in-view executable whose name is a prefix sibling of an allow entry (`bin/ok_evil` vs `bin/ok`) | denied `ENOTALLOWED` (exact match, never prefix) |
| hard-link alias of an allow-listed inode under a different path (`bin/ok_hardlink`) | denied `ENOTALLOWED` (path policy, not inode identity) |
| missing component / non-directory parent / empty or `.` request | denied (`ENOTFOUND` / `ENOTDIR` / `EINVAL`) |
| allow entry with `..`, empty path, or absolute path outside the view | rejected on `add` |
| allow-list full | denied `EFULL` |

The allowed view is anchored on a directory descriptor opened once at
`wubu_os_exec_allow_init` (`O_DIRECTORY | O_CLOEXEC` on the canonical
`realpath` of the root). Each request is normalized, then walked component by
component with `fstatat(..., AT_SYMLINK_NOFOLLOW)`; intermediates are opened
with `O_DIRECTORY | O_NOFOLLOW`, and the final authorized target is opened
with `O_NOFOLLOW | O_CLOEXEC` and re-`fstat`ed to confirm it is the same
inode that was checked. Absolute inputs are compared to the canonical root
with a component-boundary prefix test, so `/x/root_evil` cannot masquerade as
`/x/root`.

Symlinks are rejected outright (rather than merely contained), matching the
fail-closed design of `wubu_os_restricted_view`. The allow list is exact:
a binary is permitted only when the normalized in-view relative path matches
an entry added through `wubu_os_exec_allow_add` from the caller's policy.

## API

`WuBuOSExecAllowCfg` carries every bound (`root`, `max_path_bytes`,
`max_components`, `max_allow_entries`, `trace_capacity`, `seed`,
`allow_absolute_inside_root`); nothing is a compiled-in tuning constant.

* `wubu_os_exec_allow_default_config` / `_validate_config` / `_init` / `_destroy`
* `wubu_os_exec_allow_add` — add one explicit allow entry (duplicates are
  idempotent; relative entries are normalized; absolute entries must be
  inside the view)
* `wubu_os_exec_allow_count`
* `wubu_os_exec_allow_check` — authorization decision without returning the
  target fd (it briefly opens the authorized inode to run the same script
  interpreter check, so `check` and `authorize_fd` always agree)
* `wubu_os_exec_allow_authorize_fd` — same checks plus an
  `O_NOFOLLOW | O_CLOEXEC` open of the authorized inode. On success it returns
  the fd for the caller's `fexecve()`/`execveat()`, so the kernel never
  re-resolves a path that could have changed after the check; a denied request
  writes `-1`.
* `wubu_os_exec_allow_spawn` — authorize, `fork()`, then `fexecve()` the exact
  authorized descriptor. Returns `WUBU_OS_EXEC_ALLOW_OK` only when the child
  exited 0; a denied request never forks. The child clears `FD_CLOEXEC` on the
  validated descriptor before `fexecve()` so `#!` interpreters can read the
  script; ELF callers that want the tighter `O_CLOEXEC` path should use
  `authorize_fd` + their own `fexecve`.
* `wubu_os_exec_allow_trace_count` / `_trace_get` / `_trace_seq` / `_trace_digest`

### Wizard-training traces

Every public decision (`check`, `authorize_fd`, and the authorization step of
`spawn`) records one deterministic `WuBuOSExecAllowTrace` (up to
`trace_capacity`, with dropped decisions counted in `trace_dropped`):

```
seq, allowed, status, absolute_input, allow_matched, allow_index,
path_digest, chain_hash, requested, relative, resolved, reason
```

Each entry is chained into a 64-bit FNV-1a hash seeded from `cfg.seed`;
`wubu_os_exec_allow_trace_digest` folds the chain head with the decision count
so two independent instances fed the same request sequence produce the same
digest. Allowed and denied decisions are therefore directly consumable as
wizard-training supervision.

## Merge-train wiring

No live `wubuos` CLI hook is added in this lane (`src/wubu_os_main.c` and
`src/wubu_main.c` are intentionally untouched). The merge train can wire the
module as follows:

1. Add `--exec-root DIR` and repeatable `--exec-allow REL` flags to
   `src/wubu_os_main.c` (and/or the shell path handler in
   `src/wubu_os_shell.c`), hold a `WuBuOSExecAllow` in the session state, and
   add each allow entry at session start.
2. Route every child-exec site through `wubu_os_exec_allow_spawn` (or
   `authorize_fd` + `fexecve`) so the check sits at the process boundary
   rather than in one tool; keep the existing cwd, umask, and restricted-view
   handling separate.
3. Register the module as a gate-only module in
   `scripts/wubu_wiring_audit.py` (already done by the Lane 19 red-team so the
   Gate AL wiring audit passes while the module is unwired), then add a
   `gate_wubuos_run` entry in `scripts/wubu_regression_eval.sh` and the
   matching gate id to `MANIFEST["regression_gates"]` in
   `scripts/check_all_headers.sh`.
4. Fold `eval-wubuos-exec-allow` into `eval-regress`.

## Measured results (this worktree)

Fast feature verification only; the full strict regression belongs to the
single merge train.

```
make clean && make -j4 all && make -j4 fast   # pass, -Werror, 0 warnings
./test_wubu_os_exec_allow --gate              # 320 checks passed, 0 failed
make eval-wubuos-exec-allow                   # gate-ea PASS (28/28 contract)
./scripts/wubu_os_exec_allow_gate.py --self-test
                                              # 46 planted failures rejected
python3 tests/test_wubu_os_exec_allow_redteam.py
                                              # PASS
make -j4 test_wubu_os_exec_allow_san          # ASan+UBSan+LSan pass, 0 leaks
./scripts/check_all_headers.sh --json         # headers_ok=74/74, combined_tu_ok=true
python3 scripts/wubu_wiring_audit.py --root . --obj-dir obj/fast
                                              # passed=true, 0 unreachable
```

Gate report (`obj/gate/wubuos_exec_allow_gate.json`):

| Metric | Value | Bar |
| --- | --- | --- |
| `contract_cases_passed` / `_total` | `28 / 28` (`100.0%`) | `100%` |
| `outside_view_accept_count` | `0` | `== 0` |
| `symlink_escape_accept_count` | `0` | `== 0` |
| `traversal_escape_accept_count` | `0` | `== 0` |
| `not_allowlisted_accept_count` | `0` | `== 0` |
| `non_exec_accept_count` | `0` | `== 0` |
| `interpreter_accept_count` | `0` | `== 0` |
| `resolved_outside_count` | `0` | `== 0` |
| `escape_attempts_total` | `20` | `>= 1` |
| `allowed_count` / `denied_count` | `15` / `76` | — |
| `denied_not_allowlisted` / `denied_symlink` | `10` / `16` | — |
| `denied_outside` / `denied_traversal` | `9` / `13` | — |
| `denied_not_exec` / `denied_not_regular` | `3` / `3` | — |
| `opened_fds` / `spawned` | `7` / `2` | `>= 1` |
| `trace_records` / `trace_dropped` | `91` / `0` | — |
| `deterministic_trace_diffs` | `0` | `== 0` |

Contract fixtures cover: relative / normalized / absolute in-view allow-listed
executables, in-view binary absent from the allow list, in-view prefix-sibling
executable and hard-link alias (both denied), relative and nested `..`
traversal, sibling traversal, `/bin/sh`, outside binary, prefix-confusable
sibling root, absolute-prefix `..`, relative / absolute / directory / nested /
in-view symlinks, non-executable regular file, directory target, missing file,
empty path, `.`, non-directory parent, script interpreter outside the view /
unlisted / symlinked / allow-listed, allow-list validation and capacity,
config validation, bounded trace capacity, descriptor inode binding, a
post-authorization rename + symlink swap (the authorized fd still launches the
original inode; re-authorizing the swapped path fails closed), trace
determinism across two independent views, and real `spawn()` confinement
(unlisted script never runs; allow-listed script runs and exits 0).

## Sources (live `keenable` research, 2026-12-27)

* *Names Are Not Objects: Object-Bound Confinement for Compromised AI Coding
  Agents* — https://arxiv.org/html/2610.14488v1 — names the path/object gap
  (symlinks, `..`, directory swaps) and argues a check must resolve the object
  it authorizes and bind the decision to that object at use; motivates the
  anchored `O_NOFOLLOW` walk plus authorized-inode descriptor.
* `sbexec` / SBE documentation — https://docs.rs/crate/sbexec/0.4.0 — Linux
  path rules are opened with descriptor-relative `openat2` using
  `RESOLVE_BENEATH`, `RESOLVE_NO_SYMLINKS`, and `RESOLVE_NO_MAGICLINKS`;
  executable paths use a Landlock allowlist and fail closed; notes the
  hard-link caveat of inode-based authorization.
* `syd(7)` manual — https://man.archlinux.org/man/syd.7.en — `exec` confinement
  covers `execve`, `execveat`, `mmap`, and `memfd_create`; scripts require
  checking both script and interpreter; denies `/proc` magic links to other
  processes.
* `cloudllm::cloudllm::tools::bash` — https://docs.rs/cloudllm/0.16.3/cloudllm/cloudllm/tools/bash
  — a cwd restriction alone does not prevent a symlink out of the directory;
  recommends an OS-level `execve` allowlist rather than string matching.
* `cdxgen/safer-exec` — https://github.com/cdxgen/safer-exec — rules match
  relative, dot-segment, up-level and absolute forms after resolution, plus the
  symlink-resolved real path so a symlink standing in for a denied target does
  not bypass a rule.
* *Testing What Coding Agents Authorize and What Shells Execute* —
  https://arxiv.org/html/2611.29546v1 — prefix allow-list matching can disable
  a sandbox; dispatch approved plans directly with `execve` instead of a shell.
* *261004_exec-carriers* — https://lambdabetaeta.github.io/ral/wiki/decisions/261004_exec-carriers
  — a user-writable symlink to a system binary must not be trusted, since its
  owner can repoint it; carrier trust is about the resolved object.
* `execveat(2)` manual — https://man7.org/linux/man-pages/man2/execveat.2.html
  — `AT_EMPTY_PATH` executes the exact file descriptor (no pathname
  re-resolution); a `#!` script requires the descriptor not be `O_CLOEXEC`
  and is passed to the interpreter as `/dev/fd/N`, and the interpreter itself
  is opened by ordinary path resolution — which is why the module checks the
  script's interpreter path against the same allow list.
* `exec(3p)` manual — https://man7.org/linux/man-pages/man3/exec.3p.html —
  `fexecve()` exists so a file verified on its descriptor is not exchanged
  for another between the check and the execution.
* *execveat(2): execute a binary you already have open* —
  https://rodhat.com/tips/2026-10-20-execveat-execute-by-fd — documents the
  check-then-open TOCTOU gap in pathname-based exec and why the open
  descriptor is the verified handle.
* *execveat Binds Program Execution to an Open File Reference* —
  https://nalar.dev/execveat-binds-program-execution-to-an-open-file-reference
  — notes the `#!` close-on-exec/ENOENT trade-off: clearing `FD_CLOEXEC`
  makes the script readable by the interpreter but leaks the descriptor.

## Honest caveats

* This is a **policy + launch primitive, not kernel-enforced confinement**.
  A process that can issue raw `execve(2)` syscalls is not stopped by this
  library; a seccomp/LSM/Landlock profile that restricts `execve` to the same
  allow list is still the stronger boundary. The module provides the
  fail-closed check and an `fexecve()` path that avoids check-to-use path
  re-resolution.
* All symbolic links are rejected, including in-view links, which is stricter
  than kernel containment (`RESOLVE_BENEATH`). A future flag could relax this
  with kernel-enforced containment.
* `authorize_fd` re-opens the target with `O_RDONLY | O_NOFOLLOW | O_CLOEXEC`;
  an execute-only file (mode `0111` with no read bit) is therefore denied
  `EACCES` even if it is on the allow list. `check()` performs the same open
  to run the script interpreter check, so it denies execute-only targets too.
  This is fail-closed.
* A `#!` script is only allowed when its interpreter line names an absolute
  path inside the view that resolves (through the same `O_NOFOLLOW` walk) to a
  non-script, allow-listed regular executable. The interpreter path is parsed
  from the first line of the already-authorized descriptor, and a nested `#!`
  interpreter is rejected (`EINTERP`). Shebang arguments (e.g.
  `/usr/bin/env python3`) are not examined; the named interpreter itself must
  be in-view and allow-listed.
* Hard links inside the view share the target inode. If an inode is reachable
  through an allow-listed path, another in-view hard link to the same inode
  would fail the exact-path allow-list check (denied); the inverse — a
  non-allowlisted path to an allowed inode — is denied by path. Operators
  should treat allow entries as path policy, not inode identity.
* The `spawn` helper clears `FD_CLOEXEC` in the child so `#!` interpreters can
  read the authorized script; use `authorize_fd` directly if the caller wants
  `O_CLOEXEC` preserved for an ELF binary. The kernel hands the interpreter
  `/dev/fd/N`, so the descriptor is inherited by the interpreter (the same
  trade-off documented in `execveat(2)`).
* No live `wubuos` CLI hook is added here; the merge train must wire
  `--exec-root` / `--exec-allow` (steps above) before claiming end-to-end
  child-exec confinement. The module is registered as gate-only in
  `scripts/wubu_wiring_audit.py` so Gate AL records that gap instead of
  failing on an unreachable `SRCS` module.
* Gate numbers are deterministic synthetic-fixture measurements, not a live
  agent-session measurement. Trace digests include the requested path strings,
  so absolute-path fixtures make the digest PID-dependent across runs;
  determinism is checked between two independent instances in one run.
* No numeric version suffix or manifold constant is used; all structural
  limits are `WuBuOSExecAllowCfg` fields with config-overridable values.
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

The persistent shell session manager (`include/wubu_os_shell.h` +
`src/wubu_os_shell.c`) now routes every interpreter launch through this
module.  Phase 20 Lane 23 replaced the raw `execve("/bin/sh")` at the shell
handler with an authorized-descriptor `fexecve()` launch and added an optional
attached allow policy that also gates command-position executable paths and
restricts the child `PATH`.  The `wubuos` CLI still has no
`--exec-root` / `--exec-allow` flags (see [Merge-train wiring](#merge-train-wiring)),
so end-to-end CLI confinement remains library-only until the merge train wires
the flags.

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

## Shell session confinement (Lane 23)

Before Lane 23, `src/wubu_os_shell.c` called `execve("/bin/sh", ...)` directly
and never consulted `wubu_os_exec_allow`.  Measured on the pre-fix tree with a
policy whose allow list was empty (`allow_count=0`):

```
exec_allow_check(/bin/sh) = -3 (EOUTSIDE, allowed=0)
wubu_os_shell_session_run("echo shell-still-execs-bin-sh")
  -> rc=0 denied=0 exit=0 output="shell-still-execs-bin-sh\n"
```

The shell handler had zero references to `wubu_os_exec_allow` and one raw
`execve("/bin/sh", ...)` call.  A shell launch therefore bypassed the allow
list entirely.

Lane 23 closes that path inside the shell and exec-allow modules (the merge
train is still responsible for the CLI flags):

* `WuBuOSShellConfig` carries the configurable interpreter path
  (`exec_interpreter`, default `/bin/sh`); nothing is compiled in.
* `wubu_os_shell_session_open` derives an owned, single-entry implicit
  `WuBuOSExecAllow` view from the canonical interpreter path.  Every launch
  authorizes that interpreter with `wubu_os_exec_allow_authorize_fd()` and
  starts it with `fexecve()` on the authorized descriptor; there is no raw
  `execve()` call left in `src/wubu_os_shell.c`.
* `wubu_os_shell_session_attach_exec_allow(session, exec)` accepts a
  caller-owned `WuBuOSExecAllow` policy.  With a policy attached:
  * the configured interpreter must be in the policy's allow list
    (`exec_interpreter` may be an absolute in-view path or a path relative to
    the policy root);
  * every command-position path-like word is authorized against the policy
    before the shell forks and a denial is journaled as `deny_exec_allow`;
  * the child `PATH` is restricted to a host-owned directory of symlinks
    named for the allow-listed entries' basenames, so a bare unlisted command
    is not resolvable (exit 127);
  * `eval`, `exec`, `command`, `builtin`, `.`, `source`, deferred-execution
    builtins (`trap`, `alias`, `unalias`, `enable`, `fc`, `function`), function
    bodies and re-entry into the configured interpreter (`sh -c`) plus shell
    expansion (`$`, backticks, backslash) are refused because a static check
    cannot see through them.
* Fail closed: an attached policy whose allow list excludes the interpreter,
  an unreachable exec-view directory, or a session with no attached policy
  (default) denies the action with `WUBU_OS_SHELL_EDENIED`, exit code 126,
  `stats.exec_denied++`, and a journal record; nothing is forked.
* Legacy callers that want the pre-fail-closed contract must explicitly opt in
  with `WuBuOSShellConfig.allow_unconfined_exec` / `--shell-unconfined`, which
  restores the implicit interpreter-only launch plus host `PATH` and is
  documented as **not confined**.

Measured after the fix with the same empty-allow policy attached:

```
exec_allow_check(/bin/sh) = -3 (EOUTSIDE, allowed=0)
wubu_os_shell_session_run("echo shell-still-execs-bin-sh")
  -> rc=-1 (EDENIED) denied=1 exit=126 exec_denied=1 output=""
```

The new contract cases `exec_allow_denies_unlisted_interpreter` and
`exec_allow_confines_commands` cover: an attached policy without the
interpreter (denied), an in-view allow-listed interpreter with a working
`echo`, an allow-listed tool resolved through the restricted `PATH`, an
allow-listed tool by relative path, an unlisted path word (denied), an
`eval` attempt (denied), and an unlisted bare name (exit 127).  The shell gate
now requires `exec_denied >= 1` and the `exec_allow_confined` fixture.

## Merge-train wiring

The merge train wired the CLI and shell attach path: `src/wubu_os_main.c`
accepts `--exec-root DIR`, repeatable `--exec-allow REL`, and
`--exec-interpreter PATH`.  It builds a `WuBuOSExecAllow` from
`--exec-root`, adds each `--exec-allow` entry, applies `--exec-interpreter`
to `WuBuOSShellConfig.exec_interpreter`, and calls
`wubu_os_shell_session_attach_exec_allow()` after
`wubu_os_shell_session_open()` (destroying the policy after session close).
The role of each step below is retained for reference:

1. Add the flags as described above and create the `WuBuOSExecAllow` policy.
   (Done in the merge train; Gate `CW`.)
2. When an allow policy is attached, set `WuBuOSShellConfig.exec_interpreter`
   to an in-view, allow-listed shell interpreter (for example a copy or
   hard link at `bin/sh` under the exec root, configured as `bin/sh`).  The
   module refuses a symlink interpreter and refuses to launch if the
   interpreter is not allow-listed.
3. Route any other child-exec site through `wubu_os_exec_allow_spawn` (or
   `authorize_fd` + `fexecve`) so the check sits at the process boundary
   rather than in one tool; keep the existing cwd, umask, and restricted-view
   handling separate.
4. `src/wubu_os_exec_allow.c` is reachable from `src/wubu_os_shell.c` in the
   production object graph; the `wubu_wiring_audit.py` allowlist entry is
   kept as a safety net.  The merge train added Gate `CW`
   (`gate_wubuos_run CW`) to `scripts/wubu_regression_eval.sh` and the
   matching gate id to `MANIFEST["regression_gates"]` in
   `scripts/check_all_headers.sh`.
5. `eval-wubuos-exec-allow` and `eval-wubuos-shell` are folded into
   `eval-regress` via Gates `CW` and `CX`.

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

### Lane 23 shell confinement (this worktree)

```
# pre-fix measurement (empty allow list; /bin/sh denied EOUTSIDE by the module)
wubu_os_exec_allow_check("/bin/sh")        -> -3 (EOUTSIDE)
wubu_os_shell_session_run("echo ...")      -> rc=0, exit=0, output emitted
# post-fix measurement (same policy attached to the session)
wubu_os_shell_session_run("echo ...")      -> rc=-1 (EDENIED), exit=126,
                                              denied=1, exec_denied=1, output=""
make -j4 fast                              # pass, -Werror, 0 warnings
make -j4 test_wubu_os_shell && ./test_wubu_os_shell
                                           # 17/17 cases, 0 failed,
                                           # exec_denied=8, exec_allow_confined=true
make eval-wubuos-shell                     # gate-shell PASS (17/17, exec_denied>=1)
./scripts/wubu_os_shell_gate.py --self-test
                                           # 15 planted failures rejected
make -j4 test_wubu_os_shell_san && ./test_wubu_os_shell_san
                                           # ASan+UBSan+LSan PASS, 0 leaks
./scripts/check_all_headers.sh             # 74/74 standalone + combined TU PASS
make -j4 test_wubu_os_exec_allow && ./test_wubu_os_exec_allow --gate
                                           # 320 checks passed, 0 failed (28/28)
./wubuos_fast --shell-unconfined --shell-cmd 'echo ...'  # explicit legacy path
```

Lan 23 also verified that `src/wubu_os_shell.c` has no raw `execve(` call and
that `wubu_os_exec_allow.c` is now reachable from the production object graph
(`library_only_modules` no longer lists it).

### Lane 5 deferred-execution bypass and fail-closed default (this worktree)

An independent rerun on the Lane 23 commit attached an exec-allow policy that
allowed only `bin/sh`, then ran the shell session API directly:

```
eval echo hi                          -> rc=-1 denied=1 exit=126
trap 'echo pwned > <marker>' EXIT     -> rc=0  denied=0 exit=0
# after the session closed, <marker> existed and contained "pwned"
```

`shell_exec_allow_validate()` only denied `eval`/`exec`/`command`/`builtin`/
`.`/`source`, and the tokenizer hides a quoted payload, so `trap` (and function
bodies / re-entrant `sh -c`) could schedule shell code that wrote outside the
sandbox.  Separately, a session with no attached policy used the implicit
interpreter-only view for the launch but still handed the child the ordinary
host `PATH` — confirmed directly (`true` -> rc=0; `command -v sleep` ->
`/usr/bin/sleep`).

Lane 5 closes both:

* `shell_exec_allow_validate()` now denies deferred-execution builtins
  (`trap`, `alias`, `unalias`, `enable`, `fc`, `function`), tracks
  command-position words correctly through keywords, redirects and function
  bodies (`f() { ...; }`), and refuses re-entry into the configured interpreter
  (`sh -c '...'`), so a quoted payload cannot write outside the sandbox.
* An unattached session now fails closed (`WUBU_OS_SHELL_EDENIED`,
  `exec_denied++`, exit 126) instead of falling back to the host `PATH`.  The
  pre-fail-closed contract remains only as the explicit, documented-as-NOT-
  confined compatibility path (`WuBuOSShellConfig.allow_unconfined_exec` /
  `wubuos --shell-unconfined`).

Measured after the fix, with the same policy attached (`bin/sh` only):

```
eval echo hi                          -> rc=-1 denied=1 exit=126
trap 'echo pwned > <marker>' EXIT     -> rc=-1 denied=1 exit=126  (marker absent)
trap "<payload>" EXIT                 -> rc=-1 denied=1 exit=126  (marker absent)
f() { eval '<payload>'; }; f          -> rc=-1 denied=1 exit=126  (marker absent)
sh -c '<payload>'                     -> rc=-1 denied=1 exit=126  (marker absent)
# unattached session (default config):
echo must-not-run                     -> rc=-1 denied=1 exit=126  (exec_denied++)
# explicit compatibility path (allow_unconfined_exec=true):
echo legacy-unconfined                -> rc=0  exit=0
```

Regression wiring: `tests/test_wubu_os_shell.c` gains
`exec_allow_denies_deferred_builtins` and `unattached_fails_closed`
(15/15 -> 17/17 cases), and the Makefile shell gate now requires
`WUBU_OS_SHELL_MIN_CONTRACT_CASES ?= 17`.  The `wubuos` CLI still cannot attach
`--exec-root`/`--exec-allow`; `--shell-unconfined` only restores the
unconfined legacy path.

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
* The merge train wired `--exec-root` / `--exec-allow` / `--exec-interpreter`
  and the shell attach call (above).  **Resolved by Phase 21 Lane 5 (merged in
  this train):** the quoted `trap '...' EXIT` payload bypass is denied under an
  attached policy and unattached sessions now fail closed rather than falling
  back to the host `PATH` (the legacy path requires explicit
  `--shell-unconfined`).  Do not claim the shell is fully confined: an
  allow-listed interpreter can still `execve` internally, so a seccomp/LSM/
  Landlock boundary is still required for a hard boundary.
* A shell interpreter authorized by the policy is still an interpreter: an
  allow-listed shell or allow-listed tool can itself issue `execve(2)` to
  launch programs that are not on the allow list.  Lane 23/5 narrow the shell
  path (command-position path words are checked, bare names resolve only
  through an allow-list-only `PATH` directory, and `eval`/`exec`/`command`/
  `builtin`/`.`/`source` plus deferred-execution builtins (`trap`, `alias`,
  `unalias`, `enable`, `fc`, `function`), function bodies, re-entry into the
  configured interpreter and shell expansion are refused when a policy is
  attached), but a seccomp/LSM/Landlock profile is still required for a hard
  boundary.  Compound, background, and redirect behavior stays available and
  executes through the allow-listed interpreter.
* Without an attached policy the session fails closed (denied with
  `exec_denied++`, exit 126) instead of falling back to the host `PATH`.  The
  pre-fail-closed legacy contract is only reachable through the explicit
  `allow_unconfined_exec` / `--shell-unconfined` compatibility flag, where the
  implicit single-entry policy authorizes only the configured interpreter
  (`exec_interpreter`, default `/bin/sh`) and the child keeps the host `PATH`;
  that path is documented as **not confined**.  Attach a `WuBuOSExecAllow`
  policy to obtain the stronger confinement.
* The restricted `PATH` directory is built from allow-list basenames; two
  allow entries with the same basename are ambiguous and the first entry
  wins.  It lives under the host-owned session state directory (outside the
  sandbox) and contains symlinks only to paths the policy resolved.
* Gate numbers are deterministic synthetic-fixture measurements, not a live
  agent-session measurement. Trace digests include the requested path strings,
  so absolute-path fixtures make the digest PID-dependent across runs;
  determinism is checked between two independent instances in one run.
* No numeric version suffix or manifold constant is used; all structural
  limits are `WuBuOSExecAllowCfg` fields with config-overridable values.
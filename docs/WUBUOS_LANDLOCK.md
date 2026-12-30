# WuBuOS Landlock Filesystem Path Boundary

Phase 21 Lane 2 gives `wubuos` child processes a kernel-enforced filesystem
path boundary. A caller-configured set of anchor paths is compiled into an
unprivileged Landlock ruleset: read (and optionally write/execute) is allowed
under the anchors, the rest of the filesystem is denied, and the domain is
installed on the calling thread before exec so the kernel enforces it for every
descendant — including an interpreter (e.g. `/bin/sh`) that a userspace exec
allow list cannot see into.

Scope is deliberately narrow: this lane is the kernel filesystem path surface
only. It does not reimplement the userspace anchored fd walk
(`wubu_os_restricted_view` / `wubu_os_exec_allow`), the seccomp-BPF syscall
surface (Phase 21 Lane 1), umask, cwd confinement, or process-group signal
confinement. It adds no network or namespace rules.

## Primary sources

- [Landlock: unprivileged access control — Linux kernel documentation](https://docs.kernel.org/userspace-api/landlock.html)
  defines the ruleset, ABI versioning, `PR_SET_NO_NEW_PRIVS` requirement, path
  hierarchy rules and the caveat that access is checked when a file is opened.
- [Landlock project](https://landlock.io) is the upstream unprivileged
  sandboxing home page (kernel development and resources).
- [Sandlock: Confining AI Agent Code with Unprivileged Linux Primitives](https://arxiv.org/html/2605.26298v1)
  (ASPLOS 2026, Agentic OS Workshop) separates static, input-independent policy
  (Landlock for filesystem/TCP-port/IPC scope, seccomp-bpf for unconditional
  syscall denials) from runtime-dependent supervisor decisions. This lane
  implements the static filesystem path portion; the runtime supervisor and
  network/IPC portions are out of scope.

## Before / after measurements

Measured on this host (kernel `6.12.115+`, x86_64) on 2026-12-27.

### Landlock availability (host result)

- `/sys/kernel/security/lsm` contains `landlock`
  (`capability,landlock,selinux,bpf`).
- `landlock_create_ruleset(NULL, 0, LANDLOCK_CREATE_RULESET_VERSION)` returns
  **ABI 6**.
- Landlock is **available** on this host; the module reports the detected ABI
  honestly and fails closed when the kernel does not support it.

### Before (current tree, no kernel filesystem domain)

A child process started under the allowed workspace with no Landlock domain
reads every path it can reach:

```sh
BASE=$(mktemp -d /tmp/wubu_ll_before.XXXXXX)
mkdir -p "$BASE/root" "$BASE/sibling"
echo inside > "$BASE/root/inside.txt"
echo outside > "$BASE/sibling/outside.txt"
cd "$BASE/root"
sh -c 'cat inside.txt >/dev/null 2>&1; echo inside=$?; \
       cat ../sibling/outside.txt >/dev/null 2>&1; echo sibling=$?; \
       cat /etc/passwd >/dev/null 2>&1; echo etcpasswd=$?'
```

Observed: `inside=0 sibling=0 etcpasswd=0` — the sibling outside the allowed
root and `/etc/passwd` were both readable (2/2 escape reads succeeded).

### After (this lane, Landlock enforced before exec)

`./test_wubu_os_landlock` (contract cases = 15/15, 100%):

| Metric | Before | After | Bar |
|---|---|---|---|
| `landlock_available` / ABI | — | `true` / `6` | available, ABI >= 1 |
| `before_outside_read_success` | `1` | — | baseline recorded |
| `before_etc_passwd_success` | `1` | — | baseline recorded |
| `after_outside_read_success` | `1` | `0` | `== 0` |
| `after_etc_passwd_success` | `1` | `0` | `== 0` |
| `escape_reads_after` | `2/2` reads | `0` | `== 0` |
| `escape_writes_after` | n/a | `0` | `== 0` |
| `contract_cases_passed` | — | `15/15` (100.00%) | `== 100%` |

Fixtures that must report `true`: availability probe, config/anchor
validation, baseline before measurement, allowed-root read, outside sibling
denial (EACCES), `/etc/passwd` denial (EACCES), read-only root write denial,
read-write root write allowance, outside write denial, interpreter inherits
domain (`/bin/sh` reads inside the allowed root), interpreter outside read
denial (`/bin/sh -c 'cat outside'` exits non-zero), empty-root deny-all,
fail-closed when Landlock is unsupported (simulated `ENOSYS`), fail-closed on
a missing anchor, and ABI subsetting (ABI 1 mask = `0x1FFF`).

## API

Header: `include/wubu_os_landlock.h` — implementation: `src/wubu_os_landlock.c`.

- `wubu_os_landlock_query_abi()` probes the kernel and returns the ABI (or `0`
  with `supported = false`).
- `WuBuOSLandlockCfg` carries the caller-supplied anchor capacity
  (`max_roots`), maximum path length and an optional ABI override used only to
  exercise older-kernel / unsupported-kernel paths in tests.
- `wubu_os_landlock_add_root(domain, path, access)` attaches one absolute anchor
  with `WUBU_OS_LANDLOCK_ACCESS_READ`, `_WRITE` and/or `_EXECUTE`.
- `wubu_os_landlock_enforce(domain, &report)` creates the ruleset with every
  filesystem right supported by the detected ABI, adds one
  `LANDLOCK_RULE_PATH_BENEATH` rule per anchor, sets
  `PR_SET_NO_NEW_PRIVS`, calls `landlock_restrict_self()` and closes the
  ruleset descriptor.
- `WuBuOSLandlockReport` reports `supported`, `enforced`, `abi`,
  `handled_access_fs`, `root_count` and `status`.

Fail-closed contract: `wubu_os_landlock_enforce()` returns
`WUBU_OS_LANDLOCK_OK` only after the domain is active. If Landlock is not
available (`WUBU_OS_LANDLOCK_ENOSYS`), an anchor cannot be opened
(`WUBU_OS_LANDLOCK_EOPEN`), a rule cannot be added, or the requested rights
need a newer ABI, it returns a negative status with `report.enforced = false`,
and the caller must refuse to exec.

## How to use it before exec

In the forked child, immediately before `execv()`/`execve()`:

1. Build a `WuBuOSLandlockDomain` from the config-driven anchors.
2. Call `wubu_os_landlock_enforce(&domain, &report)`.
3. If the return is non-zero (including `WUBU_OS_LANDLOCK_ENOSYS`), exit
   without exec — fail closed.
4. Otherwise call `execv()`; the kernel domain is inherited by the new image
   and every descendant it spawns.

The domain applies to the calling thread and all future children. It does not
retroactively constrain other threads of the same process.

## Honest caveats

- **Already-open descriptors are not restricted.** Landlock checks access when
  a file is opened (and, for truncation/ioctl, when the descriptor was opened).
  A descriptor opened before enforcement — or inherited across exec — keeps
  its access. This lane does not close stray descriptors.
- **Peer Unix sockets / non-filesystem objects** accessible through
  `/proc/<pid>/fd/*` (pipes, sockets) cannot be explicitly restricted by
  Landlock filesystem rules. This lane does not apply
  `LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET`, `LANDLOCK_SCOPE_SIGNAL`, or
  `LANDLOCK_ACCESS_FS_RESOLVE_UNIX` network/IPC policy; network and namespace
  rules are out of scope. Landlock is not a network namespace.
- **Per-thread and inherited domain.** `landlock_restrict_self()` applies to
  the calling thread; call it in the child (or single-threaded parent) before
  exec. Every descendant, including interpreters and their children, inherits
  the domain from the kernel. A process that forks before enforcement and
  restricts only the parent does not confine the sibling.
- **Unprivileged enforcement requires `PR_SET_NO_NEW_PRIVS`.** The module sets
  it before `landlock_restrict_self()`, which also prevents setuid/setgid
  privilege gains in the confined child.
- **Anchor semantics.** Anchors must be absolute paths; symlinked anchors
  resolve at open time (for example `/bin` → `/usr/bin`). Directory anchors get
  directory rights; non-directory anchors such as `/dev/null` get only
  file-compatible rights. An allowed read-write root is writable, not
  copy-on-write.
- **ABI coverage is finite.** The handled mask covers every filesystem right
  known to this build for the detected ABI (ABI 1..9 FS rights). Filesystem
  rights added by a future kernel ABI are not handled until the table is
  extended.
- **Merge-train wiring is live.** The `wubuos` CLI accepts repeatable
  `--landlock-root PATH[:ro|rw][:exec]` anchors and the shell child calls
  `wubu_os_landlock_enforce()` after `chdir()` and before `fexecve()`, failing
  closed with `_exit(126)` when Landlock is unavailable or enforcement fails.

## Merge-train wiring

The merge train wired the module as follows:

1. `wubuos --landlock-root PATH[:ro|rw][:exec]` (repeatable) parses anchor
   paths and access rights into `WuBuOSLandlockDomain`; no root or access mask
   is compiled in.
2. `src/wubu_os_shell.c` enforces the attached domain in the fork/exec child
   after `chdir()` and before `fexecve()`.
3. Any non-zero status (including `WUBU_OS_LANDLOCK_ENOSYS`) refuses to exec
   with exit code `126`; the shell JSON output reports the requested
   `landlock_roots` count.
4. The userspace anchored fd walk, seccomp-BPF surface, umask, cwd and
   process-group signal boundaries remain in their own lanes; Landlock layers
   beneath them as the kernel filesystem path boundary.
5. `scripts/wubu_regression_eval.sh` runs the contract as Gate `DA` and
   `scripts/check_all_headers.sh` lists `DA` in `MANIFEST["regression_gates"]`
   (123 gates total).

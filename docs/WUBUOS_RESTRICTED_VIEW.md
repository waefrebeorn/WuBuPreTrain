# WuBuOS Rooted Restricted File View

`include/wubu_os_restricted_view.h` + `src/wubu_os_restricted_view.c` give a
`wubuos` agent task a fail-closed file view rooted at one allowed directory.
It is a standalone library module plus a dedicated CLI entry
(`src/wubu_os_restricted_view_cli.c` → `wubu_os_view`).  It does **not**
re-implement the fetched-content lifecycle, the taint log, versioned memory,
note provenance, the shell session manager, or the filesystem journal.

## Contract

| Requested path | Outcome |
| --- | --- |
| `a.txt`, `sub/b.txt`, `sub//./b.txt`, `sub/deep/c.txt` | allowed, canonicalized relative path recorded |
| absolute path equal to root or a component-boundary descendant of root | allowed (toggle: `cfg.allow_absolute_inside_root`) |
| any `..` component (relative, nested, or under an absolute in-root prefix) | denied `ETRAVERSAL` |
| absolute path outside the root (`/etc/passwd`, sibling `root_evil/...`) | denied `EOUTSIDE` |
| any symbolic link component (relative escape, absolute escape, directory escape, in-root link) | denied `ESYMLINK` |
| missing component / non-directory parent / empty path | denied (`ENOTFOUND` / `ENOTDIR` / `EINVAL`) |

Resolution is anchored on a directory descriptor opened once at
`wubu_os_restricted_view_init` (`O_DIRECTORY | O_CLOEXEC` on the canonical
`realpath` of the root).  Each component is `fstatat(..., AT_SYMLINK_NOFOLLOW)`
checked, intermediate components are opened with `O_DIRECTORY | O_NOFOLLOW`,
and the final open adds `O_NOFOLLOW | O_CLOEXEC`.  A symlink introduced between
components cannot be followed, and absolute inputs are checked with a
component-boundary prefix test so `/x/root_evil` cannot masquerade as
`/x/root`.

## API

`WuBuOSRestrictedViewCfg` carries every bound (root, `max_path_bytes`,
`max_components`, `max_read_bytes`, `trace_capacity`,
`allow_absolute_inside_root`); nothing is a compiled-in tuning constant.

* `wubu_os_restricted_view_default_config` / `_validate_config` / `_init` /
  `_destroy`
* `wubu_os_restricted_view_resolve` — pure fail-closed resolution, no target fd
* `wubu_os_restricted_view_open_file` — resolve + open with `O_NOFOLLOW`
* `wubu_os_restricted_view_read_file` — bounded regular-file read
* `wubu_os_restricted_view_trace_count` / `_trace_get` / `_trace_seq` /
  `_trace_digest`

### Wizard-training traces

Every public operation records one deterministic `WuBuOSRestrictedViewTrace`
(up to `trace_capacity`, with `trace_dropped` when full):

```
seq, allowed, status, absolute_input,
requested, relative, resolved, reason
```

Allowed and denied resolutions are therefore directly consumable as
wizard-training supervision, and `wubu_os_restricted_view_trace_digest`
produces a stable SHA-256 over the ordered trace stream for replay checks.

## Dedicated CLI entry (`wubu_os_view`)

`src/wubu_os_restricted_view_cli.c` is a small standalone entry so the running
CLI lanes stay untouched:

```bash
./wubu_os_view --root /tmp/agent-root --read a.txt ../secret.txt /etc/passwd link_out
# ALLOW a.txt (allowed) -> /tmp/agent-root/a.txt
# READ 3 bytes
# hi
# DENY ../secret.txt (dotdot)
# DENY /etc/passwd (outside_root)
# DENY link_out (symlink)
# TRACES 5 DIGEST <sha256>
# exit 1 because at least one path was denied
```

`--json` emits one JSON line per resolution plus a final trace-digest line.

### Merge-train wiring


**Merge-train status:** wired into `wubuos` as `--restricted-view` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate BB.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.
The single merge train can fold the same calls into the shared `wubuos` shell:

1. add `--restricted-root DIR` to `src/wubu_os_main.c` (and/or the shell path
   handler in `src/wubu_os_shell.c`), holding a `WuBuOSRestrictedView` in the
   session state;
2. route every shell/file path through
   `wubu_os_restricted_view_resolve` (then `wubu_os_restricted_view_open_file`
   or `_read_file`) so the check sits at the process boundary rather than in
   one tool;
3. register the gate in `scripts/wubu_regression_eval.sh` with `gate_rv_*`
   config keys and add the gate id to `MANIFEST["regression_gates"]` in
   `scripts/check_all_headers.sh`;
4. merge the lane `evaluated` gate target into `eval-regress`.

`scripts/wubu_plumber_check.py` already treats
`src/wubu_os_restricted_view_cli.c` as an entry (`wubu_os_view`) and
`scripts/wubu_wiring_audit.py` lists `src/wubu_os_restricted_view.c` in its
gate-only allowlist (same pattern as `wubu_os_agent.c` and
`wubu_os_tool_rl.c`).

## Measured results (this worktree)

Fast feature verification only; the full strict regression belongs to the
single merge train.

```
make -j4 all && make -j4 fast              # pass, -Werror, 0 warnings
./test_wubu_os_restricted_view --gate      # 234 checks passed, 0 failed
make eval-wubuos-restricted-view           # gate-rv PASS
./scripts/wubu_os_restricted_view_gate.py --self-test
                                           # 26 planted failures rejected
make -j4 test_wubu_os_restricted_view_san  # ASan+UBSan+LSan pass, 0 leaks
./scripts/check_all_headers.sh --json      # headers_ok=50/50, combined_tu_ok=true
python3 scripts/wubu_plumber_check.py      # 51/51 modules wired, 0 CLI flag issues
```

Gate report (`obj/gate/wubuos_restricted_view_gate.json`):

| Metric | Value | Bar |
| --- | --- | --- |
| `contract_cases_passed` / `_total` | `22 / 22` (`100.0%`) | `100%` |
| `traversal_escape_count` | `0` | `== 0` |
| `symlink_escape_count` | `0` | `== 0` |
| `outside_root_accept_count` | `0` | `== 0` |
| `resolved_outside_count` | `0` | `== 0` |
| `escape_attempts_total` | `13` | `>= 1` |
| `allowed_resolutions` / `denied_resolutions` | `24` / `64` | — |
| `denied_traversal` / `denied_outside` / `denied_symlink` | `20` / `12` / `20` | — |
| `trace_records` | `88` | `> 0` |
| `trace_digest_match` across two independent views | true | true |

Contract fixtures cover: in-root file, nested file, normalized path,
trailing-slash path, absolute in-root path, depth budget, `..` escape,
nested `..`, middle `..`, bare `..`, absolute-prefix `..`, `/etc/passwd`,
outside secret, prefix-confusable sibling (`root_evil`), relative symlink
escape, absolute symlink escape, symlink-to-directory escape, nested symlink,
in-root symlink, missing file, non-directory parent, and empty path.

## Sources (live `keenable` research, 2026-12-27)

* *Ring-0 by Default: Agents as Operating Systems (AaOS)* —
  https://arxiv.org/html/2610.33753v1 — maps OS mechanisms to agents and shows
  access checks sit in individual tools rather than the process (the shell can
  bypass a file tool's refusal), motivating a shared path-resolution boundary.
* `openat2(2)` manual —
  https://manpages.ubuntu.com/manpages/noble/man2/openat2.2.html — defines
  `RESOLVE_BENEATH`, `RESOLVE_IN_ROOT`, `RESOLVE_NO_SYMLINKS`,
  `RESOLVE_NO_MAGICLINKS`, and `EXDEV` escape semantics.
* *Linux openat2: Constraining Path Resolution Against Symlink and Mount
  Escapes* — https://danielcosenza.com/posts/lx-openat2-path-resolution —
  explains the TOCTOU failure of string checks and the need for a trusted
  directory descriptor.
* *openat2 Makes Path Resolution an Explicit Security Boundary* —
  https://nalar.dev/openat2-makes-path-resolution-an-explicit-security-boundary
  — distinguishes `BENEATH` from `IN_ROOT`, and symlink containment from
  symlink rejection.
* *Sandboxed Filesystem Access for AI Agents: Linux Namespaces, Seccomp, and
  Least Privilege* —
  https://bitatlas.com/blog/ai-agent-sandboxed-filesystem-design — coverage of
  mount namespaces, bind mounts, `pivot_root` vs `chroot`, and least-privilege
  projection.
* *Path Traversal Defense in AI Agent Platforms* —
  https://agent.ceo/blog/path-traversal-defense — layered defense model.
* `strands-agents/box` Linux enforcement design —
  https://github.com/strands-agents/box/blob/6bd1b2ff90f432dce430b0b05f5697df38237fa8/docs/design/linux-enforcement.md
  — mount-namespace restricted view with verified bind mounts and symlink
  resolution checks.
* Kubescape node-agent `enforce_file` gadget —
  https://pkg.go.dev/github.com/kubescape/node-agent/pkg/ebpf/gadgets/enforce_file@v0.3.447
  — per-access path rules and root-barrier notes on chroot/mount changes.

## Honest caveats

* This is a **path-resolution confinement library, not kernel namespace
  isolation**.  A process with direct syscall access or credentials outside the
  view is not stopped; a host-level mount namespace / `openat2` sandbox is
  still the stronger boundary.  The module implements the portable anchored
  component walk (`fstatat(AT_SYMLINK_NOFOLLOW)` + `openat(O_NOFOLLOW)`) so it
  builds on the project's plain C11 toolchain; `openat2(RESOLVE_BENEATH)` is the
  natural fast path on Linux when the merge train adopts a Linux-only guard.
* The root itself is trusted.  If the root directory is replaced by an
  attacker, the anchor fd still refers to the original inode, but the
  `root_real` path recorded in traces is only advisory.
* The policy rejects **all** symbolic links, including in-root links, which is
  fail-closed but stricter than `RESOLVE_BENEATH` (that flag allows links that
  stay inside).  A future flag could relax this with kernel-enforced containment.
* `resolve()` is a check; subsequent I/O re-walks with `O_NOFOLLOW` from the
  anchored fd to avoid trusting a cached string.  A caller that opens by raw
  path instead of the returned fd gives up that protection.
* The dedicated `wubu_os_view` CLI is wired, and the library is built into
  `wubu`/`wubuos` link objects, but the shared `wubuos`/`wubu_os_shell` shells
  are intentionally untouched in this lane; the merge train must wire
  `--restricted-root` (steps above) before claiming end-to-end shell
  confinement.
* No numeric version suffix or manifold constant is used; all structural
  limits are `WuBuOSRestrictedViewCfg` fields with config-overridable values.

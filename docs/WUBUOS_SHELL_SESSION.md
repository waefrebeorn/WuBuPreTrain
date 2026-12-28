# WuBuOS Persistent Sandboxed Shell Session Manager

`include/wubu_os_shell.h` + `src/wubu_os_shell.c` implement a persistent,
sandboxed shell session manager for the `wubuos` OS-agent runtime
(catalog P0 **WUBU-0801..0803**). A session survives across tool turns, fails
closed on sandbox escape attempts, reaps orphaned background processes, replays
from a committed journal, and emits NDJSON action + resource telemetry.

The manager is wired into the live `wubuos` CLI (and `wubuos_fast`, which links
the same `src/wubu_os_main.c`), not left as a library-only stub.

## Catalog mapping

| Catalog id | Requirement | Where |
| --- | --- | --- |
| WUBU-0801 | Persistent shell session manager behind explicit capability + resource policies; journal every action; deny outside sandbox | `wubu_os_shell_session_open`, `_run`, `_cancel`, `_close`; `WuBuOSShellConfig` |
| WUBU-0802 | Sandbox contract tests: allow, deny, timeout, cancellation, crash recovery, deterministic exit status, artifact capture | `tests/test_wubu_os_shell.c`, `scripts/wubu_os_shell_gate.py` |
| WUBU-0803 | NDJSON telemetry: action type, redacted argv, duration, exit code, CPU/RSS, policy decision, session id | `telemetry.ndjson` writer + redaction |

## Session model

Each `WuBuOSShellSession` owns two directories:

* `sandbox_root` — the command working sandbox. Session working-directory state
  (`cd`) lives inside it and persists across tool turns.
* `state_dir` — host-owned session state **outside** the sandbox. It holds:
  * `session.ndjson` — append-only committed action journal (one record per line),
  * `telemetry.ndjson` — NDJSON action + resource telemetry,
  * `artifacts/` — complete captured `stdout+stderr` for each executed action.

`wubu_os_shell_session_open` refuses a configuration whose `state_dir` is inside
`sandbox_root`, so the journal and artifacts are not reachable by sandboxed
commands (their resolved paths are additionally rejected by the path policy).

### Persistence across tool turns

`wubu_os_shell_session_run` maintains a persistent `cwd_rel` and intercepts
single-command `cd` builtins, updating the session working directory without
spawning a shell. The next invocation (a new process / tool turn) re-opens the
same `sandbox_root` + `state_dir` + `session_id`, replays the committed journal
prefix, and restores `cwd_rel`, sequence number and state hash. Session
commands are persisted (redacted) with deterministic exit statuses, so behaviour
is reproducible.

## Sandbox policy (fail closed)

Every command is validated **before** any fork. `WuBuOSShellConfig` carries the
policies; nothing is compiled into the manager:

| Knob | Meaning |
| --- | --- |
| `deny_commands[]` / CLI `--shell-deny-cmd` | command-name deny list (defaults: `sudo`, `su`, `chroot`, `mount`, `unshare`, `nsenter`, `setpriv`, `curl`, `wget`, `nc`, `ssh`, `scp`, `pkill`, …) |
| `allow_network` / `--shell-allow-network` | network capability (default deny; also blocks `curl`/`wget`/`nc`/`ssh`/`scp`/`sftp`/`telnet`) |
| `allow_env_expansion` / `--shell-allow-env` | allow `$`, backtick and backslash expansion (default deny) |
| `allow_background` / `--shell-no-background` | allow `&` background jobs (default allow, then reap) |
| `allow_compound` / `--shell-no-compound` | allow `;`, `&&`, `\|\|`, `\|` chains (default allow) |
| `allow_redirect` / `--shell-no-redirect` | allow `<`, `>`, `>>` inside the sandbox (default allow) |
| `allow_unconfined_exec` / `--shell-unconfined` | **legacy compatibility, NOT confined**: when no exec-allow policy is attached, allow the implicit interpreter launch and the host `PATH`. Default `false` = fail closed. |
| `max_command_bytes`, `max_output_bytes`, `timeout_ms`, `max_commands`, `max_journal_records`, `max_telemetry_records` | hard resource caps |
| `max_rss_kb`, `max_procs`, `max_cpu_seconds` | child `RLIMIT_AS`, `RLIMIT_NPROC`, `RLIMIT_CPU` ceilings |

Path validation scans every word token (including `KEY=value` values and
redirect targets):

* absolute paths outside `sandbox_root` are rejected;
* relative paths are lexically normalised against the session cwd and rejected
  if they climb above `sandbox_root`;
* bare filenames are `realpath()`-resolved so a symlink inside the sandbox can
  never escape to a host file;
* `~` home expansion is rejected;
* any resolved path inside host-managed `state_dir` is rejected.

A denied escape attempt returns `WUBU_OS_SHELL_EDENIED`, is journalled with
`policy=deny, escape=1`, is counted in `sandbox_escapes`, and never executes.
The gate's `sandbox_escape_count` is the number of escape attempts that
**succeeded** (must be `0`); blocked attempts are reported separately as
`sandbox_escape_attempts` (must be `> 0`, proving the probes ran).

A policy denial that is not a path escape (deny list, network capability,
expansion capability) also returns `WUBU_OS_SHELL_EDENIED` with deterministic
`exit_code = 126` but does not increment `sandbox_escapes`.

## Process lifecycle, orphans and cancellation

* Each command runs under the configured interpreter
  (`WuBuOSShellConfig.exec_interpreter`, default `/bin/sh`) with `-c`, in its
  own process group (`setpgid`), with `PR_SET_PDEATHSIG(SIGKILL)` and a
  sanitised environment (`PATH`, `HOME`/`TMPDIR` inside the sandbox, `LANG=C`;
  no inherited secrets).  The interpreter is authorized through
  `wubu_os_exec_allow` and started with `fexecve()` on the authorized
  descriptor. With no caller-attached exec-allow policy the session fails
  closed (`WUBU_OS_SHELL_EDENIED`, `exec_denied++`, exit 126) instead of
  falling back to the host `PATH`; the legacy unconfined contract is only
  reachable through the explicit `allow_unconfined_exec` / `--shell-unconfined`
  compatibility flag (documented as NOT confined).
* The manager becomes a child subreaper (`PR_SET_CHILD_SUBREAPER`). When the
  direct shell exits — normally, on timeout, or on cancellation — the manager
  sends `SIGKILL` to the whole process group and reaps every reparented
  descendant. `orphan_process_count` counts groups that were still alive after
  the reap budget and must stay `0`.
* Timeouts are measured on `CLOCK_MONOTONIC`; a timed-out command returns
  `WUBU_OS_SHELL_ETIMEOUT` with deterministic `exit_code = 124`.
* Cancellation uses an atomic flag (`wubu_os_shell_session_cancel`) polled at
  `poll_slice_ms`; a cancelled command returns `WUBU_OS_SHELL_ECANCEL` with
  `exit_code = 130`.
* Captured output is bounded by `max_output_bytes`; the first bytes are returned
  as a preview and the full capture is written to `artifacts/<seq>.out`.

## Journal, replay and interrupted sessions

Each committed journal line is JSON with a trailing CRC32 over the record:

```
{"seq":N,"cwd":"...","cmd":"<redacted>","policy":0,"escape":0,"exit":0,
 "sig":0,"timed_out":0,"cancelled":0,"dur_us":N,"state":"<fnv64>",
 "crc":"<crc32>"}\n
```

`state` is a chained FNV-1a digest over the session seed and every committed
record. `wubu_os_shell_session_open` scans the journal on every open:

* a complete, CRC-valid, hash-chained prefix is replayed (restoring `seq`,
  `cwd_rel`, `state_hash`);
* a trailing partial line (torn tail from an interrupted write) is truncated
  and rolled back — `recover_rolled_back = 1`, `recover_torn_bytes > 0`;
* a committed record with a bad CRC, broken sequence or state-hash mismatch is
  **rejected** with `WUBU_OS_SHELL_ECORRUPT` and nothing is rewritten.

`wubu_os_shell_session_replay` re-scans the journal without executing anything
and reports `records`, `mismatches`, `cwd_rel` and `state_hash`.

## Telemetry and secret redaction

When `telemetry_enabled` is set, every action appends one NDJSON line:

```json
{"session_id":"...","seq":1,"action":"exec","argv_redacted":"...",
 "duration_us":760,"exit_code":0,"term_signal":0,"cpu_us":640,
 "max_rss_kb":2600,"policy":"allow","escape_attempt":false,
 "timed_out":false,"cancelled":false,"background":false,"output_bytes":11}
```

Actions are `exec`, `cd`, `timeout`, `cancel`, `deny_escape`, `deny_policy`.
`argv_redacted` (and the journal `cmd`) redact assignment values and flag
arguments whose names contain `KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `PASSWD`,
`CREDENTIAL` or `AUTH`, plus common token prefixes (`sk-`, `ghp_`, `xoxb-`).
CPU is the `RUSAGE_CHILDREN` delta for the action; RSS is the cumulative
`ru_maxrss` reported by the kernel.

## CLI usage

```bash
# The CLI cannot attach an --exec-allow policy yet, so a run command is denied
# fail-closed unless the caller opts into the NOT-confined legacy compatibility
# path with --shell-unconfined (or a library caller attaches a WuBuOSExecAllow).

# One persistent session (state + journal survive across invocations):
./wubuos --shell-root /tmp/sbx --shell-state /tmp/state --shell-id demo \
         --shell-unconfined --shell-cmd "echo hello"

./wubuos_fast --shell-root /tmp/sbx --shell-state /tmp/state --shell-id demo \
              --shell-unconfined --shell-cmd "cat /etc/passwd"  # denied, escape_attempt=true

./wubuos --shell-root /tmp/sbx --shell-state /tmp/state --shell-id demo \
         --shell-unconfined --shell-cmd "sleep 30 &" --shell-timeout-ms 2000   # reaped, 0 orphans

./wubuos --shell-root /tmp/sbx --shell-state /tmp/state --shell-id demo \
         --shell-replay                            # journal replay, no execution
```

Every shell invocation emits a JSON report. Exit status is `0` for an allowed
command that exits `0` (or a clean replay), `1` for a denied/timed-out/failed
command, and `3` for an internal session error. Additional knobs:
`--shell-timeout-ms`, `--shell-poll-ms`, `--shell-max-output`,
`--shell-max-commands`, `--shell-max-rss-kb`, `--shell-max-procs`,
`--shell-max-cpu-sec`, `--shell-allow-network`, `--shell-allow-env`,
`--shell-no-background`, `--shell-no-compound`, `--shell-no-redirect`,
`--shell-journal-sync`, `--shell-no-telemetry`, `--shell-deny-cmd`,
`--shell-unconfined`.

## Measured results

Measured on this branch (CPU-only, Linux, 2026-12-27):

* Targeted `-Werror` build (`make -j4 wubuos wubuos_fast`,
  `make -j4 test_wubu_os_shell test_wubu_os_exec_allow`) — 0 warnings.
* `make eval-wubuos-shell`:

| Metric | Value | Gate |
| --- | ---: | ---: |
| `contract_cases_passed` / `total` | **17 / 17 (100.0%)** | 100% |
| `sandbox_escape_count` (escapes that succeeded) | **0** | `== 0` |
| `sandbox_escape_attempts` (all blocked) | **9** | `>= 8` |
| `orphan_process_count` | **0** | `== 0` |
| `orphan_reaped` | **1** | `>= 1` |
| `replay_records` / `replay_mismatches` | **2 / 0** | mismatches `== 0` |
| `interrupted_sessions_recovered` | **1** | `>= 1` |
| `telemetry_events` / `telemetry_fields_complete` | **3 / 1.00** | completeness `== 1.0` |
| `secret_redaction_failures` | **0** | `== 0` |
| `exec_denied` | **8** | `>= 1` |
| `artifacts_captured` | **1** | `>= 1` |
| `deterministic_exit_ok` | **1** | `== 1` |

* `scripts/wubu_os_shell_gate.py --self-test` — 15 planted failures rejected.
* `make test_wubu_os_shell_san` (`ASan+UBSan+LSan`) — 17/17 cases, 0 leaks,
  0 UB.
* `make eval-wubuos-exec-allow` — 320 exec-allow checks, 28/28 contract cases,
  PASS.

Reproduce:

```bash
make -j4 wubuos wubuos_fast test_wubu_os_shell test_wubu_os_exec_allow
make eval-wubuos-shell
python3 scripts/wubu_os_shell_gate.py --self-test
make test_wubu_os_shell_san && ./test_wubu_os_shell_san
make eval-wubuos-exec-allow
make test_wubu_os_exec_allow_san && ./test_wubu_os_exec_allow_san --gate
```

## Honest caveats

* **Policy-level sandbox, not kernel confinement.** This manager validates
  commands and paths (literal paths, lexical traversal, `realpath` symlink
  resolution), authorizes the interpreter through `wubu_os_exec_allow`, and
  spawns it via `fexecve()`.  It does **not** create Linux namespaces,
  `chroot`, seccomp filters or cgroups, because those require privileges and
  are outside the pure-C11 `wubuos` substrate. A command that constructs a
  host path at runtime (e.g. via an interpreter) or writes through a
  denylisted-adjacent binary is still constrained only by the OS process
  credentials. For hostile workloads, run `wubuos` inside a container / mount +
  PID namespace in addition to this policy.
* **Attached exec-allow policy.** `wubu_os_shell_session_attach_exec_allow()`
  optionally applies a `WuBuOSExecAllow` policy: the interpreter and every
  command-position path word must be allow-listed, the child `PATH` contains
  only allow-listed basenames, and `eval`/`exec`/`command`/`builtin`/`.`/
  `source` plus shell expansion are refused. Deferred-execution builtins
  (`trap`, `alias`, `unalias`, `enable`, `fc`, `function`), function bodies and
  re-entry into the configured interpreter (for example `sh -c '...'`) are
  refused as well, so a quoted payload cannot execute shell code. Without an
  attached policy the session fails closed (every action is denied with
  `exec_denied++`, exit 126) rather than falling back to the host `PATH`.
  The legacy unconfined contract is only reachable through the explicit
  `allow_unconfined_exec` / `--shell-unconfined` compatibility flag, which is
  **not confined** (the implicit interpreter-only view gates the launch, and the
  child keeps the host `PATH`). The merge train wires `--exec-root` /
  `--exec-allow` / `--exec-interpreter` and `--seccomp*` into the `wubuos` CLI
  (`src/wubu_os_main.c`, `src/wubu_os_shell.c`; Gates `CW`/`CX`/`CY`). It also
  wires repeatable `--landlock-root PATH[:ro|rw][:exec]` anchors into the shell
  child (enforced after `chdir` and before `fexecve`, fail-closed exit 126;
  Gate `DA`) and `--proc-group [--proc-group-task N]`, which enrolls each
  command child's process group before execution and routes manager cleanup
  signals through `wubu_os_proc_group_killpg()` (Gate `CZ`; shell-internal
  `kill` builtins remain outside this hook). The quoted `trap '...' EXIT`
  bypass was re-verified on this merge train: the CLI denies the action with
  `exit_code=126` and does not create the outside marker file.
* **Tokenizer is not a full POSIX shell parser.** It handles quoting and common
  operators (`;`, `&&`, `||`, `|`, `&`, redirections) and rejects `$`,
  backtick and backslash unless `allow_env_expansion` is enabled. Path tokens
  are validated, not every possible shell expansion.
* **`PR_SET_PDEATHSIG` covers one generation.** If the manager is `SIGKILL`ed,
  the direct `/bin/sh` child receives `SIGKILL`, but grandchildren that called
  `setsid` can survive until external teardown. Normal completion, timeout,
  cancellation and session close all kill the process group and reap adopted
  descendants; orphan escape under manager `SIGKILL` is documented, not hidden.
* **`RLIMIT_NPROC` is per-UID, not per-process-group.** `max_procs` is therefore
  an advisory ceiling (and is not applied when the ambient user process count
  exceeds it).
* **CPU / RSS telemetry is coarse.** CPU is a `getrusage(RUSAGE_CHILDREN)`
  delta; RSS is the cumulative `ru_maxrss` across all reaped children, not a
  per-cgroup high-water mark.
* **Journal commands are redacted.** Replay reconstructs the redacted action
  sequence and state digests; it cannot recover secrets that were redacted at
  write time. This is intentional to satisfy `secret_redaction_failures == 0`.
* **Replay does not re-execute.** By design, replay verifies journal CRC/state
  integrity without running commands (matching the "replay without a model and
  without running anything" pattern). Re-running an action is a fresh `run`.
* **Scope of verification.** Per the lane's fast-feature-verification
  instruction, the full 46-gate regression runner was not modified or run; the
  new gate is exposed as `make eval-wubuos-shell` and the new suite is part of
  `TEST_SUITES` so it will be picked up by `make test` / `make san` on the merge
  train. No live `wubu_fast` checkpoint is involved.

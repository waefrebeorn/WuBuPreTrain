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

## Pre-effect taint gate and effect-bound approval

Two opt-in pre-effect gates compose the existing policy modules into the real
command-execution boundary (`wubu_os_shell_session_run()`), **after** the
lexical policy and `wubu_os_exec_allow` checks and **before**
`shell_exec_command()` launches the interpreter. Both are attached by the
caller; with neither attached the historical behavior and every existing
counter are unchanged.

| Attachment | Signature | Behavior |
| --- | --- | --- |
| Taint gate | `wubu_os_shell_session_attach_taint(session, WuBuOSTaintLog *log, const char *task_id)` | `NULL` log clears. Builds the typed effect (canonical command bytes, resolved `cwd_abs`, configured interpreter, task id; bounded by `WuBuOSTaintLogCfg.max_args_bytes` / `max_effect_id_bytes`) and calls `wubu_os_taint_gate()`. A tainted unreviewed effect, broken chain, pre-log IO failure or allocation failure fails closed. |
| Approval binding | `wubu_os_shell_session_attach_approval(session, WuBuOSApprovalEngine *engine, const WuBuOSShellApprovalConfig *cfg)` | `NULL` engine clears. `cfg` carries the caller's irreversible-effect classifier, effect/target kind, required approver, required policy digest and optional validity-window bound. For a command the classifier marks irreversible, the shell builds the exact effect descriptor (`command`, `cwd_abs`, interpreter, taint task id) and calls `wubu_os_approval_commit()` against its SHA-256 effect digest (single-use nonce, expiry, HMAC tag and digest binding enforced by the engine). |

Helper APIs make the exact descriptors reproducible for an operator or approver:

* `wubu_os_shell_build_effect(session, cfg, command, &effect)` — the exact
  `WuBuOSApprovalEffect` the approval gate will check (`effect_id` is derived
  from the canonical content digest, so identical effects produce the same
  descriptor).
* `wubu_os_shell_serialize_taint_args(session, command, buf, cap, &len)` —
  the canonical typed argument bytes; calling `wubu_os_taint_review()` on an
  effect built from these bytes covers exactly what the shell gate checks.
* `wubu_os_shell_next_effect_id(session, buf, cap)` — the taint effect id the
  next command will use (`shell-<seq+1>`).

Denial ordering and accounting:

* **Taint denial** journals `policy=deny`, appends telemetry
  `action="deny_taint"`, increments `WuBuOSShellStats.taint_denied` (and
  `commands`/`denied`), never increments `allowed`, closes the authorized
  interpreter fd, and returns `WUBU_OS_SHELL_ETAINT` (`-8`).
* **Approval denial** journals `policy=deny`, appends telemetry
  `action="deny_approval"`, increments `WuBuOSShellStats.approval_denied` (and
  `commands`/`denied`), never increments `allowed`, closes the interpreter fd,
  and returns `WUBU_OS_SHELL_EAPPROVAL` (`-9`).
* Every gate invocation is counted in `taint_checked` / `approval_checked`.
* A gate error (IO, chain check, allocation, missing/mismatched/expired/reused
  approval, caller approver/policy/validity-window mismatch) denies; the
  interpreter is never launched and the release callback is never invoked.

No command list, approver identity, policy digest, validity window or window
bound is compiled into the shell: all of them come from `WuBuOSTaintLogCfg`,
`WuBuOSApprovalBindCfg` and `WuBuOSShellApprovalConfig` supplied by the caller.

Design basis (fetched with Keenable): *Defeating Prompt Injections by Design
(CaMeL)* (<https://arxiv.org/html/2503.18813>) enforces capability/provenance
policies deterministically when a tool is called, so untrusted data cannot
reach a side-effecting tool without clearing the gate; *"Shall We Approve?"
Consequence-Aware Approval for Autonomous Coding Agents*
(<https://arxiv.org/html/2610.40753v1>) and *Approve What, Exactly? Effect
Binding and Trusted Rendering for Agent Step-Up Authorization*
(<https://arxiv.org/html/2610.21063v1>) require approval to bind the concrete
effect digest with single-use and expiry checks. This lane applies that lesson
by calling the existing taint and approval modules at the shell boundary
instead of relying on in-prompt defense.

### Measured before/after (Phase 21 Lane 32)

Reproduced on `aee0891` (before) with a taint log containing the command bytes
registered for task `task-repro` and no attachment API:

```text
$ rg -n "taint|approval" src/wubu_os_shell.c
(no matches)
$ /tmp/repro_shell_taint            # aee0891 repro binary
shell rc=0 exit_code=0 output=[] artifact=[pwned
]
taint gate_calls=0 denied=0 allowed=0 (0 => shell never consulted the gate)
shell stats: allowed=1 denied=0 exec_denied=0
```

After composing the gates (same command `echo pwned > artifact.txt`, taint
registered for `task-repro`, shell attached with
`wubu_os_shell_session_attach_taint`, fixed sandbox root
`/tmp/wubu_l32_repro_root_taint`):

```text
tainted command: rc=-8 action_stats(commands=1 allowed=0 denied=1 taint_checked=1 taint_denied=1) artifact_exists=0 state_hash=15328317701727391699
review: rc=0
reviewed command: rc=0 exit=0 stats(commands=2 allowed=1 denied=1 taint_checked=2 taint_denied=1) artifact_exists=1 state_hash=<varies with duration_us> output=[]
unapproved irreversible: rc=-9 stats(approval_checked=1 approval_denied=1 allowed=0) state_hash=13280200994989579112
approved irreversible: rc=0 stats(approval_checked=2 approval_denied=1 allowed=1) state_hash=<varies with duration_us>
```

`rc=-8` is `WUBU_OS_SHELL_ETAINT`; `rc=-9` is `WUBU_OS_SHELL_EAPPROVAL`.
The denial state hashes are deterministic for a fixed sandbox root; allowed
records include `duration_us`, so their state hash varies per run. The
reviewed command runs only after `wubu_os_taint_review()` covers the exact
serialized arguments; the approved irreversible command runs only with an
approval issued for the exact `wubu_os_shell_build_effect()` descriptor.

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

Actions are `exec`, `cd`, `timeout`, `cancel`, `deny_escape`, `deny_policy`,
`deny_exec_allow`, `deny_taint`, `deny_approval`.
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
| `contract_cases_passed` / `total` | **21 / 21 (100.0%)** | 100% |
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
| `exec_denied` | **3** | `>= 1` |
| `taint_checked` / `taint_denied` | **2 / 1** | `taint_denied >= 1` |
| `taint_reviewed_allowed` | **1** | `>= 1` |
| `approval_denied` / `approval_allowed` | **6 / 1** | both `>= 1` |
| `no_attach_baseline_ok` | **1** | `>= 1` |

* `scripts/wubu_os_shell_gate.py --self-test` — 22 planted failures rejected
  (including a tainted command whose `taint_denied` must not be zero).
* `make test_wubu_os_shell_san` (`ASan+UBSan+LSan`) — 21/21 cases, 0 leaks,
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

* **Userspace policy composition, not kernel enforcement.** The taint gate and
  the effect-bound approval gate are two userspace policy modules called at
  the shell's effect boundary before `shell_exec_command()`. This composes
  them into the live session manager, but it is **not** a kernel sandbox: the
  same process could bypass the library, and the session still has no
  seccomp/landlock guarantee unless a seccomp policy is attached via
  `wubu_os_shell_session_attach_seccomp()` (and the attached filter is only
  installed in the child immediately before `fexecve`). The `wubuos
  --shell-cmd` CLI path does not attach either gate, so its behavior is
  unchanged (no attachments = historical behavior).
* **Policy-level sandbox, not kernel confinement.** This manager validates
  commands and paths (literal paths, lexical traversal, `realpath` symlink
  resolution), authorizes the interpreter through `wubu_os_exec_allow`, and
  spawns it via `fexecve()`.  Without an attached seccomp policy it does
  **not** create Linux namespaces, `chroot`, seccomp filters or cgroups,
  because those require privileges and are outside the pure-C11 `wubuos`
  substrate. A command that constructs a host path at runtime (e.g. via an
  interpreter) or writes through a denylisted-adjacent binary is still
  constrained only by the OS process credentials. For hostile workloads, run
  `wubuos` inside a container / mount + PID namespace in addition to this
  policy.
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

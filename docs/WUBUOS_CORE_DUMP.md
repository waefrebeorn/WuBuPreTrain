# WuBuOS Core-Dump Suppression for Agent Children

`include/wubu_os_core_dump.h` + `src/wubu_os_core_dump.c` add a fail-closed
core-dump suppression layer for wubuos agent children: a crashing child must
not leave a core dump that contains registered secrets or task memory.

This lane deliberately does **not** reimplement secret isolation of tool
results, environment sanitization or descriptor inheritance.  It is a narrow
process-launch capability that sits beside the wubuos shell/session layer:

1. **Launch decision** — a launch is accepted only when the child will run
   with zero soft *and* hard `RLIMIT_CORE` limits, the pre-exec hook is armed,
   and the kernel is not configured to pipe core dumps to a user-space handler
   (a piped `core_pattern` ignores `RLIMIT_CORE`).  Anything else fails closed.
2. **Child pre-exec hook** — `wubu_os_core_dump_child_apply` installs the zero
   limits, verifies the readback with `getrlimit`, and on Linux additionally
   clears `PR_SET_DUMPABLE`.  It is called after `fork()` and before `execve()`.
3. **Dump artifact check** — the artifact directory is snapshotted before a
   launch; after the child exits any newly appeared dump artifact is rejected
   and never treated as an allowed artifact.  When `artifact_dir` is empty,
   `wubu_os_core_dump_spawn` snapshots and scans the child's working directory
   (the directory passed as `cwd`), because a relative `core_pattern` is
   resolved against the crashing process's cwd.  A crash reported by the
   kernel (`WCOREDUMP`) is rejected as well.

Every decision is appended to an ordered, chained decision trace that is
deterministic for a fixed sequence of decisions and can be exported as NDJSON
wizard-training traces (`schema: wubu.os_core_dump_gate/1` report for the gate;
the NDJSON trace lines carry `kind`, `verdict`, `reason`, `seq`, `chain`).

## Online research

The design follows four findings from the online research below:

- Sensitive memory must not reach disk through a core dump; the POSIX
  `setrlimit(RLIMIT_CORE, {0,0})` call disables core files and its error must
  be handled ([CERT MEM06-C](https://cmu-sei.github.io/secure-coding-standards/sei-cert-c-coding-standard/recommendations/memory-management-mem/mem06-c)).
- Linux skips core dumping when the core-file size limit is zero, **unless**
  `core_pattern` pipes the dump to a user-space program, in which case
  `RLIMIT_CORE` is not enforced
  ([core(5)](https://kernel.org/doc/man-pages/online/pages/man5/core.5.html)).
- Clearing the dumpable attribute (`PR_SET_DUMPABLE`, `0`) additionally blocks
  ptrace attach and `/proc/pid/mem` reads; it is reset on set-user-ID exec
  ([PR_SET_DUMPABLE(2const)](https://man7.org/linux/man-pages/man2/PR_SET_DUMPABLE.2const.html)).
  The child hook reads the flag back with `PR_GET_DUMPABLE` and fails closed
  unless it is zero.
- `core_pattern` paths are resolved against the crashing process's mount
  namespace, root and **current working directory**
  ([core(5)](https://kernel.org/doc/man-pages/online/pages/man5/core.5.html)),
  so a spawn that chdirs the child must scan that child cwd, not the parent's.
- Piped core handlers such as systemd-coredump ignore `RLIMIT_CORE=0`, and a
  helper must be checked before relying on the limit
  ([LLVM issue #45797](https://github.com/llvm/llvm-project/issues/45797),
  [Stack Overflow #58874455](https://stackoverflow.com/questions/58874455/how-to-robustly-disable-core-dumps-in-application-code-regardless-of-linux-distr)).
- The adjacent AaOS analysis maps resource accounting / process protection
  subsystems to agents and notes that protections mostly did not arrive with
  the capabilities
  ([Ring-0 by Default: Agents as Operating Systems](https://arxiv.org/html/2610.33753v1)).

## Configuration

Every bound is supplied by `WuBuOSCoreDumpCfg`; nothing about the policy is
compiled into the module:

| Field | Meaning |
| --- | --- |
| `enforce_disable` | must stay true; a false value makes the launch fail closed |
| `apply_before_exec` | must stay true; the child hook must be armed before `execve` |
| `harden_dumpable` | Linux: clear `PR_SET_DUMPABLE` in the child |
| `soft_limit`, `hard_limit` | `RLIMIT_CORE` values applied in the child (must be zero) |
| `trace_capacity` | retained in-memory decision records (ring buffer) |
| `trace_enabled`, `trace_path`, `trace_sync` | append canonical NDJSON decision records |
| `artifact_dir` | directory scanned for dump artifacts (`""` = spawned child's cwd, else cwd) |
| `core_pattern_override` | test seam replacing `/proc/sys/kernel/core_pattern` |
| `artifact_pattern_count`, `artifact_patterns` | dump filename globs (`core`, `core.*`, `*.core` by default) |

The launch check rejects, fail-closed, when: `enforce_disable` is false; the
configured limits are non-zero; `apply_before_exec` is false; `getrlimit` or
`core_pattern` is unreadable; or `core_pattern` starts with `|`.

## API

| Function | Purpose |
| --- | --- |
| `wubu_os_core_dump_default_cfg` | zero-limit default policy |
| `wubu_os_core_dump_validate_cfg` | bounds/NUL/pattern validation |
| `wubu_os_core_dump_init` / `_destroy` | engine lifecycle, optional NDJSON trace sink |
| `wubu_os_core_dump_check_launch` | fail-closed launch decision, recorded in the trace |
| `wubu_os_core_dump_child_apply` | in-child pre-exec hook: zero `RLIMIT_CORE` + readback + `PR_SET_DUMPABLE` |
| `wubu_os_core_dump_snapshot_artifacts` | baseline the dump artifacts before a launch |
| `wubu_os_core_dump_check_artifacts` | reject any dump artifact that appeared after the launch |
| `wubu_os_core_dump_spawn` | `fork` + child hook + `execve`, then artifact verification |
| `wubu_os_core_dump_trace_*` / `_export_ndjson` | ordered chained trace accessors and canonical NDJSON export |
| `wubu_os_core_dump_stats` | launch / child / artifact counters |

## Merge-train wiring

No existing CLI file was edited in this lane (`src/wubu_os_main.c` and
`src/wubu_main.c` are untouched).  The merge train should:

1. In the wubuos agent-child spawn path (the `fork`/`execve` site in the shell
   or agent layer), call `wubu_os_core_dump_check_launch` before the fork and
   `wubu_os_core_dump_child_apply` in the child immediately before `execve`
   (call `_exit` on failure so the child never execs with dumps enabled).
2. Call `wubu_os_core_dump_snapshot_artifacts` before the fork and
   `wubu_os_core_dump_check_artifacts` after `waitpid`; treat a rejection as a
   failed action and never hand the artifact path to the agent as a tool result.
3. Point `cfg.artifact_dir` at the directory named by the host `core_pattern`
   (for a file pattern; for a piped handler the launch is rejected by design).
4. Optionally expose `--core-dump-trace PATH` to persist the decision trace as
   NDJSON for wizard training.

## Contract tests and measured results

`tests/test_wubu_os_core_dump.c` is the contract suite and `test_wubu_os_core_dump
--gate` emits the machine-readable report consumed by
`scripts/wubu_os_core_dump_gate.py` (target `make eval-wubuos-core-dump`).

Measured on this worktree (2026-12-27, Linux 6.12, host `core_pattern` =
`/tmp/core.%e.%p.%t`):

```
contract_cases_passed        41 / 41   (100.0%)
dump_enabled_attempts        5
dump_enabled_rejected        5
dump_enabled_accept_count    0
pipe_handler_rejected        1
launch_attempts              7  (accepted 2, rejected 5)
child_apply_attempts         7  (failures 0)
artifact_checks              5
artifact_probes              2
artifact_rejections          2
dump_artifact_accept_count   0
crashing_children            1
crashing_children_with_core  0
determinism_diffs            0
ndjson_lines                 4
trace_digest                 5970528324747047388
```

The end-to-end fixture spawns `/bin/sh -c 'kill -SEGV $$'` under the child
hook: the child dies by `SIGSEGV`, the kernel does not report a core dump, no
`core*` artifact appears, and the event is recorded in the decision trace.
A second spawn writes `core.999` in the artifact directory and the post-exit
check rejects it (`WUBU_OS_CORE_DUMP_EARTIFACT`); a pre-existing `core.4242`
is not misclassified, an unrelated `notes.txt` is ignored, and a spawn with
the default empty `artifact_dir` still rejects `core.777` written into the
child's cwd (the relative-`core_pattern` regression).

`make eval-wubuos-core-dump` runs the gate script; its self-test plants 17
failures and requires each to be rejected.

## Honest caveats

- **Piped core handlers ignore `RLIMIT_CORE`.**  On hosts whose
  `/proc/sys/kernel/core_pattern` starts with `|` (for example
  systemd-coredump or apport), the kernel ignores the zero limit and hands the
  dump to the collector.  This module therefore rejects the launch rather than
  claim suppression it cannot enforce.  A host that wants to allow such a host
  must first verify the specific collector honours `RLIMIT_CORE` (some
  systemd-coredump builds do) and change the policy at the caller level (the
  `core_pattern_override` field is a test seam, not a production bypass).
- **Root can re-raise the hard limit.**  `setrlimit` lowering the hard limit to
  zero is irreversible for an unprivileged process, which the contract suite
  verifies; a process with `CAP_SYS_RESOURCE` (root) can raise it again.  The
  threat model is the unprivileged agent child, not a privileged attacker.
- **Artifact detection is name-based.**  The post-launch scan matches
  configured filename globs in one directory (the child's cwd when
  `artifact_dir` is empty), plus the kernel `WCOREDUMP` status.  If
  `core_pattern` writes elsewhere (for example an absolute path), `artifact_dir`
  must be set to that directory or an artifact can go unseen.
- **Not a memory-disclosure complete solution.**  This layer suppresses core
  dumps only.  It does not lock memory (`mlock`), sanitize the environment,
  isolate tool results, or control descriptor inheritance; those remain the
  responsibility of their own subsystems.
- **No live CLI hook yet.**  This lane is a standalone library + test/gate;
  the wubuos CLI does not call it until the merge train wires the spawn path
  (see above).  The module has not yet received an independent red-team audit.
- **No independent security review of the host collectors.**  The claim
  "crashing child writes no core" was measured on this Linux host, where the
  core pattern is a file path.  On other hosts the fail-closed pipe rejection
  applies instead.

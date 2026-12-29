# WuBuOS Task Stop Bound to the Real Process

`include/wubu_os_task_stop.h` + `src/wubu_os_task_stop.c` add the next
`wubuos` process-control primitive: a task id bound to the process identity the
task actually runs in, not to a wrapper. A verified stop terminates the bound
process tree, and every decision emits a stable trace suitable for later wizard
training.

The motivation comes from the AaOS analysis of deployed agent CLIs: a task id
can name a wrapper while the real process keeps running after a reported stop
([Ring-0 by Default: Agents as Operating Systems](https://arxiv.org/html/2610.33753v1)).
The same failure mode is visible in agent dispatch systems that require proof
of process-group termination before publishing a terminal state
([Agent Layer dispatch](https://github.com/conn-castle/agent-layer/blob/main/docs/AGENT-DISPATCH.md))
and in process-tree termination policies that treat cleanup and terminal state
as inseparable ([Hypha ADR 0004](https://github.com/CodeSoul-co/Hypha/blob/main/docs/adr/0004-execution-process-tree-termination.md)).

## Identity model

A `WuBuOsProcessIdentity` is the tuple:

* `pid`
* `start_ticks` from `/proc/<pid>/stat` field 22
* `boot_id` from `/proc/sys/kernel/random/boot_id`

The POSIX process-ID lifetime rule guarantees a pid is not reused while its
process (or matching process group) lives
([POSIX Base Definitions, process ID reuse](https://pubs.opengroup.org/onlinepubs/009696699/basedefs/xbd_chap04.html)).
After exit, the kernel may reuse the number for an unrelated process; the
`start_ticks` check turns that reused pid into a rejected request rather than a
signal to the wrong process.

Binding (`wubu_os_task_stop_bind`) expands the root pid into the live process
tree:

* descendants reached by exact parent identity (`ppid` resolved against the
  included parent's `start_ticks`),
* members of the root's process group when `pgrp == root_pid`, and
* members of the root's session when `sid == root_pid`,

so descendants remain owned after a wrapper exits and is reparented.

The two led scopes are independent: a process-group leader that sits inside a
larger session expands only to its own process group, never to unrelated
members of that session. Before the scope fix the scan ORed the session into a
process-group-only root and pulled in the session leader and bystander
processes; `tests/test_wubu_os_task_stop_scope.c` locks that down.

The deepest live descendant is recorded as the task's real process. A direct
process with no descendants is its own real process.

## Stop contract

`wubu_os_task_stop_stop(reg, task_id, requested, out)`:

| Case | Result |
| --- | --- |
| `requested` matches the recorded real identity | stop the live tree, verify zero survivors |
| `requested` matches only a wrapper/helper while the real process lives | `WUBU_OS_TASK_STOP_EWRAPPER`, nothing signalled |
| `requested` has the right pid but a stale start tick | `WUBU_OS_TASK_STOP_EIDENTITY`, `pid_reuse=true` |
| the bound tree is already gone | `WUBU_OS_TASK_STOP_OUTCOME_ALREADY_STOPPED` |
| a process survives the term and kill windows | `WUBU_OS_TASK_STOP_ESURVIVOR`, not accepted |

Graceful (`term_signal`) and forced (`kill_signal`) signals, grace windows, the
poll interval, task capacity and tree width all come from
`WuBuOsTaskStopConfig`. Nothing is compiled into the policy.

## Decision traces for wizard training

Every bind and stop decision carries a fixed-size event trace (`seq`, `code`,
normalized member slot, detail), a digest over decision fields and events (pids
are excluded so structurally identical cases hash identically), and a JSON
formatter:

```json
{"task_id":129,"rc":0,"outcome":"stopped","accepted":true,"wrapper_only":false,"pid_reuse":false,"real_resolved":true,"root_pid":...,"real_pid":...,"initial_members":3,"final_members":0,"signals_sent":3,"surviving_processes":0,"trace_digest":"455ce06286c31303","events":[{"seq":1,"code":3,"member":0,"detail":0},{"seq":2,"code":7,"member":0,"detail":3},{"seq":3,"code":10,"member":0,"detail":3}]}
```

A trainer can consume one JSON object per line: `outcome`, `wrapper_only`,
`pid_reuse`, `surviving_processes` and `trace_digest` are the labels; `events`
is the decision-time trajectory. The gate writes and validates this JSONL.

## Merge-train wiring


**Merge-train status:** wired into `wubuos` as `--task-stop` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate BG.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.
This lane deliberately does not edit `src/wubu_os_main.c` or `src/wubu_main.c`.
The merge train should:

1. Call `wubu_os_task_stop_bind(reg, task_id, wrapper_pid, &bind)` immediately
   after spawning a task, while the root process is alive.
2. On cancellation, pass the caller's observed identity (or `NULL` for a
   task-id-only stop) to `wubu_os_task_stop_stop`.
3. Append `wubu_os_task_stop_decision_json` to the wizard-training JSONL.
4. Build the gate with `make eval-wubuos-task-stop`.

## Measured results

Scope-isolation regression (`tests/test_wubu_os_task_stop_scope.c`, pgrp-only
root inside a wider session with a bystander):

| Variant | cases | observed members | extra members | unrelated kept | exit |
| --- | --- | --- | --- | --- | --- |
| before (ORed session scope) | 9/12 | 4 | 2 | 0/2 | 1 |
| after (independent pgrp/session) | 12/12 | 2 | 0 | 2/2 | 0 |

Run in this worktree on the `feat/swarm-l58-wubu-os-task-stop` branch:

* `make -j2 all` and `make -j2 fast`: passed, 0 warnings under `-Werror`.
* `./scripts/check_all_headers.sh`: passed.
* `./test_wubu_os_task_stop --gate`: **73/73 contract cases (100.00%)**,
  `surviving_process_after_stop_count=0`,
  `wrapper_only_stop_accept_count=0`, `pid_reuse_misbind_count=0`,
  `determinism_diffs=0`, `stop_cases_executed=3`,
  `tree_members_terminated=5`, `trace_digest=455ce06286c31303`.
* `./test_wubu_os_task_stop_scope`: **12/12**, `observed_members=2`,
  `extra_members_included=0`, `unrelated_kept=2/2`.
* `make eval-wubuos-task-stop`: `passed=true` with the same metrics.

## Honest caveats

* **Linux `/proc` only.** A missing `/proc/sys/kernel/random/boot_id` returns
  `WUBU_OS_TASK_STOP_EUNSUPPORTED`; this is not a portable non-Linux backend.
* **Binding must happen while the root is alive.** If a wrapper has already
  exited before bind and did not lead its own session, reparented descendants
  cannot be discovered at bind time.
* **Session escape before a parent dies.** A descendant that calls `setsid()`
  and loses its parent before the stop scan can escape both the ppid chain and
  the recorded session. This layer does not use cgroups or pidfds; those remain
  the process-mediation lane's responsibility.
* **Not a hard security boundary.** A process that can signal another process
  can still race the scan. The stop result is verified against the identities
  captured, and survivors are reported as failures rather than hidden.
* **Unkillable processes.** A task stuck in uninterruptible sleep remains live
  through the kill window and returns `WUBU_OS_TASK_STOP_ESURVIVOR` with a
  non-zero survivor count.
* **Pid-reuse observation.** The test uses a stale `start_ticks` identity
  against a live pid plus an exited-identity check; this kernel's cyclic pid
  allocator did not return the exact pid within the bounded retry window
  (`pid_reuse_observed=false`), so the contract is proven by the identity
  comparison rather than by waiting for a cycle.
* **Trace availability.** The trace is a plain C struct plus a JSON formatter;
  no wizard-training consumer is wired in this lane.

# WuBuOS Non-Token Resource Accounting Quotas

`include/wubu_os_resource_quota.h` + `src/wubu_os_resource_quota.c` implement
per-task resource accounting quotas for `wubuos` tasks. Each task carries
caller-supplied budgets for four non-token resources:

- child-process count (`WUBU_OS_RESOURCE_CHILD_PROCESSES`)
- wall-clock milliseconds (`WUBU_OS_RESOURCE_WALL_CLOCK_MS`)
- bytes written (`WUBU_OS_RESOURCE_BYTES_WRITTEN`)
- output bytes (`WUBU_OS_RESOURCE_OUTPUT_BYTES`)

Before a resource is consumed, the quota engine admits or refuses the whole
request. A request that would exceed any budget is refused atomically with no
partial debit; the affected kinds latch sticky exhaustion and stay refused
until the caller performs an explicit `wubu_os_resource_quota_task_reset()`.
Every decision is recorded in an ordered, FNV-1a chained deterministic trace
that is usable later as a wizard-training signal.

This module deliberately does not reimplement the per-task token quota, the
scalar effect quota inside capability delegation, or any descriptor table.
Those mechanisms belong to their own modules.

## Research basis

Researched with Keenable before designing the mechanism:

- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Maps 116 OS textbook mechanisms onto deployed coding agents and reports
    that resource quotas (`P1: Quotas, including tokens`) are a missing
    subsystem: no limit applies to file bytes, process depth, open files,
    network traffic, or tokens that cost money. It calls for rlimit/cgroup
    limits "enforced at the tool boundary" and notes that detection alone does
    not stop the agent.
  - The non-token quota gap is directly what this lane implements: the quota
    decision sits on the tool boundary before the resource is consumed.
- **getrlimit(2), Linux Programmer's Manual** —
  <https://man7.org/linux/man-pages/man2/getrlimit.2.html>
  - Establishes the kernel accounting model this module mirrors in userspace:
    per-resource limits, an effective ceiling, `RLIMIT_NPROC` for process
    count, `RLIMIT_CPU`/wall-clock ceilings, and `RLIMIT_FSIZE` for bytes
    written. Kernel rlimits are per-process and signal-based; an agent tool
    boundary needs a per-task, admission-time decision that refuses before
    consumption.
- **Resource and Filesystem Limits (sandboxed agent execution lesson)** —
  <https://llmdeepdive.com/lessons/17-sandboxed-agent-execution/17.2-resource-and-filesystem-limits>
  - Practical agent-facing caveats kept in mind: `RLIMIT_NPROC` counts every
    process of the user (not one task), wall-clock time is not the same as CPU
    time, and `RLIMIT_FSIZE` caps each file rather than the task's cumulative
    writes. These are why the module tracks cumulative per-task usage itself
    instead of delegating the whole accounting decision to `setrlimit`.
- **agent-guard** — <https://github.com/JehadurRE/agent-guard>
  - Shows the supervisor pattern of cumulative write-byte accounting across a
    descendant tree and wall-clock limits; the quota engine keeps the same
    accounting concepts at the `wubuos` task boundary rather than polling
    `/proc`. Its README notes that tmpfs writes are not counted by
    `/proc/<pid>/io`, a limitation this module also has (see caveats).

Techniques kept for `wubuos`:

- Admission-time, atomic, all-or-nothing checks over four independent budgets.
- Sticky exhaustion that refuses even smaller follow-up requests until an
  explicit reset (no "drain the last byte" race and no accidental recovery).
- Overflow-safe arithmetic (`request > budget - usage`) with no wrap on
  `UINT64_MAX` and an explicit unlimited-budget sentinel.
- Deterministic decision trace with a rolling FNV-1a chain digest and optional
  NDJSON journal, so quota decisions compound into wizard-training traces.
- Per-task isolation: exhaustion on one task never leaks into another.

Techniques deliberately not imported:

- Kernel rlimits/cgroups (owned by the shell-session lane and host runtime;
  this layer is the admission/policy accounting layer they can be composed
  with).
- Per-task token budgets (owned by the token-quota module).
- Polling `/proc/<pid>/io` (nondeterministic and host-specific; the caller
  reports the charge before/after the operation).

## Design

### Budgets, usage and atomic requests

`WuBuOSResourceBudgets` and `WuBuOSResourceUsage` hold the four counters.
`WuBuOSResourceRequest` carries one charge per resource; zero fields charge
nothing. `wubu_os_resource_quota_request()`:

1. Looks up the task (unknown tasks return `WUBU_OS_RESOURCE_QUOTA_ETASK` and
   emit an `unknown_task` trace record).
2. For every non-zero field, checks sticky exhaustion and then the remaining
   budget. Overflow-safe comparison: for a finite budget it refuses when
   `usage > budget || amount > budget - usage`; for the `UNLIMITED` sentinel it
   refuses only when the addition would wrap `uint64_t`.
3. If any kind is refused, no counter is mutated. The decision is recorded,
   `over_mask` reports every offending kind, `reason` is `over_budget` (or
   `exhausted` when a previously exhausted kind was charged), and those kinds
   are latched in the task's sticky `exhausted_mask`.
4. Only when every kind is admitted are all counters debited; a kind that
   reaches its budget exactly is latched exhausted immediately.
5. The decision is pushed to the trace ring and (if configured) appended as
   one NDJSON line.

`wubu_os_resource_quota_charge()` is a single-kind convenience wrapper.
`wubu_os_resource_quota_check()` evaluates the same admission logic without
mutating usage, exhaustion, or the trace — callers can preview a refusal
before doing any work.

### Sticky exhaustion and explicit reset

Once a kind is exhausted (by an exact-to-budget charge or by a refused
over-budget request), any later non-zero charge to that kind is refused with
`reason=exhausted`. This holds even if a smaller request would numerically
fit, so the decision is stable and race-free. Only
`wubu_os_resource_quota_task_reset()` clears the task's usage and sticky mask;
budgets are unchanged. `wubu_os_resource_quota_task_close()` frees the slot
and a later open of the same task id starts from zero.

### Deterministic decision trace

`WuBuOSResourceQuotaDecision` carries the sequence number, task id, verdict,
reason, over/exhausted masks, and four-element `requested` / `usage_before` /
`usage_after` / `budgets` arrays. Each record is folded into an FNV-1a chain
(`chain_digest`); no pointer, clock, or address is included, so two engines
running the same request sequence produce byte-identical digests. The digest
through each decision is stored in that record's `chain_digest` field (and in
the returned decision), so a retained trace can be verified record-by-record
with `wubu_os_resource_quota_chain_digest()`; the engine-wide head is
`wubu_os_resource_quota_trace_digest()`. The in-memory ring is bounded by
`cfg.trace_capacity`, and an optional NDJSON journal writes one JSON object per
decision (with `fsync` when `cfg.sync_on_write` is set). A journal write
failure is never silent: allows, refusals and unknown-task decisions still
return their decision but the call surfaces `WUBU_OS_RESOURCE_QUOTA_EJOURNAL`
and increments `journal_write_failures`.

## Contract and measured results

Measured in this worktree on the standard, sanitizer, and UBSan builds:

- `make -j4 test_wubu_os_resource_quota` — **89/89 contract cases passed**;
  `over_budget_accepts=0`, `partial_debits=0`, `sticky_violations=0`,
  `determinism_diffs=0`.
- Standalone ASan+UBSan+LSan build of this test and module — clean,
  **0 leaks, 0 UB**, 89/89 cases passed.
- Standalone UBSan build of this test and module — clean, 89/89 cases passed.
- `make -j4 eval-wubuos-resource-quota` — gate PASS
  (`obj/gate/wubuos_resource_quota_gate.json`): `contract_cases_passed=89/89`,
  `over_budget_accept_count=0`, `partial_debit_on_refusal_count=0`,
  `sticky_violation_count=0`, `determinism_diffs=0`, `reset_recovery_count=2`,
  `chain_records_with_digest=4/4`, `chain_link_mismatches=0`,
  `journal_failure_surfaced=3`, one refusal probe per resource kind,
  `journal_records=3`, `journal_file_records=3`.
- `python3 scripts/wubu_os_resource_quota_gate.py --self-test` — **22/22
  planted failures rejected**.
- `make -j4 all && make -j4 fast` — clean under `-Werror`.
- `./scripts/check_all_headers.sh --json` — **105/105 headers ok**, combined TU
  ok (manifest updated for the new public header).

Numeric bars required by the lane:

| Bar | Required | Measured |
| --- | --- | --- |
| `over_budget_accept_count` | `== 0` | `0` |
| `partial_debit_on_refusal_count` | `== 0` | `0` |
| `chain_link_mismatches` | `== 0` | `0` |
| `journal_failure_surfaced` | `>= 3` | `3` |
| `contract_cases_passed` | `== total` (100%) | `89/89 = 100%` |

## Repository wiring

- `src/wubu_os_resource_quota.c` is compiled into the shared object set
  (`SRCS`) and `wubu_os_resource_quota` is in `TEST_SUITES`, so `make test` and
  `make san` pick up the contract suite automatically.
- `make eval-wubuos-resource-quota` builds the test and runs
  `scripts/wubu_os_resource_quota_gate.py`, writing
  `obj/gate/wubuos_resource_quota_gate.json`.
- `include/wubu_os_resource_quota.h` is in the public-header manifest in
  `scripts/check_all_headers.sh`.
- No live CLI hook is required for the feature contract. The module is a
  self-contained C library API. The merge train should wire it into the
  `wubuos` tool dispatcher by opening one task account at task start,
  calling `wubu_os_resource_quota_request()` before spawning a child / writing
  bytes / emitting output / extending wall time, and calling
  `wubu_os_resource_quota_task_reset()` only on an explicit, host-controlled
  user reset. `src/wubu_os_main.c` was intentionally not modified by this
  lane.

## Honest caveats

- This is a userspace admission/accounting layer, not kernel enforcement. A
  tool that bypasses the dispatcher (for example, a raw shell that does not
  route through the `wubuos` quota check) is not stopped by this module; pair
  it with the shell-session/process-group sandbox and host rlimits.
- The caller must report accurate charges. If the charge is reported after an
  operation rather than before it, the operation can exceed the budget before
  the refusal; the supported pattern is pre-charge (or reserve) then execute,
  or `check()` followed by a pre-charge.
- Wall-clock accounting here is charged time, not a timer that asynchronously
  kills a process; enforcement of the elapsed time still belongs to the shell
  supervisor. Likewise, `bytes_written` is cumulative charged bytes reported
  by the caller, not `/proc/<pid>/io` (which also omits tmpfs writes) or a
  filesystem quota.
- Child-process accounting is the number of child-process charges admitted for
  the task, not a live OS process count; it does not detect forks that happen
  outside the accounted path.
- Sticky exhaustion is intentionally strict: a single over-budget request
  latches the kind exhausted, so a smaller follow-up request is refused until
  an explicit reset. Callers that want to retry with a smaller amount should
  use `wubu_os_resource_quota_check()` first.
- The trace digest is a deterministic FNV-1a chain for reproducible training
  traces, not a cryptographic integrity proof. Use the resume module's
  SHA-256 provenance chain when tamper resistance is required.
- No live trained-checkpoint or remote-agent measurement is claimed; the
  gate uses deterministic contract fixtures and CPU-only tests.
- This module has not yet received an independent red-team audit.

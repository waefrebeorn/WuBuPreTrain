# WuBuOS Per-Task Open-File Descriptor Table

`include/wubu_os_fd_table.h` + `src/wubu_os_fd_table.c` add an in-memory
open-file table for `wubuos` with:

1. **Per-task descriptor cap** — every task is registered with its own cap.
   `open` and `dup` consume a descriptor slot for the calling task; an attempt
   past the cap is denied with `WUBU_OS_FD_ECAP` and never mutates the table.
2. **Reference-counted open-file descriptions** — each successful `open`
   creates one open-file description with refcount 1; `dup` creates another
   descriptor that shares the description; `close` drops one reference and
   recycles the description only at zero.
3. **Fail-closed close validation** — descriptors are opaque, globally unique
   tokens. A close (or dup) of a token that was never issued returns
   `WUBU_OS_FD_EUNKNOWN`, a token owned by another task returns
   `WUBU_OS_FD_EFOREIGN`, and a token that was already closed returns
   `WUBU_OS_FD_ECLOSED`. None of these paths decrements a refcount or frees a
   slot.
4. **Wizard-training traces** — every open/dup/close decision (allow, cap,
   full, unknown, foreign, double close, task, bound) is appended to a bounded
   deterministic trace. A replay report verifies sequence continuity, decision
   consistency and a deterministic digest.

The module is self-contained. It does not open host descriptors, interpret
paths, or re-implement the restricted file view, versioned memory, note
provenance, taint log, or effect outbox. The object id passed to `open` is an
opaque caller-owned handle.

## Research Sources

The design is grounded in the open-file-table and reference-counting pattern
from operating systems, paired with the agent-as-OS security gap described by
AaOS:

* **AaOS — *Ring-0 by Default: Agents as Operating Systems***,
  [abstract](https://arxiv.org/abs/2610.33753) /
  [HTML](https://arxiv.org/html/2610.33753v1). The paper maps 116 OS
  mechanisms and reports that only 11 are isomorphic while 65 are missing,
  most of them protections such as resource quotas and reference-monitor
  enforcement. It does **not** provide an open-file descriptor cap or a
  reference-counted file table; this module supplies that missing deterministic
  substrate for `wubuos`. Prompt text is not a lock, so quota and ownership
  checks live in code rather than in model instructions.
* **Linux kernel — File management**,
  [docs.kernel.org/filesystems/files.html](https://docs.kernel.org/filesystems/files.html).
  The kernel keeps a per-task descriptor table and reference-counts
  `struct file` open-file descriptions; a lookup must acquire a reference.
  Our single-writer version keeps the same two-layer structure: per-task
  descriptor slots plus reference-counted open-file descriptions.
* **POSIX `open(2)` / `openat(2)`**,
  [kernel.org man page](https://kernel.org/doc/man-pages/online/pages/man2/openat.2.html).
  An `open` creates a new open-file description distinct from descriptors
  that reference it. Our `open` allocates a fresh description; `dup` shares an
  existing one.
* **Xv6 file-system calls**,
  [fscall.pdf](https://cse.iitd.ac.in/~sbansal/os/previous_years/2011/xv6-book/fscall.pdf).
  Per-process descriptor tables point into a global `ftable`; `filealloc`,
  `filedup`, and `fileclose` manage the open-file description refcount.
* **Unix file descriptors and open-file tables**,
  [Virginia Tech CS 3214 notes](https://courses.cs.vt.edu/cs3214/spring2026/lecturesmilo/L-MC-5-File-Descriptors.pdf).
  The per-process fd table is bounded, while close decrements the open-file
  description refcount and reclaims it at zero.

## Data Model

```
WuBuOSFdTable
  cfg: max_tasks, max_open_files, max_task_fd_cap, trace_capacity, token_origin
  tasks[max_tasks]:
      task_id, fd_cap, active_count, slots[fd_cap]
        slot: active, token, retired_token, file_index
  files[max_open_files]:
      in_use, refcount, object, flags, open_seq
  trace[trace_capacity]:
      seq, task_index, task_digest, op, reason, allowed, token, object,
      flags, refcount
```

* **Per-task cap** — `active_count` counts that task's live descriptors. The
  cap is enforced before allocating a slot or an open-file description.
* **Global capacity** — `max_open_files` bounds open-file descriptions. A
  task below its own cap can still receive `WUBU_OS_FD_EFULL` if the global
  description table is full.
* **Token origin / uniqueness** — tokens start at `cfg.token_origin` and
  increase monotonically. Token `0` is never issued. Token exhaustion fails
  closed with `WUBU_OS_FD_EBOUND` and consumes no slot.
* **Double-close detection** — each slot retains its most recently retired
  token. Closing the same token twice returns `WUBU_OS_FD_ECLOSED`; after a
  slot is reused, an older token becomes `WUBU_OS_FD_EUNKNOWN` (still denied).
* **Foreign-close detection** — tokens are looked up across all active task
  slots. If a token exists under a different task, the caller gets
  `WUBU_OS_FD_EFOREIGN` and the owner's descriptor/refcount are untouched.

## API Surface

| Function | Purpose |
| --- | --- |
| `wubu_os_fd_table_default_config` / `_validate_config` | configurable capacities, trace bound, token origin |
| `wubu_os_fd_table_init` / `_destroy` | allocate, validate, and release the table |
| `wubu_os_fd_table_add_task` / `_release_task` | register a task with its descriptor cap; release all its descriptors |
| `wubu_os_fd_table_open` | allocate a description and a capped task slot; returns an opaque token |
| `wubu_os_fd_table_dup` | share an existing description and consume another task slot |
| `wubu_os_fd_table_close` | drop one reference after ownership/retirement checks |
| `wubu_os_fd_table_get` | inspect object, flags, open sequence, and live refcount |
| `wubu_os_fd_table_task_cap` / `_task_active` | read the configured cap and current usage |
| `wubu_os_fd_table_trace_count` / `_trace_get` | export bounded open/dup/close decisions |
| `wubu_os_fd_table_trace_digest` / `_trace_replay` | deterministic digest and replay verification |
| `wubu_os_fd_table_stats` | counters plus the three numeric fail-closed bars |
| `wubu_os_fd_table_op_name` / `_reason_name` | stable human-readable trace labels |

## Policy Semantics

```
open(task, object, flags):
    reject unknown task                          -> ETASK
    if task.active_count >= task.fd_cap          -> ECAP  (no mutation)
    if open-file description table is full       -> EFULL (no mutation)
    if token space exhausted                     -> EBOUND (no mutation)
    allocate description(refcount=1), slot, token -> ALLOW

dup(task, src_token):
    reject unknown/retired/foreign source        -> EUNKNOWN/ECLOSED/EFOREIGN
    if task.active_count >= task.fd_cap          -> ECAP  (no mutation)
    increment description refcount, allocate slot -> ALLOW

close(task, token):
    if token is active under another task        -> EFOREIGN (no mutation)
    if token is retired                          -> ECLOSED  (no mutation)
    if token is unknown                          -> EUNKNOWN (no mutation)
    decrement description refcount; reclaim at 0 -> ALLOW
```

Every attempted decision is recorded in the trace when capacity is available.
If the trace is full, enforcement continues, the decision is still applied,
and `trace_dropped` is incremented. The trace is therefore a bounded prefix
with an explicit loss counter, not a silent ring that rewrites earlier
training evidence.

## Measured Results

Environment: CPU-only Linux, `gcc -std=c11 -Wall -Wextra -Werror`, standard
`-O2` build and an ASan+UBSan+LSan build.

Commands:

```
make -j4 all
make -j4 fast
make -j4 test_wubu_os_fd_table test_wubu_os_fd_table_san
./test_wubu_os_fd_table
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  ./test_wubu_os_fd_table_san
make eval-wubuos-fd-table
python3 scripts/wubu_os_fd_table_gate.py --self-test
```

Latest standard-build report (`WUBU_OS_FD_TABLE_GATE_JSON`):

| Metric | Value |
| --- | --- |
| `contract_cases_passed` | **100.00%** (`100/100`) |
| `cap_overflow_accept_count` | **0** |
| `foreign_close_accept_count` | **0** |
| `double_close_accept_count` | **0** |
| `unknown_close_accept_count` | **0** |
| `replay_mismatch_count` | **0** |
| `open_allowed` / `open_cap_denied` | `532` / `2` |
| `dup_allowed` / `close_allowed` | `514` / `1043` |
| `trace_records` | `2092` |
| open/dup/close mean latency | `0.07 µs` |
| open/dup/close max latency | `4.99 µs` |
| `deterministic_replay` / `refcount_tracking` | `true` / `true` |
| `trace_bounded` / `bounds_fail_closed` | `true` / `true` |

The sanitizer build also reports **100.00%** (`100/100`) with zero leaks and
zero UB, and the gate accepts it. The Python gate self-test rejects 24 planted
failures (cap overflow, foreign close, double close, unknown close, replay
mismatch, contract percentage, trace/latency bounds, booleans, and malformed
JSON). `./scripts/check_all_headers.sh --json` reports `50/50` standalone
headers and a clean combined translation unit.

Latency is a single local CPU measurement of 2,048 in-memory operations; it is
sensitive to host load and is not a cross-machine benchmark.

Contract fixtures in `tests/test_wubu_os_fd_table.c`:

* opens within the configured per-task cap succeed and issue unique tokens,
* an open past the cap returns `WUBU_OS_FD_ECAP` with no slot or token,
* a dup past the cap is denied with no refcount change,
* a close of a valid descriptor succeeds and decrements the refcount,
* a double close returns `WUBU_OS_FD_ECLOSED` and never mutates the table,
* an unknown close returns `WUBU_OS_FD_EUNKNOWN`,
* a foreign close/dup returns `WUBU_OS_FD_EFOREIGN` and preserves the owner,
* a dup increments the description refcount, and one close leaves it alive
  while the second close reclaims it,
* a full global open-file table returns `WUBU_OS_FD_EFULL` and recovers when a
  slot is released,
* task release closes all owned descriptors and invalidates the task handle,
* token exhaustion, zero capacities, and invalid arguments fail closed,
* bounded trace capacity drops new records explicitly while enforcement
  continues,
* identical scripted operation sequences on two independent tables produce
  identical trace records, stats, and digests.

## Merge-Train Wiring


**Merge-train status:** wired into `wubuos` as `--fd-table` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate BC.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.
This lane ships as a library plus contract gate and intentionally does not
modify `src/wubu_os_main.c`, `src/wubu_main.c`, or any running lane's files.
The merge train should:

1. Register `eval-wubuos-fd-table` as a full-regression gate (the targeted
   Makefile target and gate script are ready).
2. Instantiate one `WuBuOSFdTable` per `wubuos` kernel and register each task
   with its policy-derived `fd_cap` before exposing file tools.
3. Translate file-tool open/close operations into `wubu_os_fd_table_open` and
   `_close` using the opaque handle returned by the restricted-view lane as
   `object`. Open only when the table returns `WUBU_OS_FD_OK`; surface
   `ECAP`/`EFULL` as quota refusals and `EFOREIGN`/`ECLOSED`/`EUNKNOWN` as
   invalid descriptor errors.
4. Export `wubu_os_fd_table_trace_get` records and the replay digest into the
   wizard-training dataset so open/close policy can be learned from actual
   allow/deny decisions.
5. Do not copy the other phase 14 lanes' files into this module; compose them
   through the table's opaque object id instead.

## Honest Caveats

* **Not yet wired into the live CLI.** `src/wubu_os_main.c` is owned by the
  merge train, so the measured numbers come from the dedicated contract suite,
  not a live agent session.
* **In-memory only.** Descriptor slots, open-file descriptions, and traces are
  lost on process exit. Persisting or reconciling live host descriptors is the
  responsibility of the merge-train runtime.
* **Single-writer table.** There is no cross-thread or cross-process lock.
  Concurrent callers must serialize access at the kernel boundary; the
  module's determinism is defined for one ordered event stream.
* **No cross-task sharing API.** `dup` intentionally stays within one task;
  a foreign token is always rejected. If the merge train needs cross-task
  passing, it must add an explicit capability transfer operation rather than
  relaxing the ownership check.
* **Bounded double-close memory.** A slot remembers its most recently retired
  token. After that slot is reused, an older token is still denied, but as
  `WUBU_OS_FD_EUNKNOWN` rather than `WUBU_OS_FD_ECLOSED`.
* **Opaque descriptors, not POSIX numbering.** Tokens are globally unique
  opaque values, so the table does not reproduce the POSIX "lowest available
  integer" rule. Tool-facing callers that need numeric presentation can map
  tokens at their boundary.
* **Trace loss is explicit, not free.** Once `trace_capacity` is reached, new
  decisions are dropped and counted in `trace_dropped`. Wizard-training users
  should size the trace for the episode or rotate tables between episodes.
* **Synthetic contract fixtures.** The suite verifies quota, ownership,
  refcount, and replay mechanics; it does not benchmark live model/agent
  behavior or prove that a trained wizard improves from the traces.

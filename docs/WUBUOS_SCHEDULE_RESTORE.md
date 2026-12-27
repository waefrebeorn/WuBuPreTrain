# WuBuOS Verified Schedule Restore

`include/wubu_os_schedule_restore.h` + `src/wubu_os_schedule_restore.c` add the
verified scheduled-task restore primitive for a resumed `wubuos` session. A
persisted schedule snapshot is checked for integrity before it is parsed, and a
verified snapshot still has to be approved again in the current resume session
before any task becomes active.

This is deliberately disjoint from checkpoint resume provenance, process
mediation, versioned memory, and note provenance.

## Threat model and source

The starting gap is Finding 4.6 of *Ring-0 by Default: Agents as Operating
Systems (AaOS)*: a resume path loads a forged transcript record written in the
record's own format and keeps a scheduled task alive across sessions
(<https://arxiv.org/html/2610.33753v1>). The paper's P1 gap section asks for
"a resume that verifies what it loads and asks again for the schedules it
restores".

The durable-execution lesson "verify on resume" reinforces the fail-closed
shape: reopening a tampered checkpoint must refuse rather than resume into a
forged state (<https://t0ul.com/blog/durable-execution-and-resume-verify/>).
That lesson uses a hash chain to detect edits; this module needs to reject
records that are *structurally perfect* but produced by someone without the
host key, so the record carries a keyed MAC as well as an unkeyed CRC32C.

Kitchen/adjacency note: this compounds into wizard training by emitting the
restore decisions as deterministic JSONL traces that a later wizard-training
pipeline can consume, and into `wubuos` as the restore gate a resume entry point
calls before re-arming scheduled tasks. Both are downstream uses of the same
verified decision, not new provenance systems.

## Record format

The canonical binary record has no version tag (timeless naming rule):

```
offset  size  field
0       8     magic "WUBUSCHD"
8       4     task_count (u32 LE)
12      4     payload_len (u32 LE)
16      4     payload_crc32c (u32 LE)
20      4     reserved, must be 0
24      ...   payload: task_count entries
24+len  32    HMAC-SHA256(trust_key, header || payload)
```

Each entry is `id u32`, `name_len u32`, `flags u32`, reserved u32 = 0,
`interval_ms u64`, `due_ms u64`, followed by `name_len` printable ASCII bytes
(`0x21..0x7e`, no quote or backslash). Task ids must be unique. The payload
length is the exact sum of entry sizes; anything left over is a format error.

Verification order is fail-closed:

1. Structural header checks (magic, reserved, length consistency, caps).
2. CRC32C over the payload. A mismatch is reported as tampering.
3. HMAC-SHA256 over `header || payload` with the host trust key. A valid-CRC
   record with the wrong MAC is reported as a forgery.
4. Only after the MAC verifies is the payload parsed into task definitions.
5. Only after that is the per-resume approver asked once per task.

A rejected resume clears any previously restored tasks before returning, so a
forged record cannot leave an older active schedule running.

## Fresh approval

The record stores schedule definitions only. It has no "approved" flag and the
loader never trusts an approval carried in the record. The caller supplies a
`WuBuOSScheduleApprover` callback plus a non-zero per-resume `session_nonce`.
The callback is invoked for each verified task with the nonce; the task becomes
active only when the callback returns true during that call. Without a
callback the task stays `pending`; with a false decision it is `rejected`.
Both remain inactive. An approver that only validates a stale nonce therefore
leaves the restored tasks inactive.

Every decision is recorded with the record digest, session nonce, task id and
1-based decision order. `wubu_os_schedule_restore_trace_write()` renders the
deterministic JSONL trace and `wubu_os_schedule_restore_trace_write_file()`
writes it for wizard-training or audit consumption.

## API

- `wubu_os_schedule_restore_default_config()` / `_init()`
- `wubu_os_schedule_restore_encode()` — canonical, MAC-signed snapshot
- `wubu_os_schedule_restore_resume()` — verify, re-ask, activate
- `wubu_os_schedule_restore_task_active()` — query active state
- `wubu_os_schedule_restore_trace_write()` / `_write_file()` — JSONL trace

All limits (`max_tasks`, `max_name_bytes`) and the trust key live in
`WuBuOSScheduleRestoreCfg`; the module embeds no tuned constants.

## Merge-train wiring


**Merge-train status:** wired into `wubuos` as `--schedule-restore` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate BE.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.
This lane does not touch `src/wubu_os_main.c`, `src/wubu_os_resume.c`, or the
running lanes' files. The merge train can wire the primitive with a small hook:

1. On resume, load the persisted schedule record bytes.
2. Call `wubu_os_schedule_restore_resume()` with the host trust key, a fresh
   session nonce, and an approver that asks the user again per task.
3. Only tasks whose `decision == APPROVED && active` may be re-armed.
4. Feed the JSONL trace to wizard-training/audit consumers.
5. Add `make eval-wubuos-schedule-restore` to
   `scripts/wubu_regression_eval.sh` as the regression gate.

## Measured results

Fast feature verification (this worktree, CPU, deterministic fixtures):

- `make -j4 test_wubu_os_schedule_restore`:
  **38 assertions passed, 0 failed**.
- `python3 scripts/wubu_os_schedule_restore_gate.py --binary ./test_wubu_os_schedule_restore`:
  **PASS (15 checks)**.
- Contract gate JSON:
  `forged_schedule_accept_count = 0`,
  `tampered_schedule_accept_count = 0`,
  `unapproved_restore_active_count = 0`,
  `contract_cases_passed = 9 / 9 = 100.0%`.
- Deterministic replay: identical record digest, per-task decisions, and
  byte-identical JSONL trace across two independent restores.
- Record size for the 2-task fixture: 149 bytes.
- Sanitizer binary (`test_wubu_os_schedule_restore_san`, ASan+UBSan+LSan,
  `detect_leaks=1`): **0 failures, 0 leaks, 0 UB**.

## Honest caveats

- The trust key is caller-owned. If an attacker can read the host key, the MAC
  no longer proves origin; key provisioning/rotation is outside this module.
- The record can be replayed across resume sessions, but replay still requires
  a fresh per-session approval; there is no additional schedule expiry or
  anti-replay counter in this primitive.
- The approver callback models the "ask again" decision; the UI or policy that
  implements the prompt is the caller's responsibility.
- Traces are deterministic and carry no wall-clock timestamps, which keeps
  them replayable for wizard training but means timing metadata is not
  recorded.
- The gate runs deterministic synthetic fixtures, not a live CLI checkpoint;
  the module is not yet wired into `wubuos` (the merge train owns that hook).
- Do not count this module as checkpoint resume provenance, process mediation,
  versioned memory, or note provenance — those remain separate lanes.

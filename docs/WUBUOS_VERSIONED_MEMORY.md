# WuBuOS Versioned Agent Memory

`include/wubu_os_versioned_memory.h` and `src/wubu_os_versioned_memory.c` add a
versioned key/value memory store to the `wubuos` layer.  It is the next
compounding subsystem after capability delegation: every read returns the
version it observed, every write is a compare-and-swap on that version, and a
stale write fails closed instead of overwriting a concurrent edit.  The store
keeps a bounded per-record history so the latest commit can be rolled back, and
it records every decision as a deterministic wizard-training trace.

The module is additive.  It does not re-implement fetched-content lifecycle,
the taint log, capability delegation, or the effect outbox; it does not touch
`src/wubu_os_main.c`, `src/wubu_main.c`, or any running lane's files.

## Why versioned memory

Agent memory is persistent state that shapes later sessions, and the same
state can be edited by multiple tasks or sub-agents.  A plain read-modify-write
is a lost-update race: two workers read the same snapshot, each derives a
change, and the second unconditional write silently discards the first.  An
operating system solves this with a version predicate checked inside the
commit, not with a check performed separately before an unconditional write.
The literature consulted for this lane is listed under **Sources** below.

## API summary

| Function | Contract |
| --- | --- |
| `wubu_os_vmem_init` / `reset` / `destroy` | Allocate, clear and release a store from `WuBuOsVersionedMemoryCfg`. |
| `wubu_os_vmem_read` | Return the current bytes plus the observed version. `out == NULL` queries only length and version. |
| `wubu_os_vmem_write` | Conditional write. `expected_version == 0` means create-only; any non-zero value must equal the current version or the call returns `WUBU_OS_VMEM_ECONFLICT`. |
| `wubu_os_vmem_rollback` | Restore the latest prior snapshot, guarded by the current version, and commit it under a fresh monotonic version. The snapshot digest is re-verified before any mutation; a corrupt snapshot fails closed with `WUBU_OS_VMEM_ECORRUPT` and the live record is untouched. |
| `wubu_os_vmem_state_digest` | Deterministic SHA-256 over live records sorted by key. |
| `wubu_os_vmem_trace_count` / `trace_at` / `export_traces_jsonl` | Bounded decision log and deterministic JSONL export. |
| `wubu_os_vmem_stats` | Counters for stale attempts/accepts, lost updates, rollbacks and mismatches. |

All capacities, key/value bounds, history depth and trace capacity come from
`WuBuOsVersionedMemoryCfg`; nothing is compiled into the module.

## Design

- **Monotonic versions.** Every accepted commit (write or rollback) mints a
  fresh store-wide version.  Versions are never reused, so a writer that read
  before a rollback stays stale and cannot exploit an ABA match.
- **Miss-conflict closes.** The version predicate and the commit happen in the
  same call.  A conflict leaves both the committed bytes and the version
  untouched, increments `stale_write_attempt_count`, and never increments
  `stale_write_accept_count`.
- **Bounded rollback history.** Each record retains `history_depth` prior
  snapshots.  Rollback pops the newest snapshot, recomputes its SHA-256 digest
  and checks it against the stored digest **before** any mutation.  On a match
  it restores the bytes and advances the version; on a mismatch (or a
  non-zero-length snapshot with a NULL payload) it drops the snapshot, leaves
  the live bytes and version untouched, records a `corrupt` reject trace and
  returns `WUBU_OS_VMEM_ECORRUPT`.  History older than the bound is dropped,
  and rollback with no snapshot returns `WUBU_OS_VMEM_ENOHISTORY`.
- **Wizard-training traces.** Every read, write and rollback decision appends a
  trace record with a sequence number, operation, decision, reason, FNV-1a key
  hash, expected/observed/new version, value length and SHA-256 value digest.
  Raw keys and values are never written to the trace.  JSONL export is
  byte-identical across deterministic replays.
- **Concurrency model.** The store is an in-process object intended to be
  serialized by the caller (one lock or one executor lane per store).  The
  contract is the version predicate, not a file lock; the test suite models
  competing writers with deterministic interleaving.

## Contract test results

The contract binary is `test_wubu_os_versioned_memory`.  The targeted gate
`scripts/wubu_os_versioned_memory_gate.py` enforces the numeric bars on its
`WUBU_OS_VMEM_GATE_JSON` report.

Measured on this worktree (`--gate --seed 20`):

| Metric | Measured | Bar |
| --- | --- | --- |
| Contract fixtures | 10 / 10 (100.0%) | 100% |
| Assertion checks | 127 passed, 0 failed | 0 failed |
| Stale write attempts / accepts | 7 / **0** | accepts == 0 |
| Lost updates | **0** | 0 |
| Writes accepted / rejected | 30 / 8 | — |
| Rollbacks accepted / rejected | 4 / 5 | — |
| Rollback mismatches | **0** | 0 |
| Commits | 34 | — |
| Wizard-training traces recorded | 69 | — |

The ten contract fixtures are: matching-version writes, stale write rejected,
concurrent overwrite prevented, rollback restores prior bytes, pre-rollback
stale write rejected (no ABA), history depth bounded, deterministic replay
(identical state digest and trace JSONL), config and bounds rejection, trace
export with no key/value leakage, and store capacity plus reset.

Verification commands run for this lane:

```sh
make -j4 all && make -j4 fast
./scripts/check_all_headers.sh --json
make -j4 test_wubu_os_versioned_memory && ./test_wubu_os_versioned_memory --gate
make -j4 test_wubu_os_versioned_memory_san && ./test_wubu_os_versioned_memory_san --gate
python3 scripts/wubu_os_versioned_memory_gate.py --binary ./test_wubu_os_versioned_memory
```

ASan+UBSan+LSan reported no leaks and no diagnostics; the header isolation gate
passed 50/50 headers plus the combined translation unit.

## Integrity hardening: rollback snapshot fails closed

**Confirmed weakness (before).** `wubu_os_vmem_rollback` recomputed the SHA-256
digest of the popped history snapshot and set a `mismatch` flag, but then
committed the snapshot anyway and returned `WUBU_OS_VMEM_OK`.  The digest check
was decorative on the write path: a corrupt snapshot silently replaced the live
bytes and advanced the version.

Measured with a probe compiled against the unfixed module
(`src/wubu_os_versioned_memory.c` at `aee0891`):

```text
before: rollback_rc=0 accepted_ok=1 bytes=v1 version_changed=1 mismatch=1 rollback_accept=1 rollback_reject=0
```

**Fix.** The digest is now recomputed and compared before any mutation.  A
mismatch (or `value_len > 0` with a NULL snapshot payload) drops the snapshot,
leaves the live bytes and version untouched, records a reject trace with
`reason="corrupt"`, and returns the new `WUBU_OS_VMEM_ECORRUPT` error.  A
successful rollback stores the recomputed digest so the live digest always
agrees with the live bytes.

Dedicated numeric regression: `tests/test_wubu_os_versioned_memory_integrity.c`
(binary `test_wubu_os_versioned_memory_integrity`, in `TEST_SUITES`).  It
injects corrupt snapshot digests, a NULL snapshot payload, and checks recovery
to the healthy snapshot underneath:

| Metric | Before (probe) | After | Bar |
| --- | --- | --- | --- |
| Corrupt rollback accepted (`OK`) | 1 | **0** | == 0 |
| Corrupt rollback rejected (`ECORRUPT`) | 0 | **3** | == injected (3) |
| Live bytes/version mutated by corrupt rollback | 1 | **0** | == 0 |
| `corrupt` reject traces | 0 | **3** | == rejects |
| Healthy rollback after corrupt snapshot dropped | 0 | **1** | == 1 |
| Integrity assertions failed | — | **0** (37 passed) | == 0 |

The original contract fixtures and Gate AZ are unchanged and still pass
(127 checks, 10/10 fixtures, `rollback_mismatch_count == 0`).

Verification for this change:

```sh
make -j2 all && make -j2 fast
./scripts/check_all_headers.sh
make -j2 test_wubu_os_versioned_memory test_wubu_os_versioned_memory_integrity
./test_wubu_os_versioned_memory_integrity
python3 scripts/wubu_os_versioned_memory_gate.py --binary ./test_wubu_os_versioned_memory
```

## Merge-train wiring


**Merge-train status:** wired into `wubuos` as `--vmem` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate AZ.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.
This branch does not edit `src/wubu_os_main.c` or `src/wubu_main.c`.  The merge
train should wire the module as a small dedicated CLI entry (for example a
`--vmem` subcommand that reads a key, performs a conditional update and prints
the version), or call the API from the agent session layer, after the running
fetched-content and taint-log lanes land.  The gate target is
`make eval-wubuos-versioned-memory`; it is intentionally explicit rather than
part of the default test/san path, matching the other lane gates.

## Honest caveats

- **No persistence layer yet.** The store is in memory.  A later lane can add a
  journal or KVFS backing without changing the version predicate; the state
  digest and trace export already make replay checks possible.
- **No internal locking.** Callers must serialize access to one store instance.
  The concurrent-writer fixture is a deterministic interleaving, not an
  OS-thread race stress test.
- **History is per record and bounded.** Rolling back more than
  `history_depth` commits is intentionally impossible; the caller can
  reconfigure the depth before `init`.
- **Rollback restores bytes, not the old version number.** The restored commit
  gets a fresh monotonic version.  This is deliberate ABA protection and means
  a rollback is visible as a new commit in the history and trace.
- **Trace privacy is hash-only.** Keys and values are represented by hashes and
  lengths, so a trace alone cannot reproduce the payload; pair it with the
  stored record when minting training examples.
- **Synthetic fixtures.** The gate measures the contract on seeded deterministic
  fixtures, not on a trained wizard or a live multi-process workload.

## Sources

- *Agents as Operating Systems* — persistent agent state lacks integrity and
  concurrency protection; memory poisoning is tampering with a store that has
  no integrity protection, and a read-modify-write overwrites a concurrent edit
  unless the tool adds a version check:
  <https://arxiv.org/html/2610.33753v1>
- *Version Checks Prevent Lost Updates in Agent State* — make every state write
  conditional on the version originally read, with the check, mutation and
  increment in one atomic operation; test competing writes and rollbacks:
  <https://hokstadconsulting.com/blog/version-checks-prevent-lost-updates-agent-state>
- *From Version Conflicts to Decision Conflicts: Selective Revalidation for
  Long-Running AI Agents* — version checks detect stale state, and a target-side
  compare-and-set binds the checked version to the commit:
  <https://arxiv.org/pdf/2609.08015>

Kevin Bacon adjacency for the wizard-training path: persistent state integrity
and concurrency control are the gap; binding every commit to the version that
was read produces trustworthy records, and the deterministic trace of accepted
and rejected decisions is the training signal.  This lane implements only that
adjacent technique and leaves lifecycle, taint and capability logic to the
lanes that own them.

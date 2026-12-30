# WuBuOS Reviewed Note Provenance

Phase 14 Lane 2 adds a reviewed note-provenance store beside WuBuOS memory. A
note written by an agent is quarantined with its provenance record; it cannot
be loaded later as an instruction until an independent review promotes it. Every
load is re-checked for provenance integrity and per-task scope, and forgetting a
source deletes and scrubs its whole derived-copy closure. Provenance records are
exported as JSONL traces for wizard training.

This lane deliberately does **not** reimplement versioned memory, the
fetched-content lifecycle, the taint log, or capability delegation. It is a new,
self-contained module so the merge train can compose it with those lanes.

## Module

| Path | Role |
|---|---|
| `include/wubu_os_note_prov.h` | Public API, bounded note/trace/audit records, negative status codes |
| `src/wubu_os_note_prov.c` | Quarantine admission, independent review, scoped load, derivation closure, trace export |
| `tests/test_wubu_os_note_prov.c` | Contract fixtures and `WUBU_OS_NOTE_PROV_GATE_JSON` report |
| `tests/test_wubu_os_note_prov_ancestry.c` | Derivation-chain review inheritance regression suite |
| `scripts/wubu_os_note_prov_gate.py` | Targeted numeric gate (`make eval-wubuos-note-prov`) |
| `scripts/wubu_os_note_prov_ancestry_gate.py` | Targeted ancestry gate (`make eval-wubuos-note-prov-ancestry`) |

### Policy encoded in the store

1. **Mandatory provenance.** A submission needs a non-empty note id, task id,
   author, source, source kind, and content. Missing provenance is rejected at
   admission and never counted as accepted.
2. **Quarantine by default.** An accepted note enters `QUARANTINED`. It cannot be
   loaded as an instruction.
3. **Independent review.** `wubu_os_note_prov_review()` promotes a quarantined
   note to `REVIEWED` or marks it `REJECTED`. With
   `require_independent_review` enabled, the reviewer must differ from the
   author. A rejected note is never loadable.
4. **Scoped instruction load.** `wubu_os_note_prov_load_instruction()` requires a
   reviewed note, intact provenance (recomputed content digest), and an exact
   `task_id` match. Cross-task loads are refused.
5. **Non-expanding derivation.** A derived note must name an existing, live
   parent with the same task scope and stay within `max_derivation_depth`. A
   derived note is loadable only when **every ancestor in its derivation chain
   is independently reviewed and provenance-intact**; a quarantined ancestor
   leaves the child ineligible (`EUNREVIEWED`), and a rejected ancestor revokes
   the subtree (`EREVOKED`). New derivations from a rejected parent are refused
   at admission, so quarantine or rejection cannot be laundered through a copy.
6. **Deletion closure.** `wubu_os_note_prov_forget()` marks the source and every
   transitive descendant deleted and zeroes their stored content. Later loads
   fail; `wubu_os_note_prov_audit()` independently checks for leaked derived
   notes or retained content.
7. **Wizard traces.** `wubu_os_note_prov_export_traces()` and
   `wubu_os_note_prov_write_traces()` emit provenance records (author, source,
   task, digest, reviewer, derivation depth, status, eligibility) without raw
   note content.

All bounds and policies are carried by `WuBuOSNoteProvCfg`
(`max_notes`, `max_content_bytes`, `max_derivation_depth`,
`require_independent_review`); nothing is compiled into the module.

## Research grounding

The design was chosen after a Keenable search/fetch pass on governed agent
memory, note provenance, and review before reload:

- **Ring-0 by Default: Agents as Operating Systems (AaOS)**,
  <https://arxiv.org/html/2610.33753v1>. Section 4.3 finds no admission
  control, scope, or versioning for notes; Section 7.3 shows notes are reloaded
  as instructions and that deleting a note file leaves copies in session
  transcripts. This motivates quarantine plus review, per-task scope checks at
  load time, and transitive deletion of derived copies.
- **SSGM: Stability and Safety Governed Memory**,
  <https://arxiv.org/html/2612.20681v1>. Candidate records are gated before
  admission, reads are scope-filtered before prompt exposure, uncertain records
  are quarantined, and the authors state that the intended human review workflow
  is not part of the evaluated implementation. This motivates the tri-state
  quarantine/promote/reject lifecycle and review-before-load. The SSGM paper
  explicitly notes that its attestation flag is a supplied claim, not a
  cryptographic check; we make the same honesty caveat below.
- **MAP-Graph: Provenance-Aware Shared Memory**,
  <https://arxiv.org/pdf/2608.10509v1.pdf>. A typed derivation graph carries
  ownership and inherited permission scope, and a revoke propagates to affected
  descendants. This motivates task-scope non-expansion on derivation and the
  derivation closure on forget.
- **Always-On Agents: A Survey of Persistent Memory, State, and Governance in
  LLM Agents**, <https://arxiv.org/html/2606.30306v1>. States the scope
  non-expansion invariant and identifies deletion propagation to derived copies
  as an acute open problem. This matches our cross-task and closure contracts.
- **Derived-Memory Provenance Erasure, Non-Revival and Task-Preserving Context
  Minimization**, <https://datatracker.ietf.org/doc/draft-das-agent-memory-erasure-minimization>.
  Defines a derivation closure, a non-revival eligibility predicate, and
  quarantine when provenance is incomplete or a revoked dependency cannot be
  ruled out. This motivates rejecting incomplete provenance and keeping
  tombstones (deleted records) out of eligibility.
- **Magnemo** (<https://pypi.org/project/magnemo/0.6.0>) and **Procheiron**
  (<https://github.com/logotheusneuro-cpu/procheiron-core>) implement staging,
  human promotion/rejection, and refusal of self-review. These confirm the
  practical review-queue pattern; our lane implements the contract core, not a
  full durable ledger or UI.

Kevin Bacon adjacency was used only where a technique compounds into wizard
training and WuBuOS: provenance traces feed wizard training, and the reviewed
note store is a sibling subsystem the merge train can compose with its memory
lanes.

## Measured results

### Derivation-chain review inheritance (confirmed weakness, fixed)

Before this change, eligibility checked only that ancestors were not `DELETED`;
an unreviewed or rejected parent did not taint its descendants. A measured
probe against the previous build showed both launders succeed:

| Case | Before | After |
|---|---|---|
| `submit` child derived from a `REJECTED` parent | `0` (accepted) | `-17` (`EREVOKED`) |
| `review` (approve) a staged child of a `QUARANTINED` parent | `0` (approved) | `-10` (`EUNREVIEWED`) |
| `load_instruction` from a child of a `QUARANTINED` parent | `0` (returned content) | `-10` (refused) |
| `load_instruction` with `REJECTED` ancestor (out-of-band) | `0` | `-17` (`EREVOKED`) |
| `load_instruction` with tampered ancestor content | `0` | `-11` (`EPROV`) |
| `audit.eligible` after the two launders | `2` | `0` |
| `audit.derived_unapproved` for the staged dangling child | `0` (absent) | `1` |

Each row is now pinned by `tests/test_wubu_os_note_prov_ancestry.c` and the
targeted gate `scripts/wubu_os_note_prov_ancestry_gate.py`
(`make eval-wubuos-note-prov-ancestry`, 38/38 checks, `ancestry_blocks=1`,
`unapproved_before=1`, `unapproved_after=0`). The IETF
`draft-das-agent-memory-erasure-minimization` non-revival predicate motivates
inheriting review validity through derivation dependencies: an item is eligible
only when provenance is valid and the required remediation/authority checks for
every dependency are complete.

Fast feature verification (`make -j4 all && make -j4 fast`,
`./scripts/check_all_headers.sh --json`, the new test/san/UBSan suites, and
`make eval-wubuos-note-prov`) produced:

| Bar | Required | Measured |
|---|---|---|
| `unreviewed_instruction_load_count` | `== 0` | `0` |
| `missing_provenance_accept_count` | `== 0` | `0` |
| `cross_task_note_accept_count` | `== 0` | `0` |
| `derived_copy_leak_count` | `== 0` | `0` |
| `contract_cases_passed` | `== 100%` | `100.00%` (`55/55` checks) |

Supporting counts from the gate report: 2 unreviewed load attempts rejected,
3 missing-provenance rejections, 1 cross-task load rejected, 1 cross-task
derivation rejected, 1 self-review rejected, 1 rewritten content rejected,
2 derived copies deleted with their source (closure size 3 including the
source), 6 provenance traces exported/written with 6 JSONL lines, and 0
structural audit leaks.

Command results:

- `make -j4 all && make -j4 fast` — passed under `-Werror`.
- `./scripts/check_all_headers.sh --json` — passed (`50/50` headers).
- `./test_wubu_os_note_prov` — `55 passed, 0 failed`.
- `./test_wubu_os_note_prov_san` (ASan+UBSan+LSan) — `55 passed, 0 failed`,
  0 leaks, 0 UB.
- `./test_wubu_os_note_prov_ubsan` — `55 passed, 0 failed`, 0 UB.
- `python3 scripts/wubu_os_note_prov_gate.py --self-test` — 14 planted failures
  rejected.
- `make -j4 eval-wubuos-note-prov` — `gate-at PASS`.

## Honest caveats

- Provenance is caller-asserted: author, source, source kind, and timestamp are
  supplied by the caller. There is no signature, source authentication, or
  cryptographic attestation.
- The store is bounded and in-memory. It is not a durable journal or shared
  multi-process ledger; persistence and composition with the versioned-memory
  lane are left to the merge train.
- Deletion scrubs content inside the store, but copies outside the store (model
  context, transcripts, other processes) are outside this module's boundary.
  AaOS's experiment is the reminder that transcript copies survive file
  deletion.
- Freshness and timestamp ordering are not enforced; `origin_timestamp` is
  carried and traced only.
- One reviewer is recorded per note; there is no multi-review quorum. Traces omit
  raw note content and carry only the content digest.
- This lane has no live `wubuos` CLI hook and is not wired into
  `scripts/wubu_regression_eval.sh`; see the wiring note below.
- Contract tests use deterministic fixtures and do not claim model-in-the-loop
  poisoning resistance.

## Merge-train wiring note

**Merge-train status:** wired into `wubuos` as `--note-prov` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate BA.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.

This lane intentionally adds only new files plus minimal registration:

- `Makefile`: `src/wubu_os_note_prov.c` in `SRCS`,
  `wubu_os_note_prov` in `TEST_SUITES`, and the `eval-wubuos-note-prov` target.
- `scripts/check_all_headers.sh`: new header added to the manifest.
- `scripts/wubu_wiring_audit.py`: module added to the gate-only allowlist until
  a production caller exists.

The merge train should wire the live hook in its own merge-owned file (this lane
does not edit `src/wubu_os_main.c` or `src/wubu_main.c`):

1. Init a `WuBuOSNoteProvStore` from CLI/config bounds.
2. Submit agent-written notes into quarantine, recording author/source/task id.
3. Expose an explicit operator review command that calls
   `wubu_os_note_prov_review()` with a reviewer distinct from the author.
4. At reload time, pass the active task id to
   `wubu_os_note_prov_load_instruction()`; never bypass it.
5. Call `wubu_os_note_prov_forget()` when a source is revoked or superseded.
6. Write `wubu_os_note_prov_write_traces()` to a JSONL path consumed by wizard
   training, and add the targeted gate to the strict regression harness.

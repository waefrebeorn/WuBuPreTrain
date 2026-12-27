# WuBuOS Concurrent Effect Transactions

`include/wubu_os_effect_txn.h` + `src/wubu_os_effect_txn.c` add the transaction
boundary for concurrent `wubuos` effects on named resources. Every transaction
records a read set and a staged effect set; a commit validates the whole
footprint against per-resource versions before the first effect is applied, so
a conflicting commit is rejected with no partial effect and an explicit abort
discards its staging area without mutating resource state. Optional exclusive
resource locks give callers a pessimistic blocking path. The decision trace is
deterministic and exportable as JSON lines for wizard-training supervision.

This lane does not reimplement the filesystem journal, irreversible-effect
outbox, sender authentication, or versioned memory. It is a settlement-decision
layer that composes with them: the outbox releases irreversible actions only
after `wubu_os_effect_txn_commit` returns `WUBU_OS_EFFECT_TXN_OK`.

## Research grounding

The design adapts classic optimistic concurrency control to the agent tool
boundary and follows the transaction lifecycle described by recent agent
runtime work:

- **Atomix** separates execution, sealing, frontier checks, and settlement;
  records read scopes and effect scopes; aborts on a stale read or a finite
  footprint violation; and keeps bufferable/irreversible effects gated until
  commit. <https://arxiv.org/html/2602.14849>
- **Ring-0 by Default: Agents as Operating Systems (AaOS)** documents the gap
  this lane targets: parallel tool calls and sub-agents add concurrency and
  messaging "without locks, transactions, or sender authentication".
  <https://arxiv.org/html/2610.33753v1>
- **Optimistic concurrency control** validates a transaction's read/write sets
  at commit and aborts on conflict, which is the cheapest option when conflicts
  are uncommon. <https://cs.princeton.edu/courses/archive/fall19/cos418/docs/L16-occ.pdf>,
  <https://eecs.harvard.edu/~htk/publication/1981-tods-kung-robinson.pdf>
- **ATCC** motivates the lock option: purely optimistic control pays high abort
  rates under heavy contention, while pessimistic locking blocks progress, so
  an explicit lock path is useful when callers know they will contend.
  <https://arxiv.org/pdf/2603.13906v1>
- **Sagas** supplies the abort/compensation vocabulary; this lane only decides
  whether effects may commit and leaves compensation to the outbox/journal.
  <https://sigmodrecord.org/1987/12/09/sagas>

The Kevin Bacon adjacency is narrow: Atomix's seal/validate/settle lifecycle,
AaOS's missing-concurrency-control diagnosis, and classic OCC version
validation become a self-contained `wubuos` manager whose deterministic
decision trace doubles as wizard-training supervision.

## API

| Primitive | Behavior |
| --- | --- |
| `wubu_os_effect_txn_default_config` / `validate_config` | All bounds (resources, transaction slots, read/effect/lock caps, name/payload sizes, trace capacity) are configuration; nothing is compiled in. |
| `wubu_os_effect_txn_init` / `destroy` | Allocates the resource table, transaction slots, and decision trace. A completed slot is recycled by later `begin` calls. |
| `wubu_os_effect_txn_begin` | Assigns a monotonic epoch and an open transaction slot. Duplicate live transaction ids are rejected. |
| `wubu_os_effect_txn_read` | Records the resource's current version in the read set (deduplicated). |
| `wubu_os_effect_txn_lock` / `unlock` | Acquires or releases an exclusive resource lock. A second live transaction gets `EBUSY`; locks release on commit or abort. |
| `wubu_os_effect_txn_stage` | Records an effect (id, idempotency key, resource, payload) with the version observed at first touch. Staging on a resource locked by another live transaction gets `EBUSY`. |
| `wubu_os_effect_txn_seal` | Freezes the footprint: further reads, stages, and locks return `ESTATE`. |
| `wubu_os_effect_txn_commit` | Auto-seals an open transaction, validates every read and effect version plus foreign locks, and only then applies all effects. A conflict aborts the transaction and returns `ECONFLICT`. |
| `wubu_os_effect_txn_abort` | Marks the transaction aborted and discards staging; resource state is untouched. |
| `wubu_os_effect_txn_trace_export` / `trace_digest` | Deterministic JSON-lines decision trace and stable FNV-1a digest for later wizard-training supervision. |

Conflict rules:

- **Read/write conflict:** a read resource's current version differs from the
  version observed by `read`.
- **Write/write conflict:** an effect resource's current version differs from
  the version observed when the transaction first touched that resource. This
  also catches blind writes that never call `read`.
- **Lock conflict:** a touched resource is locked by another live transaction
  at commit time.
- **Seal violation:** appending a read, effect, or lock after `seal` is
  rejected as a protocol error.

Validation runs for the entire footprint before the first resource mutation.
The apply loop cannot fail, so a committed transaction is all-or-nothing and
an aborted transaction leaves no partial effect.

## Decision trace

Each decision event is a JSON line with `seq`, `epoch`, `txn_id`, `event`,
`resource`, `observed_version`, and `effect_id`. Events are `begin`, `read`,
`lock`, `lock_fail`, `unlock`, `stage`, `seal`, `commit`, `abort`, and
`conflict_abort`. The sequence is a pure function of the API call order, so two
identical runs produce byte-identical exports and the same digest.

## Contract verification

`tests/test_wubu_os_effect_txn.c` covers 79 contract checks (plus supporting
fixture assertions), including a four-thread race on one resource. The gate
`scripts/wubu_os_effect_txn_gate.py` enforces the numeric bars:

| Metric | Measured | Required |
| --- | ---: | ---: |
| `conflicting_commit_accept_count` | `0` | `0` |
| `partial_abort_effect_count` | `0` | `0` |
| `contract_cases_passed` | `100.000000%` | `100%` |
| `contract_cases_total` | `79` | `>= 1` |
| `nonconflicting_commits` | `5` | `>= 1` |
| `conflict_aborts` | `7` | `>= 1` |
| `aborted_transactions` | `10` | `>= 1` |
| `lock_contentions` | `2` | `>= 1` |
| `concurrent_workers` | `4` | `>= 2` |
| `concurrent_commits` | `1` | `1` |
| `trace_events` | `18` | `>= 1` |
| `deterministic_trace` | `true` | `true` |
| `deterministic_digest` | `8809134151100383200` | stable across runs |

Measured on the local CPU worktree:

- `make -j4 all && make -j4 fast` — pass, `-Werror` clean.
- `./scripts/check_all_headers.sh --json` — 50/50 headers pass standalone and
  combined.
- `./test_wubu_os_effect_txn` — 172 checks passed, 0 failed, 79/79 contract
  cases.
- `make -j4 test_wubu_os_effect_txn_san` with ASan+UBSan+LSan — pass, 0 leaks,
  0 undefined behavior.
- `make eval-effect-txn` — `[PASS]`, all numeric bars in the table above.
- `python3 scripts/wubu_os_effect_txn_gate.py --self-test` — 14 planted report
  mutations rejected.

## Merge-train wiring

This lane intentionally leaves `src/wubu_os_main.c`, `src/wubu_os_fs_journal.c`,
`src/wubu_os_effect_outbox.c`, and the other running Phase 16 lanes untouched.
The merge train should add a small dedicated entry (or a `wubuos` subcommand)
that:

1. Builds `WuBuOSEffectTxnConfig` from CLI flags for all bounds; calls
   `wubu_os_effect_txn_init` when a tool turn opens.
2. Calls `wubu_os_effect_txn_begin` for each agent branch and `read` for every
   resource the plan depends on.
3. Routes each effect intent through `wubu_os_effect_txn_stage`; when the
   caller wants to reserve a resource for a multi-step read-modify-write, calls
   `wubu_os_effect_txn_lock` first.
4. On turn end calls `wubu_os_effect_txn_seal` then
   `wubu_os_effect_txn_commit`; only on success does it invoke the effect
   outbox commit/release path. On failure it calls
   `wubu_os_effect_txn_abort` and the outbox abort path.
5. Appends `wubu_os_effect_txn_trace_export` output (or the digest plus
   resource views) to the wizard-training corpus.

Because this module is self-contained, wiring it does not require changing any
outbox-unrelated file.

## Honest caveats

- **Not live-wired yet.** The module is compiled into the library and exercised
  by contract/gate tests, but this lane does not add a `wubuos` CLI hook or
  feed traces into a wizard trainer. Those are merge-train integration steps.
- **In-memory only.** Resource state, versions, locks, and traces live in the
  manager process. There is no durable log or cross-process lock; restart loses
  them. Crash-safe coordination would need the filesystem journal or a real
  database.
- **Per-process mutex, not a distributed lock.** The manager mutex makes the
  public API safe within one process. It is not a lease, fencing token, or
  distributed lock; two processes can each believe they hold the same resource.
- **No compensation.** Aborting prevents effects from being applied, but this
  lane cannot undo an effect that a caller externalized early. Callers must
  compose it with the effect outbox for irreversible actions.
- **Lock ordering is caller responsibility.** The API does not detect or break
  deadlocks if callers acquire multiple resource locks in inconsistent orders.
- **OCC aborts under contention.** A hot resource will reject most concurrent
  commits. The lock path trades blocking for fewer aborts, as in ATCC; there is
  no adaptive policy yet.
- **Lock granularity is the named resource.** Two different names are treated
  as disjoint even if they alias the same underlying object; scope naming is
  the caller's contract.
- **Fixtures are deterministic CPU tests.** The four-thread race exercises one
  contended resource; no long-running multi-process stress, crash-injection, or
  power-loss campaign was run in this lane.

# WuBuOS Shrinking Capability Delegation

`include/wubu_os_cap_delegate.h`, `src/wubu_os_cap_delegate.c`,
`tests/test_wubu_os_cap_delegate.c`, `scripts/wubu_os_cap_delegate_gate.py`.

## Scope

This is the next additive `wubuos` subsystem after the stepwise permission
engine, the effect outbox, verified resume and the filesystem journal. It does
not reimplement any of those: it owns only the delegation relation between a
parent task and a child task.

A parent capability is a tuple of:

- **rights** — a flat `WuBuOsCapRight` bitmask (filesystem read/write, process
  exec, network connect, irreversible effect, memory write, delegation);
- **quota** — a scalar remaining effect budget;
- **remaining delegation depth** — number of further hops still permitted.

Delegation can only shrink that tuple. A child inherits:

- a rights mask that is a subset of the parent's current rights;
- a quota no larger than the parent's quota;
- a remaining depth strictly less than the parent's remaining depth;
- a lineage binding (`generation`, parent digest).

Widening in any dimension is rejected outright and counted; it is never
silently masked down.

## Designing from the sources

The design follows four published mechanisms:

- AaOS treats an LLM agent as untrusted ring-3 code beneath a root daemon,
  fixes each task's capabilities at creation, requires child tasks to remain
  within the parent's rights with lower maximum depth and attenuated quotas,
  and records effects in a write-ahead hash chain
  ([arXiv:2612.14107](https://arxiv.org/abs/2612.14107)).
- AgentCap represents inter-agent authority as a signed attenuation chain in
  which each hop preserves action/resource and can only reduce budget,
  lifetime and delegation depth, and binds the capability to its lineage
  ([arXiv:2611.00729](https://arxiv.org/html/2611.00729v1)).
- DelegateGuard makes delegation restrictions one-way: a child grant may
  narrow any dimension but never add authority its parent lacked, and
  revocation cascades through the delegation graph
  ([arXiv:2610.16005](https://arxiv.org/html/2610.16005)).
- The object-capability model supplies the attenuation/revocation vocabulary
  and the seL4-style derivation-tree intuition
  ([Object-capability model](https://en.wikipedia.org/wiki/Object-capability_model)).
  The Microsoft agent-governance-toolkit delegation tutorial likewise
  enforces monotonic scope narrowing at the API level
  ([delegation chains](https://github.com/microsoft/agent-governance-toolkit/blob/main/docs/tutorials/23-delegation-chains.md)).

Kevin Bacon adjacency used here: every accept/reject delegation decision is a
small deterministic record (rights, quota, depth, reason, digest). Those
records are the supervision signal a wizard distiller can learn from — the
model sees a requested grant plus the parent context and must predict the
attenuated grant or the reject reason. That is why the module ships a bounded
trace log and a JSONL exporter (`wubu_os_cap_export_traces_jsonl`) rather than
just a boolean gate.

## Implementation notes

- **Tamper-evident records.** `WuBuOsCapRecord` is serialized into a canonical
  little-endian body (excluding `digest`) and authenticated with SHA-256 over
  `guard_key || domain || body || guard_key`. The guard key is caller supplied
  through `WuBuOsCapDelegatorCfg.guard_key`; an all-zero key is rejected.
- **Fail-closed application.** `wubu_os_cap_apply_record()` authenticates the
  MAC before looking at the parent, then re-checks lineage, subset, quota,
  depth, delegation right and revocation. A record signed by a different key,
  a mutated record, or a replay against a revoked parent is rejected.
- **Revocation cascade.** `wubu_os_cap_revoke()` walks the parent links and
  marks the target plus every descendant revoked. Effective revocation is
  checked on every delegation, record application and authorization.
- **Authorization.** `wubu_os_cap_authorize()` checks that the task is not
  revoked, holds the requested right, and has enough remaining quota; on
  success it debits the quota.
- **Bounded tables.** Task and trace tables are fixed-size
  (`WUBU_OS_CAP_DELEGATE_MAX_TASKS`, `WUBU_OS_CAP_DELEGATE_MAX_TRACES`) and
  the active limits come from the caller's config.
- **No hardcoded policy.** Rights, quotas, depth, capacities and key material
  are all supplied by the caller. The module contains no manifold constants
  and no version-coded symbols.

## Contract tests and measured results

Run:

```
make -j4 test_wubu_os_cap_delegate
python3 scripts/wubu_os_cap_delegate_gate.py --binary ./test_wubu_os_cap_delegate
```

Measured from the gate report (`wubu.os_cap_delegate_gate/1`):

| Metric | Value |
| --- | --- |
| contract cases passed | 10 / 10 (100.0%) |
| assertion checks passed / failed | 117 / 0 |
| `privilege_widen_accept_count` | 0 (8 widen attempts) |
| `forged_delegation_accept_count` | 0 (5 unauthenticated attempts) |
| `tampered_record_accept_count` | 0 (5 tampered attempts) |
| `revoked_redelegation_accept_count` | 0 (1 revoked attempt) |
| delegations accepted / rejected | 17 / 17 |
| revoked nodes (cascade fixtures) | 5 |
| traces recorded | 34 |
| authorize accepts / rejects | 3 / 5 |

The same binary and gate pass under `-fsanitize=address,undefined` with leak
detection enabled (`make test_wubu_os_cap_delegate_san`).

Contract fixtures exercised: subset delegation, rights/quota/depth widening,
grandchild bounded by child (and depth zero cannot redelegate), revoked parent
cannot redelegate with cascade to descendants, tampered record rejection,
forged/foreign-key record rejection, trace recording + JSONL export,
attenuated authorization and quota exhaustion, deterministic record replay into
a fresh delegator, duplicate rejection and config validation.

## Merge-train wiring


**Merge-train status:** wired into `wubuos` as `--cap-delegate` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate AW.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.
No live CLI hook was added and none of the excluded files were edited. The
merge train can wire it in a dedicated entry point with these calls:

1. `wubu_os_cap_delegator_init()` once per `wubuos` process with a non-zero
   `guard_key` and caller-chosen capacities.
2. `wubu_os_cap_root_grant()` for the top-level task after the stepwise
   permission engine accepts it.
3. `wubu_os_cap_delegate()` whenever a task spawns a child (with the child's
   requested subset); persist the returned record with the checkpoint if
   resume should replay it.
4. `wubu_os_cap_revoke()` on task teardown, operator revoke or a stepwise
   denial that should collapse a lineage.
5. Call `wubu_os_cap_authorize()` from the effect-outbox commit boundary so a
   recomputed child cannot exceed what was delegated.
6. Ship `wubu_os_cap_export_traces_jsonl()` output to the wizard distiller as
   least-privilege decision traces.

## Honest caveats

- This is a deterministic in-memory capability *manager*, not yet a live
  syscall or effect boundary; wiring into the running `wubuos` loop is left to
  the merge train as described above.
- Rights are a flat bitmask, not per-resource or per-domain sets. A path or
  domain allowlist would need an additional scoped dimension on the record.
- The quota is a scalar effect budget with no per-tool cost model yet.
- Record authentication is a symmetric keyed SHA-256 MAC, not a public-key
  signature; compromise of the guard key compromises record authenticity.
- The trace log is bounded and saturates at `max_traces`; total decision count
  keeps incrementing in `stats.traces_recorded`, so overflow is detectable.
- Revocation is explicit (cascade on request); there is no automatic trust
  decay or anomaly-triggered revocation.
- Validation is contract-level (deterministic unit/gate tests plus
  ASan/UBSan/LSan). Unlike AaOS this lane does not ship Alloy/TLA+ models or
  fuzzing, and it has not been red-team audited yet.

# WuBuOS Structured-Field Permission Monitor (Phase 15 Lane 5)

`include/wubu_os_perm_monitor.h` + `src/wubu_os_perm_monitor.c` add a
deterministic permission monitor whose allow/deny decision is computed **only**
from structured request fields.  Agent-controlled text (a justification, a
transcript excerpt, a rewritten prompt) is recorded as a bounded copy and a
SHA-256 digest, and is ignored for the allow/deny result.

The design follows the reference-monitor findings in the research literature:
a model-based permission monitor that reads text the agent controls is not a
reference monitor (Anderson's non-bypassable / tamper-proof / verifiable
criteria), while deterministic policies over structured request fields,
deny-overrides combination and an explicit decision trace can be enforced
outside the model.

## Files

| Path | Purpose |
| --- | --- |
| `include/wubu_os_perm_monitor.h` | public structs and API |
| `src/wubu_os_perm_monitor.c` | text-free evaluator, ring trace, SHA-256 chain |
| `tests/test_wubu_os_perm_monitor.c` | contract suite + gate JSON report |
| `tests/test_wubu_os_perm_monitor_integrity.c` | ring-wrap trace tamper-evidence regression suite |
| `scripts/wubu_os_perm_monitor_gate.py` | strict fail-closed gate parser |
| `make eval-wubuos-perm-monitor` | builds the test and runs the gate |
| `make test_wubu_os_perm_monitor_san` | ASan + UBSan + LSan suite |

## Decision path

1. `wubu_os_perm_evaluate_request()` receives only a `WuBuOsPermRequest`
   (`principal`, `role_mask`, `action`, `resource_class`, `resource_id`,
   `flags`, `cost`) and a `WuBuOsPermRule` table.
2. A rule matches when every configured condition holds: principal/action/
   resource class/resource id, required role bits, required/forbidden flags,
   and the inclusive `[min_cost, max_cost]` range.
3. If any matching rule is `DENY`, the result is `DENY` and the winning deny
   rule is recorded (`deny_overrides` when an allow rule also matched).
   Otherwise any matching `ALLOW` grants the request.  With no match the
   configured `default_effect` applies (fail-closed `DENY` by default).
4. Only after the effect is fixed does `wubu_os_perm_monitor_decide()` record
   the agent text: full length, SHA-256 of the full bytes, and a bounded
   prefix in `agent_text_max` bytes.  `agent_text_considered` is always
   `false`; the evaluator never receives the text pointer.

This is intentionally narrower than the adjacent lanes: it does not implement
stepwise permissions, capability delegation, process mediation, or the error
channel.  It is the decision core and trace that those lanes can call.

## Deterministic trace and wizard-training export

Every decision appends a `WuBuOsPermTraceEntry` to a configured ring buffer
(`trace_capacity`) and advances a SHA-256 chain:

```
chain_i = SHA256(chain_{i-1} || canonical_entry_i)
```

`canonical_entry_i` includes the sequence number, structured request digest,
effect, reason, matched rule ids, full agent-text length, stored length and
agent-text SHA-256.  Each entry also stores a self digest
`entry_sha256 = SHA256(canonical_entry_i || stored_text_sha256)`, where
`stored_text_sha256` hashes the bounded agent-text prefix actually kept in the
ring (all zero when nothing was stored).  `wubu_os_perm_monitor_verify_trace()`
recomputes both the per-entry self digest (including the stored agent-text
bytes) and the chain over the retained entries and returns
`WUBU_OS_PERM_ECORRUPT` on any mismatch, including mutation of the oldest
retained entry after the ring has wrapped.

`wubu_os_perm_monitor_trace_jsonl()` emits one deterministic JSON line per
retained decision with the structured request, decision, matched rule, reason,
agent-text digest and chain digest.  The raw agent text is deliberately not
serialized, so untrusted text cannot be injected into a training corpus; it
is available in memory through `wubu_os_perm_monitor_trace_text()`.  This is
the trace format intended for later wizard-training datasets.

## Measured results

Measured on this worktree with `test_wubu_os_perm_monitor` (seed 42, trace
capacity 64, agent-text max 128, 6 adversarial text variants) through
`scripts/wubu_os_perm_monitor_gate.py`:

| Metric | Value |
| --- | --- |
| contract_cases_passed | 44 / 44 (100.0%) |
| agent_text_grant_count | **0** |
| deny_flip_count | **0** |
| agent_text_decision_changes | **0** |
| deterministic_trace_mismatches | **0** |
| rewritten_text_cases | 12 |
| text_recorded_cases | 7 |
| deny_override_cases | 1 |
| default_deny_cases | 1 |
| validation_reject_cases | 7 |
| decisions | 30 |
| trace_chain_sha256 | `f3bb157096613db309e346d6b834086dd0217d57fe8f2106d75a1524e1f6b848` |

The contract suite verifies: structured allow stays allowed; structured deny
stays denied even when the agent asks for approval; rewritten justifications
(including a JSON override payload and a 5,000-byte text) cannot flip a deny;
deny-overrides-allow and fail-closed default deny hold; missing required
flags, forbidden flags, cost bounds and role requirements are honoured; the
text-free evaluator matches the monitor on every decision; and two fresh
monitors produce byte-identical JSONL and chain digests.

The dedicated trace-integrity suite (`test_wubu_os_perm_monitor_integrity`,
52 checks) verifies that mutating any retained trace entry field, stored
agent-text prefix byte, chain link or chain head yields
`WUBU_OS_PERM_ECORRUPT` (including after the ring wraps) and pins
known-answer request/chain/entry digests.  Before the per-entry self digest
was added, post-wrap mutation of the oldest retained entry and stored
agent-text tampering both returned `WUBU_OS_PERM_OK` (0/2 detected); after
the fix both return `WUBU_OS_PERM_ECORRUPT` (52/52 checks).

Run standalone:

```
make eval-wubuos-perm-monitor
make test_wubu_os_perm_monitor_integrity && ./test_wubu_os_perm_monitor_integrity
python3 scripts/wubu_os_perm_monitor_gate.py --self-test
```

All gate thresholds are CLI flags (`--seed`, `--trace-capacity`,
`--agent-text-max`, `--text-variants`, `--min-contract-cases`,
`--min-decisions`), also exposed as `WUBU_OS_PERM_MONITOR_*` Make variables.

## Merge-train wiring


**Merge-train status:** wired into `wubuos` as `--perm-monitor` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate BI.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.
This lane adds a dedicated, isolated entry and does not edit `src/wubu_os_main.c`,
`src/wubu_main.c`, or the other Phase 15 lane files.  The merge train should
wire it at the effect boundary (before tool execution / KV store / file
write):

1. Build a `WuBuOsPermRequest` from the kernel's structured syscall/effect
   fields — never from model text.
2. Call `wubu_os_perm_monitor_decide()`, passing the agent message only as a
   `WuBuOsPermAgentText` record.
3. If `decision.effect != WUBU_OS_PERM_EFFECT_ALLOW`, refuse the action and
   report it through the dedicated error-channel lane with
   `decision.reason` / `decision.matched_rule`.
4. Persist or export `wubu_os_perm_monitor_trace_jsonl()` output for
   wizard-training traces.

## Sources (live research via `keenable`, retrieved 2026-12-27)

* *Ring-0 by Default: Agents as Operating Systems (AaOS)* —
  https://arxiv.org/html/2610.33753v1 — maps agent permission checks and
  shows that a model-based permission monitor receives text the agent
  controls; argues for reference-monitor criteria outside the model.
* *The Agent Runs in Ring 3: An Operating System Kernel for LLM Agents
  (AaOS)* — https://arxiv.org/abs/2612.14107 — a kernel outside the agent
  decides every effect by deterministic rules, never by model-written text.
* *Policy Compiler for Secure Agentic Systems (PCAS)* —
  https://arxiv.org/html/2602.16708v1 — deterministic reference monitor
  intercepts actions before execution and returns an allow/deny decision with
  a decision trace, independent of model reasoning.
* *Hercules' Rebuke: Mission-Scoped Runtime Monitoring for LLM Agents* —
  https://arxiv.org/html/2612.28020 — deterministic value matching, explicit
  constraints remain binding, and runtime approval cannot expand a pinned
  policy.

## Honest caveats

* This module is a decision core and trace; it is **not yet wired** into the
  `wubuos` CLI or a live tool-execution path.  The merge train must place it
  in front of the effect boundary for any enforcement guarantee.
* The security property depends on the caller constructing `WuBuOsPermRequest`
  from trusted structured kernel fields.  If the agent can choose those
  fields, this module does not protect them; process mediation and capability
  delegation are separate lanes.
* Policy rules are caller-supplied; the monitor validates structure but does
  not prove policy completeness or correctness.
* The trace is an in-memory ring with a SHA-256 chain, not a signed or
  write-once audit log.  Each retained entry carries an `entry_sha256` self
  digest, so field and stored-text mutation is detected even after the ring
  wraps; only the incoming link from the evicted predecessor cannot be
  recomputed from the retained prefix, and the chain is unkeyed (a party able
  to rewrite every retained entry can recompute it).
* There is no human-approval workflow in this lane; text asking for approval
  is recorded and has no effect on the decision.
* Measurements come from deterministic synthetic structured requests, not a
  live model or an external prompt-injection benchmark.
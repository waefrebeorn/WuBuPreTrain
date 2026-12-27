# WuBuOS Per-Task Token Quota & Billed-Compute Accounting

`include/wubu_os_token_quota.h` + `src/wubu_os_token_quota.c` add a per-task
token ledger to WuBuOS.  A task carries a caller-supplied token budget; a
charge is priced, checked against the remaining budget, and either accepted or
refused **before** the request runs.  A refused charge never partially debits
the task, and exhaustion is sticky until the caller explicitly resets it.

This module is deliberately separate from the scalar effect quota in
capability delegation (`src/wubu_os_cap_delegate.c`, commit `a7bcbb1`): it does
not read, wrap, edit or reimplement that module, and it does not merge that
commit.

## Why this exists

The AaOS line of work identifies token budgets as a missing operating-system
mechanism: tokens consume compute and are billed, so exhausting them is a
financial loss that no ordinary OS limit covers.  A token ledger must therefore
enforce at admission (before spend) rather than only detect exhaustion after
the fact.

## Design

| Layer | Contract |
| --- | --- |
| Config | `WuBuOSTokenQuotaConfig` carries `max_tasks`, `max_trace_entries`, and `tokens_per_compute_unit`.  No budget or rate is compiled in. |
| Task creation | `wubu_os_token_quota_add_task(quota, task_id, budget_tokens)` records a unique task with a caller-supplied budget. |
| Preflight | `wubu_os_token_quota_preflight` prices a charge and reports `accepted`/denied without mutating task, counters or trace. |
| Charge | `wubu_os_token_quota_charge` prices and atomically accepts (debits) or refuses (no debit).  A charge costs `prompt_tokens + completion_tokens + compute_units * tokens_per_compute_unit`, computed with overflow checks. |
| Exhaustion | `remaining_tokens == 0` sets `exhausted`; all later charges (even zero-cost) are denied with `DENIED_EXHAUSTED` until `wubu_os_token_quota_reset`. |
| Reset | `wubu_os_token_quota_reset(quota, task_id, budget_tokens, out)` clears usage and exhaustion and installs the caller-supplied budget. |
| Trace | Every create/charge/reset decision appends a hash-chained `WuBuOSTokenTraceEntry`; `wubu_os_token_quota_export_trace` emits deterministic JSON-lines with SHA-256 task ids only. |

Verdicts (append-only):

| Verdict | Meaning |
| --- | --- |
| `accepted` | Whole cost fit in the remaining budget and was debited. |
| `denied_over_budget` | Cost exceeded remaining budget, or cost arithmetic overflowed; nothing debited. |
| `denied_exhausted` | Task was already exhausted; nothing debited. |
| `reset` | Caller reset cleared usage/exhaustion and installed a new budget. |
| `task_created` | New task entry was created. |

Overflow in `prompt_tokens + completion_tokens`,
`compute_units * tokens_per_compute_unit`, or the final sum is treated as an
over-budget denial — it never wraps into a small accepted cost.

### Decision trace for wizard training

The trace is a SHA-256 hash chain.  Each stored entry has the prior digest, the
task-id digest, the verdict, token/compute/cost values, and remaining budget
before/after.  `trace_digest` always covers the full decision sequence even
after the stored-entry buffer is full (the stored prefix is then marked
`trace_truncated`).  Identical configurations and operation sequences produce
byte-identical traces and digests, and the JSON-lines export excludes raw task
ids.

### Suggested merge-train wiring

**Merge-train status:** wired into `wubuos` as `--token-quota` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate BL.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.

This lane does not touch `src/wubu_os_main.c` or running lanes' files.  To wire
the ledger into the WuBuOS dispatch path, the merge train should:

1. Initialize a `WuBuOSTokenQuota` from the configured task capacity, trace
   capacity and compute rate.
2. Add a task (`wubu_os_token_quota_add_task`) before accepting its requests.
3. Call `wubu_os_token_quota_preflight` before dispatch; when accepted, call
   `wubu_os_token_quota_charge` before running the request and only execute
   when `decision.accepted` is true.
4. Reset the task budget (`wubu_os_token_quota_reset`) on an explicit caller
   reset, and export the trace into the wizard-training dataset.

## Measured results

Measured in the lane worktree with:
`make -j4 all && make -j4 fast`,
`make -j4 test_wubu_os_token_quota`,
`./test_wubu_os_token_quota --gate`,
`make -j4 test_wubu_os_token_quota_san && ./test_wubu_os_token_quota_san --gate`,
`python3 scripts/wubu_os_token_quota_gate.py --binary ./test_wubu_os_token_quota`,
and `./scripts/check_all_headers.sh --json`.

| Metric | Bar | Measured |
| --- | --- | --- |
| `contract_cases_passed` | 100% | **100.00%** (95/95) |
| `over_budget_accept_count` | 0 | **0** |
| `limit_overshoot_count` | 0 | **0** |
| `determinism_diffs` | 0 | **0** |
| `trace_entries` (deterministic replay) | >= 6 | **6** |
| `trace_truncations` | >= 1 | **1** |
| `trace_digest_hex` | deterministic | `98615f08352bd1d2914294855f92c66017487ac0a3b4b073f0d5514f9bbe7ff6` |
| `test_wubu_os_token_quota_san --gate` | 0 leaks / 0 UB | pass (`95/95`, exit 0) |
| `check_all_headers.sh --json` | `ok=true` | `headers_ok=50/50`, `ok=true` |
| `make -j4 all && make -j4 fast` | 0 warnings under `-Werror` | pass |

The gate self-test (`scripts/wubu_os_token_quota_gate.py --self-test`) also
verifies that planted over-budget accepts, limit overshoots, nondeterminism,
incomplete contract passes and failed fixtures are rejected.

## Honest caveats

- **Admission-first, not refund-capable.** If a model call has already run, a
  denied charge cannot undo the spend.  Callers must preflight and charge
  before dispatch, using an upper bound for the request when exact usage is not
  known in advance.  There is no refund/reconcile API in this lane.
- **Caller-reported usage.** The ledger accounts what the caller supplies; it
  does not query a model provider's billing system.
- **Single-threaded.** The ledger has no mutex; callers must serialize
  concurrent charges to the same quota instance.
- **Linear compute pricing.** Billed compute is a caller-supplied integer
  `tokens_per_compute_unit` rate applied to raw compute units; it is not a
  floating-point or per-model tariff.
- **Sticky exhaustion.** Once `remaining_tokens` reaches zero, even a zero-cost
  charge is denied until an explicit reset.  This is intentional.
- **Not yet in the live CLI.** No `wubuos` entry point was added here because
  this lane is disjoint from `src/wubu_os_main.c`; wiring instructions are
  above.

## Research grounding

- *Ring-0 by Default: Agents as Operating Systems (AaOS)*,
  https://arxiv.org/html/2610.33753v1 — maps 116 OS mechanisms to agents and
  finds resource accounting / quotas (including tokens) missing; notes that
  tokens use compute and are billed, so exhaustion is a financial loss no OS
  limit covers, and that a token budget should stop a task before it drains the
  account.
- *The Agent Runs in Ring 3: An Operating System Kernel for LLM Agents (AaOS)*,
  https://arxiv.org/html/2612.14107 — defines per-task quota vectors with
  attenuation, and states that exhausted token quotas fail loudly (a task over
  its token budget is suspended for effects).
- *Cost and Token Budgets — Agent Governance Toolkit*,
  https://microsoft.github.io/agent-governance-toolkit/tutorials/24-cost-and-token-budgets
  — describes per-session token tracking against hard limits with the principle
  that the kernel owns the budget, not the agent.
- *ResourceLedger — per-agent quota and accounting (RFC 0006)*,
  https://github.com/SAIL-Research-Lab/cheetahclaws/blob/c12a1356791992c5938389cb0cea9ae866b2cb1f/docs/RFC/0006-resource-ledger.md
  — tracks multi-dimensional per-agent budgets atomically and checks before
  dispatch; informs the entry shape and warning/exhaustion terminology.
- *Agent Contracts: A Formal Framework for Resource-Bounded Autonomous AI
  Systems*, https://arxiv.org/html/2601.08815v2 — frames strict token budgets
  and notes "token elasticity" (prompt-only limits are insufficient, so
  enforcement belongs in the substrate).

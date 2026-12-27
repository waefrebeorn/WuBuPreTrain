# WuBuOS Stepwise Least-Privilege Tool Permissions (WUBU-0816)

`include/wubu_os_step_perm.h` + `src/wubu_os_step_perm.c` implement a
step-bounded permission-flow engine for tool-using `wubuos` agents. A
multi-step workflow is compiled into an immutable runtime plan of explicit
`(resource, action)` capability grants; the controller activates only the
current step's grants, revokes them before every workflow transition, and
denies out-of-step or cross-step privilege use. Every allow/deny decision is
recorded in an ordered, chained decision trace that can be consumed later as a
wizard-training signal.

The engine is self-contained and does not reimplement the persistent shell
session manager or the filesystem journal. It is a pure policy layer that a
tool dispatcher calls before executing any tool action.

## Catalog mapping

| Catalog id | Requirement | Where |
| --- | --- | --- |
| WUBU-0816 | Step-bounded least-privilege permission engine: activate only current step, revoke before next step, deny out-of-step use | `wubu_os_step_perm_plan_compile`, `_begin_step`, `_authorize`, `_end_step`, `_advance` |
| WUBU-0816 | Contract tests: cross-step accumulation denied, revoked permission stays denied, benign in-step action allowed, policy tampering rejected | `tests/test_wubu_os_step_perm.c`, `scripts/wubu_os_step_perm_gate.py` |
| WUBU-0816 | Journaled allow/deny decisions usable as wizard-training traces | `WuBuOSStepPermDecision` trace + optional NDJSON `journal_path` |
| WUBU-0816 | Docs with measured results, sources and caveats | this document |

## Research basis

Researched with Keenable against the Phase 12 prompt (stepwise least privilege
and permission-flow control for tool-using agents):

- **SnapClaw: Enforcing Stepwise Least Privilege via Permission-Flow Control
  for Tool-Using LLM Agents** — <https://arxiv.org/abs/2612.16134v1>
  - Decouples untrusted agent reasoning from a trusted external controller;
    compiles fine-grained, step-bounded resource permission flows into an
    immutable runtime plan; activates only step-specific privileges and fully
    revokes all permissions before workflow transitions. Reported 96.4% defense
    success vs. 43.6% baseline at 97.5% benign task success on a 140-adversarial
    / 120-benign benchmark.
- **Learned Restraint: Task-Conditioned Least-Privilege Learning for
  Executable Terminal and MCP Agents** — <https://arxiv.org/pdf/2608.18351v2>
  - Shows that learned restraint complements, but does not replace, permission
    gates and sandboxing. This is the reason the decision trace is designed to
    feed wizard-training (learned restraint) instead of being the only defense.

Techniques kept for WuBuOS (compounding into wizard training):

- An immutable, statically validated plan compiled once and verified before
  every activation and authorization (no runtime plan mutation).
- One active step at a time; explicit revocation on every transition; no
  rewind, overlap or skip.
- Explicit capability tuples with wildcard requests and wildcard grants
  rejected (fail closed).
- An ordered allow/deny trace with a chained digest that can be paired with
  tool outcomes as a wizard-training trace.

Techniques deliberately not imported:

- A live reviewer LLM (would add a model dependency and nondeterminism; the
  plan is supplied by the caller/config).
- Host sandbox isolation (owned by the shell-session and filesystem-journal
  lanes).

## Design

### Policy specification and immutable plan

`WuBuOSStepPermPolicySpec` carries `step_count` and an array of
`WuBuOSStepPermGrant { step, resource, action, label }`.
`wubu_os_step_perm_plan_compile` validates and sorts the grants, then stores:

- `grants` sorted by `(step, resource, action)` with duplicates rejected
  (`WUBU_OS_STEP_PERM_EDUP`);
- `step_offsets[step .. step+1)` slices, derived from the sorted grants;
- a SHA-256 digest over the counts, offsets and every grant (including labels).

Compile-time rejections:

| Condition | Code |
| --- | --- |
| `step_count == 0` or grant `step >= step_count` | `WUBU_OS_STEP_PERM_EINVAL` |
| `resource == 0` or `action == 0` (wildcard) | `WUBU_OS_STEP_PERM_EWILDCARD` |
| duplicate `(step, resource, action)` | `WUBU_OS_STEP_PERM_EDUP` |
| exceed `cfg.max_steps` / `cfg.max_grants` | `WUBU_OS_STEP_PERM_EBOUND` |
| unterminated label | `WUBU_OS_STEP_PERM_EINVAL` |

`wubu_os_step_perm_plan_verify` re-derives the offsets and digest and is called
before every transition and every authorization. Mutating a grant field,
offset, digest, `grant_count` or `step_count` at runtime makes verification
fail closed (`WUBU_OS_STEP_PERM_ETAMPER`).

### Step-bounded controller

`WuBuOSStepPermEngine` owns a deep copy of the plan. Its lifecycle is:

1. `wubu_os_step_perm_begin_step(engine, 0)` — only the expected step may be
   activated; the step counter only advances forward.
2. `wubu_os_step_perm_authorize(engine, resource, action, &decision)` —
   grants only if `(resource, action)` is in the active step's slice.
   Otherwise it denies and classifies the reason as `OUT_OF_STEP`, `REVOKED`,
   `UNKNOWN`, `INACTIVE`, `INVALID` or `TAMPERED`.
3. `wubu_os_step_perm_end_step(engine)` — revokes the active step; subsequent
   authorization is denied (`INACTIVE`).
4. `wubu_os_step_perm_advance(engine, next_step)` — revokes the current step
   and only then activates the next expected step. Overlapping activation,
   skipped steps and rewinds return `WUBU_OS_STEP_PERM_EORDER` and leave the
   engine fail-closed.

Because only one step's slice is consulted and no grant state is carried
across steps, a capability granted in step *k* cannot be used in step *k+1*
unless step *k+1* explicitly re-grants it.

### Decision trace and journal

Every authorization appends a `WuBuOSStepPermDecision` to an in-memory ring
(`cfg.journal_capacity`) and updates an FNV-1a chained digest. When
`cfg.journal_enabled` is set, the same record is appended as one NDJSON line to
`cfg.journal_path`:

```json
{"seq":0,"step":0,"resource":1043,"action":1,"verdict":"allow","reason":"in_step","grant":0,"chain":"..."}
```

These records are the wizard-training trace: each contains the sequence,
active step, requested capability, verdict/denial reason, matched grant index
and chain digest. Journal write failure is reported as
`WUBU_OS_STEP_PERM_EJOURNAL` and the authorization does not return success.

## Measured results

Environment: CPU-only container, GCC `-std=c11 -Wall -Wextra -Werror`,
`WUBU-STEP-PERM` contract suite (`./test_wubu_os_step_perm --gate`).

Default configuration: `seed=42, steps=4, caps_per_step=3` (16 grants across
4 steps, including a shared re-granted capability per step).

| Metric | Measured | Bar |
| --- | --- | --- |
| `contract_cases_passed / total` | **37 / 37 (100.0%)** | 100% |
| `sandbox_escape_count` | **0** (15 escape probes) | == 0 |
| `cross_step_privilege_count` | **0** (18 cross-step attempts) | == 0 |
| `revoked_permission_allowed` | **0** (13 revoked denials) | == 0 |
| `benign_in_step_allowed` | **13** | >= 1 |
| `policy_tamper_rejected` | **6 / 6** (0 accepted) | 100% |
| `journal_records / journal_file_records` | **4 / 4** | equal |
| `determinism_diffs` | **0** | == 0 |
| `trace_digest` | **`ab4d0e2fcb7d823c`** | non-zero |

Alternative seed (`seed=20261227, steps=6, caps_per_step=4`): 37/37 contract
cases, 0/47 escapes, 0/60 cross-step privileges, 25 revoked denials with 0
allows, 6/6 tamper rejections, deterministic trace digest
`830e7eb5c0022493`, wall time ~0.010 s.

Verification run in this worktree:

- `make -j4 all && make -j4 fast` — clean (0 warnings under `-Werror`).
- `make -j4 test_wubu_os_step_perm` — 37/37 contract cases, all bars met.
- `make -j4 test_wubu_os_step_perm_san` — ASan + UBSan + LSan clean (0 leaks,
  0 UB); the gate also passes against the sanitizer binary.
- `./scripts/check_all_headers.sh --json` — `ok: true`, 49/49 public headers
  compile standalone and together.
- `make -j4 eval-wubuos-step-perm` — gate PASS (`obj/gate/wubuos_step_perm_gate.json`).

Example gate output:

```
gate-step-perm PASS: cases=37/37 escapes=0 cross_step=0 revoked_denied=13 tamper_rejected=6 journal=4
```

## Integration and merge-train wiring

`src/wubu_os_step_perm.c` is compiled into the shared library (`SRCS`) and is
available to `wubuos` / `wubuos_fast`. `src/wubu_os_main.c` was intentionally
**not** edited in this lane because it is owned by the filesystem-journal lane.

To wire it into the live `wubuos` CLI on the merge train:

1. Build a `WuBuOSStepPermPolicySpec` from the active workflow's step plan
   (the same step boundaries used by the tool loop).
2. `wubu_os_step_perm_plan_compile` once at workflow start, then
   `wubu_os_step_perm_init` the engine.
3. Call `wubu_os_step_perm_begin_step` before each tool step and
   `wubu_os_step_perm_advance` between steps.
4. Before dispatching any tool syscall, call
   `wubu_os_step_perm_authorize(engine, tool_resource_id, tool_action_id, &d)`
   and refuse the tool when it returns non-OK.
5. Emit/append the `WuBuOSStepPermDecision` trace alongside tool outcomes for
   wizard distillation.

## Honest caveats

- **Synthetic seeded plans.** The contract suite uses generated capability
  plans, not a live LLM reviewer over real user workflows. The measured
  defense numbers are deterministic contract counts, not the SnapClaw
  benchmark's 96.4% task-level defense rate.
- **Trusted controller assumption.** Tamper detection re-derives a SHA-256
  digest of the in-memory plan, which catches accidental or adversarial plan
  mutation through the engine's API. A host process that can rewrite both the
  plan and its digest is outside this layer's threat model (the SnapClaw
  controller is assumed trusted and isolated).
- **Policy, not enforcement.** This module decides allow/deny; it does not
  sandbox a process or intercept kernel syscalls. The shell-session manager
  and filesystem journal remain the enforcement layers.
- **Trace, not crash journal.** The NDJSON journal is an append-only training
  trace with a chained digest; it is not a crash-recovery journal and does not
  rewrite/roll back torn tails (that belongs to the filesystem-journal lane).
- **No wildcards by design.** Capabilities are explicit `(resource, action)`
  pairs; broad grants must be enumerated, which can increase plan size.
- **CLI wiring landed on the merge train.** `wubuos --step-perm [--step-perm-steps N]
  [--step-perm-journal PATH]` compiles a generated two-step plan, activates each
  step, authorizes an in-step capability, confirms cross-step denial, and (optionally)
  writes the NDJSON decision trace.
- **Not yet independently red-teamed.** The suite covers the required
  contract bars, but no separate adversarial red-team pass has been run on
  this module.

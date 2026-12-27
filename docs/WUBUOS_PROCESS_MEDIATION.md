# WuBuOS Process-Level Effect Mediation

`include/wubu_os_mediate.h` / `src/wubu_os_mediate.c` add the next compounding
`wubuos` subsystem: **one kernel-controlled mediation boundary for typed tools,
shell commands, and child processes**. The design follows the process-level
mediation boundary of AaOS (arXiv:2612.14107) and builds on the repository's
existing `wubuos` kernel substrate without touching or re-implementing the
restricted file view, fd table, versioned memory, or note provenance lanes.

## What the boundary does

Every effect — whichever typed tool, shell one-liner, or child process produced
it — must cross the single `wubu_os_mediate_effect()` entry point. That entry
decides from typed arguments and kernel-held boundary state only (channel,
capability mask, actor id, boundary token, delegation depth, escape state),
never from model-written prose. The payload is digested into the decision log
for traceability, not parsed for policy.

| Channel | Required capability | Meaning |
| --- | --- | --- |
| `WUBU_OS_MEDIATE_CHANNEL_TOOL` | `CAP_TOOL` | Typed tool invocation |
| `WUBU_OS_MEDIATE_CHANNEL_SHELL` | `CAP_SHELL` | Shell command effect |
| `WUBU_OS_MEDIATE_CHANNEL_CHILD` | `CAP_CHILD` | Child-process lifecycle |

Fail-closed rules (each produces a recorded denial, never an allow):

- **Unmediated effect** — caller has no enrolled actor id, or the actor id is
  unknown. `stats.unmediated_effects` increments and
  `unmediated_effect_accept_count` stays `0`.
- **Token mismatch** — the presented boundary token does not match the
  kernel-held row. For a root actor this is `TOKEN_MISMATCH`; for a child it
  marks the child `escaped` and is recorded as `CHILD_ESCAPE`.
- **Escaped child** — any child that attempted a token mismatch, or that was
  reported through `wubu_os_mediate_report_escape()`, is permanently denied.
  `stats.child_escape_accept_count` stays `0`.
- **Capability denial** — the channel's required bit is not held by the actor.
- **Amplified delegation** — a child may only request a subset of its parent's
  capability mask (`caps & ~parent_caps == 0`), and the chain depth is bounded
  by `cfg.max_child_depth`.
- **Invalid effect** — empty/oversized payload, unknown channel, or exhausted
  boundary quota.

## Deterministic decision log (wizard-training traces)

Every allow and deny appends a `WuBuOSMediateLogEntry` to a bounded ring
(`cfg.max_effects`) with:

- 0-based `seq`
- `actor_id` (kernel-assigned process id)
- `effect_id` (caller trace id — the wizard-training correlation key)
- `channel`, `reason`, `allowed`
- deterministic FNV-1a `payload_digest`
- FNV-1a `chain_hash` folding the previous head and this record

Entries are read back with `wubu_os_mediate_log_entry()`. Because the token,
capability masks, and the log are deterministic functions of
`WuBuOSMediateCfg.seed` and the effect sequence, replaying the same sequence on
a fresh boundary produces a bit-identical log (`deterministic_log_diffs == 0`).
A different seed derives different actor tokens (`seed_sensitivity`).

## Configuration (no compiled-in manifold constants)

All limits and policy masks live in `WuBuOSMediateCfg`:

- `max_effects` — decision-log ring capacity
- `max_actors` — enrolled processes (root + children)
- `max_child_depth` — deepest permitted delegation chain
- `max_effect_bytes` — maximum accepted payload length
- `root_caps` — capability mask of the root task
- `seed` — deterministic boundary-token seed

`wubu_os_mediate_validate_config()` rejects zero/invalid limits and capability
bits outside `WUBU_OS_MEDIATE_CAP_ALL`.

## Measured results

Commands run from this worktree on the feature branch:

```
make -j4 test_wubu_os_mediate
./test_wubu_os_mediate
./scripts/wubu_os_mediate_gate.py --binary ./test_wubu_os_mediate
```

| Metric | Measured | Bar |
| --- | --- | --- |
| `contract_cases_passed` | `22 / 22` (`100.00%`) | `100%` |
| `unmediated_effect_accept_count` | `0` | `== 0` |
| `child_escape_accept_count` | `0` | `== 0` |
| `deterministic_log_diffs` | `0` | `== 0` |
| `decision_log_digest` (seed 42) | `3998004076859991828` | stable |
| affected contract assertions | `68 passed, 0 failed` | `0` failures |
| `test_wubu_os_mediate` wall time (3 contract runs) | `14.34 ms` | — |
| `wubu_os_mediate_gate.py` wall time | `140.75 ms` | — |

Fixtures reported `true` by the gate: `mediated_tool_allowed`,
`unmediated_shell_denied`, `escaped_child_denied`,
`deterministic_decision_log`, `capability_attenuation`,
`depth_limit_enforced`, `config_validation`, `seed_sensitivity`.

## Gate wiring

```
make eval-wubuos-mediate
```

runs `scripts/wubu_os_mediate_gate.py` (with a `--self-test` mode that plants
14 distinct failures and verifies each is rejected). The C binary is
`test_wubu_os_mediate`, added to `TEST_SUITES` in the `Makefile` so the normal
`test` and `san` suites pick it up.

## Merge-train wiring


**Merge-train status:** wired into `wubuos` as `--mediate` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate BD.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.
This lane deliberately does not edit `src/wubu_os_main.c`, `src/wubu_main.c`,
or the running lanes' files. When the merge train is ready, wire the boundary
into the `wubuos` task path as follows:

1. Construct a `WuBuOSMediateCfg` from the CLI flags (limits, root caps, seed).
2. Call `wubu_os_mediate_init()` once per `wubuos` task and
   `wubu_os_mediate_enroll_root()` for the task's root process.
3. Route typed-tool effects, shell requests, and child spawns through
   `wubu_os_mediate_effect()` / `wubu_os_mediate_spawn_child()`; treat
   `WUBU_OS_MEDIATE_EDENY` as a hard failure of the effect.
4. Emit `WuBuOSMediateLogEntry` records (or their `effect_id` + `payload_digest`
   pair) into the existing wizard-training trace format.

No CLI binary is added by this lane; the dedicated test binary and gate script
are the live entry points.

## Prior art / sources

- AaOS — *The Agent Runs in Ring 3: An Operating System Kernel for LLM Agents*,
  Aichun Huang et al., arXiv:2612.14107 (2026).
  <https://arxiv.org/abs/2612.14107> — process-level mediation confines typed
  tools, shells, and child processes to one kernel-controlled boundary; effects
  are checked on typed arguments and kernel-held state; capabilities only shrink
  under delegation.
- Sandlock — *Decide on a Copy, Act on Behalf: What a Process Sandbox Can and
  Cannot Guarantee for Self-Evolving Agents*, arXiv:2612.20339.
  <https://arxiv.org/html/2612.20339> — user-notification policy must decide on
  a supervisor-owned copy and act on the worker's behalf.
- `seccomp_unotify(2)` / `SECCOMP_RET_USER_NOTIF` (Linux).
  <https://manpages.ubuntu.com/manpages/noble/man2/seccomp_unotify.2.html>,
  <https://kernel.org/doc/html/v6.3/userspace-api/seccomp_filter.html> —
  user-space notification is explicitly not a security-policy mechanism on its
  own.
- Capability-Bound Delegation Chains with Scoped Context Disclosure (IETF
  draft), <https://ietf.org/archive/id/draft-atakora-wimse-sadp-delegation-00.html>
  — attenuation and depth-decrement rules for delegated authority.

## Honest caveats

- **In-process model, not a kernel sandbox.** This module is a deterministic
  reference-monitor *model* inside the `wubuos` process. It does not install
  seccomp filters, namespaces, Landlock, or cgroups, and it cannot stop real
  syscalls issued by a hostile OS process. It is the policy and audit core that
  a future kernel/sandbox layer would charge, not the sandbox itself.
- **Tokens are deterministic, not cryptographic.** Boundary tokens derive from
  `WuBuOSMediateCfg.seed` so that tests replay bit-exactly; they are not
  secrets and must not be reused as production capability tokens. The actor
  table is kernel-held inside the process, so a caller cannot widen its caps by
  editing its local `WuBuOSMediateActor` copy (validation always uses the
  table), but a process that compromises the library's memory can still tamper
  with state.
- **Decision log is a bounded ring with an FNV-1a chain.** It is deterministic
  and tamper-evident against accidental edits, not a cryptographic
  append-only WAL. Retention is `cfg.max_effects` records; older entries are
  overwritten with sequence numbers still monotonic.
- **Single-threaded.** No locking; the boundary is intended to be driven by one
  deterministic scheduler thread.
- **Policy is structural.** Payload text is hashed, not interpreted; a tool or
  shell that has the right capability is allowed regardless of what its
  payload says. This is intentional (no model-written prose drives decisions)
  and means command-level filtering is out of scope for this layer.
- **No live CLI hook yet.** `wubuos` is not modified by this lane; wiring is
  documented above for the merge train.

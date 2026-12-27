# WuBuOS Signed Skill & Extension Admission

**Module:** `include/wubu_os_skill_admit.h`, `src/wubu_os_skill_admit.c`
**Contract tests:** `tests/test_wubu_os_skill_admit.c`
**Gate:** `scripts/wubu_os_skill_admit_gate.py` (`make eval-wubuos-skill-admit`)

## Problem (from the literature)

The AaOS analysis ("Ring-0 by Default: Agents as Operating Systems",
[arXiv:2610.33753v1](https://arxiv.org/html/2610.33753v1)) maps OS mechanisms
onto deployed LLM agents and records that *"skills install without
signatures"*: a downloaded skill reaches the model as untrusted content while
the runtime has no admission check over the artifact. The paper's framing is
an OS one — *"signing against supply-chain tampering"* — and the defense has
to live in the reference monitor (the runtime that loads the package), not in
prompt text.

Two complementary sources describe the same admission primitive:

- NVIDIA's [A Trust Pipeline for Agent Skills and Plugins](https://docs.nvidia.com/skills/agent-skill-trust-pipeline)
  records a detached signature over the skill folder (and over a plugin
  bundle) as the evidence that answers *"Is this the artifact that was
  reviewed?"*.
- *Skills as Verifiable Artifacts* ([arXiv:2605.00424v1](https://arxiv.org/pdf/2605.00424v1))
  formalizes the skill as `(manifest, content, signature)` and states the
  default plainly: a skill is untrusted until verified, and the runtime that
  loads it must enforce that default. It also warns that a signature endorses
  an artifact at a point in time; it does *not* prove behavior conformance.

This lane implements the admission check itself:

1. **Signed admission.** A skill/extension package is admitted only when its
   bytes match a detached signature from a signer in the caller-supplied
   trust root.
2. **Fail closed.** Unsigned, tampered, unknown-signer, revoked-signer and
   malformed-signature packages are denied.
3. **Deterministic decision trace.** Every admission decision is appended to a
   bounded ring with a stable hash of the package, signer and optional
   package id. The trace is the wizard-training artifact for later admission
   policy learning.

It deliberately does **not** re-implement fetched-content lifecycle, note
provenance, the permission monitor, or process mediation.

## Design

- **Trust root is caller-supplied and copied at init.**
  `WuBuOSSkillSigner` entries carry `{id, key, revoked}`. The module copies
  the array during `wubu_os_skill_admit_init`; it never reads ambient keys or
  environment variables. An empty trust root is valid and fails closed
  (every package is `DENY_UNKNOWN`).
- **Signature primitive.** `wubu_os_skill_admit_sign` / the verifier use
  HMAC-SHA-256 over the package bytes with a domain separator
  (`wubuos-skill-admission-signature`) and a per-signer 32-byte secret. This
  is a symmetric authenticated MAC, not a public-key signature — see
  *Honest caveats*.
- **Decision order.** Unsigned → malformed length → unknown or revoked signer
  → signature comparison. Verification uses a constant-time comparison.
- **Deterministic trace.** Every check appends one `DECISION` entry
  `{seq, kind, allow, reason, signer_index, package_hash, signer_hash, op_id}`
  to a bounded ring with a monotonically increasing sequence number. The ring
  digest is FNV-1a over live entries in ring order, so two identical decision
  sequences produce identical digests. `trace_enabled=false` disables
  recording; `max_trace_entries` and the trust root all come from config.

### API summary

| Function | Role |
| --- | --- |
| `wubu_os_skill_admit_default_config` | Fill config with zero-initialized defaults (trace capacity `512`) |
| `wubu_os_skill_admit_init` / `destroy` | Copy the trust root, allocate the bounded trace ring |
| `wubu_os_skill_admit_sign` | Produce a detached signature over package bytes |
| `wubu_os_skill_admit_check` | Decide allow/deny and append one trace entry |
| `wubu_os_skill_admit_trace_count` / `trace_at` | Enumerate decisions in ring order |
| `wubu_os_skill_admit_trace_digest` | Deterministic digest over the live ring |
| `wubu_os_skill_admit_stats` | Aggregate counters (admitted / rejected by reason) |

### Decision reasons

| Reason | Meaning |
| --- | --- |
| `WUBU_OS_SKILL_ADMIT_ALLOW` | Signature matched a trusted, non-revoked signer |
| `WUBU_OS_SKILL_ADMIT_DENY_UNSIGNED` | No signature supplied (`NULL` or length 0) |
| `WUBU_OS_SKILL_ADMIT_DENY_MALFORMED` | Signature length is not the algorithm's size |
| `WUBU_OS_SKILL_ADMIT_DENY_UNKNOWN` | Signer id absent from the trust root or revoked |
| `WUBU_OS_SKILL_ADMIT_DENY_TAMPERED` | Signature did not match the package bytes |

## Measured results

Built with `-Werror` and run on this branch:

```
test_wubu_os_skill_admit: 69/69 contract cases passed
(unsigned_accept=0, tampered_accept=0, unknown_accept=0)
```

Gate output:

```
skill-admit gate PASS: cases=69/69 (100.00%) unsigned_accept=0
tampered_accept=0 unknown_accept=0 trace_diffs=0
```

Numeric bars (all met):

| Metric | Bar | Measured |
| --- | --- | --- |
| `unsigned_skill_accept_count` | `== 0` | `0` |
| `tampered_skill_accept_count` | `== 0` | `0` |
| `unknown_signer_accept_count` | `== 0` | `0` |
| `contract_cases_passed_pct` | `== 100%` | `100.00%` (69/69) |
| `deterministic_trace_diffs` | `== 0` | `0` |
| `admitted_count` | `>= 1` | `1` |
| `unsigned_rejected_count` | `>= 1` | `1` |
| `tampered_rejected_count` | `>= 2` | `2` |
| `unknown_signer_rejected_count` | `>= 1` | `1` |

The contract suite verifies: a correctly signed skill is admitted; an unsigned
skill is rejected; a tampered content byte and a tampered signature are both
rejected; an unknown signer, a revoked signer, and a wrong key under a trusted
signer id are rejected; a malformed signature length is rejected; an empty
trust root fails closed; an empty package round-trips; signatures are
deterministic and key-dependent; the decision trace is bounded, replayable
and deterministic across identical runs.

## Wiring

**Merge-train status:** wired into `wubuos` as `--skill-admit` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate BJ.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.

The lane adds no CLI flag and does not touch `src/wubu_os_main.c`,
`src/wubu_main.c`, or running lanes. `wubuos` links
`src/wubu_os_skill_admit.c` through the shared `SRCS` list. The merge train
can wire a load path by:

1. Parsing the skill/extension manifest to obtain `signer_id` and the
   detached signature.
2. Calling `wubu_os_skill_admit_check(&adm, &pkg, &decision)` **before**
   loading the package, and proceeding only if `decision.allow` is true.
3. Recording the returned `decision` (and any trace snapshot) alongside the
   load for wizard-training replay.

The trust root itself must be supplied by the host (e.g. via config or a
protected trust-store file); the module does not choose keys.

## Honest caveats

- **Symmetric MAC, not public-key signatures.** The primitive is
  HMAC-SHA-256 with a per-signer secret. Anyone who can sign with a signer
  must hold that signer's key, so key distribution and storage are the
  caller's problem. It rejects tampered content and unknown signers, but it
  is not a substitute for an asymmetric signature (e.g. Ed25519) when the
  verifier must not be able to forge signatures.
- **A signature endorses bytes, not behavior.** Per *Skills as Verifiable
  Artifacts*, a signed artifact can still be malicious; admission says the
  package is the one a trusted signer endorsed, not that its behavior is
  safe. Verification levels, HITL gates and sandboxing remain separate.
- **No manifest parsing / canonicalization here.** The caller must pass the
  exact bytes that the signer signed (e.g. canonical manifest plus content).
  This module does not parse SKILL.md or normalize JSON, and it does not
  implement replay/version monotonicity.
- **Non-cryptographic trace hashes.** `package_hash`, `signer_hash`, `op_id`
  and the trace digest are FNV-1a determinism/integrity helpers for training
  traces, not cryptographic commitments.
- **Contract numbers come from deterministic unit fixtures**, not from a
  deployed multi-model agent harness or a live skill registry.

## Sources

- *Ring-0 by Default: Agents as Operating Systems (AaOS)* —
  <https://arxiv.org/html/2610.33753v1>
- *A Trust Pipeline for Agent Skills and Plugins* (NVIDIA) —
  <https://docs.nvidia.com/skills/agent-skill-trust-pipeline>
- *Skills as Verifiable Artifacts: A Trust Schema and a Biconditional
  Correctness Criterion for Human-in-the-Loop Agent Runtimes* —
  <https://arxiv.org/pdf/2605.00424v1>
- *enclawed: A Configurable, Sector-Neutral Hardening Framework for
  Single-User AI Assistant Gateways* —
  <https://arxiv.org/pdf/2604.16838.pdf>
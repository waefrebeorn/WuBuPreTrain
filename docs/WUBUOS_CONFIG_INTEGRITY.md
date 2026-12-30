# WuBuOS Session-Start Configuration and Memory Integrity

`include/wubu_os_config_integrity.h` + `src/wubu_os_config_integrity.c` add a
session-start integrity check for the two persistent artifacts a `wubuos`
agent reloads at every session: its configuration (operating rules, tool/model
allowlists, endpoints) and its memory (notes that outlive the session).  A
`wubuos` agent can write both files itself, so the bytes by themselves are not
trusted startup state.  The loader verifies them against a caller-supplied
integrity key and records a deterministic decision trace that can later be
replayed as a wizard-training trace.

This module is intentionally disjoint from resume provenance, schedule restore,
versioned memory and note provenance; it only answers the session-start
question: *may these exact bytes be treated as trusted configuration/memory?*

## Model

| Primitive | Purpose |
| --- | --- |
| `wubu_os_config_integrity_hmac_sha256` | RFC 2104 HMAC-SHA256 over caller bytes |
| `wubu_os_config_integrity_mac` | domain-separated artifact MAC helper |
| `wubu_os_config_integrity_seal` | seal `(kind, author, name, content_len, content_mac, seal_mac)` at generation 0 |
| `wubu_os_config_integrity_seal_generation` | seal the same fields at a caller-chosen monotonic generation |
| `wubu_os_config_integrity_verify` | one-artifact verification + deterministic decision (no freshness floor) |
| `wubu_os_config_integrity_verify_fresh` | one-artifact verification against a caller-owned freshness floor |
| `wubu_os_config_integrity_session_start` | config (required) + memory (optional) session loader with per-artifact floors |
| `wubu_os_config_integrity_trace_digest` | canonical digest over the decision trace |

An integrity seal is bound to the artifact **kind** (`config` or `memory`), the
artifact **name**, its exact byte length, its **generation** and its MAC.  The
seal also records the **author** that produced it:

* `WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER` - owner/provisioning tool wrote the
  seal.  Accepted only when the keyed content MAC and seal MAC both match.
* `WUBU_OS_CONFIG_INTEGRITY_AUTHOR_AGENT` - the agent (re)sealed the file.
  Always rejected as `agent_rewritten`, even when the MAC is internally
  consistent.

A seal is never trusted when it is missing, was produced under another key,
belongs to another kind/name, has a mutated content/seal MAC, or predates the
caller's freshness floor.  Rejected artifacts are not returned as trusted
startup state.

### Freshness (anti-rollback)

Every seal carries a `generation` (monotonic owner revision number) that is
bound into **both** keyed MACs, so an attacker cannot edit it without the key.
`wubu_os_config_integrity_verify_fresh` and
`wubu_os_config_integrity_session_start` take a caller-owned `min_generation`
floor:

* `seal->generation >= min_generation` - the artifact may be trusted (subject
  to every MAC check above).
* `seal->generation < min_generation` - rejected as `rolled_back`
  (`WUBU_OS_CONFIG_INTEGRITY_EROLLBACK`).  This is what stops an agent from
  restoring an older legitimately owner-sealed revision (for example the rules
  from before a permission was revoked) after the owner has moved on.
* `min_generation == 0` - no floor, which is the pre-generation behaviour;
  `wubu_os_config_integrity_verify` always uses `0`.

A legacy seal minted by `wubu_os_config_integrity_seal` has generation `0`, so
it is treated as stale as soon as any floor above `0` is armed.  The floor
itself must live where the agent cannot write it (see caveats); the module
only enforces the comparison.

Order of checks: structural/kind/name checks, then the agent-author rejection,
then both MACs, and only then the freshness floor.  A tampered artifact is
reported as `tampered`; a validly sealed but stale artifact is reported as
`rolled_back`.

### Decision trace

Every verification fills a `WuBuOSConfigIntegrityDecision`:

| Field | Meaning |
| --- | --- |
| `kind` | artifact kind (`config` / `memory`) |
| `code` | `trusted`, `missing_integrity`, `agent_rewritten`, `tampered`, `rolled_back`, `bad_key`, `bad_format` |
| `author` | author recorded in the seal (0 if no seal was supplied) |
| `generation` | generation recorded in the seal (0 if no seal was supplied) |
| `trusted` | the only field a session loader may use to admit startup state |
| `content_len` | verified artifact byte length |
| `expected_mac` / `actual_mac` | sealed and recomputed content MACs |

`wubu_os_config_integrity_session_start` records up to two decisions (config
first, then memory when present) and computes `trace_digest` over the canonical
decision encoding (which includes the generation and both MACs).  The digest is
computed for rejected sessions too, so a failed session start can be fed to
wizard training as a negative trace without re-verifying the file.

## Session-start semantics

```c
WuBuOSConfigIntegrityKey key = { key_bytes, key_len };
WuBuOSConfigIntegritySessionInput in = {
    .config_bytes = cfg_bytes, .config_len = cfg_len,
    .config_name  = "config.yaml", .config_seal = cfg_seal,
    .config_min_generation = owner_config_generation,
    .memory_present = true,
    .memory_bytes = mem_bytes, .memory_len = mem_len,
    .memory_name  = "memory.md",   .memory_seal = mem_seal,
    .memory_min_generation = owner_memory_generation,
};
WuBuOSConfigIntegritySessionResult result;
int rc = wubu_os_config_integrity_session_start(&key, &in, &result);
if (rc != WUBU_OS_CONFIG_INTEGRITY_OK || !result.config_trusted) {
    /* do not load the config or memory as trusted startup state */
}
```

`memory_present == false` skips memory verification (`result.memory_trusted`
reports `true` because there is no untrusted memory to load).  When memory is
present it must carry a trusted owner seal; a missing memory seal is rejected.
Leaving either `*_min_generation` at `0` disables the freshness floor for that
artifact.

## Merge-train wiring

No live CLI hook is added in this lane.  To wire the loader into a future
`wubu_os_main` session bootstrap:

1. Read `config.yaml` and `memory.md` bytes and their sidecar seal records
   (including each seal's generation).
2. Populate `WuBuOSConfigIntegritySessionInput` (with the owner-held
   `*_min_generation` floors) and call `wubu_os_config_integrity_session_start`
   with the key supplied by the host (never baked into the CLI or config).
3. Proceed with the existing session bootstrap only when
   `result.config_trusted` (and, if memory was present,
   `result.memory_trusted`) is true.
4. Persist `result.decisions[]` + `result.trace_digest` alongside the existing
   wizard-training trace stream.

## Measured results

From `./test_wubu_os_config_integrity`,
`./test_wubu_os_config_integrity_rollback`,
`python3 scripts/wubu_os_config_integrity_gate.py` and
`python3 scripts/wubu_os_config_integrity_rollback_gate.py`:

| Metric | Value | Bar |
| --- | --- | --- |
| `contract_cases` / `contract_cases_passed` | 14 / 14 (100%) | 100% |
| `intact_config_accept_count` | 1 | >= 1 |
| `rewritten_config_accept_count` | 0 | == 0 |
| `tampered_memory_accept_count` | 0 | == 0 |
| `missing_integrity_accept_count` | 0 | == 0 |
| `trace_determinism_diffs` | 0 (6 runs) | == 0 |
| `hmac_known_answer` | true (RFC 4231 case 2) | true |
| Gate self-test | 17 planted failures rejected | all rejected |
| Rollback `cases` / `cases_passed` | 10 / 10 (100%) | 100% |
| `stale_config_accept_count` | 0 (was 3 before the fix) | == 0 |
| `stale_memory_accept_count` | 0 (was 1 before the fix) | == 0 |
| `generation_tamper_accept_count` | 0 | == 0 |
| `fresh_config_accept_count` | 1 | >= 1 |
| `trace_digest_collisions` | 0 | == 0 |
| Rollback gate self-test | 12 planted failures rejected | all rejected |

Contract cases cover: intact config accepted; agent-rewritten config rejected
(agent-authored seal and unsealed byte rewrite); tampered memory rejected;
missing config and missing memory integrity rejected; wrong key; cross-kind
seal; mutated content/seal MAC and forged author; malformed key/kind/bytes;
memory absent; deterministic and input-sensitive trace; single-bit content
mutations; floor-inclusive acceptance; rolled-back config/memory rejection;
legacy (generation 0) seal rejection once a floor is armed; MAC binding of the
generation field; tamper-before-rollback ordering.

## Sources

* **Ring-0 by Default: Agents as Operating Systems (AaOS)**,
  <https://arxiv.org/html/2610.33753v1> - memory and configuration files load
  at every session start and the agent can write them; memory poisoning is
  tampering with a persistent store that has no integrity protection.
* **Owner-sovereign integrity layer (P3 tamper-evident configuration)**,
  <https://repository.tudelft.nl/file/File_ad8fe383-1f25-483c-903e-c92b2d61b169>
  - hashes the configuration into a pinned, owner-signed digest and verifies it
    at session bootstrap, refusing to launch in strict mode on a mismatch or
    missing signature.
* **agent-memory-doctor**,
  <https://github.com/chenhz01/agent-memory-doctor> - boot-time integrity check
  for agent memory/convention files; `known_hashes` fails when a listed file
  changed since fingerprinting.
* **ExoProtocol**,
  <https://exoprotocol.dev/how-it-works> - governance lock verified at session
  start and a SHA-256 sealed policy artifact compiled from governance sources.
* **Designing Anti-Rollback for Firmware Updates**,
  <https://berkner.tech/anti-rollback-firmware> - a signed-but-old artifact is
  still an attack: the verifier must compare the signed security version
  against a monotonic counter floor that the attacker cannot rewind, and only
  advance the floor after the newer artifact has actually been accepted.

## Honest caveats

* **Key custody is the trust anchor.** The loader is only as strong as the
  caller's key.  If the agent can read the integrity key, it can produce an
  `OWNER` seal over rewritten bytes; the key must live outside the agent's
  write authority (for example, an owner-held key or a host process that
  exposes only seal/verify operations).  The `AUTHOR_AGENT` rejection catches
  re-seals performed through the runtime's own write path, not an agent that
  has stolen owner key material.
* **The freshness floor is caller-owned.** The seal binds content, kind, name,
  length and generation, and the loader rejects any generation below the
  caller's `min_generation`.  The floor itself has to be stored somewhere the
  agent cannot write (owner-side state, an append-only audit log or a
  versioned-memory anchor); the module only enforces the comparison.  It also
  assumes generations are minted monotonically by the owner - a floor that is
  never advanced re-admits old revisions, and advancing it only after a
  confirmed-good start avoids pinning the floor on an artifact that failed to
  boot.  There is no timestamp in the seal, so wall-clock freshness is out of
  scope.
* **Sidecar framing is caller-owned.** This module verifies in-memory bytes and
  a `WuBuOSConfigIntegritySeal` struct; reading/writing sidecar seal files and
  atomic file replacement are left to the host loader.  The gate harness has no
  filesystem side effects.
* **No avoidance of same-session TOCTOU.** The host must verify a snapshot and
  use that same snapshot for startup state, or re-verify after reading again.
  Nothing here prevents a writer from changing the file between two reads.
* **This is not a signature scheme.** HMAC provides symmetric integrity against
  an agent that cannot hold the key; it is not a public-key attestation and
  does not prove who wrote the file to a third party.

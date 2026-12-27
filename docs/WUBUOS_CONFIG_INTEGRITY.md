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
| `wubu_os_config_integrity_seal` | seal `(kind, author, name, content_len, content_mac, seal_mac)` |
| `wubu_os_config_integrity_verify` | one-artifact verification + deterministic decision |
| `wubu_os_config_integrity_session_start` | config (required) + memory (optional) session loader |
| `wubu_os_config_integrity_trace_digest` | canonical digest over the decision trace |

An integrity seal is bound to the artifact **kind** (`config` or `memory`), the
artifact **name**, its exact byte length and its MAC.  The seal also records
the **author** that produced it:

* `WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER` - owner/provisioning tool wrote the
  seal.  Accepted only when the keyed content MAC and seal MAC both match.
* `WUBU_OS_CONFIG_INTEGRITY_AUTHOR_AGENT` - the agent (re)sealed the file.
  Always rejected as `agent_rewritten`, even when the MAC is internally
  consistent.

A seal is never trusted when it is missing, was produced under another key,
belongs to another kind/name, or has a mutated content/seal MAC.  Rejected
artifacts are not returned as trusted startup state.

### Decision trace

Every verification fills a `WuBuOSConfigIntegrityDecision`:

| Field | Meaning |
| --- | --- |
| `kind` | artifact kind (`config` / `memory`) |
| `code` | `trusted`, `missing_integrity`, `agent_rewritten`, `tampered`, `bad_key`, `bad_format` |
| `author` | author recorded in the seal (0 if no seal was supplied) |
| `trusted` | the only field a session loader may use to admit startup state |
| `content_len` | verified artifact byte length |
| `expected_mac` / `actual_mac` | sealed and recomputed content MACs |

`wubu_os_config_integrity_session_start` records up to two decisions (config
first, then memory when present) and computes `trace_digest` over the canonical
decision encoding.  The digest is computed for rejected sessions too, so a
failed session start can be fed to wizard training as a negative trace without
re-verifying the file.

## Session-start semantics

```c
WuBuOSConfigIntegrityKey key = { key_bytes, key_len };
WuBuOSConfigIntegritySessionInput in = {
    .config_bytes = cfg_bytes, .config_len = cfg_len,
    .config_name  = "config.yaml", .config_seal = cfg_seal,
    .memory_present = true,
    .memory_bytes = mem_bytes, .memory_len = mem_len,
    .memory_name  = "memory.md",   .memory_seal = mem_seal,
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

## Merge-train wiring

No live CLI hook is added in this lane.  To wire the loader into a future
`wubu_os_main` session bootstrap:

1. Read `config.yaml` and `memory.md` bytes and their sidecar seal records.
2. Populate `WuBuOSConfigIntegritySessionInput` and call
   `wubu_os_config_integrity_session_start` with the key supplied by the host
   (never baked into the CLI or config).
3. Proceed with the existing session bootstrap only when
   `result.config_trusted` (and, if memory was present,
   `result.memory_trusted`) is true.
4. Persist `result.decisions[]` + `result.trace_digest` alongside the existing
   wizard-training trace stream.

## Measured results

From `./test_wubu_os_config_integrity` and
`python3 scripts/wubu_os_config_integrity_gate.py`:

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

Contract cases cover: intact config accepted; agent-rewritten config rejected
(agent-authored seal and unsealed byte rewrite); tampered memory rejected;
missing config and missing memory integrity rejected; wrong key; cross-kind
seal; mutated content/seal MAC and forged author; malformed key/kind/bytes;
memory absent; deterministic and input-sensitive trace; single-bit content
mutations.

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

## Honest caveats

* **Key custody is the trust anchor.** The loader is only as strong as the
  caller's key.  If the agent can read the integrity key, it can produce an
  `OWNER` seal over rewritten bytes; the key must live outside the agent's
  write authority (for example, an owner-held key or a host process that
  exposes only seal/verify operations).  The `AUTHOR_AGENT` rejection catches
  re-seals performed through the runtime's own write path, not an agent that
  has stolen owner key material.
* **Freshness is caller-owned.** The seal binds content, kind, name and length,
  but it does not include a timestamp, a monotonic generation or a rollback
  anchor.  Rolling back a file to an older legitimately owner-sealed version is
  out of scope here and belongs to versioned memory / provenance lanes.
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

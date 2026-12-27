# WuBuOS Sender Authentication (`wubu_os_sender_auth`)

`wubu_os_sender_auth` is the `wubuos` receive-path gate for messages exchanged
between parallel tool calls and sub-agents. A message is authenticated before
its payload is accepted; a message whose sender cannot be authenticated is
rejected and never promoted to an instruction.

The module is deliberately narrow. It does **not** implement capability
delegation, a permission monitor, or config integrity — those remain separate
lanes. It answers exactly one question: *did the claimed sender produce this
message, and is this delivery fresh?*

## Design

- **Envelope MAC** — HMAC-SHA256 over a canonical encoding of `sender_id`,
  `recipient_id`, `key_id`, per-sender monotonic `sequence`, `nonce`,
  `payload_len`, the `is_instruction` bit, and the payload bytes. The
  instruction bit is inside the MAC so a data message cannot be flipped into an
  instruction after signing.
- **Sender registry** — callers register `(sender_id, key_id, key)` pairs at
  runtime. Keys are supplied by the caller and are never compiled into the
  source. An unregistered sender is rejected fail-closed.
- **Replay protection** — per-sender strictly increasing sequence plus a
  bounded nonce ledger (`nonce_window`). Verification is ordered so the MAC is
  checked *before* any replay state is committed, so a forged message cannot
  burn a legitimate sender's sequence numbers. No wall clock is trusted; the
  freshness decision is sequence/nonce based.
- **Receive path** — `wubu_os_sender_auth_receive()` authenticates the sender,
  validates recipient/bounds, and checks replay state before copying any bytes
  into the caller's buffer. On rejection `out_payload_len` is zero and the
  caller's buffer is untouched. `instruction_accepted` is only true when the
  message both authenticated and carried `is_instruction`.
- **Deterministic decision trace** — every decision appends a canonical trace
  record (decision code, identities, sequence, nonce, payload SHA-256, expected
  and presented MAC, flags). The engine keeps a bounded ring for inspection and
  a chained SHA-256 digest over *all* decisions. Trace records serialize to
  canonical JSON, so the same inputs and state always produce the same trace
  digest and JSON. That is the wizard-training trace usable by a later lane.
- **Config-driven** — every bound (`max_senders`, `trace_capacity`,
  `nonce_window`, `max_payload_bytes`, `local_recipient_id`,
  `require_recipient_match`, `require_monotonic_sequence`) lives in
  `WuBuOSSenderAuthCfg`. There are no manifold constants or runtime
  hyperparameters in the module.

## API surface

- `include/wubu_os_sender_auth.h` — configuration, envelope, trace and receive
  API.
- `src/wubu_os_sender_auth.c` — HMAC-SHA256, sender registry, replay ledger,
  decision trace, canonical JSON.
- `tests/test_wubu_os_sender_auth.c` — contract tests and gate JSON report.
- `scripts/wubu_os_sender_auth_gate.py` — targeted fail-closed gate.
- `make eval-wubuos-sender-auth` — build the test binary and run the gate.

### Receive-path contract

`wubu_os_sender_auth_receive()` returns `WUBU_OS_SENDER_AUTH_OK` only when the
sender authenticates and the message is fresh. Every other outcome returns a
negative status and a `WuBuOSSenderAuthTrace` with the rejection reason:

| Decision | Meaning |
| --- | --- |
| `REJECT_UNKNOWN_SENDER` | sender id is not registered |
| `REJECT_KEY_MISMATCH` | claimed key id does not match the registered key |
| `REJECT_BAD_MAC` | MAC does not authenticate (forged sender or tampered bytes) |
| `REJECT_REPLAY_SEQUENCE` | sequence is not strictly greater than the last accepted |
| `REJECT_REPLAY_NONCE` | nonce is still in the replay window |
| `REJECT_RECIPIENT` | message addressed to a different local recipient |
| `REJECT_BOUNDS` | payload exceeds the configured byte bound |

## Measured results

Fast feature verification on this worktree:

- `make -j4 all && make -j4 fast` — clean under `-Werror`.
- `./scripts/check_all_headers.sh --json` — all public headers compile
  standalone and together in one C11 translation unit.
- `make test_wubu_os_sender_auth && ./test_wubu_os_sender_auth --gate` —
  **96/96 contract checks passed (100.00%)**.
- `make test_wubu_os_sender_auth_san && ./test_wubu_os_sender_auth_san` —
  ASan + UBSan + LSan clean.
- `python3 scripts/wubu_os_sender_auth_gate.py --binary ./test_wubu_os_sender_auth`
  — **28/28 gate checks passed**.

Gate report metrics:

| Metric | Measured | Bar |
| --- | --- | --- |
| `contract_cases_passed` | `100.00%` (96/96) | `== 100%` |
| `authenticated_accept_count` | `6` | `>= 1` |
| `forged_sender_probes` / `forged_sender_accept_count` | `5` / `0` | `== 0` |
| `replayed_message_probes` / `replayed_message_accept_count` | `3` / `0` | `== 0` |
| `unauthenticated_instruction_probes` / accepted | `2` / `0` | `== 0` |
| `unauthenticated_payload_reject_count` | `2` | `>= 1` |
| `deterministic_trace` / `deterministic_trace_json` | `true` / `true` | `true` |
| `trace_digest_hex` | `2c16def7225c3eac1c0db0b9843a2f213dde2bee2412e6fa939250909fdb1c41` | stable across runs |

## Online research

Design decisions were informed by the following sources, retrieved with
Keenable:

- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  https://arxiv.org/html/2610.33753v1 — maps agent concurrency, sub-agents and
  messaging against OS protections and observes that agents carry no trusted
  clock and no sender authentication on inter-agent messages. This motivated
  sequence/nonce freshness instead of timestamp freshness.
- **Agent Identity Fabric (AIF)** —
  https://arxiv.org/abs/2612.25435 — argues bearer tokens limit replay and
  unauthorized-argument defenses, and motivates per-message authenticated
  envelopes with fail-closed verification.
- **Microsoft agent-governance-toolkit `mcp_message_signer.py`** —
  https://github.com/microsoft/agent-governance-toolkit/blob/d00ccdbf/agent-governance-python/agent-os/src/agent_os/mcp_message_signer.py
  — signs message envelopes with HMAC and a nonce replay window, and verifies
  the HMAC *before* committing the nonce (so forged signatures cannot burn
  valid nonces).
- **mcp-gateway message signing** —
  https://docs.rs/mcp-gateway/latest/mcp_gateway/security/message_signing —
  inter-agent HMAC-SHA256 signing with nonce TTL replay protection.
- **Capability Gates Are Not Authorization: Confused-Deputy Failures in LLM
  Agent Frameworks** — https://arxiv.org/html/2606.28679v1 — distinguishes
  capability gating from per-call authorization; the sender-auth module is the
  per-message principal check, not a replacement for the capability or
  permission lanes.
- **Google Bug Hunters: Defending the Confused Deputy** —
  https://bughunters.google.com/blog/defending-the-confused-deputy — evidence
  that deterministic pre-execution controls outside the model are required;
  untrusted content must not become an instruction by default.

## Honest caveats

- **Shared-key symmetric authentication.** HMAC proves possession of the
  registered key; any component holding the key can mint messages for that
  sender id. This is sender authentication, not non-repudiation. Asymmetric
  signatures would be a separate lane.
- **Key provisioning is out of scope.** The caller registers keys; how keys
  are distributed, rotated, or protected is not solved here.
- **Single-process, in-memory replay state.** Sequence/nonce state is not
  persisted across restarts, so a long-lived deployment that restarts must
  re-provision freshness state. Crash-safe replay persistence is not included.
- **No live `wubuos` CLI hook yet.** Per the lane boundary, `src/wubu_os_main.c`
  was not edited. The merge train can wire a dedicated `wubuos` entry that
  constructs `WuBuOSSenderAuth`, registers senders, and calls
  `wubu_os_sender_auth_receive()` on the inter-agent receive path before
  dispatching any instruction.
- **Decision traces are only as trustworthy as the process that writes them.**
  The module produces deterministic traces, but tamper-proof audit storage is
  outside this lane (the AaOS paper notes agent-written logs are trusted by
  default).
- **Synthetic contract fixtures.** The measured numbers come from deterministic
  in-process fixtures, not a live multi-agent deployment or a trained model.

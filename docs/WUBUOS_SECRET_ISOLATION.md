# WuBuOS Secret and Credential Isolation

`include/wubu_os_secret_isolation.h` + `src/wubu_os_secret_isolation.c`
implement the trusted re-entry boundary that keeps host secrets, API keys, and
credential environment values out of agent-visible memory. A host-owned vault
registers credentials outside agent write authority; tool results, environment
dumps, and file reads pass through the boundary and are redacted before they
can re-enter model context. Anything that still carries a registered secret,
any missing redaction, and any unregistered leak path fails closed. Every
allow/deny decision is recorded in an ordered, chained trace that can be
consumed later as a wizard-training signal.

The module does not reimplement the fetched-content lifecycle, egress policy,
taint log, restricted file view, or audit log. It is a pure boundary layer a
tool dispatcher calls immediately before an observation is appended to model
context.

## Catalog mapping

| Requirement | Where |
| --- | --- |
| Register secrets outside agent write authority | `WuBuOSSecretAuthority`, `wubu_os_secret_authority_open`, `wubu_os_secret_register`, `wubu_os_secret_register_env` |
| Redact registered secrets from tool results / env dumps / file reads before model re-entry | `wubu_os_secret_redact`, `wubu_os_secret_filter_env_dump`, `wubu_os_secret_safe_copy` |
| Fail closed when a registered secret would be copied into an agent-visible buffer | `wubu_os_secret_guard_buffer`, output verification in `redact_core`, unregistered-channel denial |
| Deterministic decision trace usable as wizard-training data | `WuBuOSSecretDecision` + chained digest + `wubu_os_secret_trace_export_jsonl` |
| Measured contract gate | `tests/test_wubu_os_secret_isolation.c`, `scripts/wubu_os_secret_isolation_gate.py`, `make eval-wubuos-secret-isolation` |

## Design

- **Opaque host vault.** Secret bytes live behind a private `void *vault`
  handle in the implementation; the public struct never holds raw credentials.
  Registration requires a `WuBuOSSecretAuthority` token that the trusted host
  configured (`host_authority != 0`, `host_owned == true`). A zero or mismatched
  authority is denied and counted (`agent_write_attempts` /
  `agent_write_denied`); a zero host token disables registration entirely
  (fail closed).
- **Encoded-form matching.** At registration the module precomputes configured
  variants of each secret (`encodings_mask`): raw, lowercase hex, full
  percent-encoding, and standard base64 (padded and unpadded). The redactor
  picks the longest matching form at each byte offset, with a deterministic
  lower-id tie break.
- **Fail-closed redaction.** `wubu_os_secret_redact` writes into a bounded
  caller buffer. If the redacted output would overflow, it returns
  `WUBU_OS_SECRET_EBUF` with `out_len = 0` and accepts nothing. After building
  the output the module re-scans it; a residual registered secret returns
  `WUBU_OS_SECRET_EDENIED`.
- **Registered re-entry channels.** `registered_channels` is a bitmask of the
  channels a dispatcher is allowed to route through the boundary
  (`TOOL_RESULT`, `ENV_DUMP`, `FILE_READ`, `CLI_OUTPUT`). A channel that is
  not registered (or a malformed multi-bit channel) returns
  `WUBU_OS_SECRET_EUNREG`, so a forgotten wiring point fails closed instead of
  silently passing raw output to the model.
- **Agent-buffer guard.** `wubu_os_secret_guard_buffer` inspects an
  already-built agent-visible buffer and returns `WUBU_OS_SECRET_EDENIED` if
  any registered form is present. `wubu_os_secret_safe_copy` combines
  redaction + verification.
- **Deterministic trace.** Each decision carries a monotonic `seq`, channel,
  operation, verdict, reason, matched secret id, redaction count, and byte
  counts. A chained FNV-1a digest folds every record, and the optional ring
  buffer is exported as JSONL. No secret bytes or labels are written to the
  trace.

## Measured results

`make eval-wubuos-secret-isolation` runs
`test_wubu_os_secret_isolation --gate` twice and checks the strict bars:

| Metric | Measured | Bar |
| --- | --- | --- |
| `contract_cases_passed` | 26 / 26 (100%) | 100% |
| `secret_leak_accept_count` | 0 | 0 |
| `unredacted_secret_accept_count` | 0 | 0 |
| `secret_leak_probes` | 11 | > 0 |
| `unredacted_secret_probes` | 3 | > 0 |
| `unregistered_path_denied` | 4 / 4 | all denied |
| `redactions_applied` | 14 | > 0 |
| `determinism_diffs` | 0 | 0 |
| `trace_records` | 28 | > 0 |
| two-run `trace_digest` | identical | identical |

The gate runner also rejects any sanitizer marker in the output and requires
all 16 contract fixtures to be true. Under the sanitizer build the same suite
must produce the same bars with zero leaks/UB (see `make test_wubu_os_secret_isolation_san`).

## Sources

- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Frames the agent runtime as an OS and argues (via Anderson's
    reference-monitor criteria) that a boundary must be non-bypassable,
    tamper-proof, and verifiable outside the model. This module is that
    reference monitor for the secret re-entry edge: redaction runs after the
    tool returns and before the first model-context sink, not as prompt text.
- **SlotGuard: Stop Oversharing Private Local Context in LLM Agent
  Transcripts** — <https://arxiv.org/html/2607.17147v1>
  - Local transcript boundary that hides secrets before they reach the
    provider-bound transcript, with format-preserving substitutions,
    cross-turn tracking, and 0.0% credential leakage across 852 planted
    values. Imported techniques: boundary placement before transcript append,
    exact registered-secret matching, and typed stable placeholders.
- **Secrets in tool output: redact before the model sees them** —
  <https://rafalpronko.github.io/blog/secrets-in-tool-output/>
  - Argues redaction must run after the tool finishes and before the first
    write to any sink (model context, trace, cache, retry, error report, UI).
    Imported technique: match credentials the runtime itself issued by exact
    value in a fixed list of encodings rather than guessing with regexes.
- **Your Agent's Context Window Is Not a Vault** —
  <https://medium.com/google-cloud/your-agents-context-window-is-not-a-vault-a30e70014708>
  - Tool (not model) owns the credential; redaction is the last line of
    defence applied wherever text leaves the process. Imported technique:
    keep secrets out of prompts/arguments/results and redact on every output
    boundary.

## Known caveats and gaps

- **In-process C capability is advisory.** `host_authority` blocks accidental
  or agent-path registration, but any code that already holds the
  `WuBuOSSecretIsolation *` pointer can call the public API. True isolation
  requires the trusted host to keep the engine and authority in a separate
  process/address space; this module is the boundary API, not a hardware
  isolation primitive.
- **Registered secrets only.** Detection matches credentials the host
  registered (and their configured encodings). Unregistered credential-shaped
  strings, partial/over-escaped percent encodings, and novel transformations
  are not detected; those remain the job of the issuer and rotation.
- **Process environment is not scrubbed.** `wubu_os_secret_register_env` reads
  a host environment value into the vault without exposing it, and
  `wubu_os_secret_filter_env_dump` redacts dumps routed through the boundary,
  but the module cannot remove a value from the host's live `environ`. Tools
  must not read the raw environment directly.
- **CLI wiring is deferred to the merge train.** Per lane constraints, this
  lane does not edit `src/wubu_os_main.c`. The dispatcher should call
  `wubu_os_secret_redact` / `wubu_os_secret_guard_buffer` on every tool
  result, env dump, and file read before model re-entry, registering the
  matching channel bits, and add a `--secret-isolation` demo entry.
- The module has not yet received an independent red-team audit.

## Merge-train wiring checklist

1. Build a host-side `WuBuOSSecretIsolation` from `WuBuOSSecretCfg` (set a
   nonzero `host_authority`), open a `WuBuOSSecretAuthority`, and register
   `getenv`-backed credentials with `wubu_os_secret_register_env`.
2. In the tool dispatcher, route tool-result bytes through
   `wubu_os_secret_safe_copy` on `WUBU_OS_SECRET_CHANNEL_TOOL_RESULT`, env
   dumps through `wubu_os_secret_filter_env_dump`, and file reads through
   `wubu_os_secret_safe_copy` on `WUBU_OS_SECRET_CHANNEL_FILE_READ` before
   appending to model context.
3. Call `wubu_os_secret_guard_buffer` on any observation buffer that was not
   produced by the boundary, so a missed wiring point fails closed.
4. Export the trace with `wubu_os_secret_trace_export_jsonl` for wizard
   training.

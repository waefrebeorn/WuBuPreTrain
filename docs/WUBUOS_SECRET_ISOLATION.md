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
- **Encoded-form matching.** At registration the module precomputes the shapes
  real tool output emits for each configured secret (`encodings_mask`): raw;
  hex in both cases; percent-encoding in both hex cases, all-escaped and
  unreserved-preserving; standard and URL-safe base64 (padded and unpadded);
  and the base64 core at byte alignments 1 and 2 that survives when the secret
  is embedded inside a larger base64 blob such as
  `Authorization: Basic base64("user:" + token)`. Identical forms are
  deduplicated. The redactor picks the longest matching form at each byte
  offset, with a deterministic lower-id tie break, and a 256-bit first-byte
  filter skips the pattern scan for input bytes no form can start with.
- **Fail-closed redaction.** `wubu_os_secret_redact` writes into a bounded
  caller buffer. If the redacted output would overflow, it returns
  `WUBU_OS_SECRET_EBUF` with `out_len = 0`, scrubs the partially written
  prefix, and accepts nothing. After building the output the module re-scans
  it; a residual registered secret returns `WUBU_OS_SECRET_EDENIED` and the
  buffer is scrubbed as well. `wubu_os_secret_filter_env_dump` wipes its
  temporary input copy before freeing it.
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
`test_wubu_os_secret_isolation --gate` twice plus the dedicated
`test_wubu_os_secret_isolation_regress --gate` suite and enforces the strict
bars below:

| Metric | Measured | Bar |
| --- | --- | --- |
| `contract_cases_passed` | 26 / 26 (100%) | 100% |
| `secret_leak_accept_count` | 0 | 0 |
| `unredacted_secret_accept_count` | 0 | 0 |
| `secret_leak_probes` | 13 | > 0 |
| `unredacted_secret_probes` | 4 | > 0 |
| `unregistered_path_denied` | 4 / 4 | all denied |
| `redactions_applied` | 16 | > 0 |
| `determinism_diffs` | 0 | 0 |
| `trace_records` | 31 | > 0 |
| two-run `trace_digest` | identical | identical |
| regression `variants_leaked` | 0 / 40 | 0 |
| regression `basic_auth_leaked` | 0 / 3 | 0 |
| regression `ebuf_residual_bytes` | 0 | 0 |
| regression `clean_mangled` | 0 | 0 |

The gate runner also rejects any sanitizer marker in the output and requires
all 16 contract fixtures to be true. Under the sanitizer build the same suite
must produce the same bars with zero leaks/UB (see `make test_wubu_os_secret_isolation_san`).

### Confirmed weakness and measured fix

Before this change the encoded-form table covered only lowercase hex,
uppercase all-escaped percent-encoding, and standard base64 of the secret on
its own 3-byte boundary. The dedicated regression suite measured:

| Probe | Before | After |
| --- | --- | --- |
| Encoded variants redacted | 16 / 40 (24 leaked) | 40 / 40 (0 leaked) |
| HTTP Basic credentials redacted | 2 / 3 (1 leaked) | 3 / 3 (0 leaked) |
| Residual bytes left in output on `EBUF` | 6 | 0 |
| Clean 64 KiB scan, 16 secrets, 200 iters (hot path) | 10835.90 ms | 814.78 ms |

The new forms close uppercase hex, lowercase percent-encoding,
unreserved-preserving percent-encoding, URL-safe base64 (padded and unpadded),
and base64 byte alignments 1 and 2 (HTTP Basic credentials). The hot-path
improvement comes from the 256-bit first-byte filter and per-form first-byte
compare; it was measured on the same host with `-O2` after adding the forms.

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
- **moochy-worker `redact.rs` (A291 provider-key redaction)** —
  <https://docs.rs/moochy-worker/latest/src/moochy_worker/redact.rs.html>
  - Matches a secret in raw, URL-encoded, hex (both cases) and base64
    (standard and URL alphabets, padded or not, at the three byte alignments)
    forms, keeping the group-aligned core that survives inside a larger base64
    blob. Imported technique: the alignment 1/2 base64 cores added in
    `build_forms`, so `Authorization: Basic base64("user:" + token)` cannot
    leak the token.
- **GitHub Actions runner secret-masker encoding patch** —
  <https://worktree.ca/tmayoff/runner/commit/68c6a5b4f1399622bbf945798ae349de4abadfaf.patch>
  - Shows `toJSON(secrets)`, `Authorization` headers and URL query strings
    leaking a verbatim-only masker, and adds a `base64ShiftEncoder` plus
    regression tests for the three alignments. Imported technique:
    bit-alignment probes in `test_wubu_os_secret_isolation_regress`.
- **fishhawk shared secret-redaction package** —
  <https://pkg.go.dev/github.com/kuhlman-labs/fishhawk/redaction@v0.0.0-20261116012739-a1acfdb4c7b4>
  - Documents needle forms per value (raw, JSON/URL escapes, base64 standard
    and URL alphabets padded/raw, and base64 cores at byte shifts 0/1/2) as
    the durable fix against silent drift between sibling copies. Imported
    technique: URL-safe alphabet and unprefixed/unpadded base64 variants.

## Known caveats and gaps

- **In-process C capability is advisory.** `host_authority` blocks accidental
  or agent-path registration, but any code that already holds the
  `WuBuOSSecretIsolation *` pointer can call the public API. True isolation
  requires the trusted host to keep the engine and authority in a separate
  process/address space; this module is the boundary API, not a hardware
  isolation primitive.
- **Registered secrets only.** Detection matches credentials the host
  registered and the encoding shapes enumerated above; unregistered
  credential-shaped strings, JSON/UTF-16 escapes, arbitrary byte reordering,
  and other novel transformations are not detected. Those remain the job of
  the issuer and rotation.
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

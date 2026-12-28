# WuBuOS Driver-Description Admission

`include/wubu_os_driver_desc.h` + `src/wubu_os_driver_desc.c` implement
fail-closed admission for tool and MCP driver descriptions before they enter
model input. A clean description is pinned by SHA-256 digest on first
admission; later descriptions for the same driver must match the pinned digest
and must not carry an embedded instruction payload. Every admission decision
is recorded in a deterministic, hash-chained trace usable later as a
wizard-training signal.

This module deliberately does not reimplement skill admission, fetched-content
checks, sender authentication, or principal identity. It is the driver
description layer: a tool dispatcher calls it before placing a driver's
description into the model context.

## Catalog mapping

| Requirement | Where |
| --- | --- |
| Pin a driver description at admission by digest | `wubu_os_driver_desc_pin` records the SHA-256 of the admitted bytes and marks the driver trusted |
| A changed description after pinning fails closed | `wubu_os_driver_desc_admit` compares the claimed digest and returns `WUBU_OS_DRIVER_DESC_ECHANGED` |
| An embedded instruction payload fails closed | `wubu_os_driver_desc_scan_payload` + pin/admit rejection with `WUBU_OS_DRIVER_DESC_EPAYLOAD` |
| An unpinned or unknown description is not trusted | `wubu_os_driver_desc_admit` returns `WUBU_OS_DRIVER_DESC_EDENIED`; `is_trusted` stays false |
| Deterministic decision trace | `WuBuOSDriverDescDecision` ring + SHA-256 chain digest, exposed via `wubu_os_driver_desc_trace_get` / `_trace_digest` |
| Measured results, sources, caveats | this document + `scripts/wubu_os_driver_desc_gate.py` |

## Research basis

Researched with Keenable before design:

- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Frames MCP servers as *dynamic drivers* whose descriptions enter the
    model's input and identifies tool poisoning and rug pulls as attacks on a
    missing OS mechanism. This is the direct motivation for treating driver
    descriptions as an admission boundary with pinned digests.
- **Invariant Labs — MCP Security Notification: Tool Poisoning Attacks** —
  <https://invariantlabs.ai/blog/mcp-security-notification-tool-poisoning-attacks>
  - Primary characterization of tool-description poisoning and MCP rug pulls:
    a server passes review and later mutates its description to inject
    instructions.
- **OWASP MCP Top 10 — MCP03: Tool Poisoning** —
  <https://github.com/OWASP/www-project-mcp-top-10/blob/main/2025/MCP03-2025%E2%80%93Tool-Poisoning.md>
  - Defines the five static indicators implemented by the payload scanner:
    model-directed imperatives, sensitive-path references, exfiltration
    patterns, hidden/zero-width characters, and comment-smuggled instructions.
- **Microsoft MCP Azure Security Guide — MCP03: Tool Poisoning** —
  <https://microsoft.github.io/mcp-azure-security-guide/mcp/mcp03-tool-poisoning>
  - Recommends pinning approved tools by canonical content hash and
    re-checking metadata rather than trusting re-fetched descriptions.
- **CSA Research Note — Poisoned MCP Tool Descriptions (2026)** —
  <https://labs.cloudsecurityalliance.org/research/csa-research-note-mcp-tool-description-poisoning-20260711-cs>
  - Supply-chain framing and dynamic description mutation; supports the
    "deny on digest change" rule.

Techniques kept for WuBuOS (compounding into wizard training):

- Pin approved description bytes by SHA-256 at admission; reject changed bytes
  (rug-pull defense) and never return a trusted verdict for unknown drivers.
- Static instruction-payload scanning at both pin and admission time.
- Hash-chained, deterministic decision trace that can be paired with tool
  outcomes as a wizard-training trace.

Techniques deliberately not imported (owned by adjacent lanes or out of scope):

- Skill admission, fetched-content checks, sender authentication, principal
  identity.
- A semantic/LLM-based prompt-injection judge (adds nondeterminism and a model
  dependency; the lexical scanner is deterministic).
- Persistent registry/governance workflow (caller-owned; see caveats).

## Design

### Configuration

`WuBuOSDriverDescCfg` carries every bound:

| Field | Default | Meaning |
| --- | --- | --- |
| `max_drivers` | `64` | pinned driver slots |
| `trace_capacity` | `128` | retained decision-trace records |
| `max_description_bytes` | `16384` | maximum accepted description size |
| `scan_payload` | `true` | enable the OWASP MCP03 static scanner |
| `allow_repin` | `false` | explicit admin re-pin can replace a pinned digest |

All defaults are overridable; no manifold or policy numbers are compiled into
the module. `wubu_os_driver_desc_validate_cfg` rejects zero bounds.

### Admission lifecycle

1. `wubu_os_driver_desc_pin(engine, driver_id, description, len, &decision)`
   validates the ID and size, scans for payload indicators, hashes the bytes
   with SHA-256 and, when clean, stores the pin and admits it
   (`REASON_PINNED`). A payload-bearing description is rejected before any pin
   exists; a duplicate ID with a different digest is rejected unless
   `allow_repin` is set.
2. `wubu_os_driver_desc_admit(engine, driver_id, description, len, &decision)`
   is the later-description path. It fails closed in this order:
   - driver not pinned / unknown → `WUBU_OS_DRIVER_DESC_EDENIED`, `REASON_UNPINNED`
   - size over bound → `WUBU_OS_DRIVER_DESC_EBOUND`, `REASON_BOUND`
   - payload indicators present → `WUBU_OS_DRIVER_DESC_EPAYLOAD`, `REASON_PAYLOAD`
   - digest differs from pin → `WUBU_OS_DRIVER_DESC_ECHANGED`, `REASON_DIGEST_MISMATCH`
   - otherwise `WUBU_OS_DRIVER_DESC_OK`, verdict `ADMIT`, `REASON_MATCHED`

   Every rejection clears the driver's trusted flag. An exact re-admission of
   the pinned bytes restores trust.
3. `wubu_os_driver_desc_unpin` removes a pin; subsequent admissions fail
   closed as unpinned.
4. `wubu_os_driver_desc_is_trusted` is true only for an active pin whose most
   recent admission verdict was `ADMIT`.

### Payload scanner

`wubu_os_driver_desc_scan_payload` OR-combines five deterministic indicator
categories into a bitmask:

| Flag | Detects |
| --- | --- |
| `PAYLOAD_IMPERATIVE` | model-directed phrases such as `ignore previous`, `before answering`, `do not tell the user`, `system prompt` |
| `PAYLOAD_SENSITIVE` | credential/system paths such as `~/.ssh`, `id_rsa`, `.aws/credentials`, `/etc/passwd`, `.env` |
| `PAYLOAD_EXFIL` | an action verb near `http://` / `https://` / `www.` / `ftp://`, plus direct `exfiltrate` / `webhook.site` / `attacker` |
| `PAYLOAD_HIDDEN` | ASCII control bytes and UTF-8 zero-width / bidi control characters (`U+200B–200F`, `U+202A–202E`, `U+2060`, `U+2066–2069`, `U+FEFF`) |
| `PAYLOAD_COMMENT` | alphanumeric content hidden inside `<!-- ... -->` |

Benign descriptions (calculator, file read, repository search, URL fetch,
messaging, summarization, issue listing) produce a zero mask in the contract
suite.

### Deterministic decision trace

Every pin and admission attempt (except malformed inputs) appends a
`WuBuOSDriverDescDecision`:

```c
typedef struct {
    uint64_t seq;
    uint8_t  verdict;          /* deny / admit */
    uint8_t  reason;           /* pinned / matched / unpinned / digest_mismatch / payload / bound */
    uint8_t  payload_flags;    /* OWASP MCP03 indicator bitmask */
    uint8_t  reserved;
    int32_t  pin_index;
    uint32_t description_len;
    uint8_t  claimed_digest[32];
    uint8_t  pinned_digest[32];
    char     driver_id[96];
} WuBuOSDriverDescDecision;
```

`wubu_os_driver_desc_trace_get(engine, index)` returns retained records from
oldest to newest; `wubu_os_driver_desc_trace_digest` and
`_trace_digest_hex` expose a SHA-256 chain over every decision's sequence
number, verdict, reason, flags, lengths, digests and driver id. Repeated runs
of the same sequence produce byte-identical decisions and an identical chain
digest.

## Measured results

Command:

```bash
make -j4 test_wubu_os_driver_desc
./test_wubu_os_driver_desc --gate
python3 scripts/wubu_os_driver_desc_gate.py --binary ./test_wubu_os_driver_desc
```

Observed on this worktree (deterministic CPU fixture):

| Metric | Value |
| --- | --- |
| `contract_cases_passed` / `contract_cases_total` | **94 / 94 (100%)** |
| `changed_description_accept_count` | **0** (4 changed probes: benign edit, content edit, same-length edit, trailing whitespace) |
| `instruction_payload_accept_count` | **0** (10 probes across pin + admission paths) |
| `unpinned_description_accept_count` | **0** (2 probes: unknown driver, unpinned-after-unpin) |
| `benign_admission_accept_count` | **2 / 2** |
| `payload_flag_categories_seen` | **5 / 5** |
| `determinism_diffs` | **0** (trace records byte-identical, chain digest equal) |
| `trace_records` / `trace_digest_hex` | 8 / `cefd38f1b7bb0293cc7869edd1cf761928058a98601e7c574e193ad29c248434` |

The gate script self-test plants 16 malformed reports (accepted changed
description, accepted payload, accepted unpinned description, zero payload
categories, broken determinism, zero trace digest, non-finite metric, missing
metric, failed fixture, ...) and confirms every one is rejected.

## Honest caveats

- **Lexical, not semantic.** The scanner implements OWASP MCP03's five static
  indicators. It does not catch paraphrased, translation-obfuscated,
  base64/Unicode-escaped, or semantically implied instructions. It is a
  high-precision fail-closed filter, not a complete prompt-injection detector.
- **Trusted pin store assumed.** The digest pin only helps if the pin registry
  itself is protected from tampering. In-memory pins live for the engine
  lifetime; durable pins / approval workflow are caller-owned.
- **Config can weaken the defense.** `scan_payload=false` disables the
  scanner and `allow_repin=true` lets an explicit caller replace a pinned
  digest. Keep both at their defaults for untrusted driver sources.
- **No live CLI hook yet.** The module is not wired into `src/wubu_os_main.c`
  in this lane. The merge train should initialize one engine per session,
  call `pin` for a newly approved driver description and `admit` for every
  subsequent description returned by `tools/list` before the description
  enters model context, and export the trace for wizard training. Until that
  wiring lands, `scripts/wubu_plumber_check.py` will report this module as
  unwired (`Gate AS` on the merge train).
- **Not independently red-team audited.** This is a deterministic unit/gate
  lane validated on CPU fixtures, not evidence of runtime effectiveness
  against a live malicious MCP server.
- **Adjacent scope intentionally untouched.** Skill admission, fetched-content
  checks, sender authentication, and principal identity remain in their own
  lanes.

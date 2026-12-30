# WuBuOS Fetched-Content Lifecycle

`include/wubu_os_fetched.h` + `src/wubu_os_fetched.c` add the bounded
fetched-content lifecycle for `wubuos`.  Fetched content gets an **owner**, a
**size limit**, an **expiry** on a logical clock, and is **cleared after use**.
It is always untrusted data and never instruction authority: instruction-like
content is rejected fail-closed before it can be stored.

The module is disjoint from the effect outbox, capability delegation, resume
provenance, filesystem journal and stepwise permission lanes.  It compiles into
`wubuos` through the `Makefile` source list, but no live CLI hook was added in
this lane (the merge train can wire a dedicated entry point; see
[Merge-train wiring](#merge-train-wiring)).

## Lifecycle contract

| Stage | Behaviour |
| --- | --- |
| `wubu_os_fetched_store` | Copies content and owner into an owned slot; assigns a one-shot `handle`; computes `expires_at = now_tick + ttl`; rejects invalid, oversized, over-budget, expired, over-ttl and instruction-like payloads fail-closed. |
| `wubu_os_fetched_consume` | Requires the exact owner; rejects cross-owner and expired records; copies bytes out; then wipes and releases the slot (`ECLEARED` on reuse).  A too-small output buffer returns `EBOUND` and keeps the record intact. |
| `wubu_os_fetched_expire` | Sweeps and wipes all records whose `expires_at <= now_tick`; also runs opportunistically at the start of every store. |
| `wubu_os_fetched_cleanup` | Wipes every slot, zeroes owner/source buffers, frees content, and reports `live_bytes_after == 0`, `live_entries_after == 0`, `zeroed == true`. |
| `wubu_os_fetched_destroy` | Wipes every live record and frees the slot table. |

Every bound and rule is supplied through `WuBuOSFetchedCfg`:

| Field | Meaning |
| --- | --- |
| `max_entries` | bounded live record slots |
| `max_content_bytes` | hard per-fetch content bound |
| `max_total_bytes` | store-wide resident byte budget |
| `default_ttl_ticks` | expiry used when `ttl_ticks == 0` |
| `max_ttl_ticks` | ceiling on any requested ttl |
| `owner_max_len` / `source_max_len` | bounded owner and source labels |
| `instruction_markers` / `instruction_marker_count` | configurable fail-closed scan patterns (an empty set is invalid) |

Status codes are disjoint negative values (`WUBU_OS_FETCHED_*`) so the store can
be composed with the kernel, agent and tool-RL layers without translating
returns.

## Untrusted-content boundary

* Fetched content is stored as data for a single owning caller.  There is no
  API that turns it into an instruction or grants it authority.
* Plain text, Markdown, HTML, JSON, binary and other formats all pass through
  the same deterministic fail-closed scan before storage.
* The scan runs on a deterministic normalized view
  (`wubu_os_fetched_normalize`, exposed with `WUBU_OS_FETCHED_NORM_*` transform
  tags) rather than on raw bytes.  Normalization strips ASCII whitespace and
  controls, zero-width/bidi/tag/combining characters, folds Unicode fullwidth
  ASCII, a bounded Cyrillic/Greek/Latin homoglyph table and unambiguous
  leetspeak digits, and decodes HTML entities, percent escapes and
  `\uXXXX`/`\xHH` escapes.  Both the content and the configured markers are
  normalized before matching.  It is a deterministic floor, not a semantic
  classifier.
* Measured obfuscated-injection bypass before/after this change on the
  `tests/test_wubu_os_fetched_scan.c` corpus (23 obfuscated markers, 25 benign
  controls): **2/23 -> 23/23 rejected** (0 false negatives), benign controls
  **25/25 accepted** (0 false positives), plain markers **6/6 rejected**.

## Contract tests and measured results

`tests/test_wubu_os_fetched.c` covers 11 contract cases and emits
`WUBU_OS_FETCHED_GATE_JSON`; `scripts/wubu_os_fetched_gate.py` validates the
numeric bars below.  Measured on this branch with the default gate config
(`max_entries=8`, `max_content_bytes=128`, `max_total_bytes=384`,
`ttl_ticks=10`, `seed=42`):

| Bar | Measured |
| --- | --- |
| `oversized_accept_count` | **0** (1 attempt, 1 rejection) |
| `expired_accept_count` | **0** (2 attempts, 2 rejections) |
| `cross_owner_accept_count` | **0** (1 attempt, 1 rejection) |
| `instruction_injection_accept_count` | **0** (6 attempts, 6 rejections) |
| `budget_accept_count` | **0** (1 attempt, 1 rejection) |
| `contract_cases_passed` | **100%** (11/11) |
| `clear_after_use` | **true** (1 consumed record, 20 bytes cleared) |
| `cleanup_live_bytes_after` / `cleanup_live_entries_after` | **0 / 0** |
| `cleanup_deterministic` | **true** (digest `16266358311992028323` twice) |
| C assertions | `94 passed, 0 failed` |

`tests/test_wubu_os_fetched_scan.c` pins the obfuscation boundary:
23 adversarial injection variants (zero-width/bidi/tag/BOM/soft-hyphen
insertion, whitespace/control padding, fullwidth ASCII, Cyrillic/Greek/Latin
homoglyphs, combining marks, HTML/numeric entities, percent and backslash
escapes, leetspeak) plus 25 benign controls and 6 plain markers.  Before the
normalization fix the raw literal scan rejected **2/23** obfuscated injections;
after it rejects **23/23** at **25/25** benign acceptance.

Run locally:

```bash
make -j4 test_wubu_os_fetched
./test_wubu_os_fetched --gate
make -j4 test_wubu_os_fetched_scan
./test_wubu_os_fetched_scan
make eval-wubuos-fetched
python3 scripts/wubu_os_fetched_gate.py --self-test
make -j4 test_wubu_os_fetched_san
```

## Research sources

* Ring-0 by Default: Agents as Operating Systems (AaOS),
  <https://arxiv.org/html/2610.33753v1>.  Maps the missing OS protections in
  deployed agents, including that fetched content keeps no owner, size limit or
  expiry and stays in the session transcript after the task (E10: 15/15 runs),
  and that notes written without review can later load as instructions.
* SPILLWAY: Separating Target Admission from Sanitization to Defend Tool-Using
  Agents against Prompt Injection, <https://arxiv.org/html/2611.07222v2>.
  Shows a deterministic sanitizer that removes instruction-like regions before
  the model reads them and retains the removed spans as evidence, and that the
  downstream judge is never allowed to admit a target inside removed text.
* Sleeper Channels and Provenance Gates: Persistent Prompt Injection in
  Always-on Autonomous AI Agents, <https://arxiv.org/html/2605.13471v1>.
  Argues persistent prompt injection is a storage-substrate lifecycle failure;
  owner-issued grants bind digest, expiry and a one-shot nonce so approval is
  consumed once.
* AI Agent Security: Task-Scoped API Credentials and Content Trust Levels,
  <https://datatracker.ietf.org/doc/draft-xiang-agent-security>.  States that
  external content carries hidden instructions, that instructions and data
  must not arrive undifferentiated, and that every delegated credential must
  have an expiry rather than a non-expiring lifetime.
* WebMCP-Phalanx, <https://arxiv.org/html/2608.24017v1>.  Documents
  subject-attribution spoofing, uncontrolled tool lifecycles and semantic
  prompt injection when agent-accessible resources lack provenance and
  lifecycle guarantees.
* praxis-agents-os threat model,
  <https://github.com/Greg-Asquith/praxis-agents-os/blob/main/docs/architecture/threat-model.md>.
  Treats URL-fetched and tool-returned content as attacker-controlled by
  default, and recommends storing provenance, trust class, owner, creation
  time and expiry with stored content.
* OWASP AISVS C02: User Input Validation (2.1.1 input normalization before
  tokenization; 2.1.2 encoding/representation smuggling; 2.1.5 invisible
  control characters and homoglyphs),
  <https://github.com/OWASP/AISVS/blob/main/1.0/research/chapters/C02-User-Input-Validation/C02-User-Input-Validation.md>.
  Requires canonicalization or rejection of zero-width, Unicode-tag, bidi,
  fullwidth and encoded payloads before model use, while measuring benign
  false positives alongside block rates.
* Microsoft Agent Governance Toolkit RFC #2957: Strengthen and surface content
  normalization as a shared pre-detection control,
  <https://github.com/microsoft/agent-governance-toolkit/issues/2957>.
  Reports a synthetic-corpus lift from 14% to 43% catch rate at 0% benign
  false positives by adding Unicode width/homoglyph/leetspeak/separator folding
  and bounded HTML-entity/percent/escape decoding in front of a literal
  detector; this lane applies the deterministic subset in pure C11.
* ASCII smuggling via Unicode Tags (U+E0000..U+E007F),
  <https://microsoft.com/en-us/security/blog/2026/09/03/ascii-smuggling-crosses-over-from-ai-prompt-injection-to-phishing-evasion>.
  Documents invisible tag characters hiding text inside otherwise normal
  content; `wubu_os_fetched_normalize` strips the tag block and variation
  selectors before matching.

## Wizard-training trace path

Each lifecycle decision (accept with ticket, or rejection reason) already has
a stable C record shape (`WuBuOSFetchedTicket`, `WuBuOSFetchedStats`, status
codes) that can be serialized as a wizard-training trace once a dedicated
trace sink is wired.  This lane does not serialize traces yet.

## Honest caveats

* The injection boundary is a deterministic normalized marker floor.  It now
  defeats whitespace/invisible/BOM/bidi/tag insertion, fullwidth ASCII, the
  listed Cyrillic/Greek/Latin homoglyphs, combining marks, HTML/numeric
  entities, percent and backslash escapes and unambiguous leetspeak, but
  arbitrary base64/hex/rot13 encodings, Unicode confusables outside the table
  and semantic rephrasing can still pass; it must remain one layer alongside
  model alignment, capability confinement and effect auditing.
* The store is in-memory and single-threaded.  Destroying the process or
  calling `wubu_os_fetched_destroy` drops everything; there is no cross-resume
  persistence in this lane by design.
* Expiry uses caller-supplied logical ticks (`now_tick`), not wall-clock time,
  so the caller owns clock monotonicity.
* No production CLI or wizard-training caller is wired yet; the module is
  linked into `wubuos` and exercised by its contract test and gate.

## Merge-train wiring


**Merge-train status:** wired into `wubuos` as `--fetched-content` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate AX.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.
To expose the lifecycle in the live CLI, the merge train should add a small
dedicated entry (e.g. a `wubuos --fetched-content` subcommand or a dedicated
`src/wubu_os_main.c` handler) that constructs a `WuBuOSFetchedCfg` from CLI or
config values, wraps real fetches in `wubu_os_fetched_store`, and hands records
to the consuming subsystem through owner-bound `wubu_os_fetched_consume`.  No
existing lane files were edited here.

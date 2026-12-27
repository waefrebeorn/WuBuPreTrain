# WuBuOS Tool-Schema Contract Enforcement

`include/wubu_os_schema_contract.h` + `src/wubu_os_schema_contract.c`
implement fail-closed tool-schema contracts for tool-using `wubuos` agents. A
tool schema is compiled into an immutable contract and pinned with a SHA-256
digest at admission. After pinning:

- a live schema whose digest differs from the pinned digest is rejected
  (`WUBU_OS_SCHEMA_ECHANGED`);
- a tool call whose arguments violate the pinned contract is rejected
  (`WUBU_OS_SCHEMA_EVIOLATION`);
- a schema whose natural-language text embeds an instruction payload is
  rejected (`WUBU_OS_SCHEMA_EINSTRUCTION`);
- an unpinned engine or a tampered pinned contract is rejected.

Every decision is recorded in an ordered, chained in-memory trace with an
optional NDJSON journal so the decisions can be reused as wizard-training
traces. The module does not reimplement driver-description admission, skill
admission, or fetched-content checks; it is a pure contract layer called by a
tool dispatcher.

## Requirement map

| Requirement | Where |
| --- | --- |
| Pin a tool schema contract at admission | `wubu_os_schema_contract_admit`, `wubu_os_schema_contract_compile` |
| Changed schema after pinning fails closed | `wubu_os_schema_contract_check_schema`, `wubu_os_schema_contract_validate_call` (SHA-256 digest comparison) |
| Arguments that violate the pinned schema fail closed | `wubu_os_schema_contract_validate_call` (required, unknown, type, enum, bounds, duplicate, count) |
| Schema with an embedded instruction payload fails closed | `wubu_os_schema_contract_scan_text` / `_scan_spec` invoked from compile, admission and call paths |
| Deterministic decision trace | `WuBuOSSchemaDecision` ring + FNV-1a chain digest; optional NDJSON journal |
| Contract regression gate | `tests/test_wubu_os_schema_contract.c`, `scripts/wubu_os_schema_contract_gate.py`, `make eval-wubuos-schema-contract` |

## Research basis

Researched online with Keenable before design:

- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Analyzes deployed agents as operating systems and observes that tool
    schemas act as natural-language contracts that cannot be formally checked,
    and that a driver's description can change after installation (tool
    poisoning). Its reference-monitor argument is that enforcement must sit
    outside the model and be non-bypassable, tamper-proof and verifiable
    rather than expressed as prompt text.
- **JSON Contracts** — <https://github.com/json-contracts/json-contracts>
  - Treats contracts as a schema registry plus validator: the agent produces
    JSON and the validator accepts or rejects it against the contract. It
    does not generate the structured output itself.
- **NeMo Guardrails tool-call validation rail** —
  <https://github.com/nvidia-nemo/guardrails/blob/develop/docs/configure-rails/guardrail-catalog/tool-calling.mdx>
  - Demonstrates fail-closed tool-call validation: an allowlisted tool plus
    arguments satisfying the declared JSON Schema, an outright block when the
    declared schema itself is invalid, and a structured reason that names the
    failing schema keyword without echoing argument values. Also notes that
    argument validation covers JSON Schema and not other dialects.
- **Schema-First Tool Contracts for AI Agents That Fail Closed** —
  <https://negiadventures.github.io/blog/schema-first-tool-contracts.html>
  - Practical schema-first checklist used here: reject unknown fields unless
    explicitly allowed, validate before execution, return structured reasons,
    and log decisions with execution outcomes.

Techniques kept for WuBuOS (compounding into wizard training):

- One canonical contract representation compiled once and pinned by digest;
  schema drift is a mechanical digest comparison.
- Structured denial reasons per field (missing, unknown, type, enum, bounds,
  duplicate, count, tool mismatch) so a trace can be paired with outcomes.
- Explicit instruction-payload rejection on schema text before the schema can
  be pinned or used.
- A chained deterministic decision trace and NDJSON journal.

Techniques deliberately not imported:

- A full JSON Schema engine or remote validator dependency. The C module
  models the bounded subset described below; the caller converts the JSON
  schema into `WuBuOSSchemaSpec`.
- A model-based reviewer for instruction payloads. Detection is a
  deterministic phrase/delimiter/control-byte scan so the decision is
  reproducible and testable; semantic paraphrase detection remains a caveat.

## Design

### Contract model and canonical digest

`WuBuOSSchemaSpec` describes a tool:

- identifier-validated tool `name` and a bounded `description`;
- `additional_properties_allowed` (strict false in the test suite);
- an array of `WuBuOSSchemaFieldSpec` fields, each with a name, description,
  type (`string`, `integer`, `number`, `boolean`, `enum`), `required` flag,
  optional string length bounds, optional numeric value bounds, and for enums
  a list of string values.

`wubu_os_schema_contract_compile` validates the shape (identifiers, unique
field and enum names, consistent bounds, finite numeric bounds, enum-only
bounds discipline), rejects instruction payloads, sorts fields by name and
enum values by byte order, and computes a SHA-256 digest over the canonical
representation. The digest covers the tool name, description,
`additional_properties_allowed`, field count, every field's metadata and
bounds, and every enum value. String length bounds are measured in bytes.

### Pinning and drift detection

`wubu_os_schema_contract_admit` compiles the schema and, if the engine is not
yet pinned, stores a private deep copy and its digest. Re-admitting the exact
same schema is idempotent. A different schema after pinning fails closed with
`WUBU_OS_SCHEMA_ECHANGED`. Before every admission re-check, schema check and
call validation, the engine re-derives the digest of its pinned copy; an
in-memory mutation fails closed with `WUBU_OS_SCHEMA_ETAMPER`.

`wubu_os_schema_contract_check_schema` compiles the live schema, scans it for
an instruction payload, and compares its canonical digest to the pinned
digest.

### Argument validation

`wubu_os_schema_contract_validate_call` is the primary gate. It:

1. requires a pinned, untampered contract;
2. compiles the live schema and rejects an instruction payload or a changed
   digest before looking at arguments;
3. requires the call's tool name to match the pinned tool;
4. rejects an argument count above `cfg.max_args` and a null argument array
   with a nonzero count;
5. rejects malformed or duplicate argument keys;
6. verifies every required field is present;
7. rejects unknown fields unless `additional_properties_allowed` is set;
8. checks declared (or enum) types, enum membership, string length bounds,
   finite numbers and numeric value bounds.

Failures always return `WUBU_OS_SCHEMA_EVIOLATION` (or the more specific
`WUBU_OS_SCHEMA_ECHANGED`, `WUBU_OS_SCHEMA_EINSTRUCTION`,
`WUBU_OS_SCHEMA_EUNPINNED`, `WUBU_OS_SCHEMA_ETAMPER`) and never execute the
tool.

### Instruction-payload rejection

`wubu_os_schema_contract_scan_text` rejects:

- disallowed control bytes other than tab/newline/carriage return;
- role/framing delimiters such as chat-template markers and system/instruction
  banners;
- a documented table of imperative prompt-injection phrases (for example
  paraphrases that tell a model to ignore prior instructions, reveal a system
  prompt, bypass safety rules or silently execute a command).

`wubu_os_schema_contract_scan_spec` applies the scan to the tool description,
each field description and each enum value. The scan runs before the schema
can be pinned.

### Decision trace and journal

Each admission, schema verification and call validation appends a
`WuBuOSSchemaDecision` to a bounded ring (`cfg.trace_capacity`) and updates an
FNV-1a chained digest. A decision carries the monotonic sequence, phase, verdict,
denial reason, offending field index, candidate and pinned digest prefixes,
argument-list digest and chain value. When `cfg.journal_enabled` is set, the
same record is appended as one NDJSON line to `cfg.journal_path`:

```json
{"seq":0,"phase":"admit","verdict":"allow","reason":"ok","field":-1,"schema":"...","pinned":"...","args":"...","chain":"..."}
```

Journal write failure is reported as `WUBU_OS_SCHEMA_EJOURNAL` and counted in
the statistics.

## Measured results

Environment: CPU-only container, GCC `-std=c11 -Wall -Wextra -Werror`,
contract suite `./test_wubu_os_schema_contract --gate`.

| Metric | Measured | Bar |
| --- | --- | --- |
| `contract_cases_passed / total` | **49 / 49 (100.0%)** | 100% |
| `changed_schema_accept_count` | **0** (6 changed-schema attempts, 6 rejected) | == 0 |
| `schema_violation_accept_count` | **0** (14 violation attempts, 14 rejected) | == 0 |
| `instruction_schema_accept_count` | **0** (5 instruction attempts, 5 rejected) | == 0 |
| `benign_calls_allowed` | **2** | >= 1 |
| `trace_records` | **25** | >= 20 |
| `journal_records / journal_file_records` | **4 / 4** | equal |
| `trace_digest` | **`fd932637084e0777`** | non-zero |
| `determinism_diffs` | **0** | == 0 |
| `finite` | **true** | true |

Planted fixtures exercised: pin contract, benign call allowed, changed schema
rejected (description, field type, string bounds, enum set, added field, plus
a full call with a changed schema), instruction payload rejected in tool
description, field description, enum value, special-token framing and a call
time schema swap, pinned-contract tamper rejected, unpinned rejected, tool
name mismatch, duplicate argument, missing required field, unknown field,
type mismatch, enum mismatch, bounds, null argument array, journal trace
recorded and bounded trace ring.

Verification run in this worktree:

- `make -j4 all && make -j4 fast` — clean (0 warnings under `-Werror`).
- `make -j4 test_wubu_os_schema_contract` — 49/49 contract cases, all bars met.
- `make -j4 test_wubu_os_schema_contract_san` — ASan + UBSan + LSan clean
  (0 leaks, 0 UB); the gate passes against the sanitizer binary.
- `./scripts/check_all_headers.sh --json` — `ok: true`, 56/56 public headers
  compile standalone and together.
- `make -j4 eval-wubuos-schema-contract` — gate PASS
  (`obj/gate/wubuos_schema_contract_gate.json`).
- `python3 scripts/wubu_os_schema_contract_gate.py --self-test` — 22 planted
  failures rejected.

Example gate output:

```
gate-schema-contract PASS: cases=49/49 changed_accept=0 violation_accept=0 instruction_accept=0 journal=4
```

## Integration and merge-train wiring

`src/wubu_os_schema_contract.c` is compiled into the shared library (`SRCS`)
and is available to `wubuos` / `wubuos_fast`. `src/wubu_os_main.c` was
intentionally **not** edited in this lane because it is owned by the running
CLI lanes.

To wire it into the live `wubuos` tool dispatcher on the merge train:

1. Parse each advertised tool schema (and the live schema at call time) into
   a `WuBuOSSchemaSpec` and `WuBuOSSchemaFieldSpec` array.
2. At session or tool-registry admission, call
   `wubu_os_schema_contract_admit(engine, spec, &decision)`. Refuse the tool
   when the result is not `WUBU_OS_SCHEMA_OK`.
3. Before dispatching every tool call, call
   `wubu_os_schema_contract_validate_call(engine, live_spec, tool_name, args,
   arg_count, &decision)`. Execute the tool only when the result is
   `WUBU_OS_SCHEMA_OK`.
4. Export or append the `WuBuOSSchemaDecision` trace alongside the tool
   outcome for wizard distillation; keep existing driver-description, skill
   and fetched-content checks in their own lanes.
5. Add the gate call to the merge train's regression runner (this lane did not
   edit `scripts/wubu_regression_eval.sh` to avoid conflicting with the
   single merge train).

## Honest caveats

- **Bounded schema subset.** This is not a complete JSON Schema
  implementation: it supports string/integer/number/boolean/enum fields,
  required fields, length/value bounds, an explicit additional-properties
  flag and duplicate/count checks. The caller converts provider JSON schemas
  into the C spec; provider-specific dialect features are outside this gate.
- **Heuristic instruction scanner.** Detection is a deterministic
  phrase/delimiter/control-byte scan, not a semantic classifier. A novel
  paraphrase can evade it, and a benign description containing a scanned
  phrase will be rejected (fail closed). The scanner runs outside the model,
  so it does not depend on model compliance.
- **String bounds are byte lengths.** Multi-byte UTF-8 text is measured in
  bytes, not code points.
- **Synthetic fixtures.** The measured numbers are deterministic contract
  counts on constructed schemas, not an attack-success rate on a deployed
  agent. No independent red-team audit has been run on this module yet.
- **Trusted in-process digest.** The SHA-256 check detects mutation of the
  pinned copy through the engine's API. A host process that can rewrite both
  the pinned contract and its digest is outside this layer's threat model.
- **No live CLI hook in this lane.** `wubuos` wiring is documented above and
  belongs on the merge train; the lane deliberately avoided the occupied CLI
  entry points.

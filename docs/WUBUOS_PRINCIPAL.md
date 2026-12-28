# WuBuOS Agent Principal Identity & Effect Attribution

`wubuos` now gives the agent **a principal of its own**. Every side-effecting
operation (an *effect*) must be attributed to a caller-supplied principal, and
the attribution is enforced fail-closed: an effect that presents no principal, a
different principal than the caller is bound to, or a forged principal is
denied. Each allow/deny decision is appended to a deterministic SHA-256
chained trace that can be replayed later as a wizard-training signal.

The motivating gap comes from *Ring-0 by Default: Agents as Operating Systems
(AaOS)*, which observes that the agent currently has no principal of its own,
tool schemas are natural-language contracts, and the agent writes its own audit
log (Section 4.5). This lane takes one step toward closing that gap without
duplicating adjacent work: it does **not** reimplement capability delegation,
a permission monitor, sender authentication, or skill admission.

## Design

### Principals
A principal is a stable identity with a 1-based handle, a name and a kind:

| Kind | Meaning |
| --- | --- |
| `WUBU_OS_PRINCIPAL_KIND_AGENT` | the agent's own principal (distinct from a human or service account) |
| `WUBU_OS_PRINCIPAL_KIND_SERVICE` | a backing service principal |
| `WUBU_OS_PRINCIPAL_KIND_USER` | a delegating human principal |
| `WUBU_OS_PRINCIPAL_KIND_SYSTEM` | a host/runtime principal |

Principals are registered into an engine (`wubu_os_principal_register`). Names
must be unique and non-empty; the registry is bounded by
`WuBuOSPrincipalCfg.max_principals`.

### Effect attribution
An effect is attributed with a `WuBuOSPrincipalClaim`:

```c
typedef struct {
    uint32_t principal_id;                        /* 0 = unset / none        */
    char     principal_name[WUBU_OS_PRINCIPAL_NAME_MAX];
    uint32_t effect;                              /* effect code             */
    uint64_t nonce;                               /* per-effect replay token */
    uint8_t  tag[WUBU_OS_PRINCIPAL_TAG_BYTES];    /* HMAC attestation tag    */
} WuBuOSPrincipalClaim;
```

The engine binds one active caller principal (`wubu_os_principal_bind`).
`wubu_os_principal_claim_issue` mints an attested claim for a registered
principal; the tag is `HMAC-SHA256(root_key, domain || id || kind || name ||
effect || nonce)`. `wubu_os_principal_authorize` recomputes that tag and
compares it in constant time, then compares the authentic identity against the
bound caller principal.

### Fail-closed decision table

| Condition | Verdict | Reason | Return |
| --- | --- | --- | --- |
| claim is NULL / `principal_id == 0` / empty name | DENY | `missing` | `WUBU_OS_PRINCIPAL_EMISSING` |
| principal id not registered | DENY | `forged` | `WUBU_OS_PRINCIPAL_EFORGED` |
| claim name differs from the registered name | DENY | `forged` | `WUBU_OS_PRINCIPAL_EFORGED` |
| attestation tag mismatch (tampered tag, replayed effect/nonce, foreign key) | DENY | `forged` | `WUBU_OS_PRINCIPAL_EFORGED` |
| no caller principal bound | DENY | `missing` | `WUBU_OS_PRINCIPAL_EMISSING` |
| authenticated principal != bound principal | DENY | `mismatch` | `WUBU_OS_PRINCIPAL_EMISMATCH` |
| authenticated principal == bound principal | ALLOW | `match` | `WUBU_OS_PRINCIPAL_OK` |

Every outcome is appended in order to the decision trace (bounded ring buffer)
and to an optional NDJSON journal
(`{"seq","claimed","bound","effect","nonce","verdict","reason","chain"}`), even
when the claim is missing or forged. The chain is
`SHA-256(prev_chain || canonical(decision))`, so a replay over the same inputs
produces the same digest.

### Configuration
Nothing is compiled in. `WuBuOSPrincipalCfg` carries `max_principals`,
`trace_capacity`, `trace_path`, `trace_enabled`, `sync_on_write`, and the root
attestation key. A configuration without a non-zero root key fails closed with
`WUBU_OS_PRINCIPAL_ENOKEY`; the default config leaves `has_root_key = false`.

## Measured Results

Run on this worktree (standard `-O2` build and the ASan+UBSan+LSan build both
measured; digests match):

| Metric | Value | Bar |
| --- | --- | --- |
| `contract_cases_passed / contract_cases_total` | `60 / 60` (100%) | 100% |
| `missing_principal_accept_count` | `0` | `== 0` |
| `mismatched_principal_accept_count` | `0` | `== 0` |
| `forged_principal_accept_count` | `0` | `== 0` |
| `missing_principal_attempts` | `6` | `>= 6` |
| `mismatched_principal_attempts` | `3` | `>= 3` |
| `forged_principal_attempts` | `5` | `>= 5` |
| `benign_allowed` | `2` | `>= 1` |
| `determinism_diffs` | `0` | `== 0` |
| `journal_records / journal_file_records` | `15 / 15` | equal |
| `trace_digest` | `5223616396701617194` | non-zero |
| gate self-test (`--self-test`) | PASS | planted failures rejected |

Commands:

```bash
make -j4 test_wubu_os_principal
python3 scripts/wubu_os_principal_gate.py --binary ./test_wubu_os_principal
python3 scripts/wubu_os_principal_gate.py --self-test
make -j4 test_wubu_os_principal_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_wubu_os_principal_san
```

The gate (`scripts/wubu_os_principal_gate.py`) enforces the numeric bars above
from the C suite's `WUBU_OS_PRINCIPAL_GATE_JSON` report and fails on any missing
metric, non-finite value, sanitizer marker, or unmet fixture.

## Integration note for the merge train

No live CLI hook is added in this lane (it intentionally leaves
`src/wubu_os_main.c` untouched to stay disjoint from the running lanes). To
surface the principal in the `wubuos` CLI, the merge train can add a small
dedicated entry (for example `--principal-demo`) that initializes an engine
from CLI-provided values (capacity and key) and prints the decision trace, or
call `wubu_os_principal_authorize` from the effect-emission path before an
effect executes. The intended usage is:

1. `wubu_os_principal_register` the agent's own principal (and any user/service
   principals it may act for).
2. `wubu_os_principal_bind` the caller's principal for the execution context.
3. `wubu_os_principal_claim_issue` a claim for each effect and pass it to
   `wubu_os_principal_authorize`; execute only on `WUBU_OS_PRINCIPAL_OK`.
4. Export the decision trace as part of the wizard-training dataset.

`eval-wubuos-principal` is the Make target for the contract suite + gate.

## Sources researched

- *Ring-0 by Default: Agents as Operating Systems (AaOS)*,
  https://arxiv.org/html/2610.33753v1 — records that the agent has no principal
  of its own and that tool schemas are natural-language contracts.
- NIST, *Design Tenets for Agent Identity Management Systems*,
  https://nist.gov/blogs/cybersecurity-insights/design-tenets-agent-identity-management-systems
  — distinct agent identification (Tenet 01) and cryptographically linked
  delegation (Tenet 02).
- CSA, *Who Did That? Agent Action Attribution as an Audit Obligation*,
  https://labs.cloudsecurityalliance.org/research/csa-research-note-agent-action-attribution-audit-obligations
  — four-part attribution record (agent identity, principal, authority, action).
- IETF, *draft-sharif-agent-audit-trail-11*,
  https://datatracker.ietf.org/doc/html/draft-sharif-agent-audit-trail-11 —
  mandatory `principal` field and hash-chained audit records.
- Google Cloud, *Agent Identity overview*,
  https://docs.cloud.google.com/iam/docs/agent-identity-overview — dedicated
  agent principal distinct from human and service accounts.

## Honest caveats

- **Symmetric attestation key.** The root key is caller-supplied in
  `WuBuOSPrincipalCfg` and lives in process memory. Anything that can read the
  key can mint valid claims; this module is not a hardware root of trust and
  does not provide cross-host non-repudiation.
- **No delegation chain.** This lane binds an effect to the agent's own
  principal. Verifying a delegation chain from a human operator (signer,
  attenuation, scope) is deliberately out of scope and belongs to the adjacent
  capability-delegation lane.
- **Audit trail locality.** The decision trace and NDJSON journal are written
  by the same process. The SHA-256 chain makes ordering tampering detectable if
  a trusted copy of the digest is retained separately, but a writer that can
  rewrite both the file and the digest can rewrite the history.
- **Not a permission monitor or sender authenticator.** It answers "who is this
  effect attributed to?" — not "is this sender authentic?" or "is the tool
  allowed?". Those are separate lanes.
- **Measured on this worktree only.** The numbers above are from the standard
  and sanitizer builds of `test_wubu_os_principal`; full regression/sanitizer
  sweeps belong to the single merge train.

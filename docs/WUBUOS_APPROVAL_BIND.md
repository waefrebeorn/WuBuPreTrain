# WuBuOS Effect-Bound Approval Binding for Irreversible Effects

`include/wubu_os_approval_bind.h` + `src/wubu_os_approval_bind.c` implement a
commit-boundary approval predicate for `wubuos`. An irreversible effect is
supplied as an explicit `WuBuOSApprovalEffect` descriptor. The descriptor is
canonicalized and SHA-256 hashed, and an approval is bound to that exact digest
plus a named approver, a policy digest, a one-time nonce, a validity window and
an HMAC-SHA256 tag. A release adapter is invoked **only** after the binding
succeeds; every failed approval leaves the effect unreleased and is recorded as
a fail-closed deny in a deterministic decision trace.

The module deliberately does not reimplement the irreversible-effect outbox,
stepwise permissions, the permission monitor, effect transactions or principal
identity. It is a narrow predicate that an existing outbox/commit adapter calls
immediately before executing the consequential effect.

## Catalog mapping

| Catalog id | Requirement | Where |
| --- | --- | --- |
| WUBU-0818 | Bind an approval to the digest of one exact irreversible effect | `wubu_os_approval_effect_digest`, `wubu_os_approval_issue`, `wubu_os_approval_authorize` |
| WUBU-0818 | Reject an approval for a different effect, a reused approval, a tampered approval, an expired approval and a missing approval | `wubu_os_approval_commit` (reason codes `MISMATCH`, `REUSED`, `TAMPERED`, `EXPIRED`, `MISSING`) |
| WUBU-0818 | Do not release the effect when approval fails | `wubu_os_approval_commit` invokes `release_fn` only after a successful binding |
| WUBU-0818 | Deterministic decision trace usable later as wizard-training traces | `WuBuOSApprovalDecision` ring + FNV-1a chained digest + optional NDJSON `journal_path` |
| WUBU-0818 | Docs with measured results, source URLs and honest caveats | this document |

## Research basis

Researched with Keenable (`keenable search` / `keenable fetch`) before design on
binding human or policy approval to the digest of one irreversible agent
effect, plus the adjacent AaOS source:

- **Approve What, Exactly? Effect Binding and Trusted Rendering for Agent
  Step-Up Authorization** — <https://arxiv.org/html/2610.21063v1>
  - Defines an approval as a second factor only when the agent cannot produce
    it and when it commits to exactly the action that executes. Canonicalizes a
    tool call into an effect descriptor Δ with digest h = H(JCS(Δ)); a passkey
    assertion signs a challenge that commits to h; execution is limited to the
    stored descriptor. Reports that unbound approvals allow substitution,
    replay and grant stretching (12 attack classes, 27,108 scripted trials and
    609 AgentDojo attack pairs) and that the attacked properties are P2 effect
    binding, P3 single use / expiry, P5 receipts and P7 approval flooding.
- **Guarded Commits: Transactional Human Approvals for LLM Workflows** —
  <https://arxiv.org/html/2610.00037v1>
  - Makes approval a workflow-state record checked at commit rather than a log
    line: binds the resolution record to artifact identity, policy version and
    executed path; failed checks block the action; a reused decision requires a
    fresh derived record. Reports fault-injected plan validation and replay over
    271,035 public workflow traces.
- **Authorization Receipts for High-Risk Agent Actions (EMILIA Protocol,
  IETF draft-schrock-ep-authorization-receipts-06)** —
  <https://www.ietf.org/archive/id/draft-schrock-ep-authorization-receipts-06.html>
  - Binds a named, accountable human approver to one exact action hash under a
    policy reference, a one-time nonce and a validity window; specifies
    one-time consumption (G3), fail-closed replay rejection and execution-side
    enforcement (G6). It explicitly separates this from session-level
    authentication.
- **Ring-0 by Default: Agents as Operating Systems (AaOS)** —
  <https://arxiv.org/html/2610.33753v1>
  - Adjacent source: maps 116 OS mechanisms to agent counterparts and finds
    most protections missing, including tamper-proof audit and an external
    reference monitor. The practical take-away for this lane is that the
    approval check must sit at the commit boundary outside the model, and that
    the decision record must be independent of agent-authored text.

Techniques kept for WuBuOS (compounding into wizard training):

- One canonical effect descriptor hashed to a single SHA-256 digest; the
  approval commits to that digest (effect binding).
- Single-use nonce consumption plus a validity window (replay and staleness
  rejection).
- A typed commit predicate that blocks the action on any missing, mismatched,
  reused, tampered or expired approval; the release adapter is never called on
  failure.
- A deterministic, chained allow/deny decision trace suitable as a
  wizard-training signal about when an agent attempted an unapproved
  irreversible action.
- Trusted-rendering discipline: the approver is shown/approves the exact effect
  descriptor digest, never agent narration (the module authenticates the exact
  descriptor fields it receives).

Techniques deliberately not imported:

- Passkey / WebAuthn and an out-of-band approver device: this lane is a
  self-contained library primitive; asymmetric approver signatures can be
  layered above the same effect digest without changing the commit predicate.
- A reviewer LLM, approval UX, flood rate limiting or a global consumed-nonce
  database: those are product/runtime concerns. The module provides a bounded
  in-process replay ring and leaves policy to the caller.
- The irreversible-effect outbox, transactions, stepwise permissions,
  permission monitor and principal identity: owned by other lanes and
  intentionally out of scope.

## Design

### Effect descriptor and canonical digest

```c
typedef struct {
    uint64_t effect_id;
    uint32_t kind;
    uint32_t target_kind;
    char     target[WUBU_OS_APPROVAL_NAME_MAX];
    uint8_t  payload_digest[WUBU_OS_APPROVAL_SHA256_BYTES];
    uint64_t amount;
} WuBuOSApprovalEffect;
```

`wubu_os_approval_effect_digest` serializes the descriptor in a fixed,
deterministic field order (an 8-byte domain tag, little-endian integers, a
zero-padded fixed-width target and the 32-byte payload digest) and hashes the
result with SHA-256. Any change to an identifier, kind, target, payload digest
or amount changes the digest. The digest is what an approval binds; the effect
is never named only by a session, task or tool label.

### Approval record and HMAC tag

```c
typedef struct {
    uint64_t approval_id;                        /* one-time nonce           */
    uint8_t  effect_digest[WUBU_OS_APPROVAL_SHA256_BYTES];
    char     approver[WUBU_OS_APPROVAL_NAME_MAX];
    uint8_t  policy_digest[WUBU_OS_APPROVAL_SHA256_BYTES];
    uint64_t issued_at;
    uint64_t expires_at;                         /* exclusive upper bound    */
    uint8_t  tag[WUBU_OS_APPROVAL_MAC_BYTES];
} WuBuOSApproval;
```

`wubu_os_approval_issue` computes the effect digest, fills the record and
computes `tag = HMAC-SHA256(cfg.key, canonical approval fields)`.
`wubu_os_approval_verify_record` recomputes the tag and rejects any field
mutation. The MAC key, key length, trace/replay capacities, expiry enforcement,
maximum validity window and journal path are all `WuBuOSApprovalBindCfg`
fields; there are no embedded policy numbers.

### Commit-boundary controller

`wubu_os_approval_commit(engine, effect, approval, now, release_fn, ctx, &decision)`
evaluates, in order:

1. `approval == NULL` or an all-zero record -> `MISSING`;
2. `SHA-256(canonical(effect)) != approval->effect_digest` -> `MISMATCH`;
3. malformed record (zero nonce, empty/unterminated approver) -> `INVALID`;
4. HMAC tag mismatch (mutated field, mutated tag, wrong key) -> `TAMPERED`;
5. `now` outside `[issued_at, expires_at)` -> `EXPIRED`;
6. `approval_id` already in the consumed ring -> `REUSED`;
7. otherwise consume the nonce, mark `ALLOW`/`BOUND`, invoke `release_fn`
   exactly once and record `released = 1` only if the adapter returns 0.

Every failure returns a negative status, records `verdict=deny` with the
reason, increments `release_suppressed`, and **never invokes `release_fn`**.
A denied mismatch or expiry attempt does not consume a still-valid approval.
An approval is consumed before the release adapter runs, so a release failure
cannot be retried by replaying the same approval.

### Decision trace and journal

Every decision is appended to a bounded in-memory ring and updates an FNV-1a
chained digest over `(seq, effect_id, effect_digest[0..8), approval_id,
verdict, reason, released)`. With `cfg.journal_enabled`, one NDJSON record is
written per decision:

```json
{"seq":1,"effect_id":201,"effect_digest":"…","approval_id":9001,
 "verdict":"allow","reason":"bound","released":true,
 "chain":"…"}
```

The same operation sequence always produces the same digest, which makes the
trace usable as a deterministic wizard-training signal (for example, teaching
an agent to recognize when an action requires an exact-effect approval).

### Example

```c
WuBuOSApprovalBindCfg cfg;
wubu_os_approval_default_cfg(&cfg);
memcpy(cfg.key, key_bytes, sizeof(key_bytes));
cfg.key_len = sizeof(key_bytes);

WuBuOSApprovalEngine engine;
wubu_os_approval_init(&engine, &cfg);

WuBuOSApproval approval;
wubu_os_approval_issue(&cfg, &effect, &request, &approval);

WuBuOSApprovalDecision decision;
int rc = wubu_os_approval_commit(&engine, &effect, &approval, now,
                                 release_irreversible_effect, release_ctx,
                                 &decision);
/* release_fn ran only if rc == WUBU_OS_APPROVAL_OK. */
```

## Measured results

Fast feature verification in this worktree (`-Werror`, seed 42):

| Metric | Value |
| --- | --- |
| `contract_cases_passed` / `contract_cases_total` | 114 / 114 (100%) |
| `mismatched_approval_accept_count` | 0 (1 probe) |
| `reused_approval_accept_count` | 0 (1 probe) |
| `missing_approval_accept_count` | 0 (2 probes) |
| `tampered_approval_accept_count` | 0 (5 probes: approver, expiry, approval id, tag, wrong key) |
| `expired_approval_accept_count` | 0 (2 probes) |
| `release_on_failure_count` | 0 |
| `benign_releases` | 1 |
| `journal_records` / `journal_file_records` | 3 / 3 |
| `determinism_diffs` | 0 |
| `trace_digest` | 6262719826645070986 |
| Standard test wall time | 0.005 s |
| ASan+UBSan+LSan test wall time | 0.093 s |
| Gate wall time (incl. self-test separately) | 0.052 s |

Commands used (fast feature verification only):

```sh
make -j4 all && make -j4 fast
./scripts/check_all_headers.sh --json
make -j4 test_wubu_os_approval_bind test_wubu_os_approval_bind_san
./test_wubu_os_approval_bind --gate
./test_wubu_os_approval_bind_san
python3 scripts/wubu_os_approval_bind_gate.py --binary ./test_wubu_os_approval_bind
```

The gate's own planted-failure self-test (`--self-test`) rejects inflated
accept counts, zero attempt counts, incomplete case coverage, zero digests,
nondeterminism and failed fixtures.

## Composition at the shell effect boundary

Phase 21 Lane 32 composes this commit-boundary predicate into the persistent
shell session manager. `wubu_os_shell_session_attach_approval(session,
WuBuOSApprovalEngine *engine, const WuBuOSShellApprovalConfig *cfg)` installs
a caller-owned classifier, approver identity, policy digest and optional
validity-window bound. In `wubu_os_shell_session_run()`, after the lexical and
exec-allow checks and before `shell_exec_command()`, a command the classifier
marks irreversible gets a canonical effect descriptor from
`wubu_os_shell_build_effect()` (command, resolved cwd, configured interpreter,
task id; content-derived `effect_id`) and is passed to
`wubu_os_approval_commit()` against that exact SHA-256 effect digest. Missing,
mismatched, expired, reused, tampered or caller-config-mismatched approvals
deny with `deny_approval`, increment `WuBuOSShellStats.approval_denied`,
return `WUBU_OS_SHELL_EAPPROVAL` and never launch the interpreter.

Measured on this lane: an unapproved irreversible command was denied
(`rc=-9`, `approval_checked=1 approval_denied=1 allowed=0`); after issuing an
approval for the exact `wubu_os_shell_build_effect()` descriptor it ran
(`rc=0`, `approval_checked=2 approval_denied=1 allowed=1`). The `wubuos
--shell-cmd` CLI path does not attach the gate, so its behavior is unchanged
(no attachments = historical behavior). This is userspace policy composition,
not kernel enforcement.

## Honest caveats

- **Symmetric key.** The approver authority and the commit engine share the
  HMAC key. This proves integrity against anyone without the key, but it is not
  agent-independent MFA: an agent that can read the key could mint approvals.
  Real deployments must keep the key outside the agent's reach (credential
  confinement) or replace the tag with an asymmetric approver signature; the
  effect-digest contract stays unchanged.
- **Bounded replay ring.** `replay_capacity` bounds the retained nonce set. An
  approval whose nonce has been evicted could be accepted again; keep the
  validity window shorter than the replay horizon for the expected request
  rate, or use a durable consumed-nonce store.
- **Trusted clock is caller supplied.** `now` is passed into `authorize` and
  `commit`; expiry is only as trustworthy as that clock. The trusted-clock lane
  owns clock integrity.
- **Approver identity is authenticated only under the module key.** The
  `approver` string is covered by the tag but is not an X.509 identity, a
  passkey assertion or separation-of-duties enforcement.
- **Release outcome is delegated.** The module trusts the return value of the
  release adapter and does not itself guarantee exactly-once external effects
  or rollback; that remains the outbox/transaction lane's contract.
- **Canonicalization is custom, not RFC 8785 JCS.** The serialization is
  fixed-width and deterministic for this C descriptor; it is not a general
  JSON canonicalizer.
- **Trace chain is FNV-1a, not a cryptographic audit log.** It is intended for
  determinism and wizard-training signals; tamper-evident audit storage is a
  separate lane.
- **Not wired into the live `wubuos --shell-cmd` CLI.** This lane adds the
  library plus gate, and Phase 21 Lane 32 composes the predicate into
  `wubu_os_shell_session_run()` through an opt-in attach API. The merge train
  still needs to wire `wubu_os_approval_commit` into the irreversible-effect
  release path and expose config/CLI for the HMAC key, validity window and
  replay capacity.
- **No formal verification.** The design transfers the effect-binding,
  single-use and validity-window properties from the cited literature; this
  worktree provides contract tests and a planted-failure gate, not a Tamarin
  model.

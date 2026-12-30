# WuBuOS Independent Audit Log

`include/wubu_os_audit_log.h` + `src/wubu_os_audit_log.c` add an
append-only, tamper-evident audit log whose records are written by a recorder
that lives outside the audited agent's write authority.  Records are chained
and keyed so that an agent-authored or agent-rewritten record is rejected fail
closed; a trusted count/head anchor catches deletion, reordering and
truncation.  Verified audit decisions export as deterministic canonical JSONL
wizard-training traces.

This lane deliberately does **not** reimplement the taint log, the filesystem
journal, resume provenance or config integrity.  It adds the independent
recorder layer that those subsystems lack: the record is produced outside the
agent, chained by digest, and anchored where the agent cannot write.

The design follows the two findings below: deployed agents write their own
audit log, and a record that the audited program can rewrite is not trusted
([Ring-0 by Default: Agents as Operating Systems](https://arxiv.org/html/2610.33753v1));
audit records must be hash-chained and, above low trust levels, recorded by a
component independent of the agent
([Agent Audit Trail, draft-sharif-agent-audit-trail](https://datatracker.ietf.org/doc/html/draft-sharif-agent-audit-trail-11)).
The chain-plus-Merkle-epoch design of the
[Agent Flight Recorder](https://arxiv.org/pdf/2609.01931) informs the anchor
split between the append-only log and an external head commitment.

## Authority model

The module enforces four fail-closed boundaries:

1. **Recorder key.** Every record hash is
   `SHA-256(authority_key || tag || header_mac || body || prev_hash)` and the
   anchor is MACed with the same recorder-only 32-byte key.  An agent that
   mutates a record and recomputes the chain with an unkeyed digest still
   fails verification (`EHASH`).
2. **Agent-authored records.** `wubu_os_audit_append_agent` always returns
   `EUNAUTH`; it never writes a record and increments
   `agent_authored_rejected`.  Only `wubu_os_audit_append` (recorder path)
   can produce entries.
3. **Write-root separation.** `wubu_os_audit_validate_config` refuses a
   `log_path` or `anchor_path` that falls inside `agent_root` (`EUNAUTH`).
   `wubu_os_audit_verify_file` applies the same check to the `log_path` it is
   handed, not only to the configured one.
4. **Trusted anchor.** The anchor store holds the record count and chain head.
   Deleting, reordering, truncating or appending records behind the recorder's
   back produces a count/head/chain mismatch.  An optional external pin
   (`pin_head`, `expected_head_hash`, `expected_count`) lets the caller anchor
   the head in a third place.  The pin is **copied by value when the log
   opens**, so a caller that reuses or frees its `expected_head_hash` buffer
   after `wubu_os_audit_init` cannot change what verification compares
   against.

## Write-path hardening

The recorder is the trust root, so a party that can create entries in the
recorder directory must not be able to redirect the recorder's own writes:

* **Append is descriptor-bound.** `wubu_os_audit_append` opens the log once
  with `O_WRONLY | O_APPEND | O_NOFOLLOW | O_CLOEXEC`, then `fstat`s the
  *opened* descriptor for the expected chain size.  There is no
  `stat(path)`-then-`open(path)` window, and a symlink left at `log_path`
  fails the open (`ECONFLICT`) instead of receiving the record.
* **Atomic replace cannot follow a symlink.** The header/anchor replace
  creates `<path>.tmp.<pid>.<attempt>` with `O_CREAT | O_EXCL | O_NOFOLLOW`
  and retries the attempt number on `EEXIST`.  A symlink planted at a
  predictable temporary name can neither clobber the link target nor wedge
  the recorder; 16 blocked attempts fail closed with `EIO`.

## On-disk format

Fixed-width records, native byte order (`header 440 B + N * 480 B`):

```
header (440 bytes)
  0    magic[8]          "WUBUAUDT"
  8    header_bytes u32  440
  12   flags u32         0
  16   record_bytes u32  480
  20   reserved u32      0
  24   recorder_id[128]  NUL-padded
  152  agent_id[128]      NUL-padded
  280  principal[128]    NUL-padded
  408  header_mac[32]    SHA-256(authority_key || tag || header[0..408))

record (480 bytes)
  0    seq u64
  8    tick u64          caller-supplied logical clock (no wall clock)
  16   kind u32          event category
  20   verdict u32       allow | deny
  24   target u64        resource/action id
  32   actor[128]        audited agent id
  160  tool[64]          NUL-padded
  224  detail[192]       NUL-padded
  416  prev_hash[32]     previous record hash (genesis = zeros)
  448  hash[32]          SHA-256(authority_key || tag || header_mac || body)

anchor (80 bytes, stored beside the log in recorder storage)
  0    magic[8]          "WUBUANCH"
  8    count u64         record count
  16   head_hash[32]     chain head
  48   anchor_mac[32]    SHA-256(authority_key || tag || anchor[0..48))
```

Validation is fail-closed and ordered:

* missing/short/misaligned files → `EFORMAT` / `ETRUNC`; oversized → `EBOUND`;
* bad header magic/geometry or anchor MAC → `EFORMAT` / `EHASH`;
* recorder/agent/principal header mismatch → `EUNAUTH`;
* `seq` jump → `EDELETE`; `prev_hash` break → `EORDER`; bad record hash
  (tamper or agent rewrite) → `EHASH`;
* fewer records than the anchor → `ETRUNC`; more → `EHASH`; head mismatch →
  `EHASH`; pin mismatch → `EHASH`.

`wubu_os_audit_append` checks the on-disk file size against the in-memory
count before every append, so a log that the agent has appended to directly
fails closed (`ECONFLICT`) instead of being overwritten.

## API

| Function | Purpose |
| --- | --- |
| `wubu_os_audit_default_config` / `_validate_config` | populate and validate the recorder config (paths, identities, key, bounds, write-root separation) |
| `wubu_os_audit_init` / `_destroy` | create or verify the recorder log and anchor; load verified records |
| `wubu_os_audit_append` | recorder path: assign `seq`, chain and MAC one record, update the anchor |
| `wubu_os_audit_append_agent` | untrusted path: always refuses (`EUNAUTH`) and counts the probe |
| `wubu_os_audit_verify_file` / `_verify` | verify an existing log + anchor (optionally with an external head pin) |
| `wubu_os_audit_read_record` | read one verified record by index |
| `wubu_os_audit_export_jsonl` / `_export_fp` | emit deterministic canonical JSONL wizard-training traces |
| `wubu_os_audit_stats` | append/verify/reject counters |
| `wubu_os_audit_run_contract` | built-in contract self-check shared by tests and the gate |

All paths, identities, limits (`max_records`), the authority key, and the
optional head pin are carried by `WuBuOSAuditConfig`; there are no hardcoded
manifold constants, task identities or version-coded symbols in the module.

Each exported trace line is canonical and byte-identical across repeated
exports and across a reload:

```json
{"actor":"wubuos-agent","agent":"wubuos-agent","detail":"allow read","hash":"...","kind":1,"prev_hash":"0000...","principal":"wubuos-principal","recorder":"wubuos-recorder","schema":"wubu_audit_trace","seq":0,"target":0,"tick":100,"tool":"kv.fetch","verdict":"allow"}
```

Keys are emitted in sorted order, strings are JSON-escaped, and no wall-clock
time or pointer value enters the output.

## Contract tests and measured results

`tests/test_wubu_os_audit_log.c` is the contract suite and
`test_wubu_os_audit_log --gate` emits the machine-readable report consumed by
`scripts/wubu_os_audit_log_gate.py` (target `make eval-wubuos-audit-log`).
`tests/test_wubu_os_audit_log_hardening.c` is the numeric write-path regression
suite (`make test_wubu_os_audit_log_hardening`); all three of its counters must
be `0`.

Measured on this worktree (2026-12-29):

| Metric | Measured | Bar |
| --- | --- | --- |
| contract cases | 18 / 18 (100.0%) | 100% |
| `agent_authored_accept_count` | 0 (1 probe) | 0 |
| `agent_rewrite_accept_count` | 0 (2 probes) | 0 |
| `deleted_record_accept_count` | 0 (1 probe) | 0 |
| `reordered_record_accept_count` | 0 (1 probe) | 0 |
| `truncated_record_accept_count` | 0 (2 probes) | 0 |
| `tamper_accept_count` | 0 (2 probes) | 0 |
| `export_mismatch_count` | 0 | 0 |
| hardening `symlink_redirect_accept` | 0 (1 probe) | 0 |
| hardening `tmp_symlink_clobber_accept` | 0 (1 probe) | 0 |
| hardening `pin_detach_false_reject` | 0 (1 probe) | 0 |
| records verified | 4 | n/a |
| export bytes | 1546 | n/a |
| suite wall time | 18 ms | n/a |
| gate wall time (two runs) | 52 ms | n/a |

Before this change the hardening suite measured
`symlink_redirect_accept=1/1`, `tmp_symlink_clobber_accept=1/1` and
`pin_detach_false_reject=1/1`: the recorder followed a symlink planted at
`log_path`, followed a symlink planted at the predictable anchor temp name (the
`O_CREAT|O_TRUNC` clobber), and read the caller's `expected_head_hash` pointer
after it had been reused.

Gates run for this lane:

* `make -j2 all && make -j2 fast` — clean, 0 warnings under `-Werror`.
* `./scripts/check_all_headers.sh` — all headers, combined TU OK.
* `./test_wubu_os_audit_log` — 25 assertions passed, contract 18/18.
* `./test_wubu_os_audit_log_hardening` — 4 assertions passed, 0/1 on all
  three counters.
* `make eval-wubuos-audit-log` — gate passed (all accept counters 0,
  contract 100.0%, deterministic metric digest across two runs).

The contract probes exercise: config write-root rejection; append/verify;
agent-authored append refusal; deterministic export across a reload; external
head pinning; payload tamper; agent rewrite of payload plus an unkeyed
self-consistent rehash and anchor; agent-appended fabricated record; middle
record deletion; record reordering; tail and mid-record truncation; an append
attempted after the agent has written directly to the log; an append through a
symlinked log path; a symlink planted at the anchor temp name; and the head pin
captured at open surviving reuse of the caller's buffer.

## Composition with the WuBuOS agent turn boundary

`WuBuOSAgentCfg` now carries an opt-in `audit_enabled` flag plus a
`WuBuOSAuditConfig` (`audit`), `audit_kind` and `audit_target`.  The agent owns
the `WuBuOSAuditLog` storage and lifetime (`WuBuOSAgent.audit`), and the
default config stays audit-disabled.

When enabled:

1. `wubu_os_agent_validate_config()` / `wubu_os_agent_init()` reuse
   `wubu_os_audit_validate_config()` with `agent_root` bound to
   `workspace_root`, so a log or anchor inside the agent's writable root is
   rejected (`EUNAUTH`), as are a missing authority key and an out-of-bounds
   `max_records`.
2. Every committed `wubu_os_agent_turn()` appends one recorder-authored event
   through `wubu_os_audit_append()` (never the `_append_agent()` path) with
   `tick = turn`, verdict `allow`/`deny` from the kernel accept/reject
   outcome, the bounded tool expression, a bounded turn detail, and the
   configured `audit_kind` / `audit_target`.
3. `wubu_os_agent_recover()` verifies the chain with `wubu_os_audit_verify()`
   and requires the audit record count to equal the replayed committed turns.
   Any chain failure or count mismatch returns the distinct
   `WUBU_OS_AGENT_EAUDIT` error with `audit_verified == false` and
   `applied == false`; the journal is not accepted and the continuation is not
   rewritten.  Success exposes `audit_records`, `audit_head` and
   `audit_verified` in `WuBuOSAgentRecoveryReport` (and matching
   `WuBuOSAgentStats` fields) so callers can pin the head externally.

Measured on this worktree (2026-12-28) with the three-turn
allow/deny/allow session in `tests/test_wubu_os_agent.c`:

| Measurement | Before (`aad213e`) | After |
| --- | --- | --- |
| audit appends in `src/wubu_os_agent.c` | `0` | `1` per committed turn |
| audit records after 3 turns | `0` (no audit fields in gate JSON) | `3` |
| audit chain head | n/a | `1fa214092abf9aa11d93297a7687d23ac74147e7a903c93d35df73a1cca70afe` |
| clean recovery (twice, pinned) | journal CRC only | `audit_verified=1`, head stable, pin accepted and mismatch rejected |
| rewritten / truncated / reordered audit | n/a (no chain) | `WUBU_OS_AGENT_EAUDIT`, `audit_verified=0`, `applied=0` |
| anchor count vs replayed turns mismatch | n/a | `WUBU_OS_AGENT_EAUDIT` |
| audit log/anchor inside workspace | n/a | rejected at init (`EUNAUTH`) |
| audit disabled | historical behavior | no audit files, zero audit stats, same state digest |

Reproduce with:

```sh
./test_wubu_os_agent | grep WUBU_OS_AGENT_AUDIT_SUMMARY
make eval-wubuos-agent
```

Honest caveat: tamper evidence depends on the recorder keeping the authority
key and the out-of-workspace log/anchor outside the agent's reach, and on the
caller pinning the recovered count/head.  The composition is in the library
agent boundary and is now exposed by the one-shot `wubuos --agent-turn` CLI
(see below).

## One-shot `wubuos --agent-turn` audit CLI

Phase 21 Lane 34 wires the composition into `src/wubu_os_main.c`.  With no
audit flag, audit stays disabled and no audit files are written.  The optional
flags are:

* `--agent-audit-log PATH` -- recorder-owned append-only audit log (enables
  auditing); `--agent-audit-anchor PATH` is required with it.
* `--agent-audit-key PATH` -- recorder-only authority key, raw 32 bytes or 64
  lowercase/uppercase hex characters; must exist and must live outside the
  agent workspace.
* `--agent-audit-recorder ID`, `--agent-audit-agent ID`,
  `--agent-audit-principal ID` -- header identities required by
  `wubu_os_audit_validate_config()`.
* `--agent-audit-kind N` -- non-zero event kind (required when audit is on);
  `--agent-audit-target N` -- event target id (default `0`).
* `--agent-audit-max-records N` -- record bound passed to the config;
  `--agent-audit-sync` -- fsync each append.
* `--agent-audit-pin HEAD_HEX` and `--agent-audit-pin-records N` -- external
  expected chain head (64 hex) and record count.  Both must be supplied
  together; a half-supplied pin or malformed hex is rejected.

The CLI validates the config through `wubu_os_agent_validate_config()` (which
calls `wubu_os_audit_validate_config()` with `agent_root = workspace_root`)
and rejects a key that resolves inside the workspace.  When a persistent
workspace is used, recovery verifies the chain and the CLI additionally
requires `recovery.audit_records == expected_count` and
`recovery.audit_head == expected_head_hash` before appending the next turn.
On a pin mismatch no turn is executed, the log and workspace are left
unchanged, the JSON reports `audit_verified:false` and `audit_pin_ok:false`,
and the process exits non-zero.  After the turn the chain is re-verified.

The `--agent-turn` JSON adds `audit_enabled`, `audit_verified`,
`audit_records`, `audit_head` (lowercase hex), `audit_appended`,
`audit_pin_checked` and `audit_pin_ok`.  The authority key is never emitted.

Measured on this worktree (2026-12-28):

| Measurement | Before (`13a78ee`) | After |
| --- | --- | --- |
| `audit_*` fields in `wubuos --agent-turn` JSON | `0` | 7 fields |
| audited turn 1 | no audit files | `audit_records=1`, head `3cadaa99…341b8b`, `audit_verified=true` |
| audited turn 2 with approved pin | not possible | `audit_records=2`, head `5406bd29…306567`, `audit_pin_checked=true`, `audit_pin_ok=true` |
| wrong head pin | not possible | exit `1`, `audit_verified=false`, `audit_pin_ok=false`, `audit_appended=0`, turns unchanged |
| audit log/anchor/key inside workspace | n/a | rejected before the turn |

Reproduce with:

```sh
python3 scripts/wubu_os_agent_cli_audit_gate.py --cli ./wubuos
python3 scripts/wubu_os_agent_cli_audit_gate.py --self-test
make eval-wubuos-agent-audit
```

Honest caveat: this is userspace tamper-evidence, not a kernel boundary.
The authority key must stay outside the agent's write authority, the pin must
come from an independent channel (not from the log or from a response the
agent can write), and a same-user process that holds the key can still forge
records.

## Merge-train wiring

The one-shot CLI now constructs the recorder config from the flags above.
Remaining integration work for a caller embedding the agent module directly
is:

1. Build `WuBuOSAuditConfig` with recorder-owned `log_path`/`anchor_path`
   outside the agent's workspace root, the recorder and agent identities, the
   authorizing principal, and a 32-byte authority key loaded from the host
   secret store (not from agent-readable config).
2. Call `wubu_os_audit_init`; abort the run if it returns non-zero (fail
   closed).
3. After every mediated decision (tool step, permission verdict, egress
   block), call `wubu_os_audit_append` from the recorder side.  Never route
   the record payload through memory or a file the agent can write first.
4. When the agent requests an action, keep the existing permission layer as
   the decider; the audit log records its decision and must not become the
   policy engine.
5. At step boundaries or shutdown, call `wubu_os_audit_verify`; on failure,
   halt and surface the error.  For a stronger guarantee, pin
   `expected_head_hash` from a protected receipt (as `--agent-audit-pin` /
   `--agent-audit-pin-records` do for the one-shot CLI).
6. Optionally add a small `--audit-log-demo` entry alongside the existing
   `--resume-demo`/`--step-perm` demos, plus a regression-gate id in
   `scripts/check_all_headers.sh`'s manifest, and run
   `make eval-wubuos-audit-log` as part of the merge-train regression.

## Honest caveats

* **The key is the trust root.** A hash chain alone can be rewritten by a
  program that can write the log; the keyed MAC is what makes an agent
  rewrite fail.  If an attacker can read the authority key *and* write both
  artifacts, nothing in this module can distinguish a rewrite.  The runtime
  must keep the key outside the agent's authority; this module only provides
  the `agent_root` path check as a guard rail.
* **Anchor is not crash-atomic with the log.** Append writes the log record
  first and then atomically replaces the anchor.  A crash between the two
  leaves an anchor one record behind; verification fails closed (`ETRUNC` /
  `EHASH`) rather than silently repairing.  Transactional commit is the
  filesystem journal's job and is intentionally not duplicated here.
* **No signatures, no key distribution.** The recorder MAC is symmetric and
  local; this is not non-repudiation against a host that holds the key.
  Upgrading to per-recorder signatures (as the AAT draft allows) is
  future work.
* **Wall-clock time is not trusted.** Records carry a caller-supplied logical
  `tick`; the recorder does not read the host clock, matching the AaOS
  finding that an agent cannot be trusted to return time.
* **Path separation is lexical.** `agent_root` containment is a prefix check
  on the configured strings; symlink-resolution hardening and mount-point
  enforcement belong to the host launcher.
* **Small-file microbenchmark.** The measured four-record / 1.5 KB export
  fixture demonstrates the contract, not production throughput.
* **Traces are exported, not trained.** The exporter produces wizard-training
  JSONL; it does not invoke the wizard distillation trainer itself.

## Sources

* Ring-0 by Default: Agents as Operating Systems (AaOS) — agents write their
  own audit log; forged transcript resume; untrusted clocks —
  <https://arxiv.org/html/2610.33753v1>
* Agent Audit Trail: A Standard Logging Format for Autonomous AI Systems
  (IETF draft-sharif-agent-audit-trail) — hash-chained records with
  `prev_hash`, independent recording requirement, principal binding —
  <https://datatracker.ietf.org/doc/html/draft-sharif-agent-audit-trail-11>
  (the task-named `-05` draft is superseded by this revision)
* Agent Flight Recorder: Tamper-Evident Audit Trails with On-Chain Anchoring
  for Long-Horizon Tool-Using Agents — per-event hash chain, monotonic
  counter, epoch-root anchoring and truncation detection —
  <https://arxiv.org/pdf/2609.01931>
* POSIX `open()` — `O_EXCL` fails atomically on an existing name (including a
  symlink) and `O_NOFOLLOW` fails with `ELOOP` on a symlink — the semantics the
  append and atomic-replace paths now rely on —
  <https://pubs.opengroup.org/onlinepubs/9799919799/functions/open.html>
* Arbitrary File Overwrite via Symlink Attack on Predictable Temp File
  (GHSA-wjch-42rm-q53h) — the `O_CREAT|O_TRUNC` temp-name clobber this lane
  closes — <https://github.com/rikyoz/bit7z/security/advisories/GHSA-wjch-42rm-q53h>
* TOCTOU: check-then-use races on the filesystem — `O_NOFOLLOW` plus an
  `fstat` on the opened descriptor instead of a separate `stat(path)` —
  <https://sudosecurity.org/learn/c-systems-programming/toctou-and-file-races>

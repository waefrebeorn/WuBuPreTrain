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

## Merge-train wiring

This lane intentionally does not edit `src/wubu_os_main.c`, `src/wubu_main.c`
or any running lane.  The merge train should wire the recorder as follows:

1. At wubuos startup, build `WuBuOSAuditConfig` with recorder-owned
   `log_path`/`anchor_path` outside the agent's workspace root, the recorder
   and agent identities, the authorizing principal, and a 32-byte authority
   key loaded from the host secret store (not from agent-readable config).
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
   `expected_head_hash` from a protected receipt.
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

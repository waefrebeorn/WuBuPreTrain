# WuBuOS Agentic Filesystem Memory (Gate AD)

`include/wubu_os_agent.h` + `src/wubu_os_agent.c` add an episode-persistent
agentic session layer on top of the WuBuOS kernel substrate and the hierarchical
KVFS pager.  Nothing is re-implemented: every KV store/fetch, every tool
execution and every audit goes through the existing public API.

| Primitive | Used for |
| --- | --- |
| `wubu_os_init` / `wubu_os_destroy` (`wubu_os.h`) | embedded kernel session (bounded scheduler + mounted pager) |
| `wubu_os_submit` + `wubu_os_run_pending` (`wubu_os.h`) | multi-turn `WUBU_OS_SYSCALL_TOOL_EXEC` dispatch |
| `wubu_os_tool_eval` / `wubu_os_tool_audit` (`wubu_os.h`) | trapped symbolic evaluator + malformed/unsafe corpus audit |
| `wubu_os_kv_store` / `wubu_os_kv_fetch` (`wubu_os.h`) | episode-persistent KV memory over the pager |
| `wubu_kvfs_pager_bench_needle` / `wubu_kvfs_pager_page_info` (`wubu_kvfs_pager.h`) | long-context needle recall + interior-ball (`max_bn2`) survey |
| `wubu_kvfs_eval_needle` (`wubu_kvfs.h`) | model-backed exact-recall harness at the same haystack length |

Every bound, budget and interior-ball limit lives in `WuBuOSAgentCfg`:

| Field | Meaning |
| --- | --- |
| `workspace_root` | episode-persistent workspace directory |
| `continuation_name` | bounded continuation file name inside the workspace |
| `max_turns` | maximum multi-turn tool submissions |
| `context_resets` | expected context-reset count |
| `kv_budget_pages` | agent KV memory page budget |
| `interior_bound` | Poincare-ball interior bound (pager `max_norm2_ratio`) |
| `continuation_max_bytes` | hard cap on the continuation buffer |
| `needle_count` | distinct needles in the long-context recall probe |
| `journal_enabled` / `sync_on_write` | atomic state journal controls |
| `audit_enabled` | opt-in recorder-authored audit chain (disabled by default) |
| `audit` | `WuBuOSAuditConfig` recorder paths, identities, authority key, `max_records`, optional head pin |
| `audit_kind` / `audit_target` | event category and target for each recorded turn (caller-supplied) |
| `os` | embedded `WuBuOSConfig` (KV dir is derived from the workspace) |

## Filesystem-as-memory across context resets (MemGPT pattern)

The continuation file is the agent's durable memory:

* `wubu_os_agent_continuation_append` - append a bounded entry (journaled first),
* `wubu_os_agent_continuation_revise` - replace the whole bounded buffer,
* `wubu_os_agent_continuation_search` / `_read` - search and bounded read-back.

`wubu_os_agent_context_reset` flushes the KV pager, destroys the entire
in-memory session (kernel, pager, continuation buffer), re-initialises the
workspace and replays the journal.  The post-reset state digest must equal the
pre-reset digest bit-for-bit (SHA-256 over `(length, turn, accepted, rejected,
last_value, continuation bytes)`), otherwise the reset returns `WUBU_OS_ECRC`.

The journal is the source of truth: every mutation is a sequential record

```
[WAGJ][kind][flags][payload_len:u32][payload_crc:u32][seq:u32]  header (18 B)
[payload ...]                                                   payload
[WAGC][record_crc:u32]                                          commit trailer (8 B)
```

written as three phases - pending header, payload, commit trailer - with an
optional `fsync` between phases (`sync_on_write`).  A record only counts as
committed when the commit trailer is present and both CRC32C checks
(payload + header/payload) match.

## Multi-turn tool use

`wubu_os_agent_turn` validates the turn envelope, submits a
`WUBU_OS_SYSCALL_TOOL_EXEC` syscall through `wubu_os_submit`, drains it with
`wubu_os_run_pending`, and cross-checks the kernel's accepted/rejected counters
against `wubu_os_tool_eval`.  The exact symbolic evaluator decides the value;
shell metacharacters, environment access and non-whitelisted operators are
rejected before execution and counted in `tool_rejected` (the agent also
records the `wubu_os_tool_audit` malformed-corpus rejections).  Any mismatch
between the kernel verdict and the evaluator verdict is a schema failure.

## Verified wizard-trace export from live agent turns

Each `wubu_os_agent_turn` now appends a `WUBU_OS_AGENT_MUT_TURN_TRACE` journal
record carrying the bounded turn provenance: `step`, `turn`, allow/deny
outcome (from `res.tool_valid`), tool value, monotonic `latency_us`, the tool
expression (`WUBU_OS_RESUME_TOOL_MAX` bytes) and the evaluator detail/error
(`WUBU_OS_RESUME_DETAIL_MAX` bytes).  The old 24-byte
`WUBU_OS_AGENT_MUT_TURN` record is still accepted by replay, so journals
written before this change recover bit-identically; new journals replay the
trace record by incrementing the accepted/rejected counters from the recorded
outcome.

`wubu_os_agent_export_wizard_trace()` (file) and
`wubu_os_agent_export_wizard_trace_buffer()` (memory) replay the committed
journal prefix and emit canonical `wubu_wizard_trace` JSON Lines using the
resume chain construction:

```
hash = SHA-256("wubu.os.resume.record" || prev_hash || body)
body = LE u64 seq || LE u64 step || LE u32 kind || LE u32 outcome ||
       LE u64 value || LE u64 latency_us || tool[64] || detail[192]
```

The chain, escaping and identity (owner / task id) reuse the resume/trace
schema helpers, so `wubu_wizard_trace_ingest_file()` / `_buffer()` accept the
export with zero rejections.  Paths are validated and the file export is
atomic (temp + rename); a missing/unreadable journal record, empty journal,
out-of-bounds step or unusable path fails closed.

`wubuos` wires this into the live one-turn path:

```bash
./wubuos --agent-turn '2+3*4' \
  --agent-trace-out trace.jsonl \
  --agent-trace-owner wubuos-cli --agent-trace-task agent-turn

./wubuos --wizard-trace-ingest trace.jsonl --wizard-trace-out corpus.txt \
  --wizard-trace-owner wubuos-cli --wizard-trace-task agent-turn
```

`--agent-trace-owner` and `--agent-trace-task` default to `wubuos-cli` and
`agent-turn`.  The trace is exported before the temporary agent workspace is
destroyed, and the CLI exits non-zero (with `trace_written: false`) if the
trace cannot be written.

Honest caveat: this export captures only the agent's symbolic tool turns
(expression, allow/deny outcome, value, latency).  It does not contain model
reasoning text or tool stdout/stderr bodies; those are not recorded by the
agent journal.

Measured on this worktree (2026-12-28) with
`./test_wubu_os_agent_trace --gate`:

| Metric | Value |
| --- | --- |
| Agent turns exported / accepted / rejected | `3` / `3` / `0` (`2` allow, `1` deny) |
| Chain head | `22d4e161…03f3e0ee` |
| Corpus SHA-256 | `0961723e…f77f1086` |
| Deterministic buffer + file export | `true` |
| Tampered / truncated / broken-chain / clean-drop rejected | `true` / `true` / `true` / `true` |
| Legacy 24-byte journal replay + reset | `true` / `true` (no trace records) |

Live CLI one-turn measurement (`./wubuos --agent-turn '2+3*4' --agent-trace-out
…` then `--wizard-trace-ingest`): `trace_records 1`, `accepted/rejected 1/0`,
`chain_head baf2a205…23b4f5`, `corpus_sha256 ef82e5ab…9362496`, corpus `220`
bytes.  Before this lane (`b1874d6`) an agent turn produced `0` trace files;
after, the same command produces a verified trace consumed by
`wubu_wizard_trace_ingest` with no rejections.  `latency_us` is a monotonic
clock measurement, so the chain head of two separate live runs is only
reproducible when the measured latency matches; repeated exports of the same
journal are byte-identical.

## Crash-safe journal replay

`wubu_os_agent_recover` scans the journal from offset 0:

* committed prefix (header + payload + commit trailer, CRCs valid) -> replayed,
* trailing incomplete record or a record without a commit trailer -> torn tail
  truncated (`rolled_back == 1`, `truncated_bytes > 0`),
* committed record with a bad CRC or an invalid payload schema -> rejected with
  `WUBU_OS_ECRC` and `corruption_detected == true`; nothing is rewritten, so
  corruption is never silently repaired.

After replay the continuation file is rewritten atomically (temp file + rename)
to exactly the replayed bytes, so no torn page survives.

## Recorder-authored audit chain at the live agent boundary

`WuBuOSAgentCfg.audit_enabled` composes the independent audit module
(`include/wubu_os_audit_log.h`) into the live turn and recovery paths.  It is
**disabled by default**; with `audit_enabled == false` the agent behaves
bit-identically to the pre-audit layer (the audit config is stored but never
opened, and no audit artifacts are created).

### Fail-closed configuration (`wubu_os_agent_init`)

When `audit_enabled` is true, `wubu_os_agent_validate_config()` calls the
module's own `wubu_os_audit_validate_config()` with `agent_root` bound to
`workspace_root` (the agent's writable root) and rejects at init if any of the
following fails:

* `log_path` / `anchor_path` are empty, identical, or fall inside
  `workspace_root` (`WUBU_OS_AUDIT_EUNAUTH`);
* the authority key is absent (`has_authority_key == false`);
* `max_records` is zero or above the module's cap (`WUBU_OS_AUDIT_EBOUND`);
* `audit_kind` is zero (the audit event kind must be supplied by config).

`wubu_os_agent_init()` then opens (or verifies an existing) recorder log with
`wubu_os_audit_init()`; any verification error aborts init fail closed.

### One recorder-authored event per turn

After `wubu_os_agent_turn()` has the kernel verdict and commits the turn
journal record, it appends exactly one event through `wubu_os_audit_append()`
(the recorder path, never `wubu_os_audit_append_agent()`):

| Field | Value |
| --- | --- |
| `tick` | deterministic turn number (`res.turn`) |
| `kind` | `cfg.audit_kind` |
| `verdict` | `ALLOW` when the kernel accepted the turn, `DENY` when rejected |
| `target` | `cfg.audit_target` |
| `tool` | the turn expression, truncated to `WUBU_OS_AUDIT_TOOL_MAX` |
| `detail` | bounded `turn=… value=…` (accepted) or `turn=… error=…` (rejected) |

The full expression is never copied into `detail`, and the module's own
`tool`/`detail` bounds are respected.  `WuBuOSAgentStats` exposes
`audit_records`, `audit_appended`, `audit_head` and `audit_verified`.

### Recovery contract (`wubu_os_agent_recover`)

Recovery still replays the committed journal prefix first, then verifies the
audit chain with `wubu_os_audit_verify()` before rolling back a torn tail or
rewriting the continuation file.  The recovered audit record count must equal
the number of replayed committed turns (`state.turn`):

* audit verify failure (bit-flip, rewrite, truncation, reordering, deleted
  record, anchor mismatch) -> `WUBU_OS_AGENT_EAUDIT`, `audit_verified == false`,
  `applied == false`; the journal is not accepted and the continuation is not
  rewritten;
* a valid chain whose record count disagrees with the replayed turns ->
  `WUBU_OS_AGENT_EAUDIT` (a count mismatch is a hard failure, never a warning);
* success -> `WuBuOSAgentRecoveryReport` carries `audit_records`,
  `audit_head` (SHA-256 chain head) and `audit_verified == true`, so a caller
  can pin them outside the agent.  Setting `cfg.audit.pin_head`,
  `expected_count` and `expected_head_hash` enforces the pin at init/verify,
  and a pin mismatch fails closed.

### Measured before and after

Before this lane (`aad213e`):

```sh
git show aad213e:src/wubu_os_agent.c | grep -c wubu_os_audit_append   # 0
./test_wubu_os_agent --json-out /tmp/before_agent_gate.json
```

The gate report had no audit fields at all (`audit_records` / `audit_head`
absent).  Recovery verified only per-record CRC32C and commit trailers; a
rewritten, internally consistent journal was accepted.  No audit record could
be produced or pinned.

After, with a three-turn session (allow, deny, allow) and two recoveries:

```sh
./test_wubu_os_agent | grep WUBU_OS_AGENT_AUDIT_SUMMARY
```

```
WUBU_OS_AGENT_AUDIT_SUMMARY records=3 head=1fa214092abf9aa11d93297a7687d23ac74147e7a903c93d35df73a1cca70afe verdicts=1 clean_recovery=1 head_stable=1 tamper_rejected=1 truncate_rejected=1 reorder_rejected=1 count_mismatch_rejected=1 path_guard_rejected=1 disabled_ok=1
```

* Audit record count: `3`; chain head
  `1fa214092abf9aa11d93297a7687d23ac74147e7a903c93d35df73a1cca70afe`.
* Clean recovery: `audit_verified == true`, `committed_replayed == 3`, the head
  is identical across two recoveries, and an external count/head pin is
  accepted while a mismatched pin is rejected at init.
* Tampered recovery: a bit-flipped audit record, a truncated audit log, a
  reordered pair of records, and an anchor count larger than the replayed
  turns all return `WUBU_OS_AGENT_EAUDIT` with `audit_verified == false`.
* Audit log or anchor placed inside `workspace_root` is rejected at init;
  `audit_enabled == false` leaves stats at zero, creates no audit files, and
  matches the historical state digest.
* `make eval-wubuos-agent` passes with `audit_records=3` and the same head.

Honest caveat: turns become tamper-evident only when the caller enables the
audit config, keeps the authority key and `agent_root`-outside log/anchor
storage in recorder hands, and pins the recovered count/head.  The library
boundary above is now wired into the one-shot `wubuos --agent-turn` CLI; see
the next section for the flags, pin contract and measurements.

## One-shot CLI audit chain and external pin

`wubuos --agent-turn` now constructs the recorder-owned `WuBuOSAuditConfig`
from CLI flags and passes it to `wubu_os_agent_validate_config()`,
`wubu_os_agent_init()`, `wubu_os_agent_recover()` and
`wubu_os_agent_turn()`.  With no audit flags supplied, audit stays disabled,
no audit files are created, and the existing JSON fields keep their names and
semantics.

| Flag | Meaning |
| --- | --- |
| `--agent-audit-log PATH` | recorder-owned append-only audit log; enables auditing |
| `--agent-audit-anchor PATH` | recorder-owned count/head anchor (required with the log) |
| `--agent-audit-key PATH` | recorder-only 32 raw bytes or 64 hex chars; must stay outside the agent workspace |
| `--agent-audit-recorder ID` / `--agent-audit-agent ID` / `--agent-audit-principal ID` | audit header identities |
| `--agent-audit-kind N` | non-zero event kind (required when audit is on) |
| `--agent-audit-target N` | event target id (default `0`) |
| `--agent-audit-max-records N` | audit record bound passed to the config |
| `--agent-audit-sync` | fsync each audit append |
| `--agent-audit-pin HEAD_HEX` / `--agent-audit-pin-records N` | external expected chain head (64 hex) and record count; both or neither |

Config construction fails closed: a missing or unreadable key, a wrong key
length or invalid hex, a log/anchor/key inside the agent workspace (including
the temporary `/tmp/wubuos_agent_turn_*` workspace when `--agent-workspace` is
omitted), a zero/unknown event kind, an out-of-range `max_records`, a
malformed pin, or a half-supplied pin all exit non-zero before any turn is
executed.  Pin fields are validated through
`wubu_os_audit_validate_config()` on a pin-enabled copy of the audit config,
so the library's `expected_count <= max_records` bound is enforced.  No audit
state is constructed when `--agent-audit-log` is absent.

When a persistent workspace is used, recovery runs as before and the audit
chain is verified.  If a pin was supplied, the CLI requires
`recovery.audit_records == expected_count` and
`recovery.audit_head == expected_head_hash` before the next turn is appended.
A mismatch leaves the log, anchor and workspace unchanged, reports
`audit_verified:false` and `audit_pin_ok:false`, and exits non-zero.  After
the turn the chain is re-verified and any chain-verification failure, audit
append failure or pin failure exits non-zero.  The authority key is never
printed in JSON or persisted inside the workspace.

The JSON line adds `audit_enabled`, `audit_verified`, `audit_records`,
`audit_head` (lowercase hex), `audit_appended`, `audit_pin_checked` and
`audit_pin_ok`.  `audit_pin_ok` is `true` only when a supplied pin was checked
and matched.

### Measured before and after

Before on `13a78ee`:

```sh
ws=$(mktemp -d)
./wubuos --agent-turn '2+3' --agent-workspace "$ws"
```

The emitted JSON had no `audit_*` fields (`"recovered":true,"journal_records":2,…`)
and the library default left `audit_enabled == false`.

After, with one persistent workspace, a recorder key outside it, and the audit
chain enabled:

```sh
ws=$(mktemp -d)
./wubuos --agent-turn '2+3' --agent-workspace "$ws" \
  --agent-audit-log /tmp/recorder/audit.log \
  --agent-audit-anchor /tmp/recorder/audit.anchor \
  --agent-audit-key /tmp/recorder/key.hex \
  --agent-audit-recorder wubuos-recorder \
  --agent-audit-agent wubuos-agent \
  --agent-audit-principal wubuos-principal \
  --agent-audit-kind 7 --agent-audit-target 9
# run 2 repeats run 1 with:
#   --agent-audit-sync --agent-audit-pin <head1> --agent-audit-pin-records 1
# run 3 repeats run 1 with:
#   --agent-audit-pin ffff...ffff --agent-audit-pin-records 2
```

| Run | Exit | `audit_records` | `audit_head` | `audit_verified` | `audit_appended` | `audit_pin_checked` / `audit_pin_ok` |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (enable) | 0 | 1 | `3cadaa99…341b8b` | true | 1 | false / false |
| 2 (approved pin) | 0 | 2 | `5406bd29…306567` | true | 1 | true / true |
| 3 (wrong head pin) | 1 | 2 | `5406bd29…306567` (unchanged) | false | 0 | true / false |

Run 1 produced head
`3cadaa994e9acee72c48d19be7c4dc837ba920a9d3dea2b4b9ed6b7c1e341b8b`; run 2
extended the chain to
`5406bd29860f6a29e039653bdf9d5e9526e6eb99af7621e09c58cdd3b8306567`.  Run 3
executed no new turn and left the log, anchor and workspace unchanged.
Reproduce with `python3 scripts/wubu_os_agent_cli_audit_gate.py --cli ./wubuos`
and `make eval-wubuos-agent-audit`.

Honest caveat: this is userspace tamper-evidence, not a kernel security
boundary.  The authority key must stay outside the agent's write authority,
the expected head/count pin must come from an independent channel (not from
the audit log or an API response that the agent can write), and a same-user
process holding the key can still forge records.  The pin only proves the
recovered head/count matches what the verifier previously trusted; it does not
attest to the truth of the recorded decisions.

## Episode-persistent, recoverable CLI sessions

`wubuos --agent-turn` is no longer forced to be a throwaway process.  Two
config-driven flags expose the library's episode-persistent session:

```bash
./wubuos_fast --agent-turn '2+3' --agent-workspace /tmp/episode \
  --agent-max-turns 2 --agent-trace-out trace.jsonl
```

- `--agent-workspace DIR` - validated path (empty, too-long and non-directory
  paths fail closed).  When set, `DIR` becomes
  `WuBuOSAgentCfg.workspace_root`, `wubu_os_agent_init()` opens the workspace
  journal and `wubu_os_agent_recover()` replays the committed prefix so
  `turn`, `accepted`, `rejected`, `last_value` and the continuation bytes
  continue from the previous process.  When unset the one-shot behavior is
  kept, but the temporary `/tmp/wubuos_agent_turn_*` workspace is removed on
  exit so runs no longer leak directories.
- `--agent-max-turns N` - persists the bounded `WuBuOSAgentCfg.max_turns`
  budget with the episode (turns are replayed before the check), so a new
  process fails closed (`WUBU_OS_EBOUND`, non-zero exit) once the budget is
  exhausted, before appending to the continuation.
- Recovery is fail-closed: a committed record with a bad CRC sets
  `corruption_detected` and returns non-zero without rewriting the
  continuation; a torn tail is truncated to the last committed record and
  reported via `journal_rollbacks` / `truncated_bytes`, never silently.
- The JSON line adds `recovered`, `journal_records` (committed journal
  records), `journal_replayed`, `journal_rollbacks`, `truncated_bytes`,
  `corruption_detected` and `workspace`.  The existing `valid`, `value`,
  `turns`, `accepted`, `rejected`, `continuation_bytes`, `max_bn2`,
  `state_digest` and `trace_*` fields keep their names and semantics.
- `--agent-trace-out` on a persistent workspace exports every committed turn
  in the journal (not just the current invocation), so the recovered chain is
  wizard-trainable with zero ingest rejections.

Caveat: the journal, recovery and exported trace cover the symbolic tool turns
only (expression, allow/deny outcome, value, latency, bounded detail).  They
do not contain model reasoning text or tool stdout/stderr bodies.

### Measured before and after

Before this lane (`8c514ab`) two independent
`wubuos_fast --agent-turn "2+3"` processes both reported
`"turns":1,"accepted":1,"rejected":0` with
`state_digest 17bf8bbfe3597df3220aec16f61429bbfbd760995238965f0d76b2322d25cfa9`,
and each left a new `/tmp/wubuos_agent_turn_<pid>` directory behind (12 had
accumulated before the run, 14 after two invocations).

After, with one shared `--agent-workspace`:

```sh
ws=$(mktemp -d)
./wubuos_fast --agent-turn '2+3' --agent-workspace "$ws" --agent-max-turns 2 --agent-trace-out "$ws/trace.jsonl"
./wubuos_fast --agent-turn '2+3' --agent-workspace "$ws" --agent-max-turns 2 --agent-trace-out "$ws/trace.jsonl"
./wubuos_fast --agent-turn '2+3' --agent-workspace "$ws" --agent-max-turns 2
```

| Call | Exit | `turns` | `accepted` | `state_digest` | `journal_records` | `journal_replayed` | `trace_records` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 1 | 1 | `17bf8bbf…25cfa9` | 2 | 0 | 1 |
| 2 | 0 | 2 | 2 | `be5165b0…f2dc51` | 4 | 2 | 2 |
| 3 (`--agent-max-turns 2`) | 1 | 2 | 2 | `be5165b0…f2dc51` | 4 | 4 | 0 |

The continuation on disk is `2+3` (3 bytes) after call 1, `2+32+3` (6 bytes)
after call 2, and unchanged after the rejected call 3.  The two-turn trace
exported on call 2 ingests with `accepted/rejected 2/0` (`chain_head
201cb93dfc019195920d068cad64e7e402583d36dca0791e5a8fa5bae5d960f5`,
`corpus_sha256 5fc4755a6be338bce9ebeb2b3f44d0820f9ec6a584ddb952c0f50f1bbc2f5950`).
(`recovered` is `true` on an explicit workspace once the recovery pass has
applied; `journal_replayed` distinguishes a fresh episode (`0`) from a resumed
one.)

Gate: `make eval-wubuos-agent-session` (`test_wubu_os_agent_session` +
`scripts/wubu_os_agent_session_gate.py`), which also fails closed on a
tampered journal, rolls back a torn tail exactly, and proves one-shot
temporary-workspace cleanup.

## Long-context needle recall and interior closure

`wubu_os_agent_eval_needle` runs `wubu_kvfs_pager_bench_needle` on the agent's
KVFS pager (filesystem round-trip, hierarchical Poincare index) and reports
`recall = needle_top1_hits / needle_count`; the test additionally exercises
`wubu_kvfs_eval_needle` on a tiny model at the same `gate_ad_needle_tokens`
haystack length (default `1048576`).  `wubu_os_agent_max_bn2` surveys
`wubu_kvfs_pager_page_info` landmarks and reports the interior closure
(`c * ||x||^2`), which must stay `<= gate_ad_bn2_max`.

## Gate AD

* `tests/test_wubu_os_agent.c` - unit tests, passing fixtures, planted-failing
  fixtures (corrupt journal, torn tail, unsafe tool expressions, over-long
  schema envelope, continuation overflow) and the
  `WUBU_OS_AGENT_GATE_JSON` report.
* `scripts/wubu_os_agent_gate.py` - strict parser/validator, fails closed on any
  missing/non-finite metric or violated threshold (`--self-test` plants 14
  failing reports).
* `make eval-wubuos-agent` - runs the gate directly.
* `scripts/wubu_regression_eval.sh` - Gate `AD` (`gate_ad_*` config keys):
  `>= gate_ad_min_resets` resets losing 0 bytes, needle recall
  `>= gate_ad_min_recall`, `>= gate_ad_min_turns` turns with a 0.0% schema
  failure rate and 0 unsafe expressions accepted, storage amplification
  `<= gate_ad_max_amplification`, exact crash recovery, corruption rejected and
  `max_bn2 <= gate_ad_bn2_max`.

## Agent trace export gate

* `tests/test_wubu_os_agent_trace.c` - C contract suite: live
  journal -> trace -> ingest round trip, repeated-export determinism,
  tampered/truncated/broken-chain rejection, legacy 24-byte `MUT_TURN` replay,
  new-format recovery, deny outcome, and empty/over-long escaping.
* `scripts/wubu_os_agent_trace_gate.py` - strict validator for the C
  `WUBU_OS_AGENT_TRACE_GATE_JSON` report plus end-to-end `wubuos` CLI checks
  (valid turn, rejected turn, missing trace, unwritable path; `--self-test`
  plants 25 failing reports).
* `make eval-wubuos-agent-trace` - runs the gate directly.

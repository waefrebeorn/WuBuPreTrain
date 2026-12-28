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
| `os` | embedded `WuBuOSConfig` (KV dir is derived from the workspace) |

## Filesystem-as-memory across context resets (CAMG pattern)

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

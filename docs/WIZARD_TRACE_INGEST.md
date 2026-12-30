# Verified WuBuOS Wizard-Trace Ingestion

`include/wubu_wizard_trace_ingest.h` + `src/wubu_wizard_trace_ingest.c`
close the gap between the verified WuBuOS resume/provenance export
(`src/wubu_os_resume.c`) and the wizard trainers.  `wubu_os_resume` already
emits canonical JSON Lines traces with `schema: "wubu_wizard_trace"`; this
lane parses those traces, re-verifies the provenance hash chain, and converts
the accepted records into a deterministic corpus that `wubu_wizard_train` and
`wubu_fast --wizard-distill` can read as raw training bytes.

Every record is treated as untrusted input.  Forged, torn, truncated,
wrong-schema or cross-task traces are rejected fail-closed: no corpus is
written and the CLI exits non-zero.

The design follows three durable-trajectory findings from the live research:
trajectory exports should be verified as untrusted data before reuse
([Morphz agent trajectories](https://morphz.ai/en/docs/agent-trajectories)),
a verifier should check identity, cross-references and the integrity digest
before a trace is turned into training data
([Morphz trajectory reference](https://morphz.ai/en/standards/morphz_agent_trajectory_reference_implementation_verification_v0_1)),
and derived training files should only be rebuilt from a trace that passes
compatibility and integrity checks
([Roller: reproducible agent trajectory collection](https://arxiv.org/html/2611.40591v1)).
A deterministic replay/verify round-trip that must reproduce byte-for-byte is
the same principle used by
([Crucible](https://github.com/nadeauglenn1-max/crucible)).

Outcome-aware corpus selection follows the rejection-sampling and trajectory
curation findings from the live research: keeping only successful trajectories
is the standard rejection-sampling baseline
([Step Rejection Fine-Tuning](https://arxiv.org/html/2605.10674)), trajectory
curation must be explicit and auditable rather than a single coarse signal
([MetaCurate](https://arxiv.org/pdf/2610.23134)), and contrasting successes
with valid failures changes what the learner imitates
([TAO-RL](https://arxiv.org/html/2606.03762)).  In WuBu the verified hash chain
remains the single source of truth; the outcome policy only chooses how the
verified records are rendered into derived corpora.

## Trace format

Each JSONL line is one provenance record emitted by
`wubu_os_resume_export_jsonl`:

```json
{"detail":"deny rm -rf","hash":"...","kind":"permission","latency_us":9,"outcome":"deny","owner":"wubuos-owner","prev_hash":"...","schema":"wubu_wizard_trace","seq":1,"step":1,"task_id":"task-alpha","tool":"shell.exec","value":0}
```

All 13 keys are required and unknown or duplicate keys are rejected.  The
per-record digest is byte-identical to the resume provenance construction:

```
hash = SHA-256("wubu.os.resume.record" || prev_hash[32] || body[296])
body = LE u64 seq || LE u64 step || LE u32 kind || LE u32 outcome ||
       LE u64 value || LE u64 latency_us || tool[64] || detail[192]
```

The first record's `prev_hash` must be 32 zero bytes and every later record's
`prev_hash` must equal the previous record's `hash`.  There is no wall clock
or pointer value in the export, so re-ingesting the same trace reproduces the
corpus byte-for-byte.

## Live agent-turn provenance

`wubu_os_agent` now journals a bounded `WUBU_OS_AGENT_MUT_TURN_TRACE` record
per real `wubu_os_agent_turn()` and exports it through
`wubu_os_agent_export_wizard_trace()` / `_buffer()` with the exact same
`wubu.os.resume.record` chain construction.  `body` reuses
`WUBU_OS_RESUME_TOOL_MAX` and `WUBU_OS_RESUME_DETAIL_MAX`; the record carries
step, turn, allow/deny outcome (from `res.tool_valid`), value, monotonic
`latency_us` and the bounded tool expression.

The live `wubuos` CLI writes the trace before destroying the turn workspace:

```bash
./wubuos --agent-turn '2+3*4' --agent-trace-out trace.jsonl \
  --agent-trace-owner wubuos-cli --agent-trace-task agent-turn
./wubuos --wizard-trace-ingest trace.jsonl --wizard-trace-out corpus.txt \
  --wizard-trace-owner wubuos-cli --wizard-trace-task agent-turn
```

`--agent-trace-owner` / `--agent-trace-task` are optional (defaults
`wubuos-cli` / `agent-turn`).  A rejected tool expression still exports a
`deny` record, and empty or over-long expressions are truncated and escaped so
the JSONL stays valid.  The exported trace covers only the agent's symbolic
tool turns, not model reasoning text.  Legacy 24-byte
`WUBU_OS_AGENT_MUT_TURN` journals still replay for recovery but carry no trace
payload, so exporting them fails closed with `WUBU_OS_AGENT_ENOTFOUND`.

When `--agent-workspace DIR` is used, the agent recovers the committed journal
before the current turn and the exporter replays the whole journal, so a
persistent episode's trace includes every recovered and current committed turn
(not just the current invocation).  Measured on this worktree (2026-12-28):
two `wubuos_fast --agent-turn '2+3' --agent-workspace "$ws" --agent-max-turns 2`
invocations produced a 2-turn trace (`trace_records 2`, `journal_replayed 2`);
`--wizard-trace-ingest` accepted both records with zero rejections
(`chain_head 201cb93d…d960f5`, `corpus_sha256 5fc4755a…c2f5950`).

Measured on this worktree (2026-12-28): a 3-turn live agent journal exported
`3` records (`2` allow, `1` deny), `wubu_wizard_trace_ingest_buffer` reported
`accepted/rejected 3/0`, chain head `22d4e161…03f3e0ee`, corpus SHA-256
`0961723e…f77f1086`, and repeated buffer/file exports were byte-identical.  A
single live CLI turn produced `accepted/rejected 1/0`, chain head
`baf2a205…23b4f5`, corpus SHA-256 `ef82e5ab…9362496` (`220` bytes).  Before
this lane (`b1874d6`) an agent turn produced `0` trace files.

## Fail-closed verification order

`wubu_wizard_trace_ingest_buffer` rejects (with a negative status code and no
corpus output) when:

* the file is empty or a line has no terminating newline (`ETORN`);
* a line is empty, too long, has a CR, bad JSON, missing/duplicate/unknown
  keys, a non-integer counter, or a malformed escape (`EFORMAT`);
* `schema` is not exactly `wubu_wizard_trace` (`ESCHEMA`);
* `seq` is not the contiguous 0-based record index (`EFORMAT`);
* a record step is outside `[min_step, max_step]` or decreases (`EBOUND`);
* `prev_hash` does not link to the running head, or the recomputed
  `hash` differs from the declared `hash` (`EHASH`);
* owner / task id disagrees with the caller pin (or with record 0 when the
  caller adopts identity from the trace) (`EOWNER` / `ETASK`);
* the chain exceeds `max_records` (`EBOUND`);
* a pinned 32-byte head or `expected_records` count does not match the
  verified chain (`EHASH` / `ETORN`).

A cleanly truncated tail is internally consistent by construction, so the
tail check is what catches it: pass `pin_head` (the trusted head from the
resume verifier) or `expected_records`.  The unit suite demonstrates both.

## Deterministic corpus

Accepted records are rendered line-by-line into a plain-text corpus:

```
wubu_wizard_trace owner=<owner> task=<task> records=<N>
seq=<n> step=<s> kind=<tool_step|permission> outcome=<allow|deny> tool=<escaped> value=<v> latency_us=<l> detail=<escaped>
...
trace_head=<64-hex chain head>
```

Record bytes are deterministically escaped (`\n`, `\r`, `\t`, `\\`, `\xNN`)
so the corpus is stable printable ASCII.  The corpus SHA-256 is reported by
the ingest CLI and is identical across repeated runs.

## Outcome policy

`WuBuWizardTraceIngestConfig.outcome_policy` selects how verified records are
rendered.  It is applied **after** the entire trace has been verified (hash
chain, identity pin, step bounds, head pin and expected count); a policy can
never drop a record before verification or hide a tampered trace.

| Policy | Value | Behavior |
| --- | --- | --- |
| `WUBU_WIZARD_TRACE_OUTCOME_KEEP_ALL` | `keep-all` | Default; renders every verified record. Preserves the historical corpus byte-for-byte. |
| `WUBU_WIZARD_TRACE_OUTCOME_ALLOW_ONLY` | `allow-only` | Renders only `outcome=allow` records; the corpus header `records=` counts the kept records and the `trace_head=` footer still records the full chain head. |
| `WUBU_WIZARD_TRACE_OUTCOME_PARTITION` | `partition` | Builds two disjoint corpora — accepted-only and rejected-only — via the partition entry points. Both must be non-empty. |

Any empty-result policy fails closed with `WUBU_WIZARD_TRACE_EEMPTY` (`-50`,
`empty_result`): an all-deny trace under `allow-only`, or an all-allow /
all-deny trace under `partition`, emits no corpus and returns a non-zero
status.  There is no hardcoded threshold; the only policy input is the config
enum.

Report fields added for outcome-aware ingestion:

| Field | Meaning |
| --- | --- |
| `records_kept` / `records_filtered` | Verified records rendered / excluded by the policy |
| `corpus_digest` / `corpus_bytes` | Digest and size of the primary corpus (keep-all: full; allow-only and partition: accepted-only) |
| `allow_corpus_digest` / `allow_corpus_bytes` | Digest and size of the accepted-only corpus |
| `deny_corpus_digest` / `deny_corpus_bytes` | Digest and size of the rejected-only corpus |

For `keep-all`, `corpus_digest` and `corpus_bytes` are byte-identical to the
pre-policy implementation.

## API

| Function | Purpose |
| --- | --- |
| `wubu_wizard_trace_default_config` / `_validate_config` | caller-owned identity, step bounds, record budget, optional head pin, outcome policy |
| `wubu_wizard_trace_ingest_buffer` | verify an in-memory JSONL trace and build the deterministic corpus (keep-all / allow-only) |
| `wubu_wizard_trace_ingest_file` | verify a trace file and build the corpus in memory |
| `wubu_wizard_trace_ingest_to_file` | verify a trace and atomically write the corpus |
| `wubu_wizard_trace_ingest_partition_buffer` | verify a trace and build the accepted-only and rejected-only corpora in memory |
| `wubu_wizard_trace_ingest_partition_files` | verify a trace and atomically write both partitioned corpora |
| `wubu_wizard_trace_ingest_cli` | verify + write + emit one canonical JSON summary line |
| `wubu_wizard_trace_ingest_cli_partition` | verify + write both partitioned corpora + emit one canonical JSON summary line |
| `wubu_wizard_trace_outcome_policy_name` / `_parse` | policy enum name / fail-closed CLI text parser |
| `wubu_wizard_trace_parse_hex` / `_format_hex` | 64-hex digest helpers |
| `wubu_wizard_trace_status_name` | human-readable status |

## CLI wiring

`wubu_wizard_train` ingests a verified trace, writes the deterministic
training corpus, optionally splits a held-out validation corpus at a newline
boundary, and then runs the normal train/eval loop:

```bash
./wubu_wizard_train \
  --trace trace.jsonl --trace-out train_corpus.txt \
  --trace-val-out val_corpus.txt --trace-val-frac 0.2 \
  --trace-owner wubuos-owner --trace-task task-alpha \
  --trace-expect-records 48 --trace-head <64-hex> \
  --teacher teacher.safetensors --steps 80 --seed 42 \
  --report report.json
```

`--trace` flags: `--trace-out`, `--trace-val-out`, `--trace-val-frac`,
`--trace-owner`, `--trace-task`, `--trace-min-step`, `--trace-max-step`,
`--trace-max-records`, `--trace-expect-records`, `--trace-head`.

`wubuos` exposes the standalone ingest/convert path:

```bash
./wubuos --wizard-trace-ingest trace.jsonl --wizard-trace-out corpus.txt \
  --wizard-trace-owner wubuos-owner --wizard-trace-task task-alpha \
  --wizard-trace-expect-records 48 \
  --wizard-trace-policy allow-only
```

Accepted-only and rejected-only corpora:

```bash
./wubuos --wizard-trace-ingest trace.jsonl \
  --wizard-trace-policy partition \
  --wizard-trace-out accepted_corpus.txt \
  --wizard-trace-deny-out rejected_corpus.txt \
  --wizard-trace-owner wubuos-owner --wizard-trace-task task-alpha \
  --wizard-trace-expect-records 48
```

`wubuos` flags: `--wizard-trace-ingest`, `--wizard-trace-out`,
`--wizard-trace-owner`, `--wizard-trace-task`, `--wizard-trace-head`,
`--wizard-trace-min-step`, `--wizard-trace-max-step`,
`--wizard-trace-max-records`, `--wizard-trace-expect-records`,
`--wizard-trace-policy keep-all|allow-only|partition`,
`--wizard-trace-deny-out`.

Policy parsing is fail-closed: an unknown policy name, `--wizard-trace-deny-out`
without `--wizard-trace-policy partition`, or `partition` without
`--wizard-trace-deny-out` exits non-zero and writes no corpus.  The CLI JSON
summary adds `policy`, `records_kept`, `records_filtered`,
`allow_corpus_bytes` / `allow_corpus_sha256`,
`deny_corpus_bytes` / `deny_corpus_sha256`, and (partition) `allow_corpus_path`
/ `deny_corpus_path` alongside the existing fields.

## Contract tests and measured results

`tests/test_wizard_trace_ingest.c` is the contract suite.  It builds real
provenance traces through `wubu_os_resume`, exports them with
`wubu_os_resume_export_jsonl`, and exercises:

* a valid trace is accepted, the chain head matches the resume provenance,
  the corpus is non-empty and deterministic, and identity adoption works;
* tampered detail / tool / seq / step / value / latency / hash fields,
  unknown keys and duplicate keys are rejected;
* empty and mid-line-torn traces are rejected;
* a cleanly dropped tail is rejected by `expected_records` and by a pinned
  head (an unpinned internal chain intentionally accepts `N-1`);
* wrong schema, wrong owner, wrong task id and mixed task ids are rejected;
* step bounds, `max_records`, and configuration validation are enforced;
* `wubu_wizard_trace_ingest_to_file` writes a readable corpus on success and
  writes nothing on failure;
* allow-only excludes every `outcome=deny` record while the chain head,
  accepted count and identity still cover the full trace;
* partition writes two deterministic corpora with distinct digests whose
  record counts sum to the verified total;
* a tampered deny record is rejected under allow-only (`EHASH`), so filtering
  can never bypass whole-trace verification;
* empty-result policies fail closed (`EEMPTY`); keep-all reproduces the
  historical corpus byte-for-byte.

Measured on this worktree (2026-12-28):

| Metric | Value |
| --- | --- |
| Contract assertions | `108 / 108` passed (standard and ASan+UBSan+LSan) |
| `valid_accept` | `1` |
| `tamper_probes` / `tamper_accept` | `10` / `0` |
| `torn_probes` / `torn_accept` | `6` / `0` |
| `cross_task_probes` / `cross_task_accept` | `3` / `0` |
| `schema_probes` / `schema_accept` | `1` / `0` |
| `outcome_probes` / `outcome_accept` | `1` / `0` |
| `empty_probes` / `empty_accept` | `2` / `0` |
| `partition_probes` / `partition_mismatch` | `1` / `0` |
| Fixture corpus (8 records) | `1022` bytes, deterministic `true` |

### Outcome-aware ingestion, before and after

Fixed fixture: the 8-record verified trace emitted by
`./test_wizard_trace_ingest --emit-trace fixture.jsonl 8 42 wubuos-owner
task-alpha` (chain head `38913ace…fda735`), containing 3 allow and 5 deny
records.  Measured on `main` at `aee0891` (before) and on this lane (after):

| Policy / state | Records kept / filtered | Corpus bytes | Corpus SHA-256 |
| --- | --- | --- | --- |
| Before (single flattened corpus) | `8 / 0` | `1022` | `304eedf71dacd4436cabb6bb46ee4ec4e2dc1b397975bb03ef910eadb9dec57d` |
| After: `keep-all` (unchanged) | `8 / 0` | `1022` | `304eedf71dacd4436cabb6bb46ee4ec4e2dc1b397975bb03ef910eadb9dec57d` |
| After: `allow-only` | `3 / 5` | `473` | `51d838a334ca0b25dc8bbcf1c7d4d1d6bc77f2c5cfdb247edb0198180a068d50` |
| After: `partition` accepted | `3 / 5` | `473` | `51d838a334ca0b25dc8bbcf1c7d4d1d6bc77f2c5cfdb247edb0198180a068d50` |
| After: `partition` rejected | `5 / 3` | `688` | `2157f9878c5bb18cb53a581c371065bd522fba969d19a5476892faab07bdfcc3` |

The before corpus contained both `outcome=allow` (3 lines) and `outcome=deny`
(5 lines).  The allow-only corpus contains 3 `outcome=allow` lines and zero
`outcome=deny` lines; partition counts sum to the verified total (`3 + 5 = 8`)
and the two digests differ.  In every case `accepted` is 8 and the reported
`chain_head` is the full-trace head.

Caveat: outcome filtering is a data-curation control, not a measured
improvement to wizard BPC.  The numbers above show that the derived corpus
bytes are outcome-stratified and deterministic; they do not establish a model
quality win.  No `wubu_wizard_train` BPC comparison is claimed here.

### Short live ingest + train/eval

A 48-record verified trace (`wubuos-owner`, `task-alpha`, chain head
`c064bc3c…c2afe6`) was emitted through the resume provenance exporter, ingested
through the live CLI, and split 80/20:

| Metric | Value |
| --- | --- |
| Accepted / rejected | `48` / `0` |
| Corpus size / SHA-256 | `5626` bytes / `b7d4646b…06cce7` |
| Train / held-out split | `4507` / `1119` bytes |
| `control_bpc` (random-init) | `8.2017` |
| `absorbed_bpc` | `8.2232` |
| `student_bpc` (held-out) | `1.5106` |
| `bpc_gain` | `6.6910` |
| `max_bn2` / `mean_kl` | `0.6449` / `0.00948` |
| Byte-exact reload | `true` |
| Repeat run | corpus and report byte-identical |

A tampered copy of the same trace was rejected by both CLIs with
`hash_mismatch` (`rc=-42`, `accepted=0`, `rejected=1`, `rc=1`) and wrote no
corpus.

Caveat: this is a deterministic synthetic provenance fixture with a
same-generator held-out split on the tiny CPU preset and an 80-step schedule.
The `bpc_gain` shows the ingest-to-training path is live and numerically
active; it is not a general model-quality claim.

Targeted verification commands run for this lane:

```
make clean && make -j4 all && make -j4 fast
./scripts/check_all_headers.sh
make -j4 test_wizard_trace_ingest test_wizard_trace_ingest_san
./test_wizard_trace_ingest
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
  UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_wizard_trace_ingest_san
python3 scripts/wubu_wizard_trace_ingest_gate.py --self-test
python3 scripts/wubu_wizard_trace_ingest_gate.py \
  --binary ./test_wizard_trace_ingest --wubuos ./wubuos
```

## Agent-turn export contract tests

`tests/test_wubu_os_agent_trace.c` + `scripts/wubu_os_agent_trace_gate.py`
(`make eval-wubuos-agent-trace`) prove the live producer side: an agent
journal produced by `wubu_os_agent_turn()` exports a trace that
`wubu_wizard_trace_ingest_buffer()` accepts (`accepted > 0`, `rejected == 0`)
with a byte-identical corpus across repeated exports; tampered, truncated and
broken-chain traces are rejected with no corpus; legacy 24-byte
`WUBU_OS_AGENT_MUT_TURN` journals still replay and recover identically; a
rejected expression exports `deny`; and empty/over-long expressions stay
bounded and escaped.  The Python gate also drives the live `wubuos` CLI end to
end (`--agent-turn … --agent-trace-out`, `--wizard-trace-ingest`, missing
trace, unwritable path).

The targeted Python gate parses the contract binary JSON and the live
`wubuos --wizard-trace-ingest` JSON for keep-all, allow-only and partition,
and its `--self-test` plants failure modes (kept-count mismatch, deny line in
an allow-only corpus, equal digests, accepted tamper, non-zero empty accept).
## Atomic corpus writes (symlink-safe)

`wubu_wizard_trace_ingest_to_file` stages the corpus in the target directory
with `open(O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC, 0600)` and commits it
with `rename(2)`. The previous writer used `fopen("<corpus>.tmp.<pid>", "wb")`,
which follows a pre-planted symlink at that predictable name (CWE-377/CWE-59):
a local attacker could redirect the corpus into an arbitrary file, and a
pre-existing regular temp file from another writer was truncated. The exclusive
open refuses any existing name; collisions advance to
`<corpus>.tmp.<pid>.<attempt>` without touching the existing object. The temp
file is `fsync`ed before the rename.

Regression: `tests/test_wizard_trace_ingest_atomic.c` (dedicated, numeric gate).

| Atomic-write gate | Before | After |
| --- | --- | --- |
| `symlink_temp_probes` / `symlink_temp_followed` | `2` / `2` | `2` / `0` |
| `regular_temp_probes` / `regular_temp_clobbered` | `1` / `1` | `1` / `0` |
| `corpus_regular` (committed regular files / writes) | `2` / `4` | `4` / `4` |
| Assertions | `18` passed, `5` failed | `23` passed, `0` failed |

References: [Rule: insecure temporary file handling (CWE-377/CWE-59)](https://github.com/usnistgov/macos_security/issues/826),
[Symlink and TOCTOU races in privileged file handling](https://onlysecurity.com/blog/ksec_worldwide/symlink-and-toctou-races-in-privileged-file-handling-a-linux-checklist).

## Phase 20 Lane 10 red-team audit

- Re-ran the 48-record ingest through `wubuos --wizard-trace-ingest` and
  `wubu_wizard_train --trace`: `accepted/rejected 48/0`, corpus `5626` bytes,
  `corpus_sha256 = b7d4646b…06cce7`, `chain_head = c064bc3c…c2afe6`, split
  `4507 / 1119`, and the 80-step train run reproduced `control_bpc 8.2017`,
  `student_bpc 1.5106`, `bpc_gain 6.6910`, `max_bn2 0.6449`; a repeat run was
  byte-identical for both corpus and report.
- Tampering a hash digit, a `prev_hash` digit, or any of the 13 keys was
  rejected with `hash_mismatch` (`rc=-42`) / `bad_format` with no corpus file;
  all `--trace-*` / `--wizard-trace-*` flags were confirmed wired (wrong
  owner/task → `-43`/`-44`, step bound / max-records → `-45`, wrong count →
  `-46`).  A 200,000-mutation fuzz of a valid trace produced zero accepted
  traces.
- Hygiene fix: the new `test_wizard_trace_ingest` / `_san` binaries were added
  to `.gitignore` (the lane added the suites to `TEST_SUITES` without the
  ignore entries).
- No accepted tampered trace and no unwired CLI path was found.

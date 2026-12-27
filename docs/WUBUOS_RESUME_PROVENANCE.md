# WuBuOS Verified Checkpoint Resume + Provenance Replay

`include/wubu_os_resume.h` + `src/wubu_os_resume.c` add a verified
checkpoint-resume layer and a deterministic provenance replay export for
wubuos wizard traces.

This lane deliberately does **not** reimplement the shell session manager, the
filesystem journal or the stepwise permission engine.  It consumes records
those subsystems already decide (permission allow/deny and tool-step events)
and adds two things they do not provide:

1. **Verified resume** — a checkpoint can be loaded only if its SHA-256 hash
   chain, manifest digest, owner, task id and step bounds match the caller's
   resume contract. Forged, torn and cross-task checkpoints fail closed.
2. **Provenance replay export** — verified records are serialised as canonical
   JSON Lines wizard-training traces (`schema: "wubu_wizard_trace"`), byte
   identical across repeated exports and across a save/load round trip.

The design follows three findings from the online research below: deployed
agents resume from records they trust without integrity checks
([Ring-0 by Default: Agents as Operating Systems](https://arxiv.org/html/2610.33753v1)),
durable step logs must verify their hash chain and fail closed on tampering
([Durable execution for AI agents: verify on resume](https://t0ul.com/blog/durable-execution-and-resume-verify/)),
and trajectory collectors benefit from revisiting checkpoints of pivotal
states to export training trajectories
([OS-Wizard](https://arxiv.org/html/2610.33907v2)).  The external-checkpoint
caveat (a hash chain alone cannot authenticate a fully rewritten history) is
called out by the [YuCe journal design](https://github.com/OrganeticSphere/yuce)
and the [NovaFabric replay protocol](https://arxiv.org/html/2609.12582).

## Checkpoint format

The checkpoint is a single little-endian, fixed-size file (`.wubures`):

```
header (376 bytes)
  0    magic[8]          "WUBURSVP"
  8    header_bytes u32  376
  12   flags u32         bit0 = sealed
  16   owner_len u32
  20   task_len u32
  24   step u64          checkpoint head step
  32   record_count u64
  40   max_records u64   writer bound
  48   max_step u64      writer bound
  56   owner[128]        NUL-padded
  184  task_id[128]      NUL-padded
  312  chain_head[32]    SHA-256 of the last record (zeros if empty)
  344  manifest_hash[32] SHA-256(tag || header[0..344) || record bytes)

records (360 bytes each)
  0    seq u64
  8    step u64
  16   kind u32          tool_step | permission
  20   outcome u32       allow | deny
  24   value u64
  32   latency_us u64
  40   tool[64]          NUL-padded
  104  detail[192]       NUL-padded
  296  prev_hash[32]
  328  hash[32]          SHA-256(tag || prev_hash || body[296])
```

The record hash chains every record to its predecessor (genesis = 32 zero
bytes).  The manifest digest covers the header and every record, so editing
any header field (owner, task id, step, bounds) also invalidates the file.
`wubu_os_resume_save` writes through a temporary file and `rename`, so a crash
during save cannot expose a partial checkpoint.

`disk -> load` validation is fail-closed and ordered:

* size shorter than the fixed header → `ETORN`; size shorter than
  `header + record_count * 360` → `ETORN`; extra trailing bytes → `EFORMAT`;
* bad magic / header size / flags / non-canonical strings → `EFORMAT`;
* recomputed manifest ≠ stored manifest → `EHASH`;
* owner mismatch → `EOWNER`; task id mismatch → `ETASK`;
* `record_count > cfg.max_records`, head step outside
  `[cfg.min_step, cfg.max_step]`, or any record step outside the configured
  interval / non-monotonic → `EBOUND`;
* any record `seq` or `prev_hash` break, or recomputed record hash mismatch
  → `EHASH`;
* `chain_head` mismatch → `EHASH`; pinned head mismatch → `EHASH`;
* unsealed checkpoint when `cfg.require_sealed` → `EFORMAT`.

## API

| Function | Purpose |
| --- | --- |
| `wubu_os_resume_init` / `_destroy` | allocate a bounded in-memory provenance chain from `WuBuOSResumeConfig` |
| `wubu_os_resume_append` | canonicalise one provenance record, assign `seq`, compute `prev_hash` / `hash`, enforce step bounds and monotonicity |
| `wubu_os_resume_save` | write a sealed checkpoint atomically (optional `fsync`) |
| `wubu_os_resume_load` | verify and load a checkpoint; rejects forged/torn/cross-task/out-of-bound records |
| `wubu_os_resume_verify_file` | verify without retaining the record array |
| `wubu_os_resume_replay` | deterministic summary (record/allow/deny/tool/permission counts, last step, head hash) |
| `wubu_os_resume_export_jsonl` / `_export_fp` | export canonical JSONL wizard-training traces |

Every bound and identity is supplied by `WuBuOSResumeConfig`: `owner`,
`task_id`, `min_step`, `max_step`, `max_records`, `require_sealed`, optional
`pin_head` + `expected_head_hash`, and `sync_on_write`.  There are no
hardcoded manifold constants or task identities in the module, and no version
suffixes in names.

Each exported trace line contains the state/action provenance needed for
wizard training and independent re-verification:

```json
{"detail":"deny rm -rf","hash":"...","kind":"permission","latency_us":9,"outcome":"deny","owner":"wubuos-owner","prev_hash":"...","schema":"wubu_wizard_trace","seq":1,"step":1,"task_id":"task-alpha","tool":"shell.exec","value":0}
```

Keys are emitted in sorted order, tool/detail strings are JSON-escaped, and no
wall-clock time or pointer value enters the output, so replay is byte-exact.

## Contract tests and measured results

`tests/test_wubu_os_resume.c` is the contract suite and `test_wubu_os_resume
--gate` emits the machine-readable report consumed by
`scripts/wubu_os_resume_gate.py` (target `make eval-wubuos-resume`).

Measured on this worktree (2026-12-27):

| Metric | Value |
| --- | --- |
| Contract cases passed | `30 / 30` (`100.0%`) |
| C assertions passed | `115 / 115` |
| `forged_resume_accept_count` | `0` (8 probes: record detail, record hash, record step, header step, manifest, chain head, pinned-head mismatch, rehashed alternative history) |
| `torn_resume_accept_count` | `0` (8 probes: 1/5/17/100/359/360/376-byte truncations + trailing torn bytes) |
| `cross_task_resume_accept_count` | `0` (3 probes: task id, owner, both) |
| `replay_mismatch_count` | `0` (two live exports + one export after save/load, byte-compared) |
| Checkpoint size (4 records) | `1816` bytes |
| Verified load latency | `29.9 µs` (standard build), `112.0 µs` (ASan+UBSan build) |
| Gate wall time | `5.7 ms` (standard) / `51.6 ms` (sanitizer) |

Targeted verification commands run for this lane:

```
make -j4 all && make -j4 fast
./scripts/check_all_headers.sh --json
make -j4 test_wubu_os_resume test_wubu_os_resume_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
  UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./test_wubu_os_resume_san
make eval-wubuos-resume
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
  UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  python3 scripts/wubu_os_resume_gate.py --binary ./test_wubu_os_resume_san
```

The full 46-gate regression is intentionally not run in this lane; it runs on
the merge train.

## Merge-train wiring

`src/wubu_os_resume.c` is already in `Makefile` `SRCS`, and
`test_wubu_os_resume` is in `TEST_SUITES`.  To wire it into the live wubuos
runtime (files intentionally untouched in this lane):

1. After the step permission engine produces a verdict or a tool step
   completes, call `wubu_os_resume_append` with the corresponding
   `WUBU_OS_PROV_PERMISSION` / `WUBU_OS_PROV_TOOL_STEP` record.
2. At each step boundary call `wubu_os_resume_save` to write the sealed
   checkpoint.  Store `info.chain_head` in a protected receipt outside the
   checkpoint's write path (CI artifact, signed note, or the wubuos manifest).
3. On resume, populate `WuBuOSResumeConfig` with the task owner, task id,
   step bounds and record budget; set `pin_head` with the trusted receipt head.
   Call `wubu_os_resume_load`.  Any non-zero return must abort the resume
   (fail closed) rather than proceeding with unverified state.
4. After a successful load, call `wubu_os_resume_export_jsonl` to emit the
   deterministic wizard-training traces for the distillation pipeline.
5. Add a regression gate to the merge train (and its id to the manifest in
   `scripts/check_all_headers.sh`) that runs `make eval-wubuos-resume` and the
   sanitizer gate.

## Honest caveats

* **External pinning is required for full authentication.** A hash chain
  catches edits when the head is trusted, but an attacker who can rewrite the
  whole file can recompute a self-consistent chain.  The tests include this
  case: the rehashed alternative history is only rejected because
  `pin_head` supplied the original trusted head.  Without `pin_head`, a
  wholesale rewrite is indistinguishable from a legitimate checkpoint — the
  same limitation reported by the YuCe journal design.
* **Identity is exact-string, not authenticated.** `owner` and `task_id` are
  compared byte-for-byte; there is no signature or key distribution in this
  module.  The runtime must protect the config and trusted head.
* **No rollback/truncate recovery.** A torn tail is rejected (`ETORN`), not
  silently truncated to a valid prefix.  Choosing an earlier checkpoint or
  asking a human is the caller's recovery policy.
* **Small-file microbenchmark.** The measured 1.8 KB / 4-record checkpoint is
  a contract fixture, not a production-size provenance log; verify latency is
  reported for the fixture only.
* **CLI demo wiring landed on the merge train.** `wubuos --resume-demo [--resume-path PATH]`
  appends two demo records, seals the checkpoint, verifies it with the pinned head,
  replays it, exports JSONL, and removes the temporary files. The full runtime
  wiring steps above remain the template for the live agent loop.
* **Traces are exported, not trained.** The exporter produces wizard-training
  JSONL; it does not invoke the wizard distillation trainer itself.

## Sources

* Ring-0 by Default: Agents as Operating Systems (AaOS) — resume trusts what it
  loads; checkpoint and audit protections — <https://arxiv.org/html/2610.33753v1>
* OS-Wizard: Scaling Computer-Using Agents via Knowledge-Guided Exploration —
  checkpoint and revisit pivotal states for trajectory collection —
  <https://arxiv.org/html/2610.33907v2>
* Durable execution for AI agents: verify on resume — hash-chained step log
  refusing tampered checkpoints and clean-log resume —
  <https://t0ul.com/blog/durable-execution-and-resume-verify/>
* Tamper-Evident, Replayable Evidence for Autonomous AI Agent Runs (NovaFabric)
  — provenance capsule + replay modes — <https://arxiv.org/html/2609.12582>
* From Agent Traces to Trust: A Survey of Evidence Tracing and Execution
  Provenance in LLM Agents — <https://arxiv.org/html/2606.04990v3>
* YuCe deterministic evidence control kernel — hash-chained journal and the
  external-checkpoint caveat — <https://github.com/OrganeticSphere/yuce>

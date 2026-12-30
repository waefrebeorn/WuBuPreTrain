# WuBuOS Pre-Effect Hash-Chained Taint Log

`include/wubu_os_taint_log.h` + `src/wubu_os_taint_log.c` add the provenance and
accountability layer for the `wubuos` reference monitor:

1. **Taint gate** — bytes copied from untrusted inputs (fetched pages, file
   reads, extension results) are registered per task. An effect whose typed
   arguments overlap that taint under any configured byte window is denied
   unless an operator review covers `(task_id, SHA-256(args))`.
2. **Pre-effect hash-chained log** — every decision (allowed, denied, review)
   is appended as a SHA-256 hash-chained record and made durable *before* the
   effect is allowed to run. Missing pre-logs and broken chains fail closed.

The module is self-contained and does not re-implement the effect outbox,
capability delegation, fetched-content lifecycle, resume provenance, or the
filesystem journal. It is designed to be called from the effect dispatch path
that those lanes share at merge time.

## Research Source

The design follows the taint-gate and write-ahead hash-chain mechanism in
**AaOS: *The Agent Runs in Ring 3: An Operating System Kernel for LLM Agents***
([abstract](https://arxiv.org/abs/2612.14107),
[HTML](https://arxiv.org/html/2612.14107), Section 3.8 and Algorithm 1):

* A taint set holds untrusted bytes per task; an effect is held when a window
  of its arguments of length `w ∈ {8, 16, 32}` occurs in the taint set.
* A gate decision record is hash-chained with SHA-256 and made durable before
  the effect runs, so denials are recorded too.
* The chain is verified on replay; without an externally anchored head, a
  verified prefix is indistinguishable from the whole (the paper's Theorem 4).

WuBu projections of that technique:

| AaOS mechanism | WuBu implementation |
| --- | --- |
| Per-task taint set `T_t` | `wubu_os_taint_register(log, task_id, bytes, len, digest)` |
| Overlap predicate `g_T(e)` over windows `{8,16,32}` | `WuBuOSTaintLogCfg.windows[]` / `wubu_os_taint_gate` |
| Hold tainted unreviewed effect | gate returns `WUBU_OS_ETAINT_EDENIED` with `decision=DENY` |
| Operator approval out of band | `wubu_os_taint_review` (task + argument digest) |
| Write-ahead hash chain `h_i = H(h_{i-1} ‖ r_i)` | `WBTL` records with `prev_hash` + `record_hash` (SHA-256) |
| Replay/recovery | `wubu_os_taint_log_replay` / `_verify` (chain + deterministic digest) |
| Wizard-training evidence | replay report (counts, head hash, replay digest, record decisions) |

## Record Format

All integers are little-endian. A record is a fixed 160-byte header plus the
UTF-8 `effect_id` and `task_id` bytes:

```
offset  size  field
  0      4   magic "WBTL"
  4      8   seq (0-based, contiguous)
 12      4   kind (1 = effect gate decision, 2 = operator review)
 16      4   flags (bit0 allowed, bit1 tainted, bit2 reviewed)
 20      4   effect_kind (caller operation tag)
 24      4   effect_id_len
 28      4   task_id_len
 32     32   arg_digest   = SHA-256(effect args)
 64     32   taint_digest = SHA-256(registered taint digests for the task; zero if clean)
 96     32   prev_hash    = previous record's record_hash (zero for seq 0)
128     32   record_hash  = SHA-256(bytes[0..128) ‖ effect_id ‖ task_id)
160    ...  effect_id ‖ task_id
```

`wubu_os_taint_log_replay` validates the magic, sequence continuity, previous
hash, per-record hash and payload bounds. Any mismatch returns
`WUBU_OS_ETAINT_ECHAIN` with `report.ok == false` and `report.broken == true`.
A torn tail is treated as a broken chain (fail-closed), not silently repaired.

## Taint Gate Semantics

`wubu_os_taint_gate` computes `SHA-256(args)` and scans all registered taint
buffers for the same `task_id` with the configured windows. A match marks the
effect `tainted`. Reviews are keyed on `(task_id, arg_digest)` and are
themselves hash-chained as `kind=2` records, so they survive re-initialisation
and appear in replay evidence.

```
tainted && !reviewed  -> DENY  (record written, return WUBU_OS_ETAINT_EDENIED)
tainted &&  reviewed  -> ALLOW (pre-effect record written and fsynced first)
!tainted              -> ALLOW (pre-effect record written and fsynced first)
log append fails      -> DENY  (fail-closed; no effect allowed)
chain broken/missing  -> DENY  (fail-closed)
```

`WuBuOSTaintLogCfg.sync_on_write` controls `fsync` per record (default on) and
`verify_chain_on_gate` re-verifies the on-disk chain before every append
(default on, so same-size in-place tampering is caught immediately). Every
window length, byte budget, entry cap, id cap, path and fsync choice is carried
by `WuBuOSTaintLogCfg`/CLI; nothing is compiled into the module.

## API Surface

| Function | Purpose |
| --- | --- |
| `wubu_os_taint_log_default_config` / `_validate_config` | configurable bounds and windows |
| `wubu_os_taint_log_init` / `_destroy` | open/replay chain, rebuild reviews, fail closed on corruption |
| `wubu_os_taint_register` | add untrusted bytes to a task's taint set (bounded) |
| `wubu_os_taint_review` | operator approval for one `(task, arg_digest)`, hash-chained |
| `wubu_os_taint_gate` | pre-effect decision + durable hash-chained record |
| `wubu_os_taint_log_replay` / `_verify` | verify chain and emit deterministic evidence |
| `wubu_os_taint_stats` | in-memory gate counters |

## Measured Results

Environment: CPU-only Linux, `gcc -std=c11 -Wall -Wextra -Werror`.

```
./test_wubu_os_taint_log
./test_wubu_os_taint_log_san
make eval-wubuos-taint-log
```

Latest standard-build report (`WUBU_OS_TAINT_LOG_GATE_JSON`):

| Metric | Value |
| --- | --- |
| `contract_cases_passed` | **100.00%** (`88/88`) |
| `unlogged_effect_count` | **0** |
| `broken_chain_accept_count` | **0** |
| `tainted_unreviewed_accept_count` | **0** |
| `replay_mismatch_count` | **0** |
| `gate_calls` | `95` |
| `allowed_effects` / `denied_effects` | `81` / `14` |
| `tainted_denied` / `reviewed_allowed` | `7` / `4` |
| `records_replayed` / `log_bytes` | `12` / `11,638` |
| gate latency, `sync_on_write=false` | mean `60.51 µs`, max `115.69 µs` |
| single gate, `sync_on_write=true` | `2.40 ms` |

Both the standard and ASan+UBSan+LSan binaries pass with zero leaks/UB, and
`scripts/wubu_os_taint_log_gate.py --self-test` rejects 26 planted failing
reports. The targeted gate (`make eval-wubuos-taint-log`) exits `0`.

Contract fixtures exercised by `tests/test_wubu_os_taint_log.c`:

* clean effect is recorded on disk before `WUBU_OS_OK` is returned,
* unlinked/missing pre-effect log denies a clean effect,
* 7-byte copy below the 8-byte window is clean; 8-byte window match is denied,
* tainted unreviewed effect denied and counted, review then allows it, and the
  review persists across destroy/re-init,
* chain corruption at magic/seq/prev-hash/record-hash/effect-id and truncation
  all return `WUBU_OS_ETAINT_ECHAIN`; same-size in-place tampering is rejected
  by the live gate,
* two replays and a byte-copy replay produce identical head hashes and replay
  digests,
* custom window configurations, entry/byte/id/arg bounds fail closed.

## Merge-Train Wiring


**Merge-train status:** wired into `wubuos` as `--taint-log` via
`src/wubu_os_train_wiring.c` and registered as full-regression Gate AY.
This is a contract-level CLI hook; the module is not yet composed into the
live agent enforcement path, and its gate numbers remain deterministic
synthetic-fixture measurements.

**Phase 21 Lane 32 composition (persistent shell effect boundary):** the gate
is now called on the real command-execution boundary of
`wubu_os_shell_session_run()` via
`wubu_os_shell_session_attach_taint(session, WuBuOSTaintLog *log, const char *task_id)`.
After the lexical policy and `wubu_os_exec_allow` checks and before
`shell_exec_command()` the shell builds the typed effect (canonical command
bytes, resolved cwd, configured interpreter, task id; bounded by
`WuBuOSTaintLogCfg`), calls `wubu_os_taint_gate()`, and on deny journals
`deny_taint`, increments `WuBuOSShellStats.taint_denied`, returns
`WUBU_OS_SHELL_ETAINT` and never launches the interpreter. A review covering
the exact serialized arguments (built with
`wubu_os_shell_serialize_taint_args()`) allows the same command. Measured on
this lane: tainted command denied `rc=-8` with
`taint_checked=1 taint_denied=1 allowed=0` and no artifact; after review the
same command ran (`rc=0`, `taint_checked=2 taint_denied=1 allowed=1`). The
`wubuos --shell-cmd` CLI path stays unattached, so its behavior is unchanged.
This is userspace composition, not kernel enforcement.

This lane is disjoint from `src/wubu_os_main.c`, so it ships as a library plus
contract gate. The merge train should:

1. Register `eval-wubuos-taint-log` as a full-regression gate (the targeted
   Makefile target and gate script are ready).
2. In the unified effect dispatch path (after capability delegation and effect
   classification, before the outbox releases or executes anything):
   * call `wubu_os_taint_register` when the fetched-content lane accepts
     untrusted bytes for a task;
   * build a `WuBuOSTaintEffect` from the typed effect arguments and call
     `wubu_os_taint_gate`; execute only on `WUBU_OS_OK` with
     `decision == WUBU_OS_TAINT_DECISION_ALLOW`;
   * on `WUBU_OS_ETAINT_EDENIED`, hold the effect for operator review and call
     `wubu_os_taint_review` only from the operator path;
   * re-gate deferred outbox effects at commit time against the then-current
     taint set (the AaOS commit rule).
3. Optionally expose the gate in `wubuos` via a dedicated small entry; do not
   merge this lane's files by copying the other phase 13 lane files.

## Honest Caveats

* **Not yet wired into the live `wubuos --shell-cmd` CLI**
  (`src/wubu_os_main.c` is owned by the merge train). The shell session API is
  composed via `wubu_os_shell_session_attach_taint()`, but the CLI does not
  attach it; the measured gate numbers come from the dedicated contract tests
  and the library-level before/after reproduction, not from a live agent
  session.
* **Taint bytes are in-memory only.** Effect decisions and reviews are durable
  in the chain, but registered taint buffers must be re-established after a
  restart by the fetched-content lane; only the review registry and decision
  history are reconstructed from the log.
* **Tamper evidence, not tamper proofing.** SHA-256 chaining detects edits to
  existing records, but a writer with file access can truncate the tail unless
  the head hash is anchored outside the agent's reach (AaOS pins the log in a
  root-only directory). The merge train should store the log outside task
  sandboxes and anchor the head.
* **Latency grows with log length** while `verify_chain_on_gate=true` (full
  chain verification before each append). Measured mean latency above is on a
  64-record chain. For long-lived logs, disable the per-gate full verify and
  rely on init/replay checks, or add a checkpointed head.
* **Single-writer assumption.** There is no cross-process file lock; concurrent
  writers to one log will fail the size/chain checks but were not designed for.
* **Exact window matching only.** Configured byte windows (default 8/16/32) do
  not catch transformed/encoded copies of untrusted data. A false positive
  holds an effect for review (safe direction); a false negative requires other
  mediation layers.
* **Reviews are digest-bound.** Any change to effect arguments produces a new
  digest and requires a fresh review.
* **Synthetic contract fixtures.** The test suite does not run a live
  prompt-injection benchmark or a trained wizard model; it verifies the
  mechanical pre-log, taint and replay contract.

# WuBuOS: Kernel Substrate for LLM Agents

`wubuos` is the small kernel layer that turns WuBu's existing memory and tool
primitives into a typed syscall surface for an LLM-agent runtime. It does not
re-implement any of those primitives: it composes them through their public
headers.

## Layers

| Kernel layer | Existing WuBu module reused | Syscalls |
| --- | --- | --- |
| Memory + storage | `wubu_kvfs_pager` (`include/wubu_kvfs_pager.h`) | `MEM_MOUNT`, `KV_STORE`, `KV_FETCH` |
| Scheduler | `wubu_hive_mesh` MPSC bounded queue (`include/wubu_hive_mesh.h`) | `SCHED_YIELD` |
| Tool sandbox | `wubu_sym_eval` (`include/wubu_rlvr.h`) | `TOOL_EXEC` |
| Generation | WuBuHive RNG + KVFS output ring | `GENERATE` |

The kernel is deliberately single-address-space and deterministic: the queue is
a bounded power-of-two MPSC ring, dispatch order is FIFO, and worker selection
is a pure function of the configured policy, dispatch sequence, and syscall
identity.

## Worker routing

- `round_robin` — worker `seq % workers`.
- `least_loaded` — the worker with the fewest dispatched syscalls.
- `affinity` — hashes the full syscall identity (`op`, `arg_a`, `arg_b`,
  `arg_u64`, and expression bytes) with FNV-1a followed by a 64-bit avalanche
  finalizer, then prefers that worker. If accepting the preferred worker would
  push `max_worker_share - min_worker_share` above `max_fairness_skew`, the
  syscall spills to the least-loaded worker instead. Set
  `max_fairness_skew = 1.0` to recover strict sticky affinity, at the cost of
  unbounded skew on skewed key distributions.

Before this change the affinity hash covered only `(op, arg_a, arg_b)` and took
the raw FNV low bits modulo the worker count. Syscalls that differed only in
`arg_u64` or expression text collapsed onto one worker: the 1024-syscall smoke
workload measured a fairness skew of `0.65625` against the `0.05` gate
(`ok=false`). The `test_wubu_os_scheduler` suite now enforces
`skew <= max_fairness_skew` for 2/4/8 workers plus deterministic,
policy-invariant result digests.

## KV error classification

`wubu_os_kv_store` / `wubu_os_kv_fetch` compare the pager CRC counter before and
after the pager call, so a real CRC corruption maps to `WUBU_OS_ECRC` while
bounds or I/O failures stay `WUBU_OS_EIO` even after an earlier CRC error.

## Configuration

Every knob is supplied through `WuBuOSConfig` (and exposed as `wubuos` CLI
flags). There are no manifold constants or scheduler magic numbers in the
source.

- `queue_depth` — bounded scheduler queue (power of two)
- `workers` — worker lanes
- `policy` — `round_robin`, `least_loaded`, or `affinity`
- `kv_budget_bytes` — retained resident KV byte bound
- `kv_layers`, `kv_d_model`, `kv_page_tokens`, `kv_ram_pages`,
  `kv_quant_mode`, `kv_max_ctx`, `kv_max_gen`, `kv_top_k`, `kv_search_beam`,
  `kv_index_fanout`, `kv_prefetch_depth`, `kv_output_ring`, `curvature`,
  `max_norm2_ratio`, and the eviction weights — forwarded verbatim to
  `WuBuKVFSPagerConfig`
- `tool_max_depth`, `tool_max_expr_len` — trapped symbolic tool limits
- `max_dispatch_us`, `max_fairness_skew`, `min_tool_reject_rate` — smoke gates

`wubu_os_init` rejects a configuration whose resident page capacity exceeds
`kv_budget_bytes`, so a memory bound cannot be silently ignored.

## Trapped tool syscalls

`wubu_os_tool_eval` pre-validates an expression before delegating to
`wubu_sym_eval`:

- rejects shell metacharacters (`; | & $ \` \\ ' " < >`) and control characters
- rejects unbalanced parentheses and nesting deeper than `tool_max_depth`
- rejects expressions longer than `tool_max_expr_len`
- relies on `wubu_sym_eval` for exact-integer arithmetic, div-by-zero,
  modulo-by-zero, and integer-overflow rejection

The smoke run exercises a deterministic malformed corpus (div-by-zero,
overflow, deep nesting, shell metacharacters, trailing tokens) and requires a
rejection rate of `1.0`.

## Deterministic smoke workload

`wubuos --smoke` schedules `--syscalls` typed syscalls in batches that fill the
bounded queue, then dispatches them FIFO. After dispatch it flushes and
compacts the mounted KVFS pager and re-reads a page from disk to verify the
CRC32C trailer.

The emitted JSON report contains:

- `avg_dispatch_us` — average dispatch microseconds per syscall, measured on the
  thread CPU clock so host preemption cannot inflate the smoke gate
- `queue_max_depth` / `queue_violations` — queue bound evidence
- `fairness_skew` — max worker share minus min worker share
- `retained_kv_bytes` / `peak_kv_bytes` / `kv_budget_violations`
- `kv_crc_errors`
- `tool_malformed_total` / `tool_malformed_rejected` / `tool_reject_rate`
- `result_digest` — deterministic cross-run result fingerprint

`scripts/wubu_os_smoke.sh` runs the smoke twice (checking digest determinism),
verifies every numeric gate, and independently drives `--tool-eval` with
malformed expressions. `make eval-wubuos` builds and runs it.

## Gate

The regression runner's Gate Y (`scripts/wubu_regression_eval.sh`) drives the
smoke script with config keys `gate_y_min_syscalls`,
`gate_y_sched_overhead_max_us`, `gate_y_fairness_max_skew`,
`gate_y_kv_budget_kb`, and `gate_y_tool_reject_rate`. Any violation fails the
gate; there are no warnings-only paths.

## Sources

- AIOS: LLM Agent Operating System — <https://arxiv.org/html/2403.16971>
  (source: <https://github.com/agiresearch/AIOS>)
- Agent libOS: library-OS runtime for capability-controlled LLM agents —
  <https://arxiv.org/html/2606.03895v1>
- ModelOS: elevating large models to first-class OS abstractions —
  <https://arxiv.org/html/2612.35986>
- SGLang Model Gateway bounded-load routing-key affinity —
  <https://github.com/sgl-project/sglang/issues/33625>
- CheckCo: Checkpoint-Coordinated Load Balancing for Skewed Event Streams —
  <https://arxiv.org/html/2611.22476>
- Parallel Stream Processing Against Workload Skewness and Variance —
  <https://arxiv.org/html/1610.05121v2>

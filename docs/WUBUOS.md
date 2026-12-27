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
is a pure function of the configured policy and dispatch sequence.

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

- `avg_dispatch_us` — average dispatch microseconds per syscall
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

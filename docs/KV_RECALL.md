# Two-Regime Long-Context Paged-KV Recall (Gate AG)

`include/wubu_kv_recall.h` + `src/wubu_kv_recall.c` repair the evicted-content
recall collapse on top of the existing hierarchical KV pager. They never
re-implement the page store, the Poincare landmark index or the needle bench:
every page write/read, index build, top-k retrieval and CRC32C integrity check
goes through `wubu_kvfs_pager_*` (`wubu_kvfs_pager_index_build`,
`wubu_kvfs_pager_retrieve`, `wubu_kvfs_pager_read_page`,
`wubu_kvfs_pager_page_resident`, `wubu_kvfs_pager_bench_needle`), and the
in-ball readout renormalisation reuses `wubu_hyp_state_renorm` from
`wubu_kvfs.h`.

## Two-regime composition

| Regime | Where it lives | What attends |
| --- | --- | --- |
| Resident window | `WuBuKvRecallCfg.window_tokens` tokens in RAM | every head attends locally |
| Evicted pages | pager page files, `topk_pages` per query | only retrieval heads, after the gate opens |

Each query is a real multi-head attention readout:

1. All heads score the resident window (`window_tokens` most recent K/V).
2. A query-key similarity gate, derived from the top-k Poincare retrieval
   distance (`wubu_kv_recall_gate_score(d) = exp(-d)`), compares against
   `score_floor`. When it opens, the module retrieves `topk_pages` pages,
   reads them through the fail-closed pager reader (CRC32C + size + finiteness),
   and blends the paged attention readout into the retrieval heads using
   `blend_weight`.
3. Non-retrieval heads (`head >= retrieval_heads`) never read evicted pages.
   The report exposes `retrieval_head_hits` / `nonretrieval_head_hits` and
   `head_split_ok`, so an evicted needle can only ever be recalled through the
   retrieval heads.

Every parameter is a `WuBuKvRecallCfg` field supplied by the caller:
`page_tokens`, `window_tokens`, `topk_pages`, `n_heads`, `retrieval_heads`,
`curvature`, `score_floor`, `max_bn2`, `probe_bytes`, `needles`,
`depth_buckets`, plus span/query/noise/BPC knobs. Nothing is a compile-time
manifold constant or hyperparameter.

## Hyperbolic YaRN/NTK scaling and salience-preserving retention

Three additional config groups are fully caller-supplied:

* **Positional scaling** — `rope_base`, `ntk_scale`, `yarn_scale`,
  `yarn_extrapolation`, `yarn_beta_fast`, `yarn_beta_slow`, `yarn_orig_ctx`,
  `pos_phase_weight`. `wubu_kv_recall_rope_frequency` mixes the NTK-aware base
  boost with the YaRN interpolation ramp; `wubu_kv_recall_hyperbolic_phase`
  maps positions into the Poincaré ball so the relative phase stays bounded at
  1M context; `wubu_kv_recall_position_score` folds the pair-averaged phase into
  the attention logits (weighted by `pos_phase_weight`).
* **Salience-preserving retention** — `salient_pages` pins the top high-surprise
  evicted pages (peak per-token surprise, normalised by the global peak and
  filtered by `salience_floor`) into the retrieval candidate set;
  `salient_tokens` bounds the per-page token budget. `wubu_kv_recall_retain_tokens`
  selects the highest-surprise tokens plus recency, preserving positional order.
* **Exact byte accounting** — `wubu_kv_recall_read_page` reports exact
  quantized K+V bytes from the page header (`data_bytes` minus the landmark)
  rather than an FP32 estimate, so `paged_kv_bytes_per_token` /
  `retained_kv_bytes_per_token` are exact for INT4/INT8/FP16.

Measured retention ablation on the default 1 MiB Gate AG probe:
`--kv-recall-salient-tokens 32` cuts `retained_kv_bytes_per_token` from `38.5`
to `9.625` while `evicted_paged_recall` stays `1.000`. See
[`docs/LONGCTX_NIAH_RETRIEVAL.md`](LONGCTX_NIAH_RETRIEVAL.md) for the full
audit and 10%/50%/90% multi-depth + distractor test results.

## Benchmark and planted fixtures

`wubu_kv_recall_run` streams a deterministic high-entropy haystack (random
24-bit token ids, random unit K/V with small norm) sized to `probe_bytes`
(1 MiB KV at the default 16-dim, FP16 probe), plants factual spans at
`needles` positions spread across `depth_buckets` evicted depth buckets and
`resident_needles` positions inside the resident window, and measures:

* `evicted_paged_recall` — fraction of evicted needles recovered via retrieval
  heads;
* `resident_recall` — fraction of window needles recovered locally;
* per-bucket recall -> `best_bucket_recall`, `worst_bucket_recall`,
  `depth_gap_pp`;
* `disk_reads`, `page_read_bytes`, `full_kv_bytes`, `kv_bytes_ratio`;
* held-out BPC (`heldout_bpc_paged` vs `heldout_bpc_resident`, delta) under a
  Gaussian per-coordinate log-loss with caller-supplied `bpc_sigma`;
* `max_bn2` (after `wubu_hyp_state_renorm`) and `nan_inf`.

Planted fixtures that must fail closed:

* a payload byte flipped in a page file (CRC32C mismatch) and a page truncated
  below its header are both rejected (`corrupt_page_rejected`,
  `truncated_page_rejected`);
* an always-emit-needle cheat policy trips the depth/flip guard
  (`cheat_flip_false_positive_rate`, `always_emit_cheat_rejected`);
* the haystack itself is audited with a real `gzip -9` ratio and a unique
  5-gram ratio so a boilerplate haystack cannot hide the recall collapse.

## Gate AG

`scripts/wubu_kv_recall_gate.py` (Make target `eval-kv-recall`) parses the
`KV_RECALL_GATE_JSON` report and fails non-zero on any violation or missing /
non-finite metric:

| Check | Default |
| --- | --- |
| `evicted_paged_recall` | `>= 0.90` at `needles = 9`, `probe_bytes = 1048576` |
| `resident_recall` | `>= 0.90` |
| `depth_gap_pp` | `<= 10.0` |
| `disk_reads` | `>= 1`, `kv_bytes_ratio <= 0.5` |
| `heldout_bpc_delta` | `<= 0.01` |
| `max_bn2` / `nan_inf` | `<= 0.999` / `== 0` |
| haystack entropy | `gzip >= 0.35`, unique 5-gram `>= 0.95` |
| fixtures | corrupt/truncated page rejected, head split OK, cheat rejected |

Thresholds live in `CONFIG_SPEC` (`gate_ag_*`) and are passed through
`CFG_GATE_AG_*`. The gate is registered as `AG` in
`scripts/wubu_regression_eval.sh` with dependency `E`.

## Measured on this worktree (default Gate AG run)

`make eval-kv-recall` on the merge worktree (CPU only, `needles = 9`,
`probe_bytes = 1048576`, `page_tokens = 128`, `window_tokens = 256`,
`topk_pages = 1`, `n_heads = 4`, `retrieval_heads = 3`, `depth_buckets = 5`):

| Metric | Measured |
| --- | --- |
| `evicted_paged_recall` | `1.000` |
| `resident_recall` | `1.000` |
| `depth_gap_pp` | `0.00` |
| `disk_reads` | `22` |
| `page_read_bytes` / `kv_bytes_ratio` | `315392` bytes / `0.30078125` (exact quantized bytes vs `1048576` FP32 resident KV bytes) |
| `paged_kv_bytes_per_token` | `38.5` (`9.625` with `--kv-recall-salient-tokens 32`, recall held at `1.000`) |
| `heldout_bpc_resident` -> `heldout_bpc_paged` | `1.09316` -> `1.09679` (`heldout_bpc_delta = +0.00363`) |
| `max_bn2` / `nan_inf` | `0.02886` / `0` |
| `haystack_gzip_ratio` / `haystack_unique_5gram_ratio` | `0.580` / `1.000` |
| `test_kv_recall` suite | `149 passed, 0 failed` (also clean under `make san`) |

Caveats: these numbers come from the deterministic synthetic haystack
fixtures above (not a trained checkpoint), were measured CPU-only, and the
module has not yet been red-team audited. `wubu_kv_recall` is now wired into
the live CLI via `--kv-recall` (standalone or attached to `--load` / `--eval`),
which reports recall plus real KV byte accounting per token and can emit a
`wubu.kv_recall.cli/1` JSON report (see
[`docs/LIVE_CLI_WIRING.md`](LIVE_CLI_WIRING.md)); the fixture haystack itself
is still synthetic.

## Sources (live Keenable graph-hop)

* Beyond Token Eviction: Mixed-Dimension Budget Allocation for Efficient KV Cache Compression — https://arxiv.org/pdf/2603.20616v1
* IndexMem: Learned KV-Cache Eviction with Latent Memory — https://arxiv.org/pdf/2605.25475
* CompressKV: Semantic-Retrieval-Guided KV-Cache Compression — https://arxiv.org/html/2606.24467
* Beyond the Smoothness-Recall Paradox: Dual-Regime Composable NTK Memory — https://arxiv.org/pdf/2612.37426.pdf
* SieveKV: Semantic Multi-signal Eviction for Long-Context Retrieval — https://link.springer.com/10.1007/978-981-92-3417-2_19
* ReST-KV: Robust KV Cache Eviction — https://arxiv.org/html/2605.08840v1
* Post-Compression KV Repair for Long-Context Agentic LLM Inference — https://icml.cc/virtual/2026/75269
* KV cache compaction / head-heterogeneous allocation (ACL 2026 Findings 1580) — https://aclanthology.org/2026.findings-emnlp.1580.pdf
* KV cache compression with head dimensions (EMNLP 2026 main 2162) — https://aclanthology.org/2026.emnlp-main.2162.pdf

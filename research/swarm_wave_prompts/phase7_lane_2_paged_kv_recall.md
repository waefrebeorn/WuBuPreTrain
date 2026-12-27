# Phase 7 Lane 2: Long-Context Paged-KV Evicted-Recall Repair (Gate AG)

Owned files (disjoint): `include/wubu_kv_recall.h` (new), `src/wubu_kv_recall.c` (new), `tests/test_kv_recall.c` (new), `docs/KV_RECALL.md` (new), `scripts/wubu_kv_recall_gate.py` (new), `research/swarm_wave_prompts/phase7_lane_2_paged_kv_recall.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-kv-recall` plus new `SRCS`/`TEST_SUITES` entries for `wubu_kv_recall` and `test_kv_recall` only; `scripts/wubu_regression_eval.sh` Gate `AG` (`gate_AG`, `[AG]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry) and `CONFIG_SPEC` keys `gate_ag_*`.

Goal:
1. Add a two-regime long-context recall module layered on the existing pager (`include/wubu_kvfs_pager.h`: `wubu_kvfs_pager_retrieve`, `wubu_kvfs_pager_index_build`, `wubu_kvfs_pager_read_page`, `wubu_kvfs_pager_bench_needle`) and `include/wubu_kvfs.h` (`wubu_kvfs_eval_needle`). Do not re-implement the page store, index or needle bench.
2. Implement a **resident window + evicted-page reader** composition: a small resident window attends locally; a query-key similarity gate (retrieval-head aware — treat retrieval heads separately from non-retrieval heads) decides when to pull `topk_pages` from the pager and blend their KV into the attention readout. Evicted factual spans must be recoverable, not discarded.
3. Every parameter (`page_tokens`, `window_tokens`, `topk_pages`, `n_heads`, `curvature`, `score_floor`, `max_bn2`, `probe_bytes`, `needles`, `depth_buckets`) is a `WuBuKvRecallCfg` field supplied by the caller; nothing is a compile-time constant.
4. `tests/test_kv_recall.c` must exercise: high-entropy haystack (gzip ratio and unique-5-gram audits so a boilerplate haystack cannot hide the collapse), resident vs evicted depth buckets, a `1 MiB` probe, a planted corrupt/truncated page that must be rejected, and an always-emit-needle cheat policy that must fail the depth/flip guard. `scripts/wubu_kv_recall_gate.py` parses the JSON report and fails non-zero on any violation.

Strict numeric failing gates (fail loudly, never warn):
- `evicted_paged_recall >= gate_ag_min_evicted_recall` (default `0.90`) at `gate_ag_needles` (default `9`) and `gate_ag_probe_bytes` (default `1048576`); the current live value is `0.0` (evicted-collapse).
- `resident_recall >= gate_ag_min_resident_recall` (default `0.90`); the current live value is `37.5`.
- depth gap between the best and worst bucket `<= gate_ag_max_depth_gap_pp` (default `10.0`); the current live value is `100.0`.
- at least `gate_ag_min_disk_reads` (default `1`) page reads from the pager (proves the evicted path is actually exercised), with page-read bytes `<= gate_ag_max_kv_bytes_ratio` (default `0.5`) times the full resident KV bytes.
- held-out BPC delta `<= gate_ag_max_bpc_delta` (default `0.01`) vs the resident control; `max_bn2 <= gate_ag_bn2_max` (default `0.999`); `0` NaN/Inf.
- a corrupt/truncated page must fail closed (planted fixture exists); `0` leaks under `make san` and `0` UBSan diagnostics.
- Any missing or non-finite metric in the gate JSON must fail the gate.

Sources / graph-hop (all URLs from live `keenable` calls on 2026-12-26):
- Beyond Token Eviction: Mixed-Dimension Budget Allocation for Efficient KV Cache Compression — https://arxiv.org/pdf/2603.20616v1
- IndexMem: Learned KV-Cache Eviction with Latent Memory — https://arxiv.org/pdf/2605.25475
- CompressKV: Semantic-Retrieval-Guided KV-Cache Compression — https://arxiv.org/html/2606.24467
- Beyond the Smoothness-Recall Paradox: Dual-Regime Composable NTK Memory — https://arxiv.org/pdf/2612.37426.pdf
- SieveKV: Semantic Multi-signal Eviction for Long-Context Retrieval — https://link.springer.com/10.1007/978-981-92-3417-2_19
- ReST-KV: Robust KV Cache Eviction — https://arxiv.org/html/2605.08840v1
- Post-Compression KV Repair for Long-Context Agentic LLM Inference — https://icml.cc/virtual/2026/75269
- KV cache compaction / head-heterogeneous allocation (ACL 2026 Findings 1580) — https://aclanthology.org/2026.findings-emnlp.1580.pdf
- KV cache compression with head dimensions (EMNLP 2026 main 2162) — https://aclanthology.org/2026.emnlp-main.2162.pdf

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test` (100% pass), `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB), `scripts/check_all_headers.sh --json` (pass), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AG` green; commit cleanly on branch (do NOT push). Do not implement anything outside the owned files and shared hot-file anchors.

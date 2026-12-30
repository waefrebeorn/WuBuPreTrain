# Phase 6 Lane 4: wubuos Persistent Agentic Filesystem KV-Cache & Multi-Turn Tool-Use Native Training (Gate AD)

Owned files (disjoint): `include/wubu_os_agent.h` (new), `src/wubu_os_agent.c` (new), `tests/test_wubu_os_agent.c` (new), `docs/WUBUOS_AGENT.md` (new), `scripts/wubu_os_agent_gate.py` (new), `research/swarm_wave_prompts/phase6_lane_4_wubuos_agentic_kvfs.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-wubuos-agent` plus new `SRCS`/`TEST_SUITES` entries for `wubu_os_agent` and `test_wubu_os_agent` only; `scripts/wubu_regression_eval.sh` Gate `AD` (`gate_AD`, `[AD]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry) and `CONFIG_SPEC` keys `gate_ad_*`.

Goal:
1. Add an episode-persistent agentic session layer on top of the existing `include/wubu_os.h` (`wubu_os_init`, `wubu_os_submit`, `wubu_os_run_pending`, `wubu_os_kv_store`, `wubu_os_kv_fetch`, `wubu_os_tool_eval`, `wubu_os_tool_audit`) and `include/wubu_kvfs_pager.h`. Do not re-implement the KVFS pager or the syscall ABI.
2. Implement **filesystem-as-memory across context resets** (MemGPT virtual-context pattern): the agent writes/revises/searches a bounded continuation file in an episode-persistent workspace directory, then recovers state byte-exactly after a context reset. Workspace root, continuation filename, `max_turns`, `context_resets`, `kv_budget_pages`, `max_continuation_bytes`, and the interior bound are fields of `WuBuOSAgentCfg`.
3. Implement **multi-turn tool use**: each turn submits a `WUBU_OS_SYSCALL_TOOL_EXEC` expression evaluated by the exact symbolic evaluator. Unsafe expressions (shell escapes, environment access, non-whitelisted operators) must be rejected by `wubu_os_tool_audit`/`wubu_os_tool_eval`, counted in `tool_rejected`, and never executed.
4. Implement **crash-safe journal replay**: every state mutation is appended to an atomic journal (pending -> payload -> commit); `wubu_os_agent_recover` must replay exactly the committed prefix and leave no torn page. Add a corruption fixture that must be rejected (not silently repaired).
5. Implement KV admission/budgeting so prefix eviction cannot trigger a metastable recompute loop; `kv_budget_pages` is enforced, and page eviction never loses a committed continuation byte.
6. `scripts/wubu_os_agent_gate.py` parses the C test JSON report and exits non-zero on any violated threshold; `tests/test_wubu_os_agent.c` must include both passing and planted-failing fixtures.

Strict numeric failing gates (fail loudly, never warn):
- Continuation-file round-trip across `>= gate_ad_min_resets` (default `3`) context resets must lose `0` bytes (byte-exact SHA-256 equality); any mismatch is FAIL.
- Long-context needle recall after filesystem round-trip must be `>= gate_ad_min_recall` (default `0.90`) at `gate_ad_needle_tokens` (default `1048576`) using `wubu_kvfs_eval_needle`.
- Multi-turn execution must have `>= gate_ad_min_turns` (default `50`) turns with schema-validation failure rate `0.0%` and `0` unsafe tool expressions accepted (every planted unsafe expression rejected).
- Storage amplification `<= gate_ad_max_amplification` (default `1.1`) times input tokens.
- Crash recovery: after a simulated abort at a seeded step, restored state must match the committed prefix bit-exactly (`0` lost committed bytes, `0` torn reads).
- `max_bn2 <= gate_ad_bn2_max` (default `0.80`), `0` leaks under `make san`, `0` UBSan diagnostics.
- Any missing or non-finite metric in the gate JSON must fail the gate.

Sources / graph-hop (live-verified 2026-12-29 via web search/fetch; requested keenable/fxread binaries are absent in this container):
- Filesystems for AI Agents: A Survey of Architectural Patterns and Open Design Questions — https://arxiv.org/abs/2612.31379
- Understanding and Preventing KV Capacity Driven Metastability in Agentic LLM Serving — https://arxiv.org/abs/2612.38927
- MemStretch: Recovering Lost KV Cache in Disaggregated LLM Serving — https://arxiv.org/abs/2612.41918
- MemGPT: Towards LLMs as Operating Systems — https://arxiv.org/abs/2310.08560
- PagedAttention: Efficient Memory Management for LLM Serving — https://arxiv.org/abs/2309.06180
- H2O: Heavy-Hitter Oracle for Efficient Generative Inference — https://arxiv.org/abs/2306.14048

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test` (100% pass), `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AD` green; commit cleanly on branch. Do not implement anything outside the owned files and shared hot-file anchors.

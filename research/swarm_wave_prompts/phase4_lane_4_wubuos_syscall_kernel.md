# Phase 4 Lane 4: Lily Pad -> `wubuos` Kernel Substrate (Scheduler + Memory + Trapped Tool Syscalls)
Owned files (disjoint): `include/wubu_os.h` (new), `src/wubu_os.c` (new), `src/wubu_os_main.c` (new), `tests/test_wubu_os.c` (new), `docs/WUBUOS.md` (new), `scripts/wubu_os_smoke.sh` (new).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-wubuos` (and new `SRCS`/`CORE_TEST_BINS` entries for the wubuos module only); `scripts/wubu_regression_eval.sh` Gate `Y` (`gate_Y`, `[Y]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER` entry) and `CONFIG_SPEC` keys `gate_y_*`.
Goal:
1. Build the next compounding subsystem toward `wubuos`: a small LLM-agent kernel with typed system calls for model generation, memory (KV page mount), storage (KVFS), tool execution, and scheduling.
2. Reuse the existing `wubu_kvfs_pager`, `wubu_hive_mesh`, and `wubu_sym_eval` tool path through their public headers; do not fork or duplicate their logic.
3. Provide a `wubuos` executable (from `src/wubu_os_main.c`) with config-driven queue depth, worker count, KV budget, and policy so no manifold or scheduler constant is hardcoded.
4. Enforce bounded memory, deterministic scheduling, and tool-exec safety under a strict smoke + unit gate.
Strict numeric failing gates (fail loudly, never warn):
- Fail if a smoke run scheduling at least `gate_y_min_syscalls` (default `1024`) syscalls exceeds `gate_y_sched_overhead_max_us` (default `50`) average dispatch microseconds per syscall.
- Fail if the scheduler queue ever exceeds the configured bound or shares skew more than `gate_y_fairness_max_skew` (default `0.05`) between workers.
- Fail if retained KV bytes exceed `gate_y_kv_budget_kb` (default `4096`) or if any KV page fails its CRC check.
- Fail if any malformed tool expression (div-by-zero, overflow, deep nesting, shell metacharacters) is accepted; require `gate_y_tool_reject_rate` (default `1.0`).
- Fail if `make san` reports any leak on the scheduler/KVFS path.
Sources / graph-hop (real URLs found via `keenable`):
- AIOS: LLM Agent Operating System — https://arxiv.org/html/2403.16971 (source: https://github.com/agiresearch/AIOS)
- Agent libOS: library-OS runtime for capability-controlled LLM agents — https://arxiv.org/html/2606.03895v1
- ModelOS: elevating large models to first-class OS abstractions — https://arxiv.org/html/2612.35986
Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch. Do not implement anything outside the owned files.

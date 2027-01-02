# Phase 10 Plumber Check — Full-System Wiring Audit + Unified E2E Gate (Gate AS)

`scripts/wubu_plumber_check.py` is the fail-closed wiring audit for the
`WuBuPreTrain` production stack. It answers two questions with non-zero exit
codes when the answer is "no":

1. Is every production `src/*.c` module genuinely reachable from a production
   entry point through a real `#include` + exported-symbol call graph?
2. Is every CLI flag accepted by `wubu_main.c` / `wubu_os_main.c` (and the
   other production entry points) actually consumed by a production path?

Tests (`tests/`) are never part of the traversal, so a module that is only
referenced by a unit test or dead code is reported as **unwired** and fails the
gate.

## How the check works

- Parses `SRCS` (and `TEST_EXTRA_SRCS`) from `Makefile` plus every `src/*.c`.
- Extracts each module's exported `wubu_*` symbols from its header
  (`include/<module>.h` or `src/<module>.h`) and confirms a non-`static`
  definition exists in the matching `.c` file.
- Strips comments/strings, then builds a symbol-level call graph from every
  production entry point (`wubu_main.c`, `wubu_os_main.c`, `main.c`,
  `wubu_wizard_main.c`). A module is *wired* only when a reachable source file
  references one of its exported symbols.
- Fails non-zero if any `src/*.c` module is unreachable (dead / tests-only).
- Extracts every `strcmp(argv[i], "--flag")` branch from the entry points,
  resolves the variable(s)/field(s) assigned by the branch, and fails if the
  value is never read outside the argv parse loop (ignoring plain declarations)
  or inside another production module. Meta flags (`--help`/`-h`) are exempt.

Run it directly:

```bash
python3 scripts/wubu_plumber_check.py
python3 scripts/wubu_plumber_check.py --json
make eval-plumber          # plumber check + header check + test_plumber_e2e
```

`make eval-plumber` is Gate `AS` in `scripts/wubu_regression_eval.sh`.

## Before / After wired module counts

Measured on this branch before and after the Phase 10 plumbing pass:

| State | Wired / Total | Unwired modules |
| --- | ---: | --- |
| Before (main) | **33 / 46** | 13 |
| After (plumber) | **46 / 46** | **0** |

Per-binary reachability after the pass: `wubu_fast` 38/46, `wubuos` 21/46,
`wubu_pretrain` 9/46, `wubu_wizard_train` 17/46 (union = 46/46).

After the Phase 10 Lane 1/5 merge (shared live CLI wiring + unified model
family), the same audit reports **50 / 50** wired (per-binary: `wubu_fast`
45/50, `wubuos` 26/50, `wubu_pretrain` 9/50, `wubu_wizard_train` 17/50;
union = 50/50, 0 unwired).

Current tree (Gate AS repair): `src/wubu_gpu_train_loop.c` declared its four
entry points (`wubu_gpu_train_buffer`, `wubu_gpu_train_stream`,
`wubu_gpu_set_training_requested`, `wubu_gpu_training_requested`) only in the
shared `src/wubu_gpu_backend.h`, so the plumber's per-module export scan saw no
exports and reported it unwired. Those declarations now live in
`src/wubu_gpu_train_loop.h` (included by the module and re-exported from
`src/wubu_gpu_backend.h`), so the call graph from `wubu_main.c` /
`wubu_model.c` reaches the module. Audit reports **146 / 146** wired with 0 CLI
flag problems; `make -j2 wubu-fast` and `./scripts/check_all_headers.sh` pass.

Gate AS repair (hierarchy spans): `src/wubu_hierarchy_spans.c` exported
`wubu_hierarchy_span_pairs` but declared it only in the public
`include/wubu_model.h`, so the plumber's per-module export scan looked for
`src/wubu_hierarchy_spans.h` / `include/wubu_hierarchy_spans.h`, found none and
reported the module unwired. The module now has its own export header
`src/wubu_hierarchy_spans.h` (included by the module; the public declaration in
`wubu_model.h` is unchanged and identical), so `wubu_model.c` reaches it. Audit
reports **158 / 158** wired with 0 CLI flag problems.

Modules wired in this pass (all now reachable from a real CLI switch with real
runtime execution):

| Module | CLI switch | Runtime path |
| --- | --- | --- |
| `wubu_kv_recall.c` | `--kv-recall` | Two-regime evicted-page recall over the KVFS pager (`wubu_kv_recall_run`) |
| `wubu_hyper_rl.c` | `--hyper-rl` | Geodesic GRPO shaping + weakest-link objective gate (`wubu_hyper_rl_gate_run`) |
| `wubu_wizard_distill.c` | `--wizard-distill` | Teacher-shard export → merge-once → on-policy distillation (`wubu_wizard_distill_run`) |
| `wubu_flex_train.c` | `--flex-train` | MLA forward + MTP loss/grad + CanvasGPT patch write/read |
| `wubu_fastgemm.c` | `--fastgemm` | Fused BitBall GEMM + flash-hyperbolic attention parity |
| `wubu_aether_sync.c` | `--aether-sync` | Multi-pool local windows → outer geodesic sync round |
| `wubu_omni_world.c` | `--omni-world` | Causal frame transport + episodic keyframe bank retrieval |
| `wubu_omni_reason.c` | `--omni-reason` | ZLoss/softcap + flow-matching balancer + ZClip + curriculum plan |
| `wubu_omni_systems.c` | `--omni-systems` | Synthetic doc generation + telemetry JSON + streaming hash |
| `wubu_omni_unify.c` | `--omni-unify` | Unified live harness (text + RGB → token stream → step) |
| `wubu_os_agent.c` | `wubuos --agent-turn EXPR` | Persistent workspace agent turn + journal + state digest |
| `wubu_os_tool_rl.c` | `wubuos --tool-rl` | Tool-use RL env + GRPO + held-out eval + unsafe probes |
| `wubu_nemo_speech.c` | `wubuos --voice-turn` | Streaming speech front-end + voice-agent tool turn |

Also added `--fastpath` on `wubu_fast` (sets `WuBuConfig.fastpath` for the
training/eval/load paths so the fused hot path is reachable from the CLI).

## Unified end-to-end pipeline (`tests/test_plumber_e2e.c`)

`test_plumber_e2e` is one continuous run that proves the modules work together,
not as isolated toys:

1. real text tokenization → causal byte-patch plan (`wubu_byte_patch_plan_build_entropy`)
2. model init with `fastpath` → forward/backward on the real bytes
3. Riemannian optimizer step (`wubu_riem_adam_step`) on a ball slice of the gradient
4. bidirectional physics scaling: `nest_ball` + `widen_ffn` (grow) →
   `fold_ffn` + `merge_ball_best` (shrink) → interior clamp + telemetry
5. paged-KV evicted recall (`wubu_kv_recall_run`) with corrupt/truncated/cheat guards
6. checkpoint `wubu_save` → `wubu_load`: bit-exact params, provenance
   `created_unix`, config fingerprint, zero NaN, reloaded `max_bn2 < 0.85`
7. `wubuos` trapped tool evaluation + syscall ABI submission, then a hyperbolic
   voice/speech turn (`wubu_voice_turn_*`) committed as a wubuos tool turn and
   a streaming speech feed.

It is part of `TEST_SUITES`, so it runs under `make test`, `make san` and
`make eval-plumber`.

## `wubu_pretrain` CLI fail-closed parsing (`tests/test_wubu_pretrain_cli.c`)

The `wubu_pretrain` front-end (`src/main.c`) no longer relies on `atol` or
silently drops flags:

- numeric options (`--workers`, `--budget-kb`, `--steps`) use a strict
  `strtol` check (empty, trailing junk, and overflow are rejected with exit 2);
- `--workers` is bounded by `WUBU_HIVE_MAX_WORKERS` (64), so the CLI can no
  longer accept a value the hive would silently clamp to 1 worker;
- `--demo` / `--bench` reject training override flags instead of ignoring them,
  and `--demo --bench` is rejected as ambiguous;
- missing option values report `requires a value`; `--help`/`-h` prints usage;
  `--f16`/`--no-f16` toggle register-f16 explicitly;
- a working budget smaller than the tile scratch budget is rejected instead of
  producing a `[OVER]` run.

Regression: `make test_wubu_pretrain_cli && ./test_wubu_pretrain_cli`
(40 assertions, 0 failures). Before the fix: `--steps 10abc` exited 0 with 1
step, `--workers 100` exited 0 with a hive fallback to 1 worker, and
`--demo --space goku` / `--bench --steps 1` exited 0 while ignoring the flag.

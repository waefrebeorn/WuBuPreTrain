# Phase 8 Lane 4: NeMo SLERM — Geodesic Guardrails, Switchyard Router, Trace Compass & Evaluator (Gate AP)

Owned files (disjoint): `include/wubu_nemo_guard_eval.h` (new), `src/wubu_nemo_guard_eval.c` (new), `tests/test_nemo_guard_eval.c` (new), `docs/NEMO_GUARD_SWITCH_EVAL.md` (new), `research/swarm_wave_prompts/phase8_lane_4_nemo_guardrails_switchyard_eval.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` (`test_nemo_guard_eval`, `test_nemo_guard_eval_san`, link `src/wubu_nemo_guard_eval.c` into `wubu_fast` and `wubuos_fast`); `scripts/wubu_regression_eval.sh` Gate `AP` and `CONFIG_SPEC` keys `gate_ap_*`; `scripts/check_all_headers.sh`.

Goal (SLERM NVIDIA-NeMo `Guardrails`, `Switchyard`, `Evaluator`, `eval-author`, `nemo-compass`, `Lens` into pure C11 non-Euclidean `~ WuBu ~`):
1. Build pure C11 **Geodesic Guardrails** (programmable hyperbolic radial/angular safety rails with deterministic allow/block/rewrite), **Switchyard Multi-Shell Router** (routes requests across WuBu shell depths/loop counts/backends by curvature pressure and latency budget), **Lens Manifold Telemetry** (live JSON snapshot of `max_bn2`, per-shell curvature, effective rank, entropy), **Trace Compass** (hyperbolic clustering of rollout failures), and **Evaluator + Eval-Author** (external JSONL benchmark adapter + coverage-gap generator).
2. Wire guardrails and telemetry into live `wubu_fast` inference path (`--guardrails`, `--lens-json`).
3. Include planted-failing fixtures (bypassed unsafe rail, routing miscalibration, telemetry NaN) that fail loudly. All knobs configurable; zero version numbers.

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, `scripts/check_all_headers.sh --json`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AP` green; commit cleanly on branch (do NOT push).


RESUME NOTE: previous attempt died on provider rate-limit ("stream disconnected"). Inspect existing uncommitted/committed work in /workspace/WuBuPreTrain-phase8-l4 (git status/diff), keep valid partial work, finish the task, merge current main (e194283) into this branch if needed (union-resolve shared hot files, never drop gates), update README.md and relevant docs/ for the new module, and pass all gates. Do NOT push. Write final report to /tmp/wubu_swarm/phase8_l4_r2/final_report.md.

# Phase 6 Lane 3: Live Bidirectional Physics-Bounded Scaling During Real Parquet Pretraining (Gate AC)

Owned files (disjoint): `scripts/wubu_parquet_autoscale.py` (new), `tests/test_parquet_autoscale.py` (new), `docs/PARQUET_AUTOSCALE.md` (new), `scripts/wubu_autoscale_gate.py` (new), `research/swarm_wave_prompts/phase6_lane_3_parquet_autoscale.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-autoscale`; `scripts/wubu_regression_eval.sh` Gate `AC` (`gate_AC`, `[AC]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry) and `CONFIG_SPEC` keys `gate_ac_*`.

Goal:
1. Build a live autoscaling controller that drives the *existing* physics-bounded scaling surface (`include/wubu_physics_scale.h` / `WuBuScaleConfig`, CLI `--physics-scale auto`, `--scale-*` flags in `src/wubu_main.c`) over a real Parquet token stream produced by `scripts/stream_parquet.py | ./wubu_fast --stream-stdin`.
2. The controller must implement **both directions**:
   - **Grow** on a real loss-curvature stall: `loss_stall_window` consecutive steps with `|bpc_slope| < loss_floor` and `eff_rank_fraction >= eff_rank_high` => emit a grow event (widen FFN / nest ball / spin loop per `wubu_scale_apply` decision).
   - **Shrink** on degradation or boundary pressure: `max_bn2 >= bn2_thresh`, or `bpc_slope > 0` for `degrade_window` steps => emit a shrink event (fold FFN / merge ball / relax loop) and auto-rollback if the BPC delta exceeds the configured bound.
3. Every threshold (`loss_stall_window`, `loss_floor`, `degrade_window`, `eff_rank_high/low`, `bn2_thresh`, `fisher_high/low`, `energy_floor`, `max_bpc_delta`, `min_params`, `max_params`, `check_every`) is config/CLI driven; no literal threshold inside the controller. An out-of-range hint (`min_params > max_params`, negative budget) must fail closed before any training step.
4. Provide deterministic fixtures: a seeded flat-loss phase that must trigger growth, and a seeded degradation phase that must trigger shrink; plus a real no-download Parquet slice probe when the network is online (skip only the network probe, never the numeric gates, and report `offline` provenance honestly).
5. `scripts/wubu_autoscale_gate.py` consumes the controller report and fails the gate on any missing/non-finite metric or violated threshold.

Strict numeric failing gates (fail loudly, never warn):
- The deterministic stream must produce at least `gate_ac_min_grows` (default `1`) grow events AND at least `gate_ac_min_shrinks` (default `1`) shrink events; `0` events of either kind is FAIL.
- A dedicated seeded stall probe must trigger the first grow within `gate_ac_stall_trigger_steps` (default `20`) steps; missing the trigger is FAIL.
- Post-event held-out BPC degradation must be `<= gate_ac_max_bpc_delta` (default `0.02`) after any grow/shrink event; a worse regression is FAIL.
- `max_bn2 <= gate_ac_bn2_max` (default `0.80`) at every telemetry sample.
- Autoscaled runtime must be `<= gate_ac_max_runtime_ratio` (default `3.0`) times the fixed-schedule baseline measured in the same run.
- Parameter counts must never leave `[gate_ac_min_params, gate_ac_max_params]` (defaults `wubu` CLI bounds; both overridable, 0 = no bound).
- Malformed/out-of-range scale config must be rejected with a non-zero exit (a reject fixture must exist).

Sources / graph-hop (all URLs from live `keenable` calls on 2026-12-26):
- GradMax: growing neural networks using gradient information — https://arxiv.org/html/2201.05125v3
- GradMax ICLR 2024 camera-ready — https://proceedings.iclr.cc/paper_files/paper/2024/file/d848cb2c84f0bba7f1f73cf232734c40-Paper-Conference.pdf
- Staged training (progressive sizing) — https://arxiv.org/pdf/2203.06211
- Loss deceleration in language model training — https://aclanthology.org/2025.acl-long.1366.pdf
- Does LLM Pre-Training Typically Occur at the Edge of Stability? — https://arxiv.org/html/2610.36778
- A Scalable Measure of Loss Landscape Curvature — https://arxiv.org/pdf/2601.16979v2
- Taming Curvature: Architecture Warm-Up — https://arxiv.org/pdf/2606.16768v1
- SPARKLING (width-progressive learning) — https://arxiv.org/html/2602.02472
- When is Warmstarting Effective for Scaling Language Models? — https://arxiv.org/pdf/2605.13405v1

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test` (100% pass), `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AC` green; commit cleanly on branch. Do not implement anything outside the owned files and shared hot-file anchors.

# WuBu Convergence Workflow Plan (Post-Wave-10 Devil's Advocacy)

This plan aggregates the Devil's Advocacy findings after Waves 01-10 into 5 outcome-gated phases so the 5-worker Agentastic kickstand swarm converges directly on live `wubu_fast` intelligence gains, 34/34 Gate S closure, pretraining, and AetherHub free-GPU full send — instead of churning the same files across repetitive micro-gap waves.

## Devil's Advocacy Findings Addressed
1. **Island Modules**: 14 of 33 `include/wubu_*.h` headers are not included in `wubu_main.c`/`wubu_model.c`, 13 modules sit in `TEST_EXTRA_SRCS`, and `src/wubu_gpu_backend.c` is not in `Makefile`.
2. **8 Open Gate S Charges**: 1 `CONFIRMED_WEAKNESS` (`D32`) and 7 `NEEDS_STRONGER_GATE` (`D16`, `D18`, `D19`, `D22`, `D24`, `D33`, `D34`).
3. **Micro-Gap Churn**: Waves 12-20 in `research/swarm_wave_plan.json` touch `stream_parquet.py`, `wubu_flex_train.c`, `wubu_kvfs_pager.c`, and `wubu_omni*.c` 4x each.
4. **Operational Friction**: Overlapping 5-minute heartbeat ticks (fixed with `flock` + duplicate PID/worktree guard in `scripts/agentastic_swarm_wave.sh`), stale orphan worktrees (pruned), and ~2 ms wall-clock jitter in `test_ball_ssm.c:1432`.
5. **Parked Training & Frontier Features**: Pretraining paused at step 40,488 (`val_bpc=1.9668`), arXiv:2610.12582 ELR not yet fully wired into `wubu_fast`/`wubu_ball_moe.c`, and AetherHub GPU full-send awaiting validation stamp + free-pool auth.

## 5-Phase Execution Order
- **Phase 1 — Stabilize & Finish Wave 09-10**: Complete `w09_l5`, `w10_l3`, `w10_l4`, `w10_l5`, `w11_l1`; enforce `flock` launch guard; prune stale worktrees.
- **Phase 2 — Close All 8 Open Gate S Charges (34/34 `REBUTTED_WITH_PROOF`)**:
  - `phase2_l1`: `D32/D33/D34` — mega-catalog text column schema, parquet-footer row counts, opt-in live bytes/sec + 13-gram probe.
  - `phase2_l2`: `D16/D18` — 1.2M/8M param 1-vs-4-worker throughput gate + hot-path SIMD RMSNorm/softmax wiring & micro-benchmark.
  - `phase2_l3`: `D19` — 3-cycle bidirectional physics grow/shrink (`grow -> shrink -> grow -> shrink`) drift/leak regression.
  - `phase2_l4`: `D22` — multi-layer chained MLA analytical backward `< 1e-6` FD gate at non-trivial curvature.
  - `phase2_l5`: `D24` — 2D Canvas masked diffusion monotonic conditional log-likelihood across unmask steps.
- **Phase 3 — Runtime Wiring ("No Island Modules")**:
  - `phase3_l1`: arXiv:2610.12582 ELR full wiring (`--elr-one-loop-frac 0.33`, MoE cross-loop route replay, recursive WuBu-in-WuBu nesting) in `wubu_ball_moe.c` + `wubu_fast`.
  - `phase3_l2`: Wire `src/wubu_gpu_backend.c` + `test_wubu_gpu_backend` into `Makefile` & `wubu_regression_eval.sh`.
  - `phase3_l3`: Wire `wubu_ball_attn`, `wubu_ball_ttc`, `wubu_curriculum`, and `wubu_riemann_opt` into live `wubu_main.c` / `wubu_model.c` CLI modes and prove live `wubu_fast` BPC movement.
  - `phase3_l4`: Wire `wubu_kvfs_pager`, `wubu_hive_mesh`, and `wubu_plato_absorb` into live `wubu_main.c` runtime paths with end-to-end integration tests.
  - `phase3_l5`: Stabilize `test_ball_ssm.c:1432` scaling check against OS preemption jitter (median-of-3 / CPU-time clock without loosening the 8.0 complexity bound) and verify all 23 gates green under 5-worker load.
- **Phase 4 — Dust Settled: Restart Pretraining + AetherHub Free-GPU Full Send**:
  - Unpause `wubu-v0-01-continuous-pretraining` streaming `research/hf_parquet_mega_2000.json`.
  - Write validation stamp for `./scripts/wubu_gpu_full_send.sh`, authenticate free AetherHub GPU pools, and launch live GPU training + Qwen3-0.6B / E4B tracking.
- **Phase 5 — Continuous Kevin Bacon + Lily Pad Loop (`mindpalace` -> `wubuos` / `wubuwizard`)**:
  - Keep the kickstand heartbeat generating new compounding research waves in `mindpalace` toward OS/wizard-native training; never declare done.

# Wave 9D — W2500 Hyperbolic Mixture-of-Experts (Ball-MoE)

Self-contained, conflict-free Ball-MoE engine added as four new files only
(no existing source, header, Makefile, or script was modified):

- `include/wubu_ball_moe.h` — public C11 API, config, stats, and lifecycle
- `src/wubu_ball_moe.c` — implementation (libc + libm only)
- `tests/test_ball_moe.c` — deterministic unit + finite-difference suite
- `docs/WAVE9D_BALL_MOE.md` — this document

Timeless naming is used throughout. No version-coded filenames, symbols,
structs, macros, or dotted/numeric version tags were introduced. Every
curvature, temperature, capacity factor, bias rate, headroom, prototype
radius, and weight scale arrives through `WuBuBallMoECfg`; the
`wubu_ball_moe_cfg_default` helper only seeds editable defaults.

## Exact W2500 Ball-MoE upgrades (35 / 35)

| ID | Upgrade | Public API | Test |
|---|---|---|---|
| W2500-BM-01 | Configurable Poincare curvature `c` (no compiled-in manifold constant) | `WuBuBallMoECfg.curvature` | `test_geometry_forward_backward` |
| W2500-BM-02 | Exact Poincare geodesic distance (`acosh` form) | `wubu_ball_moe_dist` | `test_geometry_forward_backward` |
| W2500-BM-03 | Analytic geodesic-distance gradients wrt prototype and token | `wubu_ball_moe_dist_grad_y`, `wubu_ball_moe_dist_grad_x` | `test_geometry_forward_backward` |
| W2500-BM-04 | Poincare prototype top-k expert router | `wubu_ball_moe_forward` | `test_router_forward_and_telemetry` |
| W2500-BM-05 | Tangent-space `log0` linear router residual | `router_w`, `router_b` | `test_finite_difference_gradients` |
| W2500-BM-06 | Learnable router temperature with gradient | `WuBuBallMoE.temperature`, `d_temperature` | `test_finite_difference_gradients` |
| W2500-BM-07 | Deterministic top-k selection with index tie-break | `wubu_ball_moe_forward` | `test_router_forward_and_telemetry` |
| W2500-BM-08 | Top-k softmax gating; selection-only dynamic bias | `router_bias` | `test_router_forward_and_telemetry` |
| W2500-BM-09 | Router z-loss with stable log-sum-exp and configurable clip | `z_loss_weight`, `z_loss_clip` | `test_zloss_and_reset` |
| W2500-BM-10 | Router entropy / collapse telemetry | `WuBuBallMoEStats` | `test_router_forward_and_telemetry` |
| W2500-BM-11 | Aux-loss-free dynamic router-bias load balancing | `wubu_ball_moe_update_router_bias` | `test_dynamic_bias_load_balance` |
| W2500-BM-12 | Dynamic bias clamp + split headroom | `bias_clamp`, `bias_headroom` | `test_dynamic_bias_load_balance` |
| W2500-BM-13 | Load-balance coefficient of variation (CV) | `wubu_ball_moe_load_cv` | `test_dynamic_bias_load_balance` |
| W2500-BM-14 | Max-over-average expert load (maxvio) | `wubu_ball_moe_maxvio` | `test_router_forward_and_telemetry` |
| W2500-BM-15 | Per-expert load counters and reset | `wubu_ball_moe_reset_loads` | `test_zloss_and_reset` |
| W2500-BM-16 | Expert capacity factor with token-choice truncation | `capacity_factor`, `WuBuBallMoERoutingMode` | `test_routing_modes_and_capacity` |
| W2500-BM-17 | Dropless token-choice routing with overflow accounting | `WUBU_BALL_MOE_DROPLESS`, `overflow_tokens` | `test_routing_modes_and_capacity` |
| W2500-BM-18 | Expert-choice routing (top-cap tokens per expert) | `WUBU_BALL_MOE_EXPERT_CHOICE` | `test_routing_modes_and_capacity` |
| W2500-BM-19 | Always-on shared-ball expert | `n_shared`, `shared_weight` | `test_shared_experts` |
| W2500-BM-20 | Multiple shared experts with configurable weight | `shared_w1..shared_b2` | `test_shared_experts` |
| W2500-BM-21 | Fine-grained routed ball experts | `n_experts` | `test_routing_modes_and_capacity` |
| W2500-BM-22 | Hyperbolic expert MLP (`log0 -> tangent GELU -> exp0`) | `expert_forward` | `test_finite_difference_gradients` |
| W2500-BM-23 | Exact Einstein-midpoint output combination | `wubu_ball_moe_einstein_midpoint` | `test_geometry_forward_backward` |
| W2500-BM-24 | Analytic Einstein-midpoint backward (points + weights) | `wubu_ball_moe_einstein_midpoint_backward` | `test_geometry_forward_backward` |
| W2500-BM-25 | Exact `exp0`/`log0` forward + backward with small-radius series | `wubu_ball_moe_exp_zero_backward`, `wubu_ball_moe_log_zero_backward` | `test_geometry_forward_backward` |
| W2500-BM-26 | Analytic expert backward (weights, bias, tangent input) | `wubu_ball_moe_backward` | `test_finite_difference_gradients` |
| W2500-BM-27 | Analytic router backward (prototype, linear, bias, temperature) | `wubu_ball_moe_backward` | `test_finite_difference_gradients` |
| W2500-BM-28 | Analytic shared-expert backward | `wubu_ball_moe_backward` | `test_finite_difference_gradients` |
| W2500-BM-29 | Analytic input gradient (`log0` + geodesic distance paths) | `wubu_ball_moe_backward(..., dx)` | `test_finite_difference_gradients` |
| W2500-BM-30 | Central finite-difference gradient verification | `fd_array_check` | `test_finite_difference_gradients` |
| W2500-BM-31 | Live expert splitting without forgetting (dormant + bias headroom) | `wubu_ball_moe_split_expert` | `test_live_expert_lifecycle` |
| W2500-BM-32 | Live expert merging (load-weighted params + midpoint prototype) | `wubu_ball_moe_merge_experts` | `test_live_expert_lifecycle` |
| W2500-BM-33 | Live expert grafting without disturbing peers | `wubu_ball_moe_graft_expert` | `test_live_expert_lifecycle` |
| W2500-BM-34 | Per-expert freeze mask | `wubu_ball_moe_set_frozen` | `test_live_expert_lifecycle` |
| W2500-BM-35 | Throughput + load-balance benchmark | `wubu_ball_moe_benchmark` | `test_benchmark_and_boundary` |

## Measured numbers

### Optimized build (`-O2 -Wall -Wextra -Werror`)

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude \
  src/wubu_ball_moe.c tests/test_ball_moe.c -lm -o /tmp/test_ball_moe
/tmp/test_ball_moe
```

- **Assertions: 1380 passed, 0 failed (10 test groups)**
- **Finite-difference gradient errors** (central differences, `h = 1e-6`):
  - prototypes: `max_rel = 5.392e-09`, `max_abs = 8.129e-12`
  - router_w: `max_rel = 4.431e-09`, `max_abs = 7.015e-12`
  - router_b: `max_rel = 1.304e-10`, `max_abs = 2.195e-12`
  - w1: `max_abs = 1.687e-12` | b1: `max_rel = 9.679e-09`
  - w2: `max_abs = 2.166e-12` | b2: `max_rel = 2.687e-09`
  - shared_w1: `max_rel = 6.219e-09` | shared_b1: `max_rel = 3.796e-09`
  - shared_w2: `max_abs = 1.667e-12` | shared_b2: `max_rel = 8.731e-10`
  - temperature: `max_rel = 5.678e-11`
  - input `dx`: `max_rel = 1.490e-09`
- **Aux-loss-free dynamic bias load balancing** (24 tokens, 4 experts,
  top-1, 600 bias updates, `bias_rate = 0.005`):
  - CV **1.7321 -> 0.1179**
  - initial dead experts 3/4 -> final load `7,6,5,6`
- **Throughput benchmark** (`T = 64`, `repeats = 5`, `dim = 16`,
  `hidden = 32`, 8 routed + 2 shared experts, `top_k = 2`, `c = 0.5`):
  - **246,635 tokens/sec**
  - benchmark load CV = `0.4100`, maxvio = `1.3913`

### Sanitizer build (ASan + UBSan + LSan)

```bash
gcc -std=c11 -fsanitize=address,undefined,leak -g -O1 \
  -Wall -Wextra -Werror -Iinclude \
  src/wubu_ball_moe.c tests/test_ball_moe.c -lm -o /tmp/test_ball_moe_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  /tmp/test_ball_moe_san
```

- **Assertions: 1380 passed, 0 failed**
- **0 ASan errors, 0 UBSan findings, 0 leaks**
- Throughput under sanitizers: **62,049 tokens/sec** (same benchmark)

## Before / after

- Before: no Ball-MoE module existed in this worktree; 0 of these 35
  W2500 Ball-MoE upgrades had a dedicated implementation or test assertion;
  load-balance CV, finite-difference error, and throughput were unmeasured.
- After: 35/35 upgrades implemented and covered by 1380 assertions;
  measured CV 1.7321 -> 0.1179, max FD relative error 9.679e-09,
  246,635 tok/s at -O2, and 0 sanitizer findings.

## Regression gates

All repository gates were run inside `/workspace/WuBuPreTrain-wave9-moe`:

- `make clean && make -j4 all && make -j4 fast` — clean, 0 warnings
- `make -j4 test` — 100% pass
- `make -j4 san` — ASan + UBSan + LSan 100% pass, 0 leaks, 0 UB
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` — 15/15 gates pass

## Live sequence-FFN wiring

The engine is now wired into the live sequence FFN path behind `--ball-moe-experts E --ball-moe-topk K --ball-moe-hidden F` (CPU + CUDA, checkpointed; `--ball-moe-euclid` equal-parameter Euclidean router control). See [`docs/BALL_MOE_FFN.md`](BALL_MOE_FFN.md).

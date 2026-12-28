# Wave 9C Ball State Space and Hybrid Recurrent-Attention

Self-contained hyperbolic state-space and hybrid recurrent-attention engine for
WuBu. The delivery adds only new files and leaves the shared build graph,
existing sources, and API surface untouched.

New files:

- `include/wubu_ball_ssm.h` — public C11 configuration, state, gradient, rotary,
  attention, and benchmark APIs
- `src/wubu_ball_ssm.c` — implementation using libc and libm only
- `tests/test_ball_ssm.c` — deterministic 35-case regression suite (192
  assertions)
- `docs/WAVE9C_BALL_SSM.md` — this measurement and upgrade record

Every tunable value (curvature, radius bound, selective contraction/decay
ranges, gate weights, recurrence clip, attention horizon/mix/temperature/sink,
rotary base, NTK scale, YaRN ramp, train/extended context, seed, and benchmark
sizes) is supplied by `WuBuBallSsmCfg`, `WuBuBallSsmParams`, or a caller-owned
tensor. No versioned filenames or symbols and no global manifold constants are
introduced.

## Exact 35 W2500 upgrades

| W2500 ID | Upgrade | Public API | Regression test |
|---|---|---|---|
| W2500-2463 | Curvature-safe Poincaré origin exponential map | `wubu_ball_ssm_exp0` | `test_geometry_exp0` |
| W2500-2464 | Curvature-safe Poincaré inverse/logarithmic map | `wubu_ball_ssm_log0` | `test_geometry_log0` |
| W2500-2465 | Interior-ball radial clamping | `wubu_ball_ssm_clamp` | `test_geometry_clamp` |
| W2500-2466 | Poincaré geodesic distance | `wubu_ball_ssm_distance` | `test_geometry_distance` |
| W2500-2467 | Möbius gyro-addition with alias safety | `wubu_ball_ssm_mobius_add` | `test_geometry_mobius` |
| W2500-2468 | Smooth curvature annealing schedule | `wubu_ball_ssm_curvature_phase` | `test_curvature_schedule` |
| W2500-2469 | Input-dependent selective contraction | `wubu_ball_ssm_affine_coefficients` | `test_selective_contraction` |
| W2500-2470 | Input-dependent selective decay | `wubu_ball_ssm_affine_coefficients` | `test_selective_decay` |
| W2500-2471 | Input-dependent recurrent gate | `wubu_ball_ssm_affine_coefficients` | `test_selective_gate` |
| W2500-2472 | Selective tangent-space recurrence | `wubu_ball_ssm_step` | `test_selective_recurrence` |
| W2500-2473 | Bounded Poincaré-ball output projection | `wubu_ball_ssm_step` | `test_ball_output_projection` |
| W2500-2474 | Parallel associative affine scan | `wubu_ball_ssm_parallel_scan` | `test_parallel_scan` |
| W2500-2475 | Chunkwise prefix carry | `wubu_ball_ssm_forward_parallel` | `test_chunk_prefix_carry` |
| W2500-2476 | Chunkwise/recurrent equivalence | `wubu_ball_ssm_forward_parallel`, `wubu_ball_ssm_forward_recurrent` | `test_recurrent_parallel_parity` |
| W2500-2477 | Reverse-mode recurrence backward | `wubu_ball_ssm_backward` | `test_analytic_backward` |
| W2500-2478 | Central finite-difference gradient pass | `wubu_ball_ssm_central_fd_grad` | `test_central_fd_gradient` |
| W2500-2479 | Tangent-state norm clipping | `wubu_ball_ssm_clip_tangent` | `test_tangent_clipping` |
| W2500-2480 | O(1)-memory streaming recurrence state | `wubu_ball_ssm_state_bytes`, `wubu_ball_ssm_step` | `test_streaming_memory` |
| W2500-2481 | Streaming/recurrent equivalence | `wubu_ball_ssm_step` | `test_streaming_equivalence` |
| W2500-2482 | Gated DeltaNet update in tangent space | `wubu_ball_ssm_deltanet_step` | `test_deltanet_tangent` |
| W2500-2483 | Householder tangent reflection | `wubu_ball_ssm_householder_reflect` | `test_householder_reflection` |
| W2500-2484 | Gated Householder matrix-state update | `wubu_ball_ssm_householder_state` | `test_householder_state` |
| W2500-2485 | Hyperbolic isometry-preserving distance checks | `wubu_ball_ssm_mobius_add`, `wubu_ball_ssm_gyrorope_ball` | `test_hyperbolic_isometry` |
| W2500-2486 | GyroRoPE rotary rotation in tangent space | `wubu_ball_ssm_gyrorope_tangent` | `test_gyrorope_tangent` |
| W2500-2487 | GyroRoPE rotation on the Poincaré ball | `wubu_ball_ssm_gyrorope_ball` | `test_gyrorope_ball` |
| W2500-2488 | NTK-aware high-frequency compression | `wubu_ball_ssm_rope_frequency` | `test_ntk_scaling` |
| W2500-2489 | YaRN wavelength ramp and blend | `wubu_ball_ssm_rope_frequency` | `test_yarn_ramp` |
| W2500-2490 | Context extension through one million positions | `wubu_ball_ssm_gyrorope_ball` | `test_long_context_extension` |
| W2500-2491 | Rotary group closure and norm conservation | `wubu_ball_ssm_gyrorope_tangent` | `test_rotary_group_closure` |
| W2500-2492 | Causal sliding-window local attention | `wubu_ball_ssm_local_attention` | `test_causal_attention` |
| W2500-2493 | Hybrid recurrent-attention mixing | `wubu_ball_ssm_hybrid_forward` | `test_hybrid_fusion` |
| W2500-2494 | Zero-value attention sink weighting | `wubu_ball_ssm_local_attention` | `test_attention_sink` |
| W2500-2495 | Sliding attention horizon control | `wubu_ball_ssm_local_attention` | `test_attention_window` |
| W2500-2496 | Finite/range validation across config and tensors | `wubu_ball_ssm_cfg_validate` and all entry points | `test_invalid_inputs` |
| W2500-2497 | Deterministic seeded parameters and streaming benchmark | `wubu_ball_ssm_params_init`, `wubu_ball_ssm_stream_benchmark` | `test_seeded_params_and_benchmark` |

All 35 upgrades are implemented and covered: **35/35**.

## Algorithmic structure

The selective recurrence operates in the tangent chart and publishes a bounded
Poincaré-ball output:

```text
c_t = c_min + (c_max - c_min) * sigmoid(w_c * x_t + b_c)
d_t = d_min + (d_max - d_min) * sigmoid(w_d * x_t + b_d)
g_t = sigmoid(w_g * x_t + b_g)
a_t = c_t * d_t
u_t = (w_in * x_t + b_in) * g_t
h_t = a_t * h_{t-1} + u_t
y_t = output_gain * exp_0(tangent_scale * h_t)
```

The affine pair composition

```text
(a_2, u_2) o (a_1, u_1) = (a_2 * a_1, a_2 * u_1 + u_2)
```

is evaluated by a logarithmic-depth inclusive prefix scan. `chunk_size` limits
the per-chunk temporary prefix storage while carrying the final tangent state
across chunk boundaries. A `chunk_size` of zero selects one full-sequence scan.

The backward pass differentiates the exact selected step, including both gates,
both contraction/decay pre-activations, the tangent recurrence, and the
Poincaré exponential-map Jacobian. `wubu_ball_ssm_central_fd_grad` provides a
separate two-sided central-difference path for independent verification.

## Parallel/recurrent parity and finite-difference error

Measured with the optimized test binary:

```text
METRIC recurrent_chunk_parity_max_abs=0
METRIC central_fd_max_abs=3.05716877595e-12
METRIC streaming_equivalence_max_abs=0
```

The parity assertion requires `< 1e-5`; the observed max absolute difference is
`0` for the deterministic `dim=4`, `tokens=11`, `chunk_size=2` exactness case.
Streaming per-token updates also match the sequence recurrence exactly in the
reported metric. Analytic backward and the central finite-difference pass
agree within `3.06e-12` on the `dim=3`, `tokens=4` gradient check.

## Streaming memory and throughput

The streaming benchmark uses `dim=8`, `tokens=256`, and `repeats=16` (4,096
tokens total). It retains only `WuBuBallSsmState` and its `[dim]` tangent
vector; no token-history or `O(tokens)` sequence buffer is allocated.

Representative optimized measurement:

```text
METRIC streaming_state_bytes=104
METRIC streaming_throughput_tokens_per_sec=5285161.290
```

Repeated runs on this container measured `5.21M`–`5.38M tokens/s`. The reported
bounded state footprint is **104 bytes** for `dim=8` (`sizeof(WuBuBallSsmState)`
plus `dim * sizeof(double)`).

## Build, test, and sanitizer results

Optimized command:

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude \
  src/wubu_ball_ssm.c tests/test_ball_ssm.c -lm -o /tmp/test_ball_ssm
/tmp/test_ball_ssm
```

Result: `RESULT pass=192 fail=0 total=192`, zero warnings.

Sanitizer command:

```bash
gcc -std=c11 -fsanitize=address,undefined,leak -g -Wall -Wextra -Werror \
  -Iinclude src/wubu_ball_ssm.c tests/test_ball_ssm.c -lm \
  -o /tmp/test_ball_ssm_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  /tmp/test_ball_ssm_san
```

Result: `RESULT pass=192 fail=0 total=192`, 0 ASan findings, 0 UBSan findings,
0 leaks.

## Tangent-norm clip parity and gradient fix

`state_clip` is enforced per token inside `ssm_step_core` (`h <- min(1, clip/|h|) h`).
That divisive radial normalization is not associative, so it cannot be deferred to
the end of a scanning chunk ([Which Recurrent Normalizations Survive a Parallel
Scan?](https://lacuna.tiptreesystems.com/hypothesis/which-recurrent-normalizations-survive-a-parallel-scan-1891037b3cd623d0)).
The chunked scan and the backward replay previously skipped it, so both silently
diverged from the recurrent path whenever the clip fired.

Before (forced clip, `dim=4`, `tokens=24`, `state_clip=0.5`):

```text
METRIC clip_parallel_parity_max_abs_before=0.310979
METRIC clip_final_tangent_norm_before_recurrent=0.5 parallel=2.43401
METRIC clip_grad_fd_max_abs_before=0.116838
```

Fix: `ssm_scan_block_sequential_clipped` re-applies the identical per-token clip
inside the chunked scan, and `wubu_ball_ssm_backward_full` replays the clipped
trajectory and applies the clip VJP `s * (g - (h.g)/|h|^2 h)`. The affine
`wubu_ball_ssm_parallel_scan` contract and the unclipped regime are unchanged.

After (`tests/test_ball_ssm_clip.c`, 20 assertions):

```text
METRIC clip_parallel_parity_max_abs=2.77555756156e-17
METRIC clip_final_state_parity_max_abs=5.55111512313e-17
METRIC clip_grad_fd_max_abs=2.82022629262e-11
METRIC unclipped_parallel_parity_max_abs=6.93889390391e-18
```

## Before / after

- Before: the ball-SSM module, its tests, and its documentation did not exist;
  there were 0 dedicated assertions for selective Poincaré-ball recurrence,
  chunkwise equivalence, tangent DeltaNet/Householder updates, GyroRoPE with
  YaRN/NTK scaling, or O(1)-memory streaming benchmarks.
- After: all 35 upgrades are implemented in new self-contained files and
  covered by 192 passing assertions with optimized and sanitizer builds.

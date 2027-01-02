# Attention entropy collapse guard (WuBuMath attnentropy / attnfrobenius)

Status: wired CPU + CUDA, enabled by default, matched-token GPU A/B **pending**
(`## needs-gpu` in `docs/NOW.md`). No BPC claim is made here.

## What it computes

For every query row of every head, from the *live* post-softmax probability
vector `p` (window or masked path, `src/wubu_ball_attn.c`,
`wubu_t_attn_mix_fwd_kernel`):

- Shannon entropy `H = -sum_i p_i log p_i` in nats.
  Uniform over `N` slots -> `log N`; one-hot -> `0`.
- Frobenius uniformity `||P - 1/N||_F^2 = sum_i (p_i - 1/N)^2`.
  Uniform -> `0`; one-hot -> `1 - 1/N` per row.
- Collapse flag: `H < floor` on that row (one-slot rows are excluded: `N=1`
  has no entropy choice).
- A hinge penalty `weight * mean_rows max(0, floor - H)` is appended to the
  loss. Its gradient is `weight * p_j * (log p_j + H)` on `dL/ds_j` for
  collapsed rows only, so it is inert when `H >= floor`.

The gradients are exact for the reported loss (finite-difference checked in
`tests/test_ball_attn.c`).

## Wiring

| Where | What |
|---|---|
| `WuBuConfig` | `attn_entropy_floor`, `attn_entropy_weight` |
| `WuBuBallAttnCfg` | same two fields; `wba_forward_core` tracks stats, `wba_row_bwd` adds the hinge gradient |
| `wubu_model.c` | `fill_attn_cfg` resolves the floor, adds `weight * hinge_mean` to the loss, accumulates `attn_collapse_rows` into `WuBuTrainStats`; checkpoint KV saves/loads `attn_entropy_floor/weight` and all-on resume enables them |
| `wubu_attn_entropy.c` | `wubu_attn_entropy_floor_eff` + collapse-row telemetry live in their own TU so `libwubu_gpu.a` can link them |
| `wubu_gpu_kernels.cu` | `wubu_t_attn_entropy_reduce_kernel` (per-head CUDA reduction, atomically adds the penalty to `d_scalar[0]`); `wubu_t_attn_row_bwd_kernel` adds the hinge gradient; stats in `WuBuGpuTrainStats` |
| `wubu_main.c` | `--attn-entropy-floor F`, `--attn-entropy-weight W`, summary line `attn_entropy_floor=... collapse_rows=...` |

### Defaults (ALL DESIGNS ON)

`wubu_preset()` sets `attn_entropy_floor = -1` (resolved to
`0.1 * log(attn_window)` nats) and `attn_entropy_weight = 0.01`. Set
`--attn-entropy-floor 0` or `--attn-entropy-weight 0` for a control arm.
The 10% margin follows the entropy-margin regularizer of Jha & Reagen
(OPT 2025) and the collapse observations of Zhai et al.
([arXiv:2303.06296](https://arxiv.org/abs/2303.06296)); the floor and weight
are config/CLI values, not hardcoded constants.

## Deterministic tests (`tests/test_ball_attn.c`)

Added (all run without a GPU, `make test_ball_attn` -> 103 passed, 0 failed after
the merge; the branch line count was 99):

- `wubu_ball_attn_row_entropy`: uniform -> `log N` (<=1e-12), Frobenius 0;
  one-hot -> `H=0`, Frobenius `1-1/N`; interpolated `0.5*uniform+0.5*onehot`
  matches the analytic reference and lies strictly between.
- Uniform-forward test (zero Q/K): mean entropy equals the causal
  `mean_t log(t+1)` reference (1e-6), Frobenius 0, collapse 0, hinge 0.
- Monotonicity over `log_beta = 0, 2, 6`: entropy decreases and Frobenius
  uniformity increases.
- Collapse gate: with a floor above the attainable entropy, `hinge_sum > 0`,
  `collapse_rows > 0`; central-difference check of `dL/dw_q` against the
  hinge objective (max err <= 1e-3); and the instrumentation-only arm
  (`weight = 0`) still reports the collapse count.
- Also confirmed on the CPU live path (hybrid `--ssm-layers 3:1`, ctx 32,
  window 8): uniform init gives `H ≈ 2.05` nats and
  `collapse_rows = 62` of 62 measurable rows at `--attn-entropy-floor 100`.
  The smoke-test loss changed only through the penalty term.

## Matched-token A/B protocol (pending GPU)

- Seeds 42/43/44, 977 steps x batch 16 x ctx 128 = **2,000,896 tokens/seed**
  per arm, same binary, same warm start and window stream.
- Control: `--attn-entropy-weight 0` (guard off). Arm: the pre-registered
  floor (baseline 5th percentile of per-row/per-head entropy, measured on the
  baseline run) and `--attn-entropy-weight 0.01`.
- Held-out: `data/wubu_val.txt` and the fixed FineWeb slice, per-domain BPC.
- Efficiency: `scripts/wubu_efficiency_pareto.py` (params, resident bytes,
  disk, energy/token, latency/token) at matched tokens/params/seed.
- Win bar: mean paired per-domain BPC delta <= -0.010 with 95% CI upper < 0,
  no domain worse than +0.010, collapse events 0 at the configured floor,
  latency/token increase <= 2%. BPC is reported only, never a keep/drop gate
  (owner rule ALL DESIGNS ON).

## Honest status

- Deterministic tests: PASS (103/103).
- Live CPU smoke: PASS (no NaN, finite loss, collapse count logged).
- CUDA compile: PASS with nvcc (cu13, sm_75), `scripts/build_wubu_gpu.sh --mode cuda`
  rc 0; `scripts/wubu_gpu_link_check.sh` checked=18 unresolved=0. Device
  runtime parity is not verified on this CPU box.
- Merge note (2027-01-02): the CUDA backward carried the entropy hinge gradient
  block twice (double-counted); the duplicate was removed. The branch's
  monotonicity test also exposed a fast-path
  numerics bug (AVX2/AVX512 `fp_exp*_pd` clamped to -745, producing an
  out-of-range biased exponent and NaN softmax -> uniform fallback at large
  logits). The vector clamp is now -708 (normal range); the scalar path is
  unchanged and handles subnormals. The test passes with the guard and the
  gyromidpoint value aggregation both active.
- CUDA compile on this host: PASS with CUDA 13.5 (`scripts/build_wubu_gpu.sh --mode cuda`, `scripts/wubu_gpu_link_check.sh`, 3 host symbols checked, 0 unresolved).
- Held-out BPC delta: UNMEASURED.

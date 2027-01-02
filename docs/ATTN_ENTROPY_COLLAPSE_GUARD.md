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
| `wubu_main.c` | `--attn-entropy-floor F`, `--attn-entropy-weight W` (`--attn-entropy-lambda L` alias), summary line `attn_entropy_floor=... collapse_rows=...` |

### Defaults (ALL DESIGNS ON)

`wubu_preset()` sets `attn_entropy_floor = -1` (resolved to
`0.1 * log(attn_window)` nats), `attn_entropy_weight = 0.01`, and the
sigmaReparam attention spectral cap `attn_specnorm = 2.0` with
`attn_specnorm_iters = 8` power-iteration steps. Set
`--attn-entropy-floor 0`, `--attn-entropy-weight 0` or `--attn-specnorm 0`
for a control arm.
The 10% margin follows the entropy-margin regularizer of Jha & Reagen
(OPT 2025) and the collapse observations of Zhai et al.
([arXiv:2303.06296](https://arxiv.org/abs/2303.06296)); the floor, weight,
sigma and iteration count are config/CLI values, not hardcoded constants.

## sigmaReparam spectral cap on live W_q/W_k

Zhai et al., *Stabilizing Transformer Training by Preventing Attention Entropy
Collapse* ([arXiv:2303.06296](https://arxiv.org/abs/2303.06296)) bounds the
logit spectral norm by controlling the spectral norm of the query/key
projections, which keeps attention entropy from collapsing.

- `wubu_attn_specnorm_project(W, rows, cols, iters, cap)`
  (`src/wubu_attn_entropy.c`) runs the WuBuMath specnorm power iteration
  (`wubu_spectral_norm_power_iter`, the C11 port of
  `WuBuMath/src/math/wubu_specnorm.c:22-78`) and rescales `W` by
  `min(1, cap / sigma(W))`. It is a no-op when `sigma(W) <= cap` or `cap <= 0`.
- CPU: `apply_optimizer_update` (`src/wubu_model.c`) projects every layer's
  `W_q` and `W_k` right after the optimizer step, so the attention forward and
  backward consume ordinary weights with exact gradients and zero extra
  forward cost.
- CUDA: `wubu_t_specnorm_kernel` + `wubu_t_scale_matrix_kernel`
  (`src/wubu_gpu_kernels.cu`) run the same power iteration on the device tensors
  after the device optimizer step (`wubu_cuda_trainer_step_impl`). The two
  power-iteration work vectors live in device scratch (`d_sn_vec`, `2*D`
  floats), so there is no 48 KB per-block shared-memory limit, and the scale is
  written/read on device (`d_sn_scale`, `2*L` floats) with no per-matrix
  device-to-host sync.
- CLI: `--attn-specnorm SIGMA` (0 = off, default 2.0), `--attn-specnorm-iters K`
  (default 8).

## Per-head attention entropy JSONL telemetry

`--eval-history PATH` appends one JSON object per eval tick with the attention
monitor fields accumulated since the previous tick (CPU training forwards only,
`grad_accum != NULL`):

```
attn_entropy_mean, attn_entropy_min_head, attn_entropy_rows,
attn_collapse_rows, attn_specnorm_cap, attn_specnorm_q, attn_specnorm_k,
attn_entropy_per_head[]
```

`attn_specnorm_cap` is the configured `attn_specnorm` ceiling (the control
arm reports 0). `attn_specnorm_q/k` are the measured mean power-iteration
spectral norms of the live `W_q`/`W_k` across layers at the eval tick, so they
must stay in `(0, cap]` when the cap is active. Per-head means are row-weighted
like the overall mean, so ragged/partial windows do not skew them. The CUDA
trainer reports the same per-head means (`WuBuGpuTrainStats.attn_entropy_per_head`,
`attn_entropy_min_head`) in its `[WuBu GPU ATTN] per_head=[...]` line and in the
same `--eval-history` JSONL when that path is set.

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

### Gate FO (`tests/test_attn_entropy_specnorm.c`)

`make test_attn_entropy_specnorm` (43 checks, 0 failed):

- Power-iteration cap: `diag(3,2,1,...)` -> sigma 3, cap 1.5 -> scale 0.5,
  projected sigma <= 1.5; cap above sigma and `cap = 0` leave `W` unchanged.
- Return contract: NULL / zero-dimension inputs return 0.0 from both
  `wubu_attn_specnorm_project` and `wubu_attn_specnorm_scale`; cap 0 returns
  1.0 (inactive).
- Ragged row weighting: per-head means are weighted by `rows` like the overall
  mean (9 rows + 1 row gives head means 1.4 / 3.2, not the unweighted 3.0 / 4.0).
- Live wiring: a 1-step CPU train with `attn_specnorm = 0.5` leaves both
  `W_q` and `W_k` spectral norms <= 0.5 afterwards; the `sigma = 0` control
  arm keeps sigma > 0.5.
- Telemetry: per-head mean entropy is accumulated from the live forward
  (`attn_entropy_telemetry_*`), min head entropy > 0.25 nats on the tiny
  uniform-init model, and the `--eval-history` JSONL line is parsed numerically:
  `attn_specnorm_cap == 0.5`, measured `attn_specnorm_q/k` finite in `(0, cap]`,
  `attn_entropy_mean`/`attn_entropy_min_head` finite in `(0, log W]`, and
  `attn_entropy_per_head` has exactly `n_heads` finite values in `(0, log W]`.
  The old `attn_specnorm_sigma` (tautological configured-cap) key is rejected.
- CPU CLI smoke (`--ssm-layers 0 --attn-window 8 --attn-specnorm 0.5`
  `--eval-history`): line shows `attn_specnorm_cap=0.500000`,
  `attn_specnorm_q=0.500000`, `attn_specnorm_k=0.500000`.

## Matched-token A/B protocol (pending GPU)

- Seeds 42/43/44, 977 steps x batch 16 x ctx 128 = **2,000,896 tokens/seed**
  per arm, same binary, same warm start and window stream.
- Control: `--attn-specnorm 0 --attn-entropy-weight 0` (both monitors off).
  Arm: the all-on defaults (`attn_specnorm = 2.0`, floor `-1` ->
  `0.1*log(attn_window)` nats, weight `0.01`).
- Held-out: `data/wubu_val.txt` and the fixed FineWeb slice, per-domain BPC.
- Efficiency: `scripts/wubu_efficiency_pareto.py` (params, resident bytes,
  disk, energy/token, latency/token) at matched tokens/params/seed.
- Win bar: mean paired BPC delta <= -0.008 with 95% CI upper < 0, no domain
  worse than +0.010, minimum tracked head entropy > 0.25 nats (no collapse),
  `max_bn2 < 0.95`, no Pareto regression. BPC is reported only, never a
  keep/drop gate (owner rule ALL DESIGNS ON).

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
- Deterministic tests: PASS (`test_ball_attn` 103/103, Gate FO 26/26).
- Live CPU smoke: PASS (no NaN, finite loss, specnorm cap + entropy JSONL
  fields emitted).
- CUDA source wiring: landed in `src/wubu_gpu_kernels.cu` (specnorm kernel +
  device optimizer projection + per-head entropy stats); **not compiled on
  this CPU-only host** (no nvcc/nvidia-smi) — Hermes must build on the RTX
  5050.
- Held-out BPC delta: UNMEASURED (queued in `docs/NOW.md` `## needs-gpu`;
  the bot does not run training).

Prior lane status (kept): `test_ball_attn` 103/103; earlier CUDA compile
verified on a host with CUDA 13.5 via `scripts/build_wubu_gpu.sh --mode cuda`
(`scripts/wubu_gpu_link_check.sh`, 3 host symbols checked, 0 unresolved);
held-out BPC delta UNMEASURED.


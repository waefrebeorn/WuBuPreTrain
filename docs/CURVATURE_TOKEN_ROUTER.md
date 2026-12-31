# Token-level hyperbolic / Euclidean / spherical curvature router

Status: implemented behind config CLI flags, **default off**. Measured numbers
below are from the matched-token CPU A/B on this host (no GPU was available in
this worktree). GPU A/B remains the adoption gate and HAS NOT BEEN RUN.

Refs: lane `swarm-l182-math-curvature-token-router`, construct card
`curvature-token-router` in `research/math_cards.json`, gap entry
"Token-level H/E/S curvature routing" in `docs/MATH_GAP_MAP.md`.

## What was built

`include/wubu_curv_router.h` / `src/wubu_curv_router.c` implement a learned
per-token top-1/top-2 router over three constant-curvature branches plus a
shared Euclidean fallback:

```
out = alpha * x + gain * sum_{b in top-k} w_b * (f_b(x) - x)
```

with the closed-form origin exponential maps of each curvature geometry over
the per-head slice `x_h` (`r = ||x_h||`, `kappa_b > 0`):

| branch | map | learned parameter |
|---|---|---|
| 0 hyperbolic | `tanh(sqrt(kappa) r)/(sqrt(kappa) r) * x` | curvature `kappa in [curv_lo, curv_max]` |
| 1 Euclidean  | `g_E * x` (flat, curvature 0) | flat scale `g_E in (1-curv_max, 1+curv_max)` |
| 2 spherical  | `sin(sqrt(kappa) r)/(sqrt(kappa) r) * x` (angle clamped at 1.5 rad) | curvature `kappa in [curv_lo, curv_max]` |

- Router logits: `z_k = b_k + <W_k, r_t>` from the layer's RMS-normalised input
  `xn1_t` (`WuBuCurvRouterCfg.topk` is 1 or 2). Selected weights are the
  softmax over the selected logits only; the full 3-way softmax feeds the
  balancing loss.
- Shared fallback: the always-on Euclidean path `alpha * x` (`alpha = 1 +
  tanh(alpha_raw)`, initialised at 1.0) with a learned branch gain
  `gain = tanh(gain_raw)`, initialised at 0.0 so the arm is
  function-identical to the dense residual at step 0.
- Balancing loss: Switch form `3 * sum_k load_k * mean_prob_k` added with
  coefficient `--curv-router-bal` (default 0.01); gradient flows to the router
  and into `xn1` through the standard RMSNorm backward.
- Backward is analytic for all branches, the gate, both scalars and the
  balancing loss (verified against central finite differences; see below).
- Kernel-wired: CPU path in `src/wubu_curv_router.c`; CUDA forward/backward
  kernels `wubu_t_curv_router_fwd_kernel` / `wubu_t_curv_router_bwd_kernel`
  in `src/wubu_gpu_kernels.cu`, wired into `wubu_cuda_trainer_forward/backward`
  (the CUDA path could not be compiled in this worktree: no `nvcc` on host).

### Same parameter budget as the dense baseline, by construction

The router block is `3*d_model + 8` floats per layer
(`router_w[3*D] + router_b[3] + raw[3] + alpha_raw + gain_raw`). It is stored
inside the **four trailing rows of the per-layer FFN gate matrix** (`w_gate`,
`4*D` floats, `3*D+8 <= 4*D` for `D >= 8`). Those four FFN hidden units are
masked out of the computation (the last 4 columns of the FFN activation are
zeroed in the forward and their gradient columns are zeroed in the backward),
so they are neither read nor written by the FFN. The parameter block is
contiguous at `lo_w_gate + (d_ff - 4) * d_model` — the model's `layer_stride`
and total parameter count are **identical** to the dense baseline.

Active compute: the router adds one `3*D` dot product and `O(D)` radial ops per
token per layer (about 0.4% of the FFN matvec budget for the d128/ff512 model);
the four masked FFN columns are still executed before being zeroed.

## CLI

```
--curv-router K           0 off (default), 1 top-1, 2 top-2
--curv-router-bal F       balancing loss coefficient (default 0.01)
--curv-router-curv-max F  upper bound on |curvature| (default 0.5)
--curv-router-curv-lo F   lower bound on |curvature| (default 1e-3)
--curv-router-curv-init F initial hyperbolic/spherical curvature (default 0.05)
```

No checkpoint metadata field is written; the flag must be passed again when
evaluating a routed checkpoint (`--eval ckpt --curv-router K`), matching how
`--product-head-split` and `--shell-topk` behave today.

## Unit test

`tests/test_curv_router.c` (`make test_curv_router`):

- central finite-difference gradient check for `dx`, `dr`, all router/curvature
  parameters and the balancing loss, for top-1 and top-2
  (`max_rel = 1.465e-02` dominated by float32 FD noise on tiny entries; all
  large-derivative entries are `< 4.2e-03`);
- init parity (`gain=0, alpha=1` reproduces the dense residual exactly);
- balancing training on a pathological all-branch-0 router drops top-1 load
  from `1.000` to `0.719` and the Switch loss from `2.361` to `1.145`, with
  two branches active;
- parameter-count identity (`wubu_curv_router_param_count(D) == 3D+8`,
  `pad_rows(D) <= 4`).

Regression gate `FI` in `scripts/wubu_regression_eval.sh` builds and runs this
test, and is registered in the `scripts/check_all_headers.sh` manifest.

### CUDA backward rooting fix

The first CUDA pass dropped the router's gradient with respect to the
RMS-normalised router input `xn1` (`d_xr_dr` was computed but never read), and
launched the forward kernel with `x` and `out` aliasing the same buffer under
`__restrict__`. Both are fixed: the forward kernel now reads the saved
pre-router residual (`d_xr_in`) and writes `x_out`, and the backward adds
`d_xr_dr` into `d_dxn1` before the RMSNorm-1 backward, mirroring the CPU path
(`src/wubu_model.c:8917`). The CUDA path still could not be compiled on this
host (no `nvcc`), so this fix is reviewed but uncompiled.

## Measured numbers

See the A/B section below (filled from the run logs).

## Matched-token A/B (CPU, this host)

No GPU was visible in this worktree (`nvidia-smi`/`nvcc` absent), so the GPU
A/B demanded by the construct card has **not** been run. The numbers below are
the matched-token CPU A/B; the CUDA path is implemented and wired but could
not be compiled here.

Protocol (both arms identical except `--curv-router`):

- config: `--d-model 128 --n-layers 4 --n-heads 8 --ff 512 --ctx-len 128
  --vocab-size 256 --batch 8 --workers 4 --lr 0.001`
- tokens: 1954 steps x 1024 tokens/step = **2,000,896 matched tokens per seed**
- seeds: 42 / 43 / 44
- held-out: `wubu_val.txt` (overall, 32768 tok) plus per-domain `val_code.txt`,
  `val_literature.txt`, `val_plato.txt`, `val_shakespeare.txt` (16384 tok
  each) and a fixed FineWeb slice `val_fineweb_edu.txt` (16384 tok)
- command: `/tmp/curv_ab/{base,top1}_s{seed}.wubu`; arm eval with
  `--curv-router 1`
- params: **1,053,060 in both arms** (identical; router lives in the masked
  trailing FFN gate rows)
- training `max_bn2`: 0.62-0.72 across all six runs (< 0.95)

Held-out BPC (lower is better):

| arm | seed | overall | code | literature | plato | shakespeare | fineweb |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 42 | 2.1270 | 1.9983 | 2.3752 | 2.2213 | 2.6691 | 3.0158 |
| base | 43 | 2.1293 | 1.9945 | 2.3819 | 2.2199 | 2.6560 | 3.0207 |
| base | 44 | 2.1383 | 2.0119 | 2.3750 | 2.2096 | 2.6593 | 3.0418 |
| top1 | 42 | 2.1822 | 2.0503 | 2.4296 | 2.2771 | 2.7242 | 3.0892 |
| top1 | 43 | 2.1865 | 2.0544 | 2.4351 | 2.2769 | 2.7068 | 3.0763 |
| top1 | 44 | 2.1887 | 2.0672 | 2.4273 | 2.2640 | 2.7101 | 3.0977 |

Paired delta (arm - base), 3 seeds:

| metric | delta | 95% CI | per-seed |
|---|---:|---|---|
| overall | **+0.05427** | [+0.04558, +0.06295] | +0.0552, +0.0572, +0.0504 |
| code | +0.05573 | [+0.04588, +0.06559] | +0.0520, +0.0599, +0.0553 |
| literature | +0.05330 | [+0.05068, +0.05592] | +0.0544, +0.0532, +0.0523 |
| plato | +0.05573 | [+0.05250, +0.05897] | +0.0558, +0.0570, +0.0544 |
| shakespeare | +0.05223 | [+0.04607, +0.05840] | +0.0551, +0.0508, +0.0508 |
| fineweb | +0.06163 | [+0.03631, +0.08695] | +0.0734, +0.0556, +0.0559 |

Every raised arm is worse on every domain; the win threshold (mean paired
<= -0.015, CI upper < 0, no domain worse than +0.015) fails on every axis.
The arm also pays the by-construction budget trade (4 of the 512 FFN hidden
units are masked out).

Efficiency ledger via `scripts/wubu_efficiency_pareto.py` (seed 42, CPU):

```
$ python3 scripts/wubu_efficiency_pareto.py measure --checkpoint .../base_s42.wubu \
    --val wubu_val.txt --seed 42 --tokens 64 --prefill-tokens 64 \
    --warmups 10 --trials 50 --params-budget 1053060 --label base_s42 \
    --out pareto_base_s42.json
$ python3 scripts/wubu_efficiency_pareto.py measure --checkpoint .../top1_s42.wubu \
    ... --label top1_s42 --extra-arg=--curv-router --extra-arg=1 \
    --out pareto_top1_s42.json
$ python3 scripts/wubu_efficiency_pareto.py compare pareto_base_s42.json pareto_top1_s42.json \
    --baseline base_s42
```

| arm | params | val_bpc | energy/token (est.) | latency/token | resident bytes |
|---|---:|---:|---:|---:|---:|
| base_s42 | 1,053,060 | 2.12700 | 0.0112167 J | 0.96757 ms | 22,904,832 |
| top1_s42 | 1,053,060 | 2.18220 | 0.0108125 J | 0.90415 ms | 23,056,384 |

Pareto verdict: `top1_s42` -> **NOT A WIN** (dominated by baseline; energy and
latency differences are within trial noise on this shared CPU host, resident
bytes is 0.66% higher, accuracy is 0.055 BPC worse). Disk footprint: the two
checkpoints are 4,219,802 and 4,219,706 bytes respectively (identical tensor
count).

## Decision

**Negative on held-out data; landed disabled (default off).** The feature stays
available behind `--curv-router K` for a GPU re-test and for the top-2 variant.
Caveats: CPU-only run on a shared host (no GPU available in this worktree),
so latency/energy are contention-noisy; the CUDA path is uncompiled here; and
the arm trades 4 FFN hidden columns to keep an identical parameter count.

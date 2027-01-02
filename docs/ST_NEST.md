# Dual-nested spatio-temporal WuBu nest (WuBu-S + WuBu-T)

Status: WIRED (default ON, CPU + CUDA kernel path; G6 side module of the
multimodal omni path). Built from the owner theory document
`WuBuMath/docs/theory/WuBu Spatio-Temporal Nesting.md` and recorded as the
G6 entry on the math gap map.

## What it is

`include/wubu_st_nest.h` + `src/wubu_st_nest.c` implement the dual-nested
architecture of the theory document:

- **WuBu-S** — a projective per-frame cascade (`dims_s`, e.g. `4 -> 3 -> 2`)
  over each frame latent, producing the spatial feature `s_t`.
- **WuBu-T** — a second nested cascade over the sequence `{s_t}`, producing the
  temporal context `ctx_t` and a decoded next-frame latent `pred_t`.

Both stacks share the WuBu Nesting level transition, with every component of
the theory document represented as a parameter block:

| Component | Parameterization |
|---|---|
| Adaptive geometry (curvature, scale) | per level `logc` (`c = softplus(logc) + eps`), `logs` (`s = exp(clamp(logs))`) |
| Boundary sub-manifolds `B_{i,k}` | `n_bound` learnable tangent vectors per level; `B_k = exp_0^c(bnd_k)` |
| Relative vectors | `e_k = log_0^c(p (-)_c B_k)` with `p = exp_0^c(s u)` |
| Level spread `sigma` | per level `softplus(spread)+eps`; weights `softmax_k(-sigma d_c(p, B_k))` |
| Level descriptor | per level tangent vector added in the intra-level processor |
| Intra-level tangent flow | per level `n x n` linear map `out = m + F m` |
| Inter-level tangent rotation | learned `SO(n)` rotation (`wubu_nest_rot`), `R = I` at init |
| Non-rotational mapping `T~_i` | per level `n_{i+1} x n_i` linear map |
| Temporal context | per WuBu-T level causal exponential context `ctx_t = (1-a) ctx_{t-1} + a v_t`, `a = sigmoid(alpha)` |

Every operation is differentiable; the backward pass is analytic and reuses the
exact Poincare primitives + analytic backwards in `include/wubu_space.h`
(`wubu_exp_map_zero_bwd`, `wubu_log_map_zero_bwd`, `wubu_mobius_add_bwd`,
`wubu_poincare_dist_bwd`).

### Matched-parameter Euclidean temporal control

`wubu_st_nest_euclidean_control()` flips `cfg.euclidean`, which replaces every
hyperbolic operation with its Euclidean counterpart (identity exp/log maps,
Euclidean difference and distance) while keeping an **identical parameter
block** (`wubu_st_nest_param_count` is equal by construction). That is the
control arm for G6.

### CUDA path

`src/wubu_gpu_kernels.cu` adds `wubu_st_nest_level_fwd_kernel` and
`wubu_st_nest_level_bwd_kernel` (one thread per row, double math, boundary
sub-manifolds/descriptor/flow analytic, scalar geometry parameters by central
finite differences) behind the C-ABI entry points
`wubu_cuda_st_nest_level_fwd_f32` / `wubu_cuda_st_nest_level_bwd_f32`.
The rotation and the inter-level map stay host side (they already have a
CPU/CUDA parity path through `wubu_nest_rot`). **This worktree has no nvcc**, so
the CUDA translation unit was not compiled here: building it on the RTX 5050
and the CPU/CUDA level parity check are queued in `docs/NOW.md` `## needs-gpu`.

### Serialization

`wubu_st_nest_serialize` writes a magic header (`WBSTNEST`), the full
configuration (dims, levels, boundaries, euclidean/rotate mode) and the float32
parameter block; `wubu_st_nest_deserialize` validates the config and parameter
count before loading. Round-trip is covered by the test.

### Live multimodal wiring

`WuBuOmniUnifyCfg.st_nest` defaults to `1` (`wubu_omni_unify_default_cfg`).
`wubu_omni_live_init` allocates the nest for the live omni harness;
`wubu_omni_live_push_video` feeds one block-averaged RGB frame latent per frame
and `wubu_omni_live_push_zephyr` feeds one PCM-bin audio latent per audio token
frame. Both run the WuBu-S encoder and the WuBu-T decoder (next-frame latent
prediction) over a rolling window of `WUBU_ST_LIVE_FRAMES` frames, and expose
`frames/calls/next_frame_mse` through `wubu_omni_live_st_nest_stats`
(`[WuBu OMNI-UNIFY ST-NEST]` line in `--omni-unify`).

## G6 metrics and measured numbers

Named G6 metrics on a held-out slice:

- **per-frame latent BPC for audio tokens** — `wubu_st_nest_latent_bpc`:
  Gaussian NLL in bits per latent byte from the held-out residuals.
- **next-frame latent prediction** — `wubu_st_nest_next_frame_mse` and
  `wubu_st_nest_next_frame_top1` (top-1 recognition against the frame bank).

Measured in `tests/test_wubu_st_nest` (`test_wubu_st_nest.c`, CPU, fixed
deterministic moving-blob slice, T=48 frames, d=12, 60 SGD steps, lr 0.02,
seeds fixed, matched params in both arms):

| arm | params | next-frame MSE | latent BPC | top-1 | us/token (train step) |
|---|---|---|---|---|---|
| dual-nested hyperbolic (design) | 282 | 0.176616 | 0.12213 | 0.0213 | 21.00 |
| matched-parameter Euclidean control | 282 | 0.175043 | 0.12127 | 0.0213 | 6.47 |

Serialized size 1292 bytes, resident parameter bytes 1568 bytes.

**Honest outcome: not a win on this slice.** Relative MSE improvement is
-0.9% (the design is slightly worse), nothing near the >= 5% relative
improvement with a 95% CI excluding zero that the task requires, and latency per
token is ~3.2x the control. The slice is a deterministic synthetic
moving-blob signal, **not** real video/audio: no real media slice exists in this
worktree (`data/` has only `atlas/atlas.json`). The real held-out video/audio
slice evaluation and the matched-token GPU A/B are queued in `docs/NOW.md`
`## needs-gpu`.

## Verification

- `make -j2 wubu-fast` builds (CPU path; CUDA kernels compiled on a GPU host).
- `./scripts/check_all_headers.sh` passes (`wubu_st_nest.h` added to the
  header manifest).
- `./tests/test_wubu_st_nest` (gate **EO** in
  `scripts/wubu_regression_eval.sh`): 18/18 checks — finite-difference
  gradients for the hyperbolic design and the Euclidean control (parameters and
  input), matched parameter count, deterministic init/forward, serialization
  round-trip, finite G6 metrics.
- `./wubu_fast --omni-unify` prints `[WuBu OMNI-UNIFY ST-NEST] on=1 ...`.

## Caveats

- Real media evaluation and the CUDA parity/compile check are outstanding
  (`docs/NOW.md` `## needs-gpu`).
- The CUDA level kernels are written but not compiled in this worktree (no
  nvcc); the CPU path is fully verified.
- Per owner order the design stays enabled by default; the reported G6 numbers
  are evidence, not a keep/drop gate.

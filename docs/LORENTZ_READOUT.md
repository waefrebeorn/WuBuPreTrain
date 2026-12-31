# Lorentz hyperboloid readout branch

Status: wired, default **off** (`--lorentz-readout`). The required matched-token GPU A/B
(seeds 42/43/44, >= 2,000,000 tokens/seed) could not be run on this worker because the
container has no GPU and no `nvcc`; the CUDA trainer currently rejects the flag with an
explicit reason. Adoption is therefore pending, and the branch stays disabled by default.

## What changed

- `include/wubu_space.h` / `src/wubu_space.c`: exact Poincaré → hyperboloid lift
  (`x_t = (1 + c||u||²)/(1 - c||u||²)`, `x_s = 2√c u/(1 - c||u||²)`), exact inverse
  `u = x_s/(√c (1 + x_t))`, Minkowski inner product `<x,y>_L = -x_t y_t + x_s·y_s`,
  boundary clamping of the ball norm and hyperboloid time coordinate, a smooth radial
  projection into the ball (`u = x·L·tanh(||x||/√d)/||x||`) with analytic backward, and
  the readout score `-<h(u), h(p)>_L` with an analytic gradient.
- `include/wubu_model.h` / `src/wubu_model.c`: opt-in branch mixed with the existing
  Poincaré lm-head readout:
  `z_v = (1 - g)·base_v + g·scale·(-<h(u), h(lm_w[v])>_L)`, `g = sigmoid(mix)`.
  Two learned scalars (`lorentz_mix`, `lorentz_scale`) are allocated only when
  `lorentz_readout` is enabled, so legacy checkpoints keep their original tensor
  layout (112/112, 0 newly initialized) and Lorentz evolution remains opt-in.
  Analytic backward covers both the mixture scalars and the `lm_w`/hidden-state paths.
- Serialized in the self-describing checkpoint KVs (`lorentz_readout`, `lorentz_curv`,
  `lorentz_mix_init`); `lorentz_readout`/`lorentz_curv` are folded into the config
  fingerprint only when enabled so legacy checkpoints keep loading.
- `src/wubu_main.c`: `--lorentz-readout`, `--lorentz-curv`, `--lorentz-mix-init`.
- `src/wubu_gpu_kernels.cu`: `wubu_cuda_trainer_config_supported` rejects
  `lorentz_readout != 0` ("lorentz readout unsupported by CUDA trainer") instead of
  silently ignoring the flag. A CUDA kernel for the branch is not implemented yet.

## Verification (CPU, measured)

- `make -j2 wubu-fast`: PASS.
- `./scripts/check_all_headers.sh`: PASS (119 headers, 120 regression gates, 8 safety gates).
- `test_wubu_pretrain` (includes the new Lorentz suite): 1824 passed, 0 failed.
  The suite covers exact map round-trip, Minkowski norm, boundary clamping, analytic
  score/projection gradients vs central differences, mixture-scalar and `lm_w` gradient
  checks, the two-scalar opt-in parameter-count difference, and bit-exact checkpoint reload for both flag states.

## Required matched A/B (not run)

Protocol: warm-start both arms from the same checkpoint; seeds 42/43/44; >= 2,000,000
tokens/seed; evaluate per-domain `data/wubu_val.txt` and FineWeb; record energy/token and
latency/token with `scripts/wubu_efficiency_pareto.py`; win iff mean paired BPC <= -0.010,
95% CI upper < 0, no per-domain regression > +0.010, `max_bn2 < 0.95`, and no Pareto loss.

Blockers on this worker: no GPU device, no `nvcc`, and no CUDA kernel for the branch.
No BPC delta is claimed.

## Small CPU pilot (indicative only, NOT the required A/B)

2-layer d=64 model (107,844 params, ctx=64, batch=8), repo-doc corpus split 200 KB
train / 45.5 KB val, shared 300-step base per seed, then 2,000 steps (~1.02M tokens)
per arm, seeds 42/43/44:

| seed | control val BPC | Lorentz val BPC | delta |
|------|-----------------|-----------------|-------|
| 42 | 3.5330 | 3.5339 | +0.0009 |
| 43 | 3.4846 | 3.4848 | +0.0002 |
| 44 | 3.4828 | 3.4843 | +0.0015 |

Mean paired delta = +0.0009 BPC (worse).  Eval (`--eval`, stride) seed 42:
control 3.4801 BPC / max_bn2 0.639; Lorentz 3.4799 BPC / max_bn2 0.641.
`scripts/wubu_efficiency_pareto.py compare` reports the treatment is **not a win**
(accuracy-only, both on the Pareto front) while energy/token rises 0.00121 → 0.00170
(+40%) and latency/token 0.0828 → 0.1139 ms (+37%). The learned mixture moved away
from the branch (mix -6.00 → -7.10, scale → -0.18), and training throughput dropped
from ~31k tok/s to ~10k tok/s on CPU.

Verdict: branch remains default-off; no GPU win was demonstrated.


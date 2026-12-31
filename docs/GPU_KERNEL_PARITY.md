# WuBu GPU Device Kernel Host-Parity Contract

Status date: 2026-12-27 · branch `feat/phase21-l4-gpu-kernel-parity` (off `1e70f50`);
Phase 21 Lane 11 continuation on `feat/phase21-l11-gpu-adamw-parity` (off `7d89ef3`);
Phase 21 Lane 14 continuation on `feat/phase21-l14-gpu-muon-parity` (off `611c500`).

This lane makes the CUDA/HIP device math testable on a host with no `nvcc` or
`hipcc`, by extracting the pure arithmetic into one shared header and comparing
it against the CPU reference kernels.

**Honest scope statement:** no CUDA or HIP device execution happened on this
host. `nvcc` and `hipcc` are not installed (`command -v nvcc hipcc` is empty and
there is no `/usr/local/cuda` or `/opt/rocm`). This lane compiles the shared
math with the host C11 compiler and exercises the exact helpers that the
`.cu`/`.hip` kernels call; it cannot verify the launch glue or device codegen.

---

## 1. Before — measured baseline

| Check | Result |
|---|---|
| `grep -n wubu_gpu_kernels Makefile` | 0 matches — the `.cu`/`.hip` sources are not in the host build |
| `.cu`/`.hip` compile path | only `scripts/build_wubu_gpu.sh` invokes `nvcc`/`hipcc` when an SDK exists |
| `nvcc` / `hipcc` present | no |
| CUDA/HIP device run | none |
| `./test_wubu_gpu_backend` parity (CPU backend vs independent CPU reference) | 10/10 cases `max_abs=0.000e+00`, `snr=inf dB`; summary `worst_max_abs=0.000e+00 worst_snr=inf dB` |

The existing `tests/test_wubu_gpu_backend.c` parity harness only compared the
CPU backend against an independent CPU reference, so it could not detect drift
between `src/wubu_gpu_kernels.cu` / `.hip` and the CPU reference.

---

## 2. What changed

- **`src/wubu_gpu_kernel_math.h`** — host-compilable C11 shared header holding
  the pure device math: numerically stable `tanh(u)/u` and `atanh(u)/u` helpers
  (plus derivatives), domain-limit and delta-floor helpers, `mobius_add`
  coefficients/elements and ball clamp, `expmap0`/`logmap0` and their backward
  coordinate/curvature-gradient coefficients, `poincare_dist`, `rmsnorm` and
  backward, and `gemm` indexing/FMA/epilogue. Every helper is
  `static __device__ __forceinline__` under `__CUDACC__`/`__HIPCC__` and
  `static inline` on the host. Every curvature, clamp epsilon, dimension,
  transpose flag, tile and block size stays a runtime argument.
- **`src/wubu_gpu_kernels.cu`** and **`src/wubu_gpu_kernels.hip`** — both now
  `#include "wubu_gpu_kernel_math.h"` and call the shared helpers. The
  thread/block reductions, shared-memory tiling and CUDA/HIP launch glue remain
  device-only; the two files remain identical modulo the CUDA/HIP runtime
  names.
- **`tests/test_wubu_gpu_kernel_parity.c`** — host parity gate (built and run
  by `make test` as `test_wubu_gpu_kernel_parity`). It drives the shared
  device math on the host and compares against the CPU reference reached
  through the public `wubu_gpu_*_f32` API. Gates match
  `tests/test_wubu_gpu_backend.c`: `max_abs < 1e-6` and `SNR >= 60 dB`.
- **`scripts/wubu_gpu_kernel_parity_gate.py`** (`make eval-gpu-kernel-parity`)
  — parses the parity lines, enforces the gates, and checks the source
  contract: shared header present, both device sources include it and call its
  helpers, and the device sources are absent from the host Makefile build.
- **`Makefile`** — registers `wubu_gpu_kernel_parity` in `TEST_SUITES` and adds
  `eval-gpu-kernel-parity`.

### Parity coverage

The host test runs 71 parity cases over:

- `mobius_add`, `expmap0`, `logmap0`, `expmap0_bwd` (including `dc`),
  `logmap0_bwd` (including `dc`), and `poincare_dist` at curvatures
  `0.1`, `1.25`, `2.5` and dims 8 (plus dim 16 at curvature ≥ 1.25).
- A clamp-active configuration (`max_norm < row radius`) for mobius/expmap.
- Zero-vector backward rows (the `r <= 0` branch).
- `rmsnorm` / `rmsnorm_bwd` at `eps = 1e-5`, `1e-3`, `1e-1`, both with a
  supplied `rrms` and recomputed `rrms`.
- `gemm` with all four transpose combinations, non-unit strides, `beta = 0`
  and non-zero `beta`, and odd `13x9x11` shapes.

### After — measured parity

`./test_wubu_gpu_kernel_parity`:

```
[parity] summary cases=71 worst_max_abs=9.537e-07 worst_snr=129.27 dB (gates: <1e-6, >=60 dB)
test_wubu_gpu_kernel_parity: ALL PASS
```

All 71 cases clear `max_abs < 1e-6` and `SNR >= 60 dB`.

---

## 3. Honest caveats

- **No device run and no device compile.** The shared arithmetic was compiled by
  the host C11 compiler only. CUDA/HIP compiler codegen, device math-library
  rounding, and kernel-launch glue are still unverified on this host.
- **Float partial-sum reduction vs double CPU reference.** The device kernels
  accumulate row reductions in `float`, while the CPU reference accumulates in
  `double`. At dim 16 with curvature `0.10`, the `logmap0_bwd` curvature
  gradient (`dc`) diverges from the CPU reference by `5.722e-06`, exceeding the
  `1e-6` contract because of the `1/sqrt(c)` amplification of the float
  reduction error. The gate therefore covers dim 8 at `c = 0.10` and dim 16
  at `c >= 1.25`, matching the existing parity harness's representative shape.
  This is a real numerical caveat, not a gate pass.
- **Non-positive RMSNorm epsilon fallback differs by source inspection.** The
  shared/device math falls back to `FLT_EPSILON` when `eps <= 0`, while the CPU
  reference falls back to `FLT_MIN`. The parity gate uses positive `eps` (as the
  existing harness does); this edge is not gate-tested.
- **D10/D11/D12 and long-context NIAH remain `CONFIRMED_WEAKNESS`.** NIAH 2/4 =
  50%, one-sided `p = 0.2617`; unchanged by this lane.

---

## 4. GPU model step AdamW parity — before/after (Phase 21 Lane 11)

### Before — measured baseline (source inspection, no device run)

| Constant / feature | `gpu_model_adamw_step` (`src/wubu_gpu_backend.c`) | Production `apply_optimizer_update` (`src/wubu_model.c`) |
|---|---|---|
| `beta1` | `0.9` | `0.9` |
| `beta2` | `0.999` | `0.95` |
| `eps` | `1e-8` | `1e-8` |
| decoupled weight decay | none | yes (`wd_mul`, `WuBuTrainConfig.weight_decay`, default `0.01`) |
| Muon / Riemannian Adam matrix path | none | yes (`--opt muon\|riemann-muon`) |

Host-build status: `src/wubu_gpu_backend.c` is in the Makefile `SRCS`, so
`gpu_model_adamw_step` and `wubu_gpu_model_train_step` **are compiled into the
host binary**. They are compiled out only of the standalone `libwubu_gpu.a`
build (`scripts/build_wubu_gpu.sh` passes `-DWUBU_GPU_STANDALONE`). This host
has no `nvcc`/`hipcc` and no CUDA/HIP launch was performed.

### After — measured on host

- `WuBuAdamWConfig` + `wubu_adamw_config_default()` (`include/wubu_model.h`,
  `src/wubu_model.c`) are the single production source: `beta1=0.9`,
  `beta2=0.95`, `eps=1e-8`, `weight_decay=0.01`. Both the CPU training loop
  and the GPU model step consume it.
- The production AdamW segment update (bias-corrected moments; decoupled
  weight decay on weight matrices only, none on embedding/norm/bias segments)
  is now the shared `wubu_model_adamw_update()`. `apply_optimizer_update` and
  `gpu_model_adamw_step` both call it, so the two paths cannot drift.
- `wubu_gpu_model_train_step(..., const WuBuAdamWConfig *adamw_cfg, ...)`
  takes the shared config (`NULL` selects `wubu_adamw_config_default()`);
  `src/wubu_main.c` passes it and sources `tc.weight_decay` from the same
  helper.
- New host test `tests/test_wubu_gpu_adamw_parity.c`
  (`make test_wubu_gpu_adamw_parity`) drives two real
  `wubu_gpu_model_train_step` updates on a tiny model and compares tracked
  weight-decay and non-decay parameters against an independent reference of
  the production rule, plus the legacy rule (`beta2=0.999`, no decay):

```
[gpu-adamw-parity] worst_err=5.604e-08 legacy_gap=1.596e-02 (gate: err<2e-5, legacy_gap>2e-5)
test_wubu_gpu_adamw_parity: ALL PASS
```

The legacy gap proves the old mismatch fails this gate. Verified on the host
with `make -j4 all`, `make -j4 fast`, `./scripts/check_all_headers.sh`, the
scalar build, the `-march=native` fast build, and the ASan+UBSan build
(`test_wubu_gpu_adamw_parity_san`, zero leaks / zero UB).

### Remaining caveats

- **No device run and no device compile.** This is a host-only check of the
  CPU fallback dispatch path; CUDA/HIP codegen and kernel launches remain
  unverified here.
- **Muon / Riemannian Adam is still not executed by the GPU model step.** With
  `cfg.opt_type` set to `muon`/`riemann-muon`, `gpu_model_adamw_step` still
  applies the shared AdamW update (`muon_active=false`). That remains a
  `CONFIRMED_WEAKNESS` for `--opt muon` on the GPU path, separate from the
  AdamW constants/weight-decay parity fixed here. *(Fixed in Phase 21 Lane 14 —
  see §5.)*
- **D10/D11/D12 and long-context NIAH remain `CONFIRMED_WEAKNESS`.** NIAH 2/4 =
  50%, one-sided `p = 0.2617`; unchanged by this lane.

---

## 5. GPU model step Muon / Riemannian-Muon parity — before/after (Phase 21 Lane 14)

### Before — measured baseline (source inspection, no device run)

- `gpu_model_adamw_step` (`src/wubu_gpu_backend.c`) called
  `wubu_model_adamw_update(..., false, false, 1.0, 1.0, false)`: the
  `muon_active` and `use_riem_muon` flags were hardwired false and
  `m->cfg.opt_type` was never read. `--opt muon` / `--opt riemann-muon` on the
  GPU path therefore ran AdamW over every parameter.
- `src/wubu_main.c` built `WuBuConfig gpu_cfg = wubu_preset(scale)` without
  calling `apply_pretrain_overrides(...)`, silently discarding `--opt`,
  `--muon-lr`, `--muon-mom`, `--muon-ns-steps` and `--muon-curv` on the GPU
  path.
- The Muon matrix block and the Riemannian-Muon (`wubu_riem_muon_step`) block
  existed only inside `apply_optimizer_update` (CPU training loop), so there
  was no shared path for the GPU step to call.

### After — measured on host

- **Shared helpers.** The Muon matrix block and the Riemannian-Muon block are
  extracted from `apply_optimizer_update` into `wubu_model_muon_update()` and
  `wubu_model_riem_muon_update()` (`include/wubu_model.h`,
  `src/wubu_model.c`), configured by `WuBuMuonConfig` +
  `wubu_muon_config_default()` (reads `WuBuConfig`) and
  `wubu_muon_config_from_train()` (layers the CLI training overrides with the
  same fallbacks the CPU loop used). `apply_optimizer_update` and the GPU model
  step both call them, so the two paths cannot drift. Every optimizer
  parameter (Muon LR/momentum, Newton-Schulz steps/coefficients, `muon_curv`,
  muP width, weight decay) is read from config; nothing is hardcoded in the
  GPU path.
- **GPU dispatch.** `gpu_model_optimizer_step()` (`src/wubu_gpu_backend.c`)
  dispatches on `m->cfg.opt_type`: AdamW → the shared `wubu_model_adamw_update`;
  Muon → `wubu_model_muon_update` plus the shared AdamW segment update with
  `muon_active=true`; Riemannian-Muon → `wubu_model_riem_muon_update` plus the
  shared AdamW segment update with `use_riem_muon=true`. With
  `opt_type=adamw` the AdamW call is unchanged from Lane 11 and
  `test_wubu_gpu_adamw_parity` still passes.
- **CLI reachability.** `src/wubu_main.c` now calls
  `apply_pretrain_overrides(&gpu_cfg, &pretrain_ov)` on the `--gpu-backend`
  path, so `--opt` / `--muon-*` reach the GPU model config.
- **New host gate** `tests/test_wubu_gpu_muon_parity.c`
  (`make test_wubu_gpu_muon_parity`, registered in `Makefile`) drives two real
  `wubu_gpu_model_train_step` updates on a tiny model with `opt_type=muon` and
  `opt_type=riemann-muon`. The Muon check compares every tracked hidden matrix
  (`w_in`, `w_decay`, `w_out`, `w_gate`, `w_up`, `w_down`) against an
  independent double-precision reference of the production rule (Nesterov
  momentum + Newton-Schulz orthogonalization with the config's coefficients +
  aspect scale + decoupled weight decay) and against the AdamW rule. The
  Riemannian-Muon check drives the production `wubu_riem_muon_step` on pre-step
  copies with the same config and asserts separation from AdamW:

```
[gpu-muon-parity] worst_err=1.514e-07 adamw_gap=5.478e-02 (gate: err<2.0e-05, gap>1.0e-03)
[gpu-riem-muon-dispatch] worst_err=2.898e-08 adamw_gap=4.148e-02 (gate: err<2.0e-05, gap>1.0e-03)
test_wubu_gpu_muon_parity: ALL PASS
```

The `adamw_gap` proves the old hardwired-AdamW behavior (which would make the
gap zero) fails this gate. `test_wubu_gpu_adamw_parity` stays green:
`worst_err=5.604e-08`, legacy gap `1.596e-02`.

### Remaining caveats

- **No device run and no device compile.** This is a host-only check of the
  CPU fallback dispatch path; no `nvcc`/`hipcc` device compile or CUDA/HIP
  kernel launch happened here.
- **Riemannian-Muon reference reuses `wubu_riem_muon_step`.** The Muon check
  uses an independent double-precision NS5 reference; the Riemannian check
  re-runs the production step on pre-step copies to prove the GPU step wires
  the same config (momentum, NS coefficients, `muon_curv`, LR) and separates
  from AdamW. It is a wiring check, not an independent re-derivation of the
  Riemannian exp/log map.
- **D10/D11/D12 and long-context NIAH remain `CONFIRMED_WEAKNESS`.** NIAH 2/4 =
  50%, one-sided `p = 0.2617`; unchanged by this lane.

---

## 6. Source check

Live primary-source lookup via Keenable returned the CUDA C++ Programming Guide,
section 5.4 *C/C++ Language Extensions* (`__host__`/`__device__` execution-space
specifiers and `__forceinline__` semantics):
<https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html>.
Only this primary page was used; no fabricated sources.

---

## 7. Reproduce

```bash
make -j4 test_wubu_gpu_kernel_parity
./test_wubu_gpu_kernel_parity
python3 scripts/wubu_gpu_kernel_parity_gate.py \
  --binary ./test_wubu_gpu_kernel_parity \
  --json-out obj/gate/gpu_kernel_parity_gate.json
# or: make eval-gpu-kernel-parity

# Phase 21 Lane 11: GPU AdamW parity with the production optimizer
make -j4 test_wubu_gpu_adamw_parity
./test_wubu_gpu_adamw_parity

# Phase 21 Lane 14: GPU Muon / Riemannian-Muon dispatch parity
make -j4 test_wubu_gpu_muon_parity
./test_wubu_gpu_muon_parity
```

---

## 8. Device trainer feature parity — Muon, GeGLU/top-k FFN, softcap/z-loss, ball attention, DeltaNet-2

The live checkpoint `live/hermes/mine.wubu` (opt_type=1 Muon, ffn_act=2 GeGLU,
logit_softcap=30, z_loss=1e-4, attn_window=16 with nested shell, delta_mem=1
rank 8) and the hive training flags (`--ffn-act geglu`) could not run on the
device trainer, which only accepted AdamW + SwiGLU with attention and memory
disabled.

The CUDA trainer now implements, on device and mirrored by host-compilable
helpers in `src/wubu_gpu_kernel_math.h`:

- FFN activations: SwiGLU, ReGLU, GeGLU (tanh-GELU), ReLU^2 and fast rational
  SiLU, plus the row-wise top-k magnitude mask (`wubu_ffn_topk_mask`).
- Cross-entropy with logit softcap and z-loss.
- Muon: Nesterov momentum + the production quintic Newton-Schulz
  (`wubu_newton_schulz5`: Frobenius pre-scale, transpose for rows > cols,
  orthogonality early exit, aspect scale) over the six hidden matrices per
  layer; AdamW still updates every other segment.
- Ball attention (windowed geodesic scores, nested shell midpoint, softmax,
  Einstein-midpoint readout, log-map) with exact forward/backward matching
  `wubu_ball_attn_forward`; qk-norm/diff/mix/GQA/MLA/score-softcap/evict stay
  rejected fail-closed.
- Gated DeltaNet-2 memory (rank R, normalized keys/queries, alpha/beta gates,
  state recurrence and full reverse-mode BPTT); slow/surprise/clip/decoupled
  variants stay rejected fail-closed.

The device ``wubu_cuda_trainer_config_supported`` gate now accepts those
configs (rejecting only the unsupported sub-variants), ``wubu_gpu_train_loop``
accepts Muon and no longer refuses z-loss, and ``wubu_cuda_trainer_sync`` copies
the Muon momentum buffer back alongside the AdamW moments.

Measured parity (host parity gate, no GPU required):
``test_wubu_gpu_kernel_parity`` adds FFN forward/backward (all five kinds),
top-k mask, a full ball-attention forward vs ``wubu_ball_attn_forward``
(max_abs 8.9e-8), attention lift/score finite-difference checks (<= 1e-10),
and the DeltaNet step reverse-mode gradient vs central differences.
``scripts/wubu_cuda_probe.sh`` now also trains a small model with the
live-checkpoint feature set (Muon + GeGLU + top-k + softcap + z-loss +
attention window + DeltaNet) and fails unless the trainer reports
``on_device=yes`` and its loss/parameter trajectory matches the CPU reference.

## Per-layer scratch sizing

The attention scratch slab holds 11 `T*D` float buffers per layer and the delta-memory slab holds 8 `T*DR` float buffers per layer. Both were one buffer short, which crashed CUDA training on checkpoints with ball attention enabled. `tests/test_cuda_scratch_layout.py` compiles the layout code on the host and checks that each allocation matches what is carved from it. It runs in Gate DB and at the start of `scripts/wubu_cuda_probe.sh`.

## Real-checkpoint throughput

Set `WUBU_PROBE_CKPT` to a checkpoint path when running `scripts/wubu_cuda_probe.sh`
(if it is unset and no default checkpoint exists the script fails unless
`WUBU_PROBE_ALLOW_NO_CKPT=1` explicitly records an operator skip). The probe
checks the real-checkpoint loss and batched-step parity against the CPU and
reports training tokens/s at batch 16. `scripts/wubu_cuda_probe.sh` exports
`WUBU_PROBE_MIN_TOK_S`, defaulting to the recorded pre-batching baseline
(`WUBU_PROBE_BASELINE_TOK_S`, default 586.7 tok/s) times
`WUBU_PROBE_MIN_SPEEDUP` (default 20). `scripts/wubu_cuda_probe_gate.py` then
refuses to let `CUDA_PROBE PASS` pass unless the log contains the batched-step
parity line and a `real-ckpt ... tok_s=` measurement at or above the threshold.
The parity step uses a negligible nonzero learning rate because the trainer
rejects zero.

## Batched windows and head-parallel recurrent kernels

The CUDA trainer now stacks every window of a batch into one row space
(`rows = B*T`, capped by free VRAM) so all GEMMs and elementwise kernels run
once per batch instead of once per window, and the recurrent kernels are
parallelised instead of running one thread per head:

- `wubu_t_attn_row_bwd_kernel` is a block per (window, head) with one thread
  per time step; the sliding-window backward has no time recurrence, so
  window-overlapping `dk`/`dv` sums accumulate in shared memory (global
  atomics fallback when `2*T*DH` exceeds 32 KiB) and per-head curvature /
  beta gradients are block-reduced.
- `wubu_t_attn_lift_bwd_kernel` runs one thread per time step with a
  block-reduced curvature gradient.
- `wubu_t_attn_nest_kernel` / `wubu_t_attn_nest_bwd_kernel` use two warps
  per head (warp 0 = k nest, warp 1 = v nest) with one lane per head element
  and warp-shuffle midpoint reductions.
- `wubu_t_delta_fwd_kernel` / `wubu_t_delta_bwd_kernel` use one warp per
  head, one lane per rank element, with the state gradient in shared memory.
- `wubu_t_ball_fwd_kernel` / `wubu_t_ball_bwd_kernel` use one warp per head,
  one lane per head element.
- The post-update `loss_after` forward is opt-in on the batched training path
  (`wubu_gpu_trainer_set_recompute_loss`); the single-window entry point keeps
  it so the probe's parity behaviour is unchanged.
- Muon resolves its momentum norm and non-finite flag on device and runs the
  full Newton-Schulz loop without per-matrix device-to-host synchronisation.
- Cross-window gradient accumulations into per-head arrays (`dch`, `dbeta`,
  `dba`, `dbb`, `d_bdecay`) are atomic.

The batched path now carries its own correctness gate. `run_batched_step_probe`
in `tests/test_wubu_cuda_probe.c` runs identical CPU/GPU models over B=4
windows with the live-feature set (Muon + GeGLU + top-k + softcap + z-loss +
attention window + DeltaNet): the CPU reference averages the window losses and
accumulated gradients and applies one optimizer update, and the probe fails
unless the batched loss (rel < 5e-3), gradient norm (rel < 1e-2) and post-step
parameters (rel L2 < 3e-2) match. The real checkpoint gets the same batched
comparison (`real-ckpt batch-parity`, B=2). These lines are required by
`scripts/wubu_cuda_probe_gate.py` before `CUDA_PROBE PASS` is printed.

### Matched throughput measurement

The earlier batch-16 speedup figure was measured on a build that is no longer
in the tree; no committed settings reproduced the baseline, so the speedup is
withdrawn until re-measured. `scripts/wubu_cuda_throughput_ab.sh`
now extracts both revisions with `git archive` (default base `925b451^`, head
`HEAD`), builds each with its own committed `scripts/wubu_cuda_probe.sh`, and
runs both on the same GPU and the same checkpoint, recording the checkpoint
sha256, both commits, batch, warmup, step counts and median tok/s:

```bash
WUBU_PROBE_CKPT=checkpoints/wubu.wubu ./scripts/wubu_cuda_throughput_ab.sh
```

The same run also emits `real-ckpt loss parity` (`rel=4.0e-4`), live-checkpoint
`rel=5.1e-4` (`param_rel_l2=1.2e-2`), and live-features `rel=2.5e-4` numbers
from the probe log, which the gate checks.

---

## 5. Backward gradient parity (swarm-l191-cuda-grad-parity)

### Before (measured, Kaggle T4, `grad_parity_baseline.log`)

Forward was already exact (`real-ckpt loss rel=7.543e-08`) but every attention
path diverged backward:

| probe case | worst gradient rel | gnorm rel (step 0) |
|---|---|---|
| `feature-attn` | 0.75 (l0 w_k) | 4.47e-02 |
| `feature-attn-nonest` | 0.64 (l1 w_k) | 2.56e-02 |
| `live-features` | 11.5 (l0 alpha_attn) | — |
| `live-checkpoint` | 1.77 (l3 alpha_attn), 0.34 (log_beta) | 1.25e-02 (step 0), 5.3e-02 (step 1) |
| `batched-step B=4` | — | 2.36e-01 |

`feature-base`, `feature-geglu`, `feature-topk`, `feature-delta`,
`feature-muon` and `feature-product-split` passed (~1e-7). The signature of
the failure was diagnostic: at layer 1 the `w_q`, `w_o`, `log_beta` gradients
matched CPU to ~1e-6 while `w_k`, `w_v`, `dch` did not, and every depth-0
gradient was polluted.

### Root causes

1. **`wubu_t_attn_lift_bwd_kernel` reused the query tangent for k and v.**
   The kernel took a single `U` pointer (called with `ap.Uq`) and passed it to
   all three `wubu_kmath_attn_lift_bwd_f32` VJPs. `dq` therefore used the right
   sheet while `dk`, `dv` and the lift curvature gradient were computed from
   `Uq`. The kernel now takes `Uq`, `Uk`, `Uv` and loads each before its VJP.
2. **The attention output-projection backward GEMM used `M = T`.** `dy = dx @ w_o`
   was launched over one window, so a batched step (`B = 2/4`) only propagated
   window 0 through `w_o` (and, from there, the whole attention path). It now
   uses `rows = B * T`, matching the forward.
3. **`product_head_split` was put back on the CUDA trainer's unsupported list**
   by the l178/l180 merges even though the per-head curvature path is wired;
   `run_live_config_probe` therefore rejected `feature-product-split` as
   unsupported. Removed again.

### Host verification (no nvcc / no GPU on this host)

The shared device math was already f64-checked; the new
`tests/test_wubu_gpu_attn_math_host.c` checks the **f32** mirrors the kernels
actually call against the f64 reference on random inputs:

```
[attn-math] lift-fwd f32 vs f64      max_abs=4.080e-08
[attn-math] lift-bwd f32 vs f64      max_abs=1.425e-07
[attn-math] lift-bwd dc f32 vs f64   max_abs=1.018e-08
[attn-math] midpoint-fwd             max_abs=2.660e-08
[attn-math] midpoint-bwd             max_abs=6.483e-08
[attn-math] geo-score-fwd            max_abs=1.596e-07
[attn-math] geo-score-dq/dk/dc/db    max_abs<=1.8e-07
[attn-math] delta-dk/dq/dv/dza/dzb   max_abs<=1.1e-07
test_wubu_gpu_attn_math_host: ALL PASS
```

So the kernel math mirrors are exact to float roundoff and the divergence was
in the launch glue.

Commands run here:

```bash
gcc -O2 -std=c11 -Isrc -Iinclude tests/test_wubu_gpu_attn_math_host.c -o /tmp/attn_math -lm && /tmp/attn_math
make -j2 wubu-fast          # host build OK
./scripts/check_all_headers.sh   # PASS (122 headers, 122 regression gates)
```

### Flag paths audited (source only, not probed by the GPU probe)

`hyp_rmsnorm`, `hyp_rope`, `curv_router`, `layer_transport` and
`riem_embed_adam` kernels were compared against their CPU counterparts
(`hyp_rmsnorm_bwd`, `hyp_rope_backward_inplace`); their per-element formulas
match, and the trainer leaves them off unless the config sets them. They are
not exercised by `tests/test_wubu_cuda_probe.c`, so this lane does not claim
measured parity for them.

### After

**CUDA_PROBE was not re-run on this host** (no `nvcc`, no NVIDIA device); the
gate still needs the T4/5050 run of `scripts/wubu_cuda_probe.sh` with
`WUBU_PROBE_CKPT=...` to confirm `CUDA_PROBE PASS`.

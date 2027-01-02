# Live transformer-block invariant probe (`--block-probe`)

Status: implemented, wired CPU + device trainer loops, **default off** (`block_probe = 0`)
because the strict active-ball assertion currently fails on the live residual stream
(fail-closed; see Measured below).
Module: `include/wubu_block_probe.h`, `src/wubu_block_probe.c`; capture hook in
`src/wubu_model.c` (`wubu_block_probe_begin_capture`, `wubu_model_block_probe_forward`).
Test: `tests/test_block_probe.c` (`make test_block_probe`).
Gate: `block_probe` suite stays opt-in (`make test_block_probe`); default `make test` excludes it while the strict active-ball assertion fails on the live residual stream.

## What it asserts

The probe runs the real WuBuPreTrain transformer block (`seq_forward_backward_impl`,
the same forward code as training, gradients disabled, no RNG draws) on a
deterministic seeded token tensor and captures per-layer inputs, post-attention
residuals, post-FFN residuals and final layer outputs. Every threshold is passed
through `WuBuBlockProbeCfg` / `WuBuConfig`; nothing is hardcoded in the training loop.

1. **Finite** — every captured sublayer output is finite.
2. **On-ball** — every captured sublayer output satisfies
   `c_l * ||x||^2 < 1` i.e. `||x|| < 1/sqrt(c_l)` using the live per-layer
   curvature (`wubu_layer_curvature`).
3. **Deterministic** — two identical seeded calls are bitwise identical
   (`memcmp` on all four capture buffers).
4. **Residual alpha=0** — a probe-only residual scale (`g_bp_res_alpha`, default
   `1.0f`, bitwise-identical to training math, `_Thread_local` so concurrent
   workers never observe the control run) is set to 0 for one control run;
   each layer's post-FFN residual must equal its input (max diff <= 1e-7).
5. **Dropout rate=0** — the live embedding-dropout scale shared with the
   training forward (`wubu_emb_dropout_scale`) must return exactly `1.0` at
   rate 0 on the captured block inputs; a rate `> 0` positive control must
   drop at least one probe token so the path is provably wired.
6. **No oversmoothing** — mean pairwise geodesic distance across four layer
   outputs / mean pairwise distance of the block input must be
   `>= block_probe_dist_min` (default `0.10`, injected by config).
7. **CPU/GPU parity** — a small live-weight block (RMSNorm -> GEMM ->
   Mobius add, layer-0 `ln1`/`w_in`) runs through the active dispatch backend
   (`wubu_gpu_*`, CUDA when a device is selected) and the shared host kernel
   math (`wubu_gpu_kernel_math.h`); max abs diff must be `<= block_probe_tol`
   (default and hard cap `1e-5`), and the device output must be bitwise
   deterministic and on-ball.  Device parity fails closed: a CPU-only run
   reports `gpu_ran=0` and `cpu_gpu_ok=0` instead of claiming parity.

Wiring: `--block-probe` enables the gate; it runs at start-of-run and every
`--block-probe-steps` optimizer steps in both CPU trainer loops
(`src/wubu_model.c`) and both GPU trainer loops (`src/wubu_gpu_train_loop.c`).
A violation returns `-4` and aborts the run. Flags:
`--block-probe --block-probe-steps N --block-probe-dist-min X --block-probe-tol X
--block-probe-seq-len N --block-probe-seed N`.

The probe is read-only: it never touches parameters, optimizer state or RNG.
The only forward-path change is the residual combine scaled by `g_bp_res_alpha`
(`1.0f` during training, exact same IEEE arithmetic as before, thread-local so
concurrent workers cannot see the probe's alpha=0 control run) and capture
copies when the capture pointers are armed.

## Measured (CPU, this worktree)

The probe currently **fails closed on the strict ball invariant**: the live
residual stream is not compacted to the active Poincare ball.

- `./test_block_probe` (tiny preset, 4 layers, seed 4242, seq_len 8):
  `checks=7 failures=2 layers=4 finite=1 ball=0 det=1 alpha0=1 dropout0=1
  oversmooth=1 cpu_gpu=0 gpu_ran=0 max_ball_norm2=17.6274
  dist_ratio=220.869 alpha0_max_diff=0 dropout0_max_diff=0
  cpu_gpu_max_diff=2.38e-07`.  The ball maximum is now scanned across every
  captured row (no early exit) — the previous `10.1554` was the first-failure
  value, not the true maximum.
  Falsifiability: `--block-probe-dist-min 1e9` fails closed
  (`oversmooth=0`); a tolerance above `1e-5` is rejected (`rc = -1`).  The
  gate also fails closed on a CPU-only host (`gpu_ran=0`, `cpu_gpu=0`).
- CPU/GPU parity on this host is the CPU dispatch fallback (`gpu_ran=0`, so
  the parity check fails closed); the CUDA kernel comparison (`gpu_ran=1`)
  requires a CUDA device.

The `ball=0` result is the real G5 gap: every layer's residual state must be
brought onto the active ball (or the probe's ball bound must be corrected if the
residual stream is intentionally tangent-space) before `--block-probe` can be
enabled by default. The gate stays opt-in until that is fixed; enabling it now
aborts default training on the first step, as designed.

## Matched-token GPU A/B (needs-gpu)

Not run in this worktree: no CUDA device and no `data/wubu_train.txt` /
`data/wubu_val.txt` corpora. Harness: Hermes on the RTX 5050. Run arms
`--block-probe --block-probe-steps 1000` vs control on seeds 42/43/44,
>= 2,000,000 tokens/seed (ctx_len 128, batch 16, 1024 steps = 2,097,152
tokens), held-out `data/wubu_val.txt` plus fixed FineWeb slice
`data/val_fineweb_edu.txt`, and the full
`scripts/wubu_efficiency_pareto.py` ledger. Win threshold: all probes pass,
CPU/GPU agreement <= 1e-5, mean paired per-domain BPC delta within +/-0.005
(none worse than +0.005), live tok/s within 1% of control.
Exact command is in `docs/NOW.md` under `## needs-gpu`.

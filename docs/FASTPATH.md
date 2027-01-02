# WuBu Hot-Path Fusion (Gate AH)

`include/wubu_fastpath.h` / `src/wubu_fastpath.c` add a runtime-dispatched
fused control-path layer on top of the existing kernels. It never
re-implements quantization or a GEMM: BitBall dispatch calls the packed-weight
kernel in `wubu_bitball.c` directly, and the RMSNorm/softmax math composes the
same control operations used by the model hot path.

## Dispatch

Three paths are compiled target-attributed and selected at run time from the
CPUID + XGETBV probe in `wubu_kernels.c`:

| Path | Enum | Notes |
| --- | --- | --- |
| Scalar | `WUBU_FASTPATH_SCALAR` | Portable C11 reference (no-tree-vectorize baseline) |
| AVX2 | `WUBU_FASTPATH_AVX2` | AVX2 + FMA |
| AVX-512 | `WUBU_FASTPATH_AVX512` | AVX-512F + FMA |
| Auto | `WUBU_FASTPATH_AUTO` | Resolves to the best supported path |

`wubu_fastpath_detect_isa()` reports the runtime probe result and
`wubu_fastpath_active_isa()` reports the path actually used. Forcing an ISA the
running CPU cannot execute fails closed (`wubu_fastpath_set_forced_isa()`
returns `-1` and the active ISA is unchanged); ops called with an unsupported
`WuBuFastPathCfg.isa` return `-1` instead of silently falling back.

## Fused control operations

All tile sizes, clamp bounds, scale steps, block sizes and ISA choices live in
`WuBuFastPathCfg` (`wubu_fastpath_cfg_default()` derives shape-aware defaults):

- `wubu_fastpath_add_rmsnorm_scale_f32()` — residual-add + clamp + RMSNorm +
  weight/scale multiply, returning `1/sqrt(mean+eps)` for backward reuse.
- `wubu_fastpath_rmsnorm_scale_f32()` — the same norm without a residual add.
- `wubu_fastpath_rmsnorm_bwd_f32()` — matching backward (`dx` + `dw`).
- `wubu_fastpath_hyp_rmsnorm_fwd_f32()` / `_bwd_f32()` — conformal-gated
  hyperbolic RMSNorm forward/backward; the all-on model now dispatches these
  instead of always running the scalar hyper-RMSNorm.
- `wubu_fastpath_l2norm_f32()`, `_scale_f32()`, `_axpby_f32()`,
  `_all_finite_f32()` and the double `_dot_f64()`, `_dot_f32_f64()`,
  `_norm2_f64()`, `_scale_f64()`, `_axpby_f64()`, `_softmax_f64()`,
  `_silu_mul_f64()` helpers — runtime-dispatched hot-path ops used by the
  EuclidParam ball map, curvature-MoE matvecs, multihop/ball-attention
  softmax, and the per-step parameter finiteness check.
- `wubu_fastpath_online_softmax_f32()` — blocked online softmax with a running
  max and rescaling in a single reduction pass, then one normalize pass.
  Exp/log are evaluated inline (double-precision polynomial range reduction)
  so the fused hot path performs zero scalar libm exp/log calls.
- `wubu_fastpath_bitball_gemv_f32()` / `wubu_fastpath_bitball_gemm_f32()` —
  BitBall int4/int8 fused GEMM dispatch consuming `WuBuBitBallMatrix.packed`
  directly (no fp32 weight expansion), with the activation width selected by
  `cfg.act_bits`.
- `wubu_fastpath_geo_logits_f32()` — fused geodesic-distance readout (lift +
  pairwise reduction + acosh/log series) dispatching on `cfg->isa`, wired into
  `wubu_geo_logits_fwd()` behind `WuBuConfig.fastpath`. This keeps full-model
  fused throughput above the scalar baseline under the all-on defaults (Gate AH
  model speedup `1.12x` -> `1.42x`, BPC delta `1.97e-9`).

## Model wiring

`WuBuConfig.fastpath` selects the hot-path implementation in
`src/wubu_model.c`:

- `fastpath = 0`: exact prior scalar hot path (RMSNorm / softmax keep their
  existing baseline implementations; behaviour is unchanged).
- `fastpath = 1`: fused runtime dispatch (`WUBU_FASTPATH_AUTO` -> detected ISA);
  if a fused op rejects its configuration the model falls back to the scalar
  baseline for that call.

All RMSNorm forward/backward call sites (including the conformal hyper-RMSNorm
used by the all-on preset) and the CE/softmax hot path consult
`m->cfg.fastpath`; the fastpath ISA selector also dispatches the EuclidParam,
curvature-MoE, ball-attention/multihop softmax and parameter-finiteness hot
paths. The all-designs-on preset keeps `fastpath` enabled by default.

## Gate AH measurement

`tests/test_fastpath.c --gate-bench` emits one JSON document and
`scripts/wubu_fastpath_gate.py` enforces every numeric threshold:

- scalar-vs-fused parity `<= gate_ah_parity_max_rel` (default `1e-6`) across
  `>= gate_ah_min_shapes` shapes (default `8`) including odd tails, 0 NaN/Inf;
- RMSNorm fused speedup `>= gate_ah_min_rmsnorm_speedup` (default `2.0`) and
  softmax speedup `>= gate_ah_min_softmax_speedup` (default `1.5`) against the
  scalar baseline measured in the same run;
- full-model throughput `>= gate_ah_min_toks` (default `12000` tok/s) and
  `>= gate_ah_min_toks_speedup` (default `1.3`) times the scalar baseline,
  with held-out BPC delta `<= gate_ah_max_bpc_delta` (default `0.005`);
- hot-path scalar exp/log calls `== 0` via the runtime counter probe;
- forced-unsupported ISA rejected;
- 1-vs-N worker throughput scaling `>= gate_ah_min_worker_scaling`
  (default `1.5`) with per-core drop `<= gate_ah_max_contention_drop`
  (default `0.35`).

Every timing uses `CLOCK_PROCESS_CPUTIME_ID`, and the worker scaling test
launches `N` concurrent processes (each timing itself with process CPU time)
just like Gate W, so host contention shows up as a per-core drop instead of
faking a speedup. Any missing or non-finite metric fails the gate closed.

Run the gate directly with `make eval-fastpath`, or as part of the regression
suite (`STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh`).

## Measured result (single box, AVX-512F+FMA)

Latest local run of `scripts/wubu_fastpath_gate.py` (CPU-only, this build
box's ISA, not yet red-team audited):

- active ISA: `avx512f_fma`; scalar-vs-fused parity `1.37e-7` across 15 shapes
  (RMSNorm, hyp-RMSNorm, softmax, double helpers)
- RMSNorm speedup `~9.6x`, online softmax speedup `~8.5x`, 0 scalar exp/log calls
- full-model `~47,800 tok/s` vs `~36,200 tok/s` scalar (`1.32x`), BPC delta
  `3.1e-8`; 16,000-token-seq microbenchmark on the all-on preset
- 4-worker aggregate scaling `~3.97x`, per-core drop `<1%`

Numbers are hardware-specific and will differ on other ISAs.

## Honest caveats

- The speedups are CPU-only and measured on this box's ISA (AVX-512F+FMA);
  other ISAs will report different numbers (or take the scalar path).
- It is wired into `src/wubu_model.c` behind `WuBuConfig.fastpath` (default
  `0`, so existing checkpoints stay on the exact scalar path) and into the live
  `wubu_fast` CLI through `--fastpath` / `--no-fastpath`. `--fastpath-parity`
  runs a paired BPC/logit comparison against `--no-fastpath` on real text (see
  [`docs/LIVE_CLI_WIRING.md`](LIVE_CLI_WIRING.md)); measured on a tiny 2-step
  checkpoint: `bpc_delta=4.773e-09`, `logit_max_rel=0.0`, `ok=1`.
- Gate AH has not yet received an independent red-team audit.
- BitBall dispatch reuses the existing `wubu_bitball.c` packed kernels; the
  gate's model throughput measures the fused control path, not a new GEMM.
- Merge port note: the curv-MoE hyp-RMSNorm forward call site in
  `outer_layer_stack_forward` (added on main after the fastpath branch point)
  was missing the trailing `fastpath` argument; it now forwards
  `m->cfg.fastpath` so both the all-on curv-MoE and fastpath paths stay wired.

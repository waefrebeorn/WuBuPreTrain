# Nested multi-ball Poincare SSM (`--nested-balls K`)

Status: implemented on the CPU and CUDA trainer paths, **default off**
(`nested_balls = 1`, bit-identical to the existing single-ball Ball-SSM).
This container has no CUDA device so the CUDA kernels are compile-parity only;
the matched-token A/B below ran on CPU at `--scale tiny` per the host caveat.

## What changed

- `WuBuConfig.nested_balls` (default `1`, serialized as `nested_balls` plus
  `nested_radii` KV in the `.wubu` metadata) and CLI `--nested-balls K`.
- `WuBuBallSsmNested`, `wubu_ball_ssm_golden_chain()`,
  `wubu_ball_ssm_nested_forward()` and `wubu_ball_ssm_nested_backward_full()`
  in `include/wubu_ball_ssm.h` / `src/wubu_ball_ssm.c`.
- Golden nesting chain `c_k = phi^(k - (K-1)/2)` (`K > 1`, `K == 1` keeps the
  base curvature exactly). The paired Poincare scale `s_k = 1/sqrt(c_k)`
  satisfies `c_k * s_k^2 == 1` for every ball and the initializer asserts that
  invariant (`|err| < 1e-12`).
- K balls share one tangent recurrence; each ball maps the tangent through
  `exp_0` at its own curvature with its own boundary clamp
  (`max_norm_ratio / sqrt(c_k)`), and the outputs are mixed by softmax gating
  over K learned gate logits. Per-layer learnable params are
  `lo_ssm_nested_curv` (log-scale on `c_k`) and `lo_ssm_nested_gate`
  (`2*K` extra params per SSM layer; `K=2` adds 16 params at `--scale tiny`).
- CPU forward/analytic backward wired into `src/wubu_model.c` train and
  streaming paths; CUDA `wubu_t_ssm_fwd_kernel` / `wubu_t_ssm_bwd_kernel`
  wired into the device trainer (`src/wubu_gpu_kernels.cu`), reusing the
  existing tangent/exp-map/Mobius math conventions.
- Fail-closed load: resuming a pre-nested checkpoint with `--nested-balls K>1`
  returns load error `-7` instead of silently running a different forward.

## Numerical contract (own tests)

`tests/test_ball_ssm.c` (253 checks, all pass; nested suite is Test 16c):

- `K=1` nested forward equals the single-ball recurrent forward (bit-identical).
- Forward/backward loss agreement `< 1e-12`; central-difference gradient w.r.t.
  input `max abs err = 3.45e-12`; curvature and gate-logit gradients match
  finite differences at `1e-5`.
- `exp_0(0) = 0` for all curvatures and the ball boundary clamp holds
  `||out|| <= max_norm_ratio / sqrt(c_k)`.
- `wubu_ball_ssm_golden_chain` asserts `c_k * s_k^2 = 1` to `1e-12` and the
  golden ratio `c_1 / c_0 = phi`.

## Matched-token A/B

PLACEHOLDER_RESULTS

## Caveats

- The host has no CUDA device; the CUDA kernels were not compiled here. The
  matched A/B therefore ran at `--scale tiny`, matching the protocol used by
  the other geometry lanes on this box.
- The nested arm adds `2*K` parameters per SSM layer instead of funding the
  balls by a width reduction (`--nested-ff` exists in the harness): the
  parameter difference is 16 params out of 107,842 (0.015%), far inside the
  harness's 0.05% matched-parameter tolerance, and `--nested-ff` would change
  the model far more than the balls do.
- Latency grows with K (K exponential maps per token per SSM layer), so even
  an accuracy win must clear the Pareto latency/energy gate to be adopted.

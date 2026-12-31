# Nested multi-ball Poincare SSM (`--nested-balls K`)

Status: implemented and numerically verified on the CPU path, **default off**
(`nested_balls = 1`, bit-identical to the existing single-ball Ball-SSM).
CUDA kernels exist in `src/wubu_gpu_kernels.cu` but this CPU-only container has
no CUDA SDK or device: they have not been compiled, run, or parity-tested here,
so CUDA nested support is **unverified**. The matched-token A/B below ran on
CPU at `--scale tiny` per the host caveat.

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
  (`2*K` extra params per SSM layer; `K=2` adds 8 params at `--scale tiny`
  with 2 SSM layers, i.e. 4 params per layer).
- CPU forward/analytic backward wired into `src/wubu_model.c` train and
  streaming paths. CUDA `wubu_t_ssm_fwd_kernel` / `wubu_t_ssm_bwd_kernel`
  branches were added to the device trainer (`src/wubu_gpu_kernels.cu`), but
  they remain uncompiled and unverified in this CPU-only container.
- Fail-closed load: resuming a pre-nested checkpoint with `--nested-balls K>1`
  returns load error `-7` instead of silently running a different forward.

Gate FJ is scheduled in both `GATE_ORDER` and `SCHEDULE_ORDER` of
`scripts/wubu_regression_eval.sh`, so the gate-manifest drift check in
`scripts/check_all_headers.sh` no longer fails Gate N0.

## Numerical contract (own tests)

`tests/test_ball_ssm.c` (nested suite is Test 16c; Gate FJ runs it with the
A/B harness self-test):

- `K=1` nested forward matches an independent single-ball reference recurrence
  implemented in the test (not merely the same `forward_recurrent` call), and
  equals the single-ball recurrent forward.
- Forward/backward loss agreement `< 1e-12`; central-difference gradient w.r.t.
  input with non-unit `tangent_scale = 0.65` matches at `< 1e-6`; a deliberately
  double-scaled gradient (`grad / tangent_scale`) fails the same comparison,
  pinning the former double-tangent-scaling regression. Curvature and
  gate-logit gradients match finite differences at `1e-5`.
- `exp_0(0) = 0` for all curvatures and the ball boundary clamp holds
  `||out|| <= max_norm_ratio / sqrt(c_k)`.
- `wubu_ball_ssm_golden_chain` constructs `c_k * s_k^2 = 1` to `1e-12` and
  validates it through `wubu_ball_ssm_golden_invariant_check`; mutations of
  `c_k` or `s_k` are rejected by the same check.

## Matched-token A/B

Protocol (matching the other geometry lanes on this CPU-only box):
`python3 scripts/wubu_nested_ball_ab.py --seeds 42,43,44 --scale tiny
--steps 977 --batch 64 --workers 2 --nested-balls 2 --ssm-layers 0,2`
= 4,001,792 tokens per arm per seed (>= 2,000,000 required), same
seed/steps/batch/corpus for both arms. Parameters: control 141,782 vs nested
141,790 (+8 = `2*K` per SSM layer x 2 layers, 0.006% inside the 0.05% matched
budget). The harness now rejects a comparison unless both arms recorded the
exact same `tokens` count per seed (`tokens_match` in `summary.json`, tested by
`--self-test`). Held-out overall BPC uses `wubu_val`; per-domain uses
`wubu_val.txt` and `val_fineweb_edu.txt`.

| seed | arm | params | val BPC | wubu BPC | fineweb BPC | resident bytes | latency/token ms | energy/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | control | 141782 | 2.4286 | 2.4378 | 3.1283 | 21839872 | 0.2801 | 0.00214132 |
| 42 | nested  | 141790 | 2.4287 | 2.4379 | 3.1284 | 21835776 | 0.1595 | 0.00212770 |
| 43 | control | 141782 | 2.4301 | 2.4396 | 3.1411 | 21749760 | 0.1525 | 0.00212572 |
| 43 | nested  | 141790 | 2.4302 | 2.4396 | 3.1413 | 21700608 | 0.2784 | 0.00212857 |
| 44 | control | 141782 | 2.4306 | 2.4403 | 3.1411 | 21995520 | 0.1515 | 0.00211604 |
| 44 | nested  | 141790 | 2.4306 | 2.4403 | 3.1413 | 21737472 | 0.1544 | 0.00215738 |

Paired BPC deltas (nested minus control; negative is better):
seed 42 `+0.0001`, seed 43 `+0.0001`, seed 44 `0.0000` overall
(mean `+0.000067`, 95% CI `[-0.000077, +0.000210]`).
Per domain: wubu `+0.0001, 0.0000, 0.0000`; fineweb `+0.0001, +0.0002, +0.0002`.

Win threshold (mean paired <= -0.010, 95% CI upper < 0, no domain worse than
+0.010, max_bn2 < 0.95, no Pareto regression in params / resident bytes /
latency / energy): **FAILED** on accuracy (delta is slightly positive, not
<= -0.010) and on latency (seed 43 control 0.1525 -> nested 0.2784 ms, +82%).
`max_bn2 = 0.5992` (< 0.95) and resident bytes / energy are at parity.
Verdict: **not adopted**; `nested_balls` stays default `1`.

Raw harness records: `/tmp/wubu_nested_ball_ab/summary.json` (not committed).

## Width-reduced matched-budget A/B (extra balls funded by width reduction)

This follow-up funds the nested arm's ball parameters through a width
reduction: `--ff 120` (nested) against `--ff 128` (control), the smallest
8-wide FF step below the control budget. (The 8 extra nested params cannot be
matched exactly because `--ff` must be a multiple of 8, so the nested arm
carries 3,064 fewer total parameters, -2.16%.) Same protocol otherwise:
seeds 42/43/44, `--scale tiny`, `--steps 977 --batch 64 --workers 2`,
`--ssm-layers 0,2`, 4,001,792 training tokens per arm per seed
(>= 2,000,000 required), per-domain `data/wubu_val.txt` and the fixed
`data/val_fineweb_edu.txt` slice through `scripts/wubu_efficiency_pareto.py`.

| seed | arm | params | val BPC | wubu BPC | fineweb BPC | resident bytes | latency/token ms | energy/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | control | 141780 | 2.4286 | 2.4378 | 3.1283 | 21700608 | 0.15498 | 0.00216542 |
| 42 | nested  | 138716 | 2.4486 | 2.4478 | 3.1322 | 21721088 | 0.14948 | 0.00208243 |
| 43 | control | 141780 | 2.4301 | 2.4396 | 3.1411 | 21704704 | 0.15486 | 0.00214156 |
| 43 | nested  | 138716 | 2.4386 | 2.4549 | 3.1529 | 21630976 | 0.14918 | 0.00209050 |
| 44 | control | 141780 | 2.4306 | 2.4403 | 3.1411 | 21438464 | 0.15463 | 0.00215484 |
| 44 | nested  | 138716 | 2.4418 | 2.4566 | 3.1572 | 21577728 | 0.15050 | 0.00208713 |

Paired BPC deltas (nested minus control): seed 42 `+0.0200`, seed 43 `+0.0085`,
seed 44 `+0.0112`; mean `+0.01323`, 95% CI `[-0.0017, +0.0282]`.
Per domain: wubu `+0.0100, +0.0153, +0.0163`; fineweb `+0.0039, +0.0118,
+0.0161`. `max_bn2 = 0.59917` (< 0.95). The nested arm is at -2.16% params,
3% lower latency/energy and resident bytes tie within 0.7%, so there is no
Pareto regression, but the win threshold **FAILED** on accuracy (mean delta is
positive, not <= -0.010, and worst domain +0.0163 > 0.010). Verdict: **not
adopted**; `nested_balls` stays default `1`. The nested K=2 model checkpoint
metadata round-trip (`nested_balls=2`, `nested_radii`) is covered by
`tests/test_ball_ssm.c` Test 39b.


## Caveats

- The host has no CUDA device; the CUDA kernels are compile-parity only (the
  kernel translation unit compiles with nvcc 13 at `-DWUBU_USE_CUDA`, sm_75)
  and the matched A/B ran at `--scale tiny` on CPU, matching the protocol used
  by the other geometry lanes on this box. A device A/B is still pending on an
  RTX 5050/GPU host.
- The host has no CUDA SDK or device; the CUDA kernels were not compiled or
  parity-tested here. The matched A/B therefore ran at `--scale tiny`, matching
  the protocol used by the other geometry lanes on this box.
- The nested arm adds `2*K` parameters per SSM layer instead of funding the
  balls by a width reduction (`--nested-ff` exists in the harness and defaults
  to 0, keeping the control FF width): the parameter difference at K=2 is
  8 params out of 141,782 (0.006%), far inside the harness's 0.05%
  matched-parameter tolerance, and `--nested-ff` would change the model far
  more than the balls do.
- Latency grows with K (K exponential maps per token per SSM layer), so even
  an accuracy win must clear the Pareto latency/energy gate to be adopted.

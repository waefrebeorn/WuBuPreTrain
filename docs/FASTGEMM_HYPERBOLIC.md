# Fast-GEMM and Flash-Hyperbolic Attention (Gate AB)

This document covers the hardware-aware fused BitBall GEMM and the
block-tiled Flash-Hyperbolic attention added in Phase 6 Lane 2.

## Files

- `include/wubu_fastgemm.h` -- public API (no versioned symbols).
- `src/wubu_fastgemm.c` -- implementation.
- `tests/test_fastgemm.c` -- deterministic unit + performance suite.
- `scripts/wubu_fastgemm_gate.py` -- Gate AB threshold enforcer.

## Fused BitBall GEMM

`wubu_fastgemm_bitball()` computes `C[M x N] = A[M x K] * W^T` where `W` is a
`WuBuBitBallMatrix` with `rows = N`, `cols = K`.

The kernel consumes the packed ternary representation directly:

1. Trits are decoded from the two-bit or base-3 packed layout to `int8`
   values in `{-1, 0, +1}`. No float32 weight expansion is performed.
2. Activations are quantized to `int4` (`act_bits = 4`, symmetric `[-7, 7]`)
   or `int8` (`act_bits = 8`, symmetric `[-127, 127]`) per BitBall group.
3. Each group dot product is an **exact int32 accumulation** of trit * int
   activation values. The per-group weight scale and activation scale are
   folded once after the integer reduction (the integer-exact microscaling
   rule):

   ```
   C[m][n] = sum_g ( sum_{k in g} trit[n][k] * qact[m][k] )
                   * wscale[n][g] * ascale[m][g]
   ```

Because the integer reduction is exact and the scale fold order is shared by
every ISA path, scalar, AVX2 and AVX-512 produce bit-identical float outputs
(observed parity error `0`).

### Configuration

Everything tunable is in `WuBuFastGemmCfg` (no baked-in constants):

| field | meaning |
|---|---|
| `block_k`, `block_n` | tile depths for the K reduction and N panels |
| `act_bits` | activation quantizer width (4 or 8) |
| `clamp_min`, `clamp_max` | activation clamp bounds |
| `scale_min`, `scale_max`, `scale_step` | weight-scale clamp / grid snapping |
| `act_scale_min`, `act_scale_max`, `act_scale_step` | activation-scale clamp / snapping |

`wubu_fastgemm_default_cfg()` only supplies neutral defaults; callers override
any field from config or CLI.

### Runtime ISA dispatch

`wubu_fastgemm_detect_isa()` probes the CPU (via `wubu_kernel_detect_caps()`)
and picks the best compiled + executable path:

- `WUBU_FASTGEMM_ISA_SCALAR` -- portable C11 (genuine scalar baseline).
- `WUBU_FASTGEMM_ISA_AVX2` -- guarded by `__AVX2__ && __FMA__`.
- `WUBU_FASTGEMM_ISA_AVX512` -- guarded by `__AVX512F__`.
- `WUBU_FASTGEMM_ISA_AVX512_VNNI` -- guarded by `__AVX512F__ && __AVX512VNNI__`.

`wubu_fastgemm_force_isa()` **fails closed**: if the requested ISA is not
compiled in, not executable on this CPU, or masked away by the test hook, it
returns `-1` and leaves the active path unchanged. The active ISA is reported
in the Gate AB JSON (`isa_active`, `isa_best`, `isa_paths`).

### Weight-traffic counter probe

`wubu_fastgemm_traffic_reset()` / `wubu_fastgemm_traffic_bytes()` measure the
packed weight bytes plus scale bytes actually read by the most recent fused
GEMM call. On the gate reference shape the ratio versus fp32 weight bytes is
`0.09375` (packed two-bit + per-group scales), well under the `0.25` bound.

## Block-tiled Flash-Hyperbolic attention

`wubu_fast_hyper_attn()` implements:

```
qt_i = log_0^c(Q_i)          (wubu_klog_map_zero_f32)
kt_j = log_0^c(K_j)
s_ij = -temperature * d_c(qt_i, kt_j)^2    (Mobius add + atanh primitive)
p_ij = softmax_j(s_ij)       (online max rescaling across key blocks)
o_i  = exp_0^c( sum_j p_ij * V_j )         (wubu_kexp_map_zero_f32)
```

`curvature`, `q_block`, `k_block`, `temperature` and `eps` are all passed in
`WuBuFastHyperAttnCfg`. The dense reference
(`wubu_fast_hyper_attn_ref` / `wubu_fast_hyper_scores_ref`) implements the same
definition and is used for parity checks. The online max-rescaled block
softmax matches the dense reference score-for-score and keeps the output inside
the interior of the Poincare ball (`max_bn2 < 1`).

## Gate AB

`make eval-fastgemm` runs `scripts/wubu_fastgemm_gate.py` against the compiled
test binary. The regression runner exposes the same thresholds as
`gate_ab_*` config keys and schedules Gate `AB` in
`scripts/wubu_regression_eval.sh`.

Strict failing thresholds (all overridable):

| metric | default |
|---|---|
| ISA parity max abs error | `<= 1e-6` |
| fast-path throughput | `>= 4.0` GFLOPS single-core |
| speedup vs scalar baseline | `>= 1.5x` |
| BitBall weight byte ratio vs fp32 | `<= 0.25` |
| Flash-Hyperbolic score max error | `<= 1e-5` |
| attention max interior-ball `bn2` | `<= 0.999` |
| attention non-finite entries | `== 0` |
| shape configurations passing | `>= 6` (tails included) |

Any missing or non-finite metric in the gate JSON fails the gate.

## Red-team caveats

The independent Phase 6 audit ([`research/REDTEAM_PHASE6.md`](../research/REDTEAM_PHASE6.md)) confirmed that Gate AB is still a kernel-only gate:

- `wubu_fastgemm.c` and the Flash-Hyperbolic attention APIs are not wired into the `wubu_fast` runtime;
- the reported `6.02×` scalar speedup is measured against the `no-tree-vectorize` scalar baseline; removing only that suppression yields a fair `1.34×` speedup, below the gate's `1.5×` threshold;
- the fast and reference attention score paths call the same score helper, so the score-parity check cannot catch a regression in that helper;
- the traffic counter covers packed weights and scales only; including the decoded `int8` scratch buffer raises the lower-bound ratio to `0.59375×` fp32 on the gate shape;
- the ISA check does not require AVX-512 VNNI, so a host with AVX-512 but without VNNI can pass without exercising the claimed VNNI path.

# Causal windowed-graph multi-hop attention

Status: implemented and ON by default (`--ball-hops 2`, edge window 1, hop
temperature `tau=0.5`, squared-distance weight 1.0). The design is
parameter-free, so baseline and hop arms are parameter-matched.

## Semantics

Edges connect context positions within `edge_window` (default 1, the causal
path graph). The graph distance from query position `t` to source `j` is
`ceil((t-j)/edge_window)`. For `j` within `ball_hops` graph steps, the hop logit
is

```
s(t,j) = -hop(t,j) / tau - geo_scale * ||x_t - x_j||^2
p(j|t) = softmax_j s(t,j)
y_t = sum_j p(j|t) x_j
```

A small `tau` makes `exp(-hop/tau)` vanish for non-self positions, so the 1-hop
block is self-dominant. `ball_limit = 1 - c_min_base` radially contracts any
message that leaves the configured ball using the aggregated message `y_t`
(not the input row). The contraction Jacobian is `s * (I - u u^T)` on clamped
rows and the identity on unclamped rows; the backward pass differentiates that
Jacobian and still backpropagates through the softmax weights and `geo_scale`
term. The CUDA hop backward uses the same `wubu_kmath_ball_contract_scale` /
`wubu_kmath_ball_contract_bwd` helpers as the host parity gate, and ball
attention applies its `w_o` weight gradient through the post-hop message.

## Wiring

- C11 module: `include/wubu_multihop.h`, `src/wubu_multihop.c` (forward, cached
  backward, self/neighbor mass telemetry, ball contraction).
- Live model path: `src/wubu_model.c` applies the block once at the shared
  embedding/backbone boundary for every sequence (forward and analytic backward),
  so it is active even when the all-on SSM mask occupies every layer. The
  token-by-token path keeps a bounded ring of the last
  `ball_hops * ball_hop_window + 1` embeddings (`WuBuState.hop_ring`) so
  streaming logits match the sequence path. The
  attention block also supports the same block directly (`WuBuBallAttnCfg`
  hop fields); the live model keeps the ball-attention inner hook at identity to
  avoid applying the design twice.
- Config/CLI/checkpoint: `ball_hops`, `ball_hop_window`, `ball_hop_tau`,
  `ball_hop_geo`; `--ball-hops`, `--ball-hop-window`, `--ball-hop-tau`,
  `--ball-hop-geo`; serialized in the `.wubu` KV block and the current config
  fingerprint (legacy fingerprints remain loadable).
- CUDA: `wubu_t_multihop_fwd_kernel` / `wubu_t_multihop_bwd_kernel` in
  `src/wubu_gpu_kernels.cu`, wired at the embedding boundary of the live CUDA
  trainer. The GPU path uses the same self-dominance, graph distance and
  on-ball contraction rules.

## Deterministic regression

`tests/test_ball_multihop.c` requires:

1. a source two graph hops away changes the 2-hop output while leaving the
   1-hop output bit-identical;
2. at `tau=0.01`, average self mass exceeds 0.999 and neighbor mass is below
   `1e-6`;
3. extreme inputs remain finite and every output row is inside the configured
   ball radius;
4. analytic backward matches central finite differences, including clamped
   rows where the contraction Jacobian is active;
5. the live ball-attention wrapper produces finite outputs and nonzero
   parameter gradients, and full finite-difference gradient checks pass with
   `hop_hops > 0` and `hop_ball_limit > 0` (windowed and masked);
6. host parity checks verify the clamped contraction backward against finite
   differences and that unclamped rows preserve the radial component.

Run: `make -j2 test_ball_multihop test_ball_attn test_wubu_gpu_kernel_parity`
-> `test_ball_multihop` 58 passed, `test_ball_attn` 79 passed,
`test_wubu_gpu_kernel_parity` ALL PASS. Gate `FJ` is registered in
`scripts/wubu_regression_eval.sh` and the header manifest.

## Held-out A/B

Not measured in this worktree: no CUDA device and no `data/wubu_val.txt` or
FineWeb slice are present. The matched-token 3-seed command is queued under
`## needs-gpu` in [`docs/NOW.md`](NOW.md). Win criteria remain unchanged:
mean paired per-domain BPC delta <= -0.010 with 95% CI upper < 0, no domain
worse than +0.010, latency/token <= +10% at matched params, and the 2-hop
propagation test passing. The design stays enabled by default regardless of
the A/B outcome (owner all-designs-on order).

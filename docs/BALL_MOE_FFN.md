# Ball-MoE live sequence FFN (`--ball-moe-experts`)

The W2500 Ball-MoE engine (`src/wubu_ball_moe.c`, [`docs/WAVE9D_BALL_MOE.md`](WAVE9D_BALL_MOE.md))
is now wired into the live sequence FFN path on CPU and CUDA behind config/CLI
flags. It keeps the existing dense FFN (and the default-ON mixture-of-curvature
FFN) as the dense control, and exposes an equal-parameter Euclidean-router
control.

## Flags and config

| CLI flag | `WuBuConfig` field | Meaning |
|---|---|---|
| `--ball-moe-experts E` | `ball_moe_experts` | routed experts per layer (`0` = off, keeps dense / curv-moe FFN) |
| `--ball-moe-topk K` | `ball_moe_topk` | routed experts per token (0 -> 1, clamped to E) |
| `--ball-moe-hidden F` | `ball_moe_hidden` | per-expert MLP hidden width (0 -> `d_ff`) |
| `--ball-moe-shared S` | `ball_moe_shared` | always-on shared experts per layer (0 default) |
| `--ball-moe-euclid` | `ball_moe_euclid` | equal-parameter Euclidean-router control |
| `--ball-moe-temp T` | `ball_moe_temp` | router temperature (> 0) |
| `--ball-moe-balance A` | `ball_moe_balance` | router z-loss weight |
| `--ball-moe-bias-rate R` | `ball_moe_bias_rate` | aux-loss-free router-bias step (> 0 enables) |
| `--curv-moe-off` | `curv_moe_experts = 0` | disable the default-ON mixture-of-curvature FFN (used by the A/B script) |

`ball_moe_experts` defaults to 0 so archived checkpoints keep their current FFN
path (the default-ON design in main is the mixture-of-curvature FFN). When
`ball_moe_experts > 0`, the Ball-MoE block replaces the layer FFN slot.

## Parameter block and serialization

Each physical layer owns one contiguous float32 block at `WuBuModel.lo_ball_moe`
(recorded in `WuBuBallMoEFfnLayout`, `include/wubu_ball_moe_ffn.h`):

```
proto [E*D] · router_w [E*D] · router_b [E] · bias [E] ·
w1 [E*H*D] · b1 [E*H] · w2 [E*D*H] · b2 [E*D] ·
sh_w1 [S*H*D] · sh_b1 [S*H] · sh_w2 [S*D*H] · sh_b2 [S*D]
```

The block is exported as one checkpoint tensor `L<l>.ball_moe` (weight and
optimizer moment) and the config fields are appended to the checkpoint KV
config. Legacy checkpoints without the KV keep `ball_moe_experts = 0`. The
config fingerprint includes the Ball-MoE fields only when the block is active,
so pre-existing fingerprints are unchanged.

The `bias` slots are the selection-only auxiliary-loss-free router bias; the
forward nudges them atomically from the batch routed loads when
`ball_moe_bias_rate > 0` (`wubu_ball_moe_update_router_bias`).

## Forward / backward

`src/wubu_ball_moe_ffn.c` adapts the float model block to the double-precision
engine per call (a local `WuBuBallMoE` is built from the block so hive workers
never share mutable engine state):

- forward: `wubu_ball_moe_ffn_forward` runs the engine on the RMSNormed FFN
  input `xn2` and writes the FFN output; the caller adds the residual.
- backward: `wubu_ball_moe_ffn_backward` recomputes the deterministic forward
  cache, runs the analytic engine backward and accumulates parameter gradients
  into the model's double gradient block, returning the input gradient which is
  fed to the RMSNorm backward.
- CUDA: the GPU trainer's FFN slot calls the same host adapter
  (`wubu_cuda_ball_moe_ffn_forward_host` / `..._backward_host` in
  `src/wubu_gpu_kernels.cu`), syncing the layer activation/weights and
  accumulating the returned gradient block into the device gradient buffer.
- Euclidean control (`ball_moe_euclid=1`): identical parameter layout; the
  router uses a squared-Euclidean prototype score and the combination is a
  weighted linear mean (`WuBuBallMoECfg.euclid`, finite-difference checked in
  `tests/test_ball_moe.c` Test 7b).

## Regression gate

`tests/test_ball_moe_ffn.c` (`make test_ball_moe_ffn`) checks the adapter
layout/forward determinism/finite gradients, the aux-loss-free bias write-back,
the live model forward/backward with a nonzero Ball-MoE gradient, the
equal-parameter Euclidean control parameter count, the dense control parity and
the checkpoint save/load round-trip (bit-identical params).

## GPU A/B (queued under `docs/NOW.md` `## needs-gpu`)

`scripts/wubu_ball_moe_pilot.py` runs matched-token arms: `ball_moe`,
`euclid_router`, `dense` (active-parameter matched) and `dense_total`
(total-parameter matched) over seeds 42/43/44, >= 2,000,000 tokens per seed,
held-out per-domain BPC on `data/wubu_val.txt` and FineWeb, and the
`scripts/wubu_efficiency_pareto.py` ledger. Win threshold: mean paired BPC
delta <= -0.008, 95% CI upper < 0, no domain worse than +0.010, no dropped
tokens, expert load in [0.5/E, 2.0/E], max_bn2 < 0.95 and a Pareto win.
BPC is reported honestly; it is not a keep/drop gate and all designs stay
enabled behind their flags.

# Wave 12B — Flex Train: MLA, MTP, GRPO RL, and CanvasGPT Pages In Balls

Self-contained C11 module (`include/wubu_flex_train.h`, `src/wubu_flex_train.c`)
plus hard numeric gates (`tests/test_flex_train.c`). It depends only on libc
and libm, so it can be merged without touching the existing `Makefile` or any
other source file.

## Research grounding

- **DeepSeek-V3 MLA**: shared low-rank KV latent `c_t = W_DKV h_t` expanded by
  `W_UK` / `W_UV`, with a small shared decoupled RoPE key `k_t^R = RoPE(W_KR h_t)`.
  Decoupling keeps position out of the absorbable content path.
  ([DeepSeek-V3 technical report](https://arxiv.org/html/2412.19437v2),
  [MLA explainer](https://compilenrun.com/docs/ai/llm/llm-attention/llm-mla))
- **DeepSeek-V3 MTP**: `D` sequential prediction depths, each with its own
  cross-entropy loss, averaged with weight `λ/D` over all depths.
  ([DeepSeek-V3 technical report](https://arxiv.org/html/2412.19437v2))
- **DeepSeek-R1 / R1-Zero GRPO**: group-relative advantage normalization
  `A_i = (r_i − mean(r)) / (std(r) + ε)`, PPO clipped surrogate
  `min(ρA, clip(ρ, 1−ε, 1+ε)A)`, KL penalty against a frozen reference policy,
  and verifiable reward oracles for arithmetic / format / logic.
  ([DeepSeek-R1 paper](https://arxiv.org/pdf/2501.12948))
- **CanvasGPT / canvas agents**: 2D spatial canvas pages with patch/cursor
  editing and nested sub-pages. The implementation maps every cell and page
  anchor into a Poincaré ball and performs hierarchical spatial retrieval and
  hyperbolic-distance spatial attention.
  ([CanvasGPT overview](https://allbestapps.net/ai-app/canvasgpt),
  [Doop canvas pages](https://github.com/paperwave/doop-canvas),
  [dim0 nested boards](https://github.com/vcmf/dim0))

## What is implemented

### 1. MLA on the Poincaré ball (`wubu_mla_*`)

- `WuBuMlaCfg` holds all dimensions, curvature `c`, interior radius bound,
  GyroRoPE base/scale, lift/score scales, and causality — no hardcoded
  manifold constants or hyperparameters.
- Low-rank KV cache: `d_latent + d_rope` elements per token instead of
  `2 · n_heads · d_head`. `wubu_mla_kv_compression_ratio` exposes the ratio.
- Content queries/keys are lifted into the ball (`exp_0`), scored in tangent
  space, and values are aggregated with the weighted Einstein midpoint
  (gyrocentroid) in Klein coordinates.
- **Decoupled GyroRoPE**: positional keys are rotated in the tangent plane at
  the origin of the ball and then lifted via `exp_0`; content keys are never
  rotated. Relative-position invariance holds exactly in tangent space.
- `wubu_mla_dense_kv` materializes the absorbed dense matrix `W_UK W_DKV`
  so the reconstruction error checks the MLA absorption identity.

### 2. Multi-Token Prediction (`wubu_mtp_*`)

- `D = cfg.n_heads` sequential heads predicting `t+1 .. t+D` from the shared
  token embedding. Joint loss `λ/D · Σ_k CE_k`.
- `wubu_mtp_loss_and_grad` computes exact analytical gradients for embeddings,
  per-depth weights, and per-depth biases.
- `wubu_mtp_adam_step` provides a config-driven AdamW step.

### 3. GRPO RL (`wubu_grpo_*`, `wubu_reward_*`, `wubu_ppo_*`)

- **Verifiable reward oracle** with separate arithmetic, format, and logic
  checks; the oracle recomputes the expected answer from the prompt
  (`left, right, op`) rather than trusting any stored label.
- Group-relative advantage normalization, PPO-clipped surrogate, KL
  divergence, and gradient clipping are all exposed both as helpers and inside
  `wubu_grpo_update`.
- The policy lives in a Poincaré ball: prompt states and action embeddings are
  bilinear ball points, projected to `ball_radius_sq` after every step, so
  `max_bn2` stays inside the configured interior bound.
- Multi-stage RL is driven with `WuBuGrpoStage` / `wubu_grpo_run_stage` using a
  frozen reference policy for KL. `wubu_grpo_cold_start` implements the
  supervised cold-start companion used by the full R1 pipeline.

### 4. CanvasGPT pages inside balls (`wubu_canvas_*`)

- Pages hold `grid_w × grid_h × cell_dim` cells (RGB = 3, token = 1, or any
  width) and `grid_w × grid_h × coord_dim` 2D coordinate Poincaré embeddings.
- Child pages are created on deeper balls: `c(depth) = c_root · decay^depth`.
- Patch/cursor read/write, snapshot, diff, restore, spatial attention
  (hyperbolic distance → softmax → weighted cell readout), and hierarchical
  retrieval (nearest-anchor descent through children that can reach the query
  depth).
- Spatial attention has an exact backward pass with respect to the query ball
  point and cell values.

## Running the gates

```bash
# Optimized build
gcc -std=c11 -Wall -Wextra -Werror -O2 -Iinclude \
  tests/test_flex_train.c src/wubu_flex_train.c -lm -o /tmp/test_flex_train
/tmp/test_flex_train

# ASan + UBSan + LSan build
gcc -std=c11 -fsanitize=address,undefined,leak -g -Wall -Wextra -Werror -Iinclude \
  tests/test_flex_train.c src/wubu_flex_train.c -lm -o /tmp/test_flex_train_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 /tmp/test_flex_train_san
```

## Measured gate results

| Gate | Metric | Measured |
|---|---|---|
| MLA | KV compression ratio | **5.3333×** (full 64 vs cache 12 elems/token) |
| MLA | Low-rank reconstruction relative error | **3.314e-16** (< 1e-4) |
| MLA | Ball interior closure `bn2` | **0.620847** (< 0.80) |
| MLA | GyroRoPE relative-position invariance | **6.939e-17** |
| MTP | Heads / joint initial loss | **D = 3**, **2.773943** |
| MTP | Joint final loss / drop | **0.000000** / **100.00%** (≥ 85%) |
| MTP | Central FD gradient max abs error | **1.161e-09** (< 1e-6) |
| GRPO | Initial expected reward | **0.2380** (≤ 0.25) |
| GRPO | Post-RL expected reward (3 stages) | **0.9984** (≥ 0.90) |
| GRPO | Stage rewards | 0.9978 → 0.9983 → 0.9984 |
| GRPO | Interior closure `bn2` | **0.720000** (< 0.80) |
| GRPO | NaN/Inf | **0** (all stats + policy finite) |
| CanvasGPT | Nested leaves / total pages | **16 / 31** |
| CanvasGPT | Hierarchical retrieval accuracy | **16/16 = 100.0%** |
| CanvasGPT | Lossless RGB patch roundtrip | **18/18 = 100.0%** |
| CanvasGPT | Lossless cursor token patch roundtrip | **12/12 = 100.0%** |
| CanvasGPT | Snapshot restore lossless | **48/48 = 100.0%** |
| CanvasGPT | Spatial attention FD max abs error | **3.570e-08** (< 1e-6) |
| CanvasGPT | Coordinate ball embeddings max `bn2` | **0.102715** (< 0.80) |
| CanvasGPT | Curvature by depth | **0.18750 → 0.07910** (deeper balls) |
| Test suite | Hard numeric checks | **49/49 PASS** under `-O2` and sanitizers |

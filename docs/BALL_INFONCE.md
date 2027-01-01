# Poincare-ball InfoNCE / SupCon auxiliary objective

Status: WIRED (CPU + CUDA, all-on default). Source card: `docs/MATH_GAP_MAP.md`
(WuBuMath `test_wubu_manifold_clip.c` / `test_wubu_hsupcon.c` invariants).
No added parameters and no extra disk footprint: the objective reuses the
final RMSNorm hidden states (`xf`) through the existing origin exponential
map (`exp_0^c(x / sqrt(D))`).

## Loss

Anchors are sampled every `stride` tokens inside the context window
(`K = floor((T-1)/stride)`). Anchor `k` (token `k*stride`) is the positive of
anchor `k-1`; every other anchor of the same document is a negative. The
softmax logit is the negative geodesic distance scaled by the temperature,

    logit_ij = -d_c(b_i, b_j) / tau,   d_c from wubu_poincare_dist

    L = -mean_k log softmax_j(logit_kj)[j = pos(k)]

The backward uses the exact analytic `wubu_poincare_dist_bwd` per pair and the
origin exp-map VJP (`fast_exp_map_zero_bwd_sc`) back into `dx_byte` before the
final RMSNorm backward. Pair validity respects the document reset byte
(`doc_reset_mask`): a positive that crosses a document boundary is skipped and
negatives are restricted to the same document.

## Config / CLI

| flag | config field | default (all-on) | meaning |
|---|---|---|---|
| `--ball-infonce-weight` | `ball_infonce_weight` | `0.05` | loss weight (`0` = exact no-op) |
| `--ball-infonce-temp` | `ball_infonce_temp` | `0.2` | InfoNCE temperature tau |
| `--ball-infonce-stride` | `ball_infonce_stride` | `8` | anchor/positive stride in tokens |

The three fields are serialized in the checkpoint KV block and enter the config
fingerprint only when the weight is positive, so older checkpoints keep their
fingerprint.

## Wiring

- CPU path: `src/wubu_space.c` (`wubu_ball_infonce_loss_grad`,
  `wubu_ball_infonce_recall_at1`, `wubu_ball_infonce_anchor_doc_ids`) and
  `src/wubu_model.c` (`ball_infonce_objective`, called once per step from
  `seq_forward_backward_impl`; the weighted `dx_byte` gradient is cached in a
  temporary buffer until the LM-head backward so the objective forward is not
  run twice).
- CUDA path: `src/wubu_gpu_kernels.cu` (`wubu_t_ball_infonce_fwd_kernel`,
  `wubu_t_ball_infonce_bwd_kernel`, one block per window anchor, shared-memory
  K x K geodesic logits, analytic backward with atomic accumulation into
  `d_dxf`), launched from `wubu_cuda_trainer_forward/_backward`. The config
  guard computes the exact `(32 + 5*D + K)*sizeof(double)` footprint with
  `K = (ctx_len - 1) / stride` and fail-closes above the portable 48 KiB block
  limit. CPU/CUDA parity is verified for the single-document windows the CUDA
  trainer supports: `wubu_cuda_trainer_config_supported` rejects
  `doc_reset_byte != 0`, so multi-document windows never reach the CUDA
  kernel.

## Deterministic regression gate (Gate EH)

`tests/test_ball_infonce.c` (`make test_ball_infonce`, `./test_ball_infonce`):

- G1 geodesic identity: `d(x,x)=0`, symmetry, `d(x,y)>0`
- G2 clustered pairs have lower InfoNCE loss than scrambled pairs
  (`good=15.2248` vs `scrambled=21.6878` at c=0.5, tau=0.1)
- G3 recall@1 beats 1/B chance (`0.5714` vs `0.2143` scrambled, chance `0.1429`)
- G4 analytic gradient vs central finite differences (`max_abs=4.06e-09`)
- G5 document ids isolate pairs (cross-document loss is the mean of the two
  per-document losses and gradients match)
- G6 lifted ball points stay strictly inside the ball (`max_norm2=0.9283`)
- G7 all-on default `ball_infonce_weight/temp/stride` are enabled and
  `wubu_config_enable_all_designs` turns the design on
- G8 live `wubu_seq_forward_backward` wiring: aux loss raises total loss and
  changes parameter gradients through `dx_byte`
- G9 Euclidean mode disables the auxiliary objective
- G10 `doc_reset_mask` → anchor document-id translation (mid-window reset,
  reset on an anchor token, reset at token 0)
- G11 CPU loss matches the CUDA `B*(K-1)` normalization semantics
- G12 CUDA shared-memory guard rejects D=1024, stride=1, ctx=1024 (49,400 B)
  and accepts the tiny model footprint

## Matched-token GPU A/B

Not run in this worktree: there is no CUDA device or `nvcc` here. The exact
Hermes command (seeds 42/43/44, >=2,000,000 tokens/seed, held-out
`data/wubu_val.txt` + fixed FineWeb slice, per-domain BPC and
`scripts/wubu_efficiency_pareto.py`) is recorded under `## needs-gpu` in
`docs/NOW.md`. Pre-registered win threshold: mean paired per-domain BPC delta
<= -0.005 (95% CI upper < 0), recall@1 +5 absolute points (CI > 0), no domain
worse than +0.010, latency/token increase <= 5%. BPC is reported evidence, not
a keep/drop gate: the design stays enabled by default per the all-on order.

Smoke check (CPU, synthetic 100 KB byte data, 2L d=32 ctx=64, 4 steps):
training completes with finite loss and no NaN both at the default weight and
at `--ball-infonce-weight 0`.

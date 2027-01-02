# WuBuMath tests inventory: every test property and its live enforcement

Status: deep audit of one source area, not a measured quality claim. Audit date: 2026-12-31.
Companion to [`docs/MATH_GAP_MAP.md`](../MATH_GAP_MAP.md), which is category-level, and to
[`docs/math/CORE_INVENTORY.md`](CORE_INVENTORY.md), which covers WuBuCore/WuBuHIVE/WuBu.

This file reads **every one of the 191 files** in
`/workspace/wubu-sources/WuBuMath/src/tests` (19,417 lines) and records the invariant each test
pins, whether the live WuBuPreTrain trainer/inference path enforces the same invariant, and the
expected effect if it were wired. Test paths below are relative to
`/workspace/wubu-sources/WuBuMath/src/tests/`; live paths are relative to this tree's root.

Status values are the same as `MATH_GAP_MAP.md`:

- **WIRED** — reached by the normal trainer/inference path or by an explicit live CLI flag.
- **PARTIAL** — a live subset exists, or it is reached only in a side path/optimizer rather than
  the main hidden-state transition.
- **PRESENT-UNWIRED** — an implementation exists in WuBuPreTrain (or WuBuMath) but has no live caller.
- **MISSING** — no equivalent implementation or live operation exists in this tree.

"Expected effect" is an engineering expectation, not a measured BPC claim. Every candidate is a
ranked card in [`research/math_cards_tests.json`](../../research/math_cards_tests.json).

Citation convention: every live claim is written as `` `symbol` at `path:line` `` where the symbol
is the C identifier that appears on that line. Evidence cells without a `path:line` citation are
audit judgments and are marked **(unverified)**. `tests/test_math_tests_inventory.py` enforces both
rules, so a stale line number fails CI.

Coverage summary: all **191/191** test files are named below across **134** property rows —
**9 WIRED**, **40 PARTIAL**, **65 PRESENT-UNWIRED**, **20 MISSING** in the live WuBuPreTrain path
(rows that group several files share one status).

## 1. Poincaré / hyperbolic geometry and analysis

| Property / equation | Source test | Live WuBuPreTrain evidence | Status | Expected effect |
|---|---|---|---|---|
| `exp_0` / `log_0` round trip, near-origin limit, scaled Euclidean limit | `test_wubu_hyperbolic.c:39-131,216`; `test_hyperbolic_analytics.c:54` | `wubu_exp_map_zero` at `src/wubu_space.c:372`; `wubu_log_map_zero` at `src/wubu_space.c:403`; `fast_exp_map_zero_sc` at `src/wubu_model.c:1890`; `fast_exp_map_zero_sc` at `src/wubu_model.c:3625`; `wubu_log_map_zero` at `src/wubu_model.c:4235` | **WIRED** | None; primitive already live. |
| Möbius add identity, Euclidean limit, closure inside ball, closed form `(1+2c<u,v>+c\|v\|²)u+(1-c\|u\|²)v / (1+2c<u,v>+c²\|u\|²\|v\|²)` | `test_wubu_hyperbolic.c:145,156`; `test_hyperbolic_analytics.c:75`; `test_wubu_quaternion_ops.c:165` | `wubu_mobius_add` at `src/wubu_space.c:186`; `wubu_mobius_add` at `src/wubu_space.c:3157`; `fast_mobius_add` at `src/wubu_model.c:1902`; `fast_mobius_add_bwd` at `src/wubu_model.c:1938` | **WIRED** | None; fused Möbius add has forward + backward. |
| Poincaré distance analytic, self-distance 0, Euclidean limit, isometry check | `test_wubu_hyperbolic.c:197,205`; `test_hyperbolic_analytics.c:110` | `wubu_poincare_dist` at `src/wubu_space.c:629`; `wubu_poincare_dist_bwd` at `src/wubu_space.c:649`; `distill_infonce_grad` at `src/wubu_model.c:9528`; live call `distill_infonce_grad` at `src/wubu_model.c:9711` (opt-in `distill_infonce` at `src/wubu_main.c:6113`) | **PARTIAL** | G1/G6: used only by the opt-in `--distill-infonce` contrastive path, not the default loss. |
| Conformal factor `λ_c(x)=2/(1-c\|x\|²)` at origin / half radius | `test_wubu_parallel_transport.c:64,74`; `test_wubu_manifold_ad.c` | `wubu_conformal_factor` at `src/wubu_space.c:167`; `wubu_conformal_factor` at `src/wubu_space.c:447`; `wubu_exp_map_x` at `src/wubu_model.c:6604` | **WIRED** | None; used in gradient preconditioning. |
| `poincare_clip` inside / outside / Euclidean mode | `test_wubu_hyperbolic.c:39-59` | `wubu_gyro_norm_clip` at `src/wubu_space.c:303`; gated call `wubu_gyro_norm_clip` at `src/wubu_model.c:6810`; `gyro_clip_on` at `src/wubu_model.c:6015`; default clamp `wubu_ball_norm_limit` at `src/wubu_model.c:2089` | **PARTIAL** | G1: default path uses the ball-norm limit; the explicit gyro clip is opt-in (`--gyro-norm-clip`). |
| `egrad2rgrad` at origin / Euclidean limit (`λ²` scaling) | `test_wubu_hyperbolic.c:171,182`; `test_wubu_manifold_ad.c` | `wubu_riem_riemannian_grad` at `src/wubu_riemann_opt.c:1096`; opt-in `riem_adam` at `src/wubu_model.c:10443`; flag `riem_adam` at `src/wubu_main.c:6880` | **PARTIAL** | G1: Riemannian preconditioning is only active behind `--riem-embed-adam` / `--riem-adam`, not the default Adam path. |
| Parallel transport norm-preserving, round trip `PT(x→y)`, `PT(x→0)`, PT via origin | `test_wubu_parallel_transport.c:36-115`; `test_hyperbolic_analytics.c:157` | `wubu_parallel_transport` at `src/wubu_space.c:488`; `wubu_parallel_transport_bwd` at `src/wubu_space.c:1031`; `wubu_transport_row_f32_fwd` at `src/wubu_model.c:2188`; gated call `wubu_transport_row_f32_fwd` at `src/wubu_model.c:7217` | **PARTIAL** | Live for opt-in layer transport only; no runtime norm-preservation gate, and no shell-to-shell use by default. |
| Geodesic path endpoints exact, all intermediate on-ball, path length > chord, constant speed | `tests/test_geodesic_path.c` | `wubu_nest_geodesic_point` at `src/wubu_nest_merge.c`; blend path `wubu_nest_midpoint_blend` in the same-shape hive checkpoint merge (`wubu_aether_outer --blend-mode einstein|geodesic`, wired in `scripts/wubu_hive_node.py`) | **COVERED** | G2/G6: constant-speed geodesic + alpha-weighted Einstein/Einstein-geodesic checkpoint midpoint, Gate `make test_geodesic_path` (72 checks), matched GPU A/B queued under `docs/NOW.md` `## needs-gpu` ([docs/GEODESIC_CHECKPOINT_MIDPOINT.md](../GEODESIC_CHECKPOINT_MIDPOINT.md)). |
| Manifold clip suite: geodesic identity/symmetry/triangle, InfoNCE decreases + recall@1 beats chance, learnable curvature band, entailment cone monotone | `test_wubu_manifold_clip.c:23-69,113` | `distill_infonce_grad` at `src/wubu_model.c:9528`; live call `distill_infonce_grad` at `src/wubu_model.c:9711` (opt-in `distill_infonce` at `src/wubu_main.c:6113`); no runtime metric audit | **PARTIAL** | G5/G1: deterministic metric audit + ball-contrastive auxiliary loss; no live metric or cone gate yet. |
| Christoffel-symbol RK4 acceleration vs analytic curvature constant `K=-1/+1/0`, scalar `R=K n(n-1)` | `test_wubu_poincare_geom.c` | none (unverified) | **MISSING** | G5: validates curvature scheduling/transport claims; no accuracy change until a bug is caught. |
| Riemannian AD vs finite-difference gradient (`grad^r = df/λ²`) | `test_wubu_manifold_ad.c` | helper `wubu_riem_fd_gradient_check` at `src/wubu_riemann_opt.c:3025`, no caller outside the module | **PRESENT-UNWIRED** | G5/G1: catches backward bugs in `exp_map`, `mobius`, and `poincare_dist` before training silently drifts. |
| Unbounded Euclidean parameterisation `z -> ball`, huge `\|z\|=1000` stays valid, SGD reduces distance | `tests/test_wubu_euclidparam.c` | `tests/test_wubu_euclidparam.c` (`make test_wubu_euclidparam`, 96 checks pass) | **COVERED** | G1/G3: removes brittle norm clipping for ball-resident readout/embedding parameters; wired behind `--euclidparam-embed/--euclidparam-readout` ([docs/EUCLIDPARAM.md](../EUCLIDPARAM.md)). |
| Product metric `d_prod >= d_factor`, zero sphere → hyperbolic, project factors | `test_wubu_prodman.c:29-58`; `test_wubu_hmix.c:33-58` | `product_head_split` at `src/wubu_model.c:6730`; `product_head_split` at `src/wubu_model.c:8419`; sphere stack is a side module (`wubu_sphere_stack_init` at `src/wubu_sphere_layers.c:94`) | **PARTIAL** | G1: a learned per-token mixture of Euclidean/hyperbolic/spherical geometry is only partially live. |
| Conformal tangent clip: small gradient untouched, huge clipped exactly to `max`, boundary invariance | `test_wubu_hclip.c:20-42` | `wubu_hclip_tangent` at `src/wubu_opt.c:703`; live call `wubu_hclip_tangent` at `src/wubu_model.c:11016` | **PARTIAL** | G1 stability: clipping is live but not checked at boundary points, where conformal `λ²` fattens gradients. |
| Warmup linear ramp, cosine decay to `eta_min`, conformal damping by `λ(x)` | `test_wubu_lrsched.c:19-45` | `wubu_lr_warmup_cosine` at `src/wubu_opt.c:840`; live call `wubu_lr_warmup_cosine` at `src/wubu_model.c:10338`; no conformal damping | **PARTIAL** | G1: boundary-aware LR is cheap and may cut late-training instability. |
| Riemannian Adam stays on-ball, beats RSGD, moments nonzero | `test_wubu_radam.c:27-73` | `wubu_riem_adam_step` at `src/wubu_riemann_opt.c:1363`; opt-in `riem_adam` at `src/wubu_model.c:10443` | **PARTIAL** | G1/G3: full-vector Riemannian AdamW exists but is not default; matched-token measurement still pending. |
| Riemannian SGD stays on-ball, reduces loss, boundary points move more | `test_wubu_rsgd.c:22-46` | `src/wubu_riemann_opt.c` (module), no live hidden-state optimizer (unverified) | **PARTIAL** | G1: a boundary-stable optimizer for Poincaré hidden states. |
| Euclidean SGD convergence/momentum/clip/LR-clamp/weight-decay/multidim invariants | `test_wubu_riemannian_sgd.c:40-219` | `wubu_adamw_range_simd` at `src/wubu_model.c:1798`; `wubu_model_muon_update` at `src/wubu_model.c:10680` | **WIRED** | None; baseline optimizer behavior is covered by existing tests. |
| Lorentz lift `L(x,x)=-1/c`, distance symmetry, InfoNCE beats chance | `test_wubu_lorentz_clip.c:25-79` | none (unverified) | **PRESENT-UNWIRED** | G1: numerically stable hyperbolic readout alternative. |
| Lorentz clip: lift on hyperboloid, distance properties, project restores membership | `test_lorentz_clip.c:52-79` | none (unverified) | **PRESENT-UNWIRED** | G1: boundary-stable Lorentz readout. |
| Lorentz geodesic interp, tangent target velocity, multi-keyframe rollout | `test_lorentz_flow.c:41-80` | none (unverified) | **PRESENT-UNWIRED** | G1/G6: stable manifold interpolation; source-only. |
| Lorentz↔Poincaré conversion isometry (`d_L == d_P`) | `test_wubu_lorentz_poincare.c` | none (unverified) | **PRESENT-UNWIRED** | G1: enables Lorentz readout over Poincaré state. |
| Lorentz `exp_0/log_0/nested embed/project` | `test_wubu_lorentz.c` | none (unverified) | **PRESENT-UNWIRED** | G1: source-only geometry library. |
| SO(3) `rot_exp/log`, geodesic distance, round trips, symmetry | `test_wubu_so3.c` | none (no quaternion/SO(3) include in live `src/`) (unverified) | **MISSING** | G2/G1: rotation-aware shell/merge transport and codec math. |
| Geodesic integrator on `S²`, arc length `=\|v\|T`, great-circle distance | `test_wubu_manifold.c` | none (unverified) | **MISSING** | G1/G6: spherical branch integration is absent from the live path. |
| Entailment cone aperture `(0,π/2]`, inward child entailed, off-axis not entailed | `test_wubu_entail2.c:24-41` | none (only distance + scalar confidence in loss) (unverified) | **MISSING** | G6/G1: hierarchical consistency for text/knowledge data. |
| Analogy composition `d = c + (a-b)` and `exp0(log0(x))==x` | `test_wubu_hanalogy.c:31-40` | none (unverified) | **MISSING** | G7: compositional knowledge/edit retrieval. |
| Hyperbolic kNN exact nearest, distance-ordered top-k, self-excluded recall | `test_wubu_hknn.c:21-46` | `src/wubu_ball_memory.c` `wubu_ball_knn`; `tests/test_ball_memory.c` (79 checks) | **WIRED** | G6/G7: ball memory index behind `--ball-memory-index` (`docs/BALL_MEMORY_INDEX.md`). |
| Hyperbolic k-means centers on-ball, all assigned, blobs recovered | `test_wubu_hkmeans.c:44-55`; `test_wubu_hdpc.c:40-53`; `test_wubu_kpp.c:29-60` | `src/wubu_ball_memory.c` `wubu_ball_hkmeans`; `tests/test_ball_memory.c` | **WIRED** | G6: leaf clustering of the ball memory index. |
| HTSNE P/Q normalization and KL decrease | `test_wubu_htsne.c:31-60` | none (unverified) | **PRESENT-UNWIRED** | G6: embedding diagnostics, not a training lever. |
| UMAP fuzzy weights symmetric, CE finite, structure lowers CE | `test_wubu_humap.c:29-58` | none (unverified) | **PRESENT-UNWIRED** | G6: diagnostics. |
| Golden-angle scan coverage uniformity / progressive coverage | `test_wubu_golden_scan.c:9,24` | none (the live sequence is linear token order) (unverified) | **MISSING** | G7: long-context retrieval ordering and sweep sampling. |
| Geometric attention matching softmax / identical aggregate identity / gyromidpoint between / on-ball | `test_wubu_hattention.c:28-68` | `wubu_ball_attn_forward` at `src/wubu_ball_attn.c:1681`; live call `wubu_ball_attn_forward` at `src/wubu_model.c:6996`; no `gyromidpoint` check | **PARTIAL** | G1: intrinsic attention exists only behind `attn_window`; aggregation invariants are not guarded. |

## 2. Hyperbolic layers, normalization, positional encodings, VAE

| Property / equation | Source test | Live WuBuPreTrain evidence | Status | Expected effect |
|---|---|---|---|---|
| Full block stays on-ball, finite, identity-weights residual path, deterministic | `test_wubu_hblock.c:49-83`; `test_wubu_hstack.c:43-65`; `test_wubu_hmha.c:38-55` | `tangent_beta` at `src/wubu_model.c:6726`; `wubu_ball_norm_limit` at `src/wubu_model.c:2089`; no full-block on-ball invariant gate | **PARTIAL** | G5: an invariant probe over the real block catches silently off-manifold hidden states. |
| Four-layer stack does not oversmooth (mean pairwise distance > 10% of input) | `test_wubu_hstack.c:65` | none (unverified) | **MISSING** | G1: direct anti-oversmoothing regularizer/monitor. |
| Hyperbolic linear identity / random W on-ball / zero W → `exp_0(0)` | `test_wubu_hlinear.c:35-51`; `test_wubu_hconv.c:31-63` | none (unverified) | **PRESENT-UNWIRED** | G1: intrinsic hyperbolic linear/conv layer. |
| Tangent-free Lorentz linear identity / bias dominance | `test_wubu_ldirect.c:32-61` | none (unverified) | **PRESENT-UNWIRED** | G1: stable Lorentz linear layer. |
| Hyperbolic activation stays on hyperboloid, ReLU zeroes negative space, tanh finite | `test_wubu_hactivation.c:46` | none (unverified) | **PRESENT-UNWIRED** | G1. |
| Hyperbolic RMSNorm on-ball, tangent mean≈0/var≈1, deterministic, gamma/beta control | `test_wubu_hnorm.c:32-85` | Euclidean RMSNorm at `src/wubu_model.c`; no hyperbolic norm (unverified) | **PRESENT-UNWIRED** | G1: direct layer hook; one of the cheapest remaining geometry additions. |
| Hyperbolic RoPE monotone norm, finite at position 10000, positions distinguishable | `test_wubu_hope.c:25-49` | Euclidean RoPE at `src/wubu_model.c` (unverified) | **PRESENT-UNWIRED** | G1: improves position awareness in the manifold. |
| Learned positional rows distinct, apply on-ball, positions distinguish, gradient moves rows | `test_wubu_learned_pos.c:24-61` | Euclidean learned position/embedding tables (unverified) | **PARTIAL** | G1: only the Euclidean form is live. |
| Hyperbolic dropout on-ball, rate 0 identity, perturb at high rate | `test_wubu_hdropout.c:19-47` | none (unverified) | **PRESENT-UNWIRED** | G1. |
| Full hyperbolic transformer scores finite, deterministic, order matters, intermediates on-ball | `test_wubu_htransformer.c:28-44`; `test_wubu_htransformer.c` | ball attention + tangent layers exist, no unified hyperbolic transformer (unverified) | **PARTIAL** | G1: increasing fraction of the block lives intrinsically. |
| HGAT on-ball finite, distance-ordered weights | `test_wubu_hgat.c:41-54` | none (unverified) | **PRESENT-UNWIRED** | G1/G6. |
| Hyperbolic MoE nearest expert dominates, weights sum 1, combine on-ball deterministic | `test_wubu_hmoe.c:24-44` | `wubu_curv_router_forward` at `src/wubu_curv_router.c:195`; live call `wubu_curv_router_forward` at `src/wubu_model.c:7161` | **PARTIAL** | G1/G3: routing exists, but not an intrinsic mixture of ball experts. |
| Hyperbolic MLR softmax sums 1, CE decreases, accuracy beats chance | `test_wubu_hmlr.c:35-54` | Euclidean LM head (unverified) | **PRESENT-UNWIRED** | G1: hyperbolic vocabulary readout. |
| Tree softmax leaf probabilities in `[0,1]`, nearest leaf wins, deterministic | `test_wubu_htree_softmax.c:36-53` | none (flat vocabulary softmax) (unverified) | **MISSING** | G1/G3: hierarchical vocabulary head, potential compute/latency win. |
| Ball VAE samples on-ball, cluster around `mu`, sigma controls spread, log-density ordered | `test_wubu_hvae.c:22-69`; `test_wubu_hvae_kl.c:25-43` | none (unverified) | **PRESENT-UNWIRED** | G1: latent regularization / density modeling. |
| Hyperbolic autoencoder codes on-ball, training reduces MSE, beats mean baseline | `test_wubu_hae.c:34-67` | none (unverified) | **PRESENT-UNWIRED** | G1/G6: ball autoencoder. |
| Hyperbolic MDS stress decreases, distances match targets, on-ball | `test_wubu_hmds.c:46-69` | none (unverified) | **PRESENT-UNWIRED** | G6 embedding diagnostics. |
| Product quantization codes in `[0,K)`, monotone refinement, compression ratio | `test_wubu_hpq.c:38-73` | none (unverified) | **PRESENT-UNWIRED** | G3 memory; PQ math not in the G1 path. |
| Hyperbolic temporal learning loss decreases, `tau` moves | `test_wubu_temp_learn.c:17-29` | none (unverified) | **PRESENT-UNWIRED** | G6 temporal geometry. |
| Hyperbolic GNN exp/log round trip, on hyperboloid, distance properties | `test_wubu_hgnn.c:16-41` | none (unverified) | **PRESENT-UNWIRED** | G1/G6. |
| Multi-hop: on-ball finite, 1-hop self-dominant, multi-hop pulls to 2-hop cluster | `test_wubu_multihop.c:28-50` | none (unverified) | **MISSING** | G7: multi-step reasoning over context/entity graph. |
| Hyperbolic temporal conv: on-ball, constant invariant, smoothing reduces jitter | `test_wubu_tconv.c:37-63` | none (unverified) | **PRESENT-UNWIRED** | G6: audio/video temporal manifolds. |
| Hyperbolic KV cache: append/overflow, decode on-ball, nearest key dominates | `test_wubu_kvcache.c:35-61` | KV cache is Euclidean (`src/wubu_model.c`); recall index exists (unverified) | **PARTIAL** | G7: on-manifold memory for long context. |
| Attention rollout rows sum 1, identity attention → residual identity, 2-layer product | `test_wubu_attn_rollout.c:19-50` | none (unverified) | **MISSING** | G5: interpretability/credit-assignment diagnostics. |
| Attention entropy: uniform max `log N`, one-hot zero, collapse flag | `test_wubu_attnentropy.c:18-45` | `wubu_ball_attn_row_entropy` at `src/wubu_ball_attn.c:1270`; `wubu_ball_attn_entropy_stats` at `src/wubu_ball_attn.c:1289`; `wubu_t_attn_entropy_reduce_kernel` at `src/wubu_gpu_kernels.cu:3503`; loss hinge `wubu_model_attn_collapse_rows` at `src/wubu_model.c:53` | **WIRED** | G1: attention collapse detector + hinge regularizer behind `--attn-entropy-floor/weight`, on by default (`docs/ATTN_ENTROPY_COLLAPSE_GUARD.md`). |
| Attention Frobenius `\|\|P\|\|_F` uniformity monotone, head-count scaling | `test_wubu_attnfrobenius.c:19-48` | `wubu_ball_attn_row_entropy` at `src/wubu_ball_attn.c:1270` (per-row `sum_i (p_i - 1/N)^2`); per-head means in `WuBuBallAttnEntropy`, tests in `tests/test_ball_attn.c` | **WIRED** | G5/G1: collapse metric paired with entropy; deterministic uniform/one-hot/interpolated tests. |
| Causal mask: upper triangle zeroed, rows renormalized, `respected()` detects violations | `test_wubu_causal.c:18-47` | causal attention mask live at `src/wubu_model.c` (unverified) | **WIRED** (equivalent) | None; model is already autoregressive. |
| Speculative/beam search: reaches goal, on-ball, wider beam better | `test_wubu_hbeam.c:28-51` | speculative decoding / MTP path exists (`mtp_steps` at `src/wubu_model.c:6119`) | **PARTIAL** | G7 latency; hyperbolic beam path not wired. |
| Bellman contraction `gamma`, monotonicity, fixed point | `test_wubu_bellman.c:32-56` | none (unverified) | **PRESENT-UNWIRED** | G7: planning/value iteration in agent loops. |

## 3. Optimizers, curvature scheduling and geometric diagnostics

| Property / equation | Source test | Live WuBuPreTrain evidence | Status | Expected effect |
|---|---|---|---|---|
| Conformal LR schedule: warmup, cosine decay, boundary damping | `test_wubu_lrsched.c:19-45` | `wubu_lr_warmup_cosine` at `src/wubu_opt.c:840`; live call `wubu_lr_warmup_cosine` at `src/wubu_model.c:10338`; `wubu_nesting_init_golden_curvatures` at `src/wubu_space.c:2905` | **PARTIAL** | G1: boundary-aware LR. |
| Curvature progression across nested shells (`phi` curvature) | `test_hyperbolic_analytics.c:129`; `test_beam_8k16k.c:51` | `layer_curvature_floor` at `src/wubu_model.c:1988`; no spread objective | **PARTIAL** | G1: controlled curvature spread. |
| Riemannian Adam steps and moment transport | `test_wubu_radam.c`; `test_riemannian_sgd.c` | `wubu_riem_adam_step` at `src/wubu_riemann_opt.c:1363`; opt-in `riem_adam` at `src/wubu_model.c:10443` | **PARTIAL** | G1/G3. |
| Finite-difference gradient check | `test_wubu_manifold_ad.c` | `wubu_riem_fd_gradient_check` at `src/wubu_riemann_opt.c:3025` (no caller) | **PRESENT-UNWIRED** | G5. |
| Conditioning: boundary moves more than center (RSGD), norm <= rmax | `test_wubu_rsgd.c:22-46`; `test_wubu_hclip.c` | clip live: `wubu_hclip_tangent` at `src/wubu_model.c:11016` | **PARTIAL** | G1 stability. |
| Gradient spectrum / spectral norm normalization (`diag(3,2)` → 3, cap) | `test_wubu_specnorm.c:18-48` | `wubu_riem_newton_schulz` at `src/wubu_riemann_opt.c:1688`; `wubu_riem_muon_step` at `src/wubu_riemann_opt.c:1878`; `wubu_model_muon_update` at `src/wubu_model.c:10680` | **WIRED** (Muon path) | None; measured Pareto already pending. |
| Thread pool basic + parallel DCT correctness | `test_wubu_parallel.c:10,18` | `hive_model_worker` at `src/wubu_model.c:10241`; `wubu_compute_hive_init` at `src/wubu_hive.c:338` | **WIRED** | None. |

## 4. Graph, clustering, tree, retrieval and RL math

| Property / equation | Source test | Live WuBuPreTrain evidence | Status | Expected effect |
|---|---|---|---|---|
| Graph walk validity, graph→ball loss decreases, adjacency separation | `test_wubu_graph2ball.c:36-68` | none (unverified) | **PRESENT-UNWIRED** | G6: knowledge graph embeddings. |
| Hyperbolic clustering accuracy, centers on-ball, all points assigned | `test_wubu_hkmeans.c:44-55`; `test_wubu_hdpc.c:40-53` | `src/wubu_ball_memory.c` `wubu_ball_hkmeans`; `tests/test_ball_memory.c` | **WIRED** | G6/G7: memory indexing. |
| Medoids are data points, outlier not chosen, clusters recovered | `test_wubu_hkmedoids.c:36-48` | none (unverified) | **MISSING** | G2/G6. |
| KNN graph k neighbors, mutual symmetry, true nearest | `test_wubu_knngraph.c:37-63` | none (unverified) | **MISSING** | G6. |
| Krum outlier flagging, scores finite non-negative | `test_wubu_hkrum.c:33-44` | Krum exists in hive mesh (`src/wubu_hive_mesh.c`) (unverified) | **PRESENT-UNWIRED** | G2 Byzantine aggregation. |
| Hierarchical classifier valid leaf, accuracy beats chance, positive confidence | `test_wubu_hier.c:26-60`; `test_wubu_hdt.c:37-60` | none (unverified) | **MISSING** | G7: hierarchical prediction. |
| Hierarchical merge n-1 internal nodes, pairs merge first, root on-ball | `test_wubu_hiermerge.c:38-60` | merge has row projection (`src/wubu_nest_merge.c`) (unverified) | **PARTIAL** | G2 merge quality. |
| Dasgupta cost non-negative; good tree cheaper than bad tree | `test_wubu_dasgupta.c:37-44` | none (merge uses greedy row projection) (unverified) | **MISSING** | G2: principled hierarchical checkpoint/shell merging. |
| Silhouette good clustering > bad | `test_wubu_silhouette.c:29-48` | none (unverified) | **PRESENT-UNWIRED** | G6 diagnostics. |
| Poincaré embedding loss decreases, on-ball, positive edges closer than random | `test_wubu_poincare_emb.c:29-63` | `distill_infonce_grad` at `src/wubu_model.c:9528`; live call `distill_infonce_grad` at `src/wubu_model.c:9711` | **PARTIAL** | G1/G6. |
| SupCon good < bad arrangement, loss gap | `test_wubu_hsupcon.c:25-44` | `distill_infonce` at `src/wubu_main.c:6113`; `distill_infonce_grad` at `src/wubu_model.c:9528`; not ball hidden-state contrastive | **PARTIAL** | G1: contrastive auxiliary loss. |
| Retrieval same-class top, hierarchy bonus, precision@k in `[0,1]` | `test_wubu_hretrieval.c:34-67` | KV recall exists (`include/wubu_kv_recall.h`), no hyperbolic hierarchy bonus (unverified) | **PARTIAL** | G6/G7 recall quality. |
| Hyperbolic logistic regression loss decreases, perfect separable, boundary at geodesic midpoint | `test_wubu_hlogreg.c:41-61` | none (unverified) | **PRESENT-UNWIRED** | G1 classification head. |
| KG translation positive > random, training reduces loss, true tail ranks top-3 | `test_wubu_kgtrans.c:27-56` | none (unverified) | **PRESENT-UNWIRED** | G6/G7 factual recall. |
| Text encoder deterministic, distinct, similarity order, CLIP end-to-end > chance | `test_wubu_text_encoder.c:34-71`; `test_pair_retrieval.c:50,64`; `test_kodak_clip.c:80` | modality encoders exist (`src/wubu_plato_key.c`, `src/wubu_omni.c`); no held-out recall gate (unverified) | **PARTIAL** | G6: multimodal alignment quality. |
| Bandit posterior starts 50%, reward moves mean, best arm learned | `test_wubu_hbandit.c:28-42` | none (RL curriculum uses other statistics) (unverified) | **PRESENT-UNWIRED** | G4/G7 exploration. |
| PPO identity ratio, clip bounds objective, improvement direction | `test_wubu_hppo.c:28-50` | RLVR/live RL modules exist (`src/wubu_rlvr.c`) (unverified) | **PARTIAL** | G4: PPO-style policy optimization. |
| Prioritized replay fill/wrap, TD priority sampling, diversity bonus | `test_wubu_hreplay.c:23-55` | none (unverified) | **PRESENT-UNWIRED** | G4 continual training. |
| Dasgupta / hierarchical tree costs | `test_wubu_dasgupta.c`; `test_wubu_hiermerge.c` | none (unverified) | **MISSING** | G2. |
| Hyperbolic beam search reaches goal / on-ball / wider better | `test_wubu_hbeam.c` | MTP/spec decode exists; no manifold beam (unverified) | **PARTIAL** | G7. |

## 5. Quaternions, SO(3), flow matching, interpolants and topology

| Property / equation | Source test | Live WuBuPreTrain evidence | Status | Expected effect |
|---|---|---|---|---|
| Hamilton product identity/conjugate/basics, normalize idempotent, rotation norm-preserving, 90°/180° | `test_wubu_quaternion.c:37-184`; `test_wubu_quaternion_ops.c:23-118` | no live quaternion include/call (unverified) | **PRESENT-UNWIRED** | G1/G2: rotation-aware geometry and shell merge. |
| SLERP endpoints, midpoint, monotonicity, unit norm, constant angular speed, shortest path | `test_quat_properties.c:48`; `test_wubu_slerp_path.c:26-64`; `test_wubu_quaternion_ops.c:104,118` | none (unverified) | **PRESENT-UNWIRED** | G2: checkpoint interpolation/EMA. |
| SCLERP endpoints/midpoint, dual-quaternion translation/rotation | `test_wubu_sclerp.c:24-42`; `test_wubu_dualquat.c:10-37` | none (unverified) | **PRESENT-UNWIRED** | G6: rigid-motion video/robotics. |
| Quaternion velocity, fast motion more bits, roundtrip | `test_wubu_qflow.c:25-43`; `test_wubu_qspline.c:23-33`; `test_wubu_quat_rate.c:12-36` | quaternion latent codec only in WuBuMath tests, not trainer (unverified) | **PRESENT-UNWIRED** | G6: rotation codec efficiency. |
| Flow matching: geodesic endpoints, Heun on-manifold, target velocity tangent, flow loss positive, training reduces loss | `test_wubu_flow_matching.c:36-403` | no live flow-matching objective (LLB/LoxoRel side paths measured negative) (unverified) | **PRESENT-UNWIRED** | G1: on-manifold generative/denoising auxiliary; needs fresh matched A/B. |
| Tangent noise stays on-ball, scale-aware path, multi-keyframe rollout | `test_wubu_flow_matching.c:117,168,217` | none (unverified) | **PRESENT-UNWIRED** | G1: on-manifold data augmentation/regularization. |
| Flow-exp / p-flow trajectory endpoints, on-ball, monotone approach | `test_wubu_flow_exp.c:19,35`; `test_wubu_pflow.c:43-64` | none (unverified) | **PRESENT-UNWIRED** | G1/G6. |
| Tangent-flow MLP finite, scale positive/scaling, linear flow identity | `test_wubu_tangent_flow.c:36-114` | `tangent_beta` at `src/wubu_model.c:6726`, no MLP module | **PARTIAL** | G1. |
| Anyon `SU(2)_k` fusion, R-matrix unitarity, 6j reality | `test_wubu_anyon.c` | none (unverified) | **PRESENT-UNWIRED** | G5 research only. |
| Spin rep theory Wigner 3j / Clebsch-Gordan, orthonormality | `test_wubu_rep_theory.c` | none (unverified) | **PRESENT-UNWIRED** | G5 research only. |
| 360° viewport, wrap, cube-face assignment | `test_wubu_360.c:14-37` | omnimodal 360 path in `src/wubu_omni_world.c`? no direct caller (unverified) | **PARTIAL** | G6 video. |
| VHF audio: posenc, Hamilton encoder, decoder, loss, canvas, audio strip, E2E | `test_vhf_engine.c:53-356`; `test_wubu_tests.c` | none in G1 text trainer (unverified) | **PRESENT-UNWIRED** | G6 audio. |
| Phase-1 encoder: masks, textures, patterns, FiLM, pipeline | `phase1_test.c` | none (unverified) | **PRESENT-UNWIRED** | G6 image/video. |
| Nested encoder 8-bit/all resolutions/training improves PSNR/lossless 16-bit | `test_nested_encoder.c:42-188`; `test_gaad_encoder.c:16-117` | none (unverified) | **PRESENT-UNWIRED** | G6 image compression. |

## 6. Signal, image, audio and codec property tests

All 60+ files below are source-only; the live G1 byte trainer does not call these transforms.
The `src/wubu_codec.c` and `src/wubu_omni*.c` modules exist but are not in the G1 hidden-state path,
so each row is **PARTIAL** only where a live module exists, else **PRESENT-UNWIRED** or **MISSING**.

| Property / equation | Source test | Live evidence | Status | Expected effect |
|---|---|---|---|---|
| DCT DC-only input, round-trip quality, quantization zeros | `test_wubu_dct.c:14-58`; `test_wubu_simd_dct.c:11-25` | codec math in `src/wubu_codec.c` (no G1 path) (unverified) | **PARTIAL** | G6 image. |
| Variable-size transform 4×4/16×16 roundtrip, DC energy concentration | `test_wubu_transform.c:14-51` | none (unverified) | **PRESENT-UNWIRED** | G6. |
| Zigzag / RLE / Exp-Golomb / CABAC compression and roundtrip | `test_wubu_zigrle.c:10-20`; `test_wubu_expgolomb.c:17-57`; `test_wubu_expgolomb2.c:10-26`; `test_wubu_cabac.c:10-102`; `test_wubu_coeff.c`; `test_wubu_delta.c:18-60` | none (unverified) | **PRESENT-UNWIRED** | G6/G3 codec. |
| YUV420 size reduction/quality, color space weights, tonemap, HDR PQ/HLG | `test_wubu_yuv420.c:13-22`; `test_wubu_color.c:14-25`; `test_wubu_hdr.c:14-38` | codec-driven omni path (unverified) | **PARTIAL** | G6. |
| STFT FFT bin, STFT→ISTFT round trip, correlation > 0.999 | `test_wubu_stft.c:20-35` | `src/wubu_nemo_speech.c` (audio side) (unverified) | **PARTIAL** | G6 audio. |
| Psychoacoustic masking, SMR ordering, audio-visual fidelity weighting | `test_wubu_psychoacoustic.c:46-92`; `test_wubu_av_fidelity.c:22-32`; `test_wubu_bands.c:22-43` | none (unverified) | **PRESENT-UNWIRED** | G6 audio. |
| Audio→image encode/correlation, Kodak audio-image pair retrieval | `test_wubu_aud2img.c:19-29`; `test_wubu_kodak.c:38-53`; `test_kodak_clip.c:80` | omni/plato modality paths (`src/wubu_omni.c`, `src/wubu_plato_key.c`) (unverified) | **PARTIAL** | G6 multimodal. |
| Motion estimation zero/known translation, compensation reduces error, sub-pel | `test_wubu_motionest.c:11-44`; `test_wubu_subpel.c:15-57`; `test_wubu_mc2.c:11-43`; `test_wubu_partitions.c:12-61` | none (unverified) | **PRESENT-UNWIRED** | G6 video. |
| Intra angular prediction DC/vertical/best-mode selection | `test_wubu_angular.c:15-54`; `test_wubu_intra.c:12-50` | none (unverified) | **PRESENT-UNWIRED** | G6 video. |
| Inter/B-frame temporal layers, frame types, bipred average, DPB FIFO | `test_wubu_bframe2.c:10-31`; `test_wubu_dpb.c:15-32`; `test_wubu_mvprep.c:15-61`; `test_wubu_part2.c:11-37` | none (unverified) | **PRESENT-UNWIRED** | G6 video. |
| Deblocking smooths boundary, preserves real edges; SAO offsets improve | `test_wubu_deblock.c:12-35`; `test_wubu_deblock2.c:10-28`; `test_wubu_sao.c:19-46` | none (unverified) | **PRESENT-UNWIRED** | G6 video. |
| Scene change detect / no-change / spatial complexity; scene-cut and lookahead | `test_wubu_scene.c:15-39`; `test_wubu_scene_cut.c:40-67`; `test_wubu_lookahead.c:10-43` | none (unverified) | **PRESENT-UNWIRED** | G6 video. |
| RDO lambda increases with QP, skip identical, early termination, RD tradeoff | `test_wubu_rdo.c:14-37`; `test_wubu_rdomode.c:28-55`; `test_wubu_fastmode.c:10-30`; `test_wubu_encoder.c:51-132` | none (encoder loop absent) (unverified) | **PRESENT-UNWIRED** | G6/G3. |
| Quantization trellis vs rounding, zero-coefficient free | `test_wubu_trellis.c:14-33`; `test_wubu_rd_subpix.c:41-53`; `test_wubu_rd_curve.c` | none (unverified) | **PRESENT-UNWIRED** | G6. |
| SSIM identical/degrades/noise, BD-rate savings | `test_wubu_ssim.c:15-44`; `test_wubu_bench_quality.c:15-35` | none (unverified) | **PRESENT-UNWIRED** | G6 metrics. |
| Sweep beam memory O(strip), infrared never renders, orientation, phi order, decode-at-N | `test_wubu_beam.c:20-231`; `test_beam_8k16k.c:18-51` | none (unverified) | **PRESENT-UNWIRED** | G7 long-context sweep representation. |
| Invisible UV/IR band payload roundtrip, coexistence, checksum | `test_uv_band.c:39-52`; `test_wubu_infrared.c:14-29`; `test_pframe_ir.c:52-113` | none (unverified) | **PRESENT-UNWIRED** | G6 provenance/watermark. |
| WUBV header/frame roundtrip, CRC integrity | `test_wubuv.c:28-68`; `test_wubu_latent_codec.c` | none (unverified) | **PRESENT-UNWIRED** | G6 video container. |
| NAL Annex-B parse, emulation prevention, ftyp; CCLM fit; FGS AR estimation; keyselect | `test_wubu_nal.c:10-44`; `test_wubu_cclm.c:14-43`; `test_wubu_fgs.c:14-62`; `test_wubu_keyselect.c:24-38`; `test_wubu_ncodec.c:14-56`; `test_wubu_kseg.c:24` | none (unverified) | **PRESENT-UNWIRED** | G6 codec container. |
| Camera viewport 360 / angular / multi-resolution canvas / decode quality | `test_wubu_360.c`, `test_canvas_resolutions.c:64-152`, `test_decode_at_quality.c` | none (unverified) | **PRESENT-UNWIRED** | G6 video. |
| Hilbert scan locality, board partitions, thread pool DCT, quantization layout | `test_wubu_hilbert.c:18-29`; `test_wubu_partitions.c:12-61`; `test_wubu_parallel.c:10-18` | none (unverified) | **PRESENT-UNWIRED** | G3/G6. |
| Audio→image→audio roundtrip, VHF pipeline, psychoacoustics | `test_wubu_kodak.c`, `test_vhf_engine.c`, `test_wubu_aud2img.c` | audio modules in `src/wubu_nemo_speech.c` (unverified) | **PARTIAL** | G6. |
| Colour roundtrip / SCLERP / dualquat / quaternion codec | `test_wubu_sclerp.c`, `test_wubu_dualquat.c`, `test_wubu_quat_codec.c`, `test_wubu_qc_final.c:37-46`, `test_wubu_qc_improve.c:24-48`, `test_wubu_qc_zlib.c`, `test_wubu_qflow.c`, `test_wubu_qspline.c`, `test_wubu_quat_rate.c` | none (unverified) | **PRESENT-UNWIRED** | G6 video. |
| Screen-content IBC repeated block / palette roundtrip; sweep time roundtrip/endpoint | `test_wubu_screenc.c:11-30`; `test_wubu_sweeptime.c:8-18` | none (unverified) | **PRESENT-UNWIRED** | G6 screen/video. |
| Learned codec init/free, encode-decode, compression ratio, weight save/load, state preserved | `test_learned_codec.c:29-141` | none (unverified) | **PRESENT-UNWIRED** | G6 image/video. |

## 7. Framework, linear algebra and core smoke tests

| Property / equation | Source test | Live evidence | Status | Expected effect |
|---|---|---|---|---|
| Arena alignment, non-overlap, exact accounting, scratch restore | `test_arena_alignment.c:26,58` | register/scratch allocators in `src/wubu_register.c`, `src/wubu_tiling.c` (unverified) | **PARTIAL** | G3 memory safety. |
| Tensor create/ops, GEMM, activations, softmax, MLP fwd/bwd, value, Adam, transpose/reshape/slice/gather/scatter/concat/reduce/dot/attention/conv/pad/sort/clamp/select/compare/IR | `jax_slermed_test.c` (36 RUN_TEST blocks) | live kernels in `src/wubu_model.c` and `src/wubu_tiling.c` (subset) (unverified) | **PARTIAL** | G5: reference parity subset is live, no parity harness callable from CI. |
| NN layers: linear/GELU/LayerNorm/GroupNorm/softmax/CE/MSE/BCE/clip-grad/embedding/pool/conv/dropout/activations/xavier | `test_wubu_nn.c:45-255` | live matmul/attention/norm kernels; not all layers exist as standalone (unverified) | **PARTIAL** | G5 kernel parity. |
| WuBuMath core suite: RGB↔HSL, circular L1, canvas, audio strip, Hamilton encode, Q-controller, RNG, VHF | `test_wubu_tests.c` | RNG live: `rng_next` at `src/wubu_model.c:465`; others source-only | **PARTIAL** | G6. |
| NestGPT init/forward/loss/param count/embed mode | `test_wubu_nest_gpt.c:36-160` | live shell merge/nesting (`src/wubu_nest_merge.c`) but no NestGPT forward (unverified) | **PARTIAL** | G2 shell model. |
| Slermed color/VHF/quantization smoke checks | `wubu_tests.c`, `bench_cartoon.c`, `presentation.c`, `presentation2.c`, `presentation3.c`, `presentation_final.c`, `presentation_victory.c`, `wubu_bench_final.c`, `wubu_bench_full.c`, `wubu_codec_integrated.c`, `wubu_codec_summary.c`, `wubu_quat_ab.c`, `wubu_rd_full.c`, `wubuv_ab.c` | benchmark-only drivers (no assertions) (unverified) | **PRESENT-UNWIRED** | Diagnostics; not gates. |

## 8. Properties WuBuPreTrain does not enforce yet (ranked by expected gain per cost)

From the 191 files, the invariant families with **no live enforcement** are, in prior order:

1. **Finite-difference / analytic gradient and metric self-check** (`test_wubu_manifold_ad.c`,
   `test_wubu_poincare_geom.c`, `test_hyperbolic_analytics.c`). The helper already exists at
   `wubu_riem_fd_gradient_check` at `src/wubu_riemann_opt.c:3025`; only a caller and numeric gate are missing.
2. **Real-block on-ball / determinism / no-oversmoothing probe** (`test_wubu_hblock.c`,
   `test_wubu_hstack.c`, `test_wubu_hdropout.c`). Cheap, prevents silent off-manifold drift.
3. **Conformal LR damping + boundary-aware gradient clipping invariance** (`test_wubu_lrsched.c`,
   `test_wubu_hclip.c`).
4. **Attention entropy / Frobenius collapse guard** (`test_wubu_attnentropy.c`,
   `test_wubu_attnfrobenius.c`). A known failure mode with no live detector or regularizer.
5. **Unbounded Euclidean parameterisation (`EuclidParam`)** (`test_wubu_euclidparam.c`).
6. **Ball contrastive / InfoNCE auxiliary loss** (`test_wubu_manifold_clip.c`,
   `test_wubu_hsupcon.c`, `test_wubu_poincare_emb.c`).
7. **Multi-hop geodesic message passing** (`test_wubu_multihop.c`, `test_wubu_hgat.c`).
8. **On-manifold flow matching / tangent noise** (`test_wubu_flow_matching.c`).
9. **Entailment-cone consistency loss** (`test_wubu_entail2.c`).
10. **Geodesic / Einstein-midpoint checkpoint averaging** (`test_geodesic_path.c`,
    `test_wubu_parallel_transport.c`).
11. **Hyperbolic tree/ball memory index (tree_embed + hkmeans)** (`test_wubu_tree_embed.c`,
    `test_wubu_hkmeans.c`, `test_wubu_hknn.c`).
12. **Geodesic / hyperbolic VAE latent regularization** (`test_wubu_hvae.c`,
    `test_wubu_hvae_kl.c`).
13. **Dasgupta-cost hierarchical shell merge** (`test_wubu_dasgupta.c`, `test_wubu_hiermerge.c`).
14. **SLERP/SCLERP checkpoint interpolation** (`test_wubu_slerp_path.c`, `test_wubu_sclerp.c`).

This list is the source of the 14 ranked cards in
[`research/math_cards_tests.json`](../../research/math_cards_tests.json); existing owner math is
wired before new inventions.

## Non-claims

- No BPC, speed, memory or capacity number is claimed by this inventory.
- A test file passing in WuBuMath is not evidence that WuBuPreTrain enforces the same property.
- `D10`, `D11`, `D12` and `NIAH` remain **CONFIRMED_WEAKNESS**; no gate threshold was changed.
- Codec, audio, video and quantum rows are recorded for completeness; they are not G1 text-BPC levers
  until a named G2-G7 metric is measured.

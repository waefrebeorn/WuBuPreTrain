# WuBu mathematical construct gap map

Status: inventory and experiment queue, not a measured quality claim. Audit date: 2026-12-30.
Deep function-level follow-up for `WuBuMath/src/{nn,train,model,jax,entropy,io}`:
[`docs/math/NN_INVENTORY.md`](math/NN_INVENTORY.md), with ranked plans in
[`research/math_cards_nn.json`](../research/math_cards_nn.json).

Function-level inventory of all 510 WuBuMath exports: [`docs/math/MATH_INVENTORY.md`](math/MATH_INVENTORY.md). New owner-math wiring cards: [`research/math_cards_math.json`](../research/math_cards_math.json).

Deep function-level follow-up for governance, scoring, Merkle, hive and P2P sources: [`math/CORE_INVENTORY.md`](math/CORE_INVENTORY.md), with ranked cards in [`../research/math_cards_core.json`](../research/math_cards_core.json).

Deep test-property follow-up for all 191 files in `WuBuMath/src/tests`: [`math/TESTS_INVENTORY.md`](math/TESTS_INVENTORY.md), with ranked cards in [`../research/math_cards_tests.json`](../research/math_cards_tests.json).

## Scope and method

The audit covered the six source repositories at `/workspace/wubu-sources` (`WuBu`, `WuBuCore`, `WuBuHIVE`, `WuBuMath`, `wubu-nesting-gift`, `wubu-register-stacking`) and the live `WuBuPreTrain` tree. `WuBuMath` contains 279 public headers, 148 files under `src/math`, and 14 Lean files; the nesting gift adds six Lean files and a C11 reference implementation. Statuses below mean:

- **WIRED**: reached by the normal trainer/inference path or by an explicit live CLI flag with forward/backward wiring.
- **PARTIAL**: a live subset exists, or the construct is reachable only in a side path/merge/optimizer rather than the main hidden-state transition.
- **PRESENT-UNWIRED**: source implementation and tests exist, but there is no caller in the live trainer or inference path.
- **MISSING**: no equivalent implementation or live operation exists in this tree.

## Deep theory pass (WuBuMath/docs/theory + Lean)

The category-level map below was followed by a source-by-source audit of every file in
`WuBuMath/docs/theory` (including `WuBu_Nesting.pdf`, `WuBuHypCD.tex`, `power_tower_*`,
`papers/` and `math_viz/`) and all eight `WuBuMath/lean/WubuProofs` files. Equation- and
function-level definitions, theorems, live wiring and expected effects are in
[`docs/math/THEORY_INVENTORY.md`](math/THEORY_INVENTORY.md); the ranked, self-contained
implementation/A-B plans are in `research/math_cards_theory.json`. Headline: the core
WuBu Nesting transition (`T̃_i ∘ R_i` with simultaneous rotation of main, boundary and
descriptor vectors, relative vectors, spread and flow) is **PRESENT-UNWIRED** in the
owner C11 reference and absent from the live hidden-state transition; wiring it is the
top-ranked G1 work.

## Inventory

| Construct | Source evidence | Status | Live evidence and remaining gap |
|---|---|---|---|
| Poincaré ball, Möbius addition, gyro operations | `WuBuMath/include/wubu_mobius_add.h:5-6`, `WuBuMath/include/wubu_poincare_geom.h:22-36` | **WIRED** | `src/wubu_model.c:1800-1812` has fused Möbius add; its backward is at `1836-1865`. Live layer transitions use it at `5841-5884`. |
| Exponential/log maps, geodesic distance, Einstein midpoint | `WuBuMath/include/wubu_poincare_geom.h:26-36`, `WuBuMath/include/wubu_einstein_midpoint.h:5-7` | **WIRED** | `fast_exp_map_zero_sc` at `src/wubu_model.c:1788-1798`; distance loss at `8308-8333`; optional Einstein head consensus at `5919-5929`. General non-origin exp/log for hidden layers remain absent. |
| Learned curvature, curvature floors and schedules | `WuBuMath/include/wubu_curvature.h:5-6`, `WuBuMath/include/wubu_curvature_schedule.h` | **WIRED** | Bounded per-layer curvature at `src/wubu_model.c:1886-1907,3135-3141`; cosine/floor helpers at `src/wubu_space.c:2910-2935`. Golden-ratio shell init (`--shell-scale`) and an exact spread/schedule/floor objective (`--shell-spread-lambda`, CPU+CUDA) are wired behind config, off by default; matched-token CPU A/B neutral (overall -0.0003 BPC), GPU A/B pending — [`docs/SHELL_CURVATURE_LADDER.md`](SHELL_CURVATURE_LADDER.md). |
| Tangent lift, centering and tangent beta | `WuBuMath/include/wubu_tangent_flow.h:4-12` | **PARTIAL** | Live scalar/adaptive lift and centering at `src/wubu_model.c:5772-5783,5841-5884`; the tangent-flow MLP/SwiGLU module is not called. |
| Boundary compaction and safe ball closure | `WuBuMath/include/wubu_gyro.h` | **WIRED** | Norm limit and compaction at `src/wubu_model.c:1909-1933`; gyro-norm clipping and backward at `src/wubu_space.c:303-330`. |
| Unbounded Euclidean parameterisation (EuclidParam) | `WuBuMath/src/tests/test_wubu_euclidparam.c` contract | **WIRED (default ON)** | `include/wubu_euclidparam.h` + `src/wubu_euclidparam.c` implement the radius-configurable `z -> ball` map (`wubu_ep_to_ball/from_ball/jvp/vjp/distance/sgd_step`, float32 row helpers), tested by `tests/test_wubu_euclidparam.c`. Wired at read time for `tok_emb`/`lm_w` behind `--euclidparam-embed`/`--euclidparam-readout` (CPU + CUDA), replacing the epoch-end row-RMS clip on those rows (clip-event counter stays 0); GPU A/B pending — [`docs/EUCLIDPARAM.md`](EUCLIDPARAM.md). |
| Live transformer-block invariant probe (on-ball, determinism, alpha=0, dropout=0, no oversmoothing, CPU/GPU parity) | `WuBuMath/src/tests/test_wubu_hblock.c`, `test_wubu_hstack.c`, `test_wubu_hdropout.c` | **WIRED (opt-in, default off, fails closed)** | `include/wubu_block_probe.h`, `src/wubu_block_probe.c`, `--block-probe`; runs the real block forward at start-of-run and every `--block-probe-steps` steps in CPU + GPU trainer loops (`docs/BLOCK_PROBE_GATE.md`). Measured CPU tiny 4L: `finite=1 det=1 alpha0=1 dropout0=1 oversmooth=1 cpu_gpu=0 gpu_ran=0` but `ball=0` (max `c*||x||^2=17.63`); GPU parity fails closed without a device; gate stays opt-in until the residual-ball gap is fixed. GPU A/B queued in `docs/NOW.md` `## needs-gpu`. |
| Nested Poincaré shells and shell routing | `WuBuMath/include/wubu_nested_ball.h:5-7`; `wubu-nesting-gift/README.md:7-10` | **PARTIAL** | Per-layer curvature floors, `--shell-scale` golden-ratio curvature init and `--shell-topk` head routing are live (`src/wubu_model.c:2533-2537,5909-5918`); cross-shell isometric transport is not in the normal hidden path. |
| Nested isometric transitions, rotation and scale | `wubu-nesting-gift/c11/src/wubu_nest.c:40-74`; `wubu-nesting-gift/lean/WuBuNestingGift.lean:190-247` | **PRESENT-UNWIRED** | The C11 reference implements a learned quaternion rotation plus bounded affine map, and Lean proves rescaled isometry. No `wubu_nest.c` call exists in `src/`; live merge has its own row projection (`src/wubu_nest_merge.c:524-540`). |
| Lorentz/hyperboloid geometry | `WuBuMath/include/wubu_lorentz.h:40-85` | **WIRED-DEFAULT-OFF** | Exact Poincaré ↔ hyperboloid maps, Minkowski inner product and time clamping are implemented in `src/wubu_space.c` (`wubu_lorentz_*`) and wired into the model readout behind `--lorentz-readout` (default off); see `docs/LORENTZ_READOUT.md`. No GPU A/B has been run yet. Lorentz attention remains source-only. |
| Klein model and proper-velocity model | `WuBuMath/include/wubu_klein_model.h:5-7`, `WuBuMath/include/wubu_pv_space.h` | **PRESENT-UNWIRED** | No live include. A Klein conversion exists in the Omni-World side path (`src/wubu_omni_world.c:587-640`) and is not used by the byte LM trainer. |
| Mixed-curvature product manifolds | `WuBuMath/include/wubu_product_space.h:5-7`; `WuBuMath/include/wubu_prodman.h:1-11` | **PARTIAL** | `--product-head-split` assigns Euclidean heads and hyperbolic heads inside one attention block (`src/wubu_model.c:5777-5782`, CLI `src/wubu_main.c:6632-6634`). There is no spherical factor, per-token manifold routing, or live product metric/optimizer. |
| Rotation groups, quaternions, SLERP/SCLERP | `WuBuMath/include/wubu_quaternion.h:34-96`, `WuBuMath/include/wubu_so3.h:31-56` | **PRESENT-UNWIRED** | No live include or call. Quaternion rotation is only in the nesting-gift C11 reference (`wubu-nesting-gift/c11/src/wubu_nest.c:9-52`). |
| Parallel transport between hidden states | `WuBuMath/include/wubu_parallel_transport.h:38-74` | **PARTIAL** | Native model transport is implemented at `src/wubu_space.c:488-500` and used for optimizer moments (`src/wubu_space.c:2412`), but not to move layer residual streams between curvature shells. |
| Hyperbolic attention | `WuBuMath/include/wubu_hyperbolic_attn.h`; `WuBuMath/include/wubu_hyp_attention.h:5-6` | **PARTIAL** | Ball attention is live behind `attn_window` (`src/wubu_main.c:3159-3167`, call `src/wubu_model.c:6039-6046`). WuBuMath's older hyperbolic-attention modules are not included, and `wubu_hyp_attention.h` documents a Euclidean dot-product implementation. |
| Hyperbolic SSM and associative memory | `WuBuMath/include/wubu_hyp_gru.h`, `wubu_hyp_lstm.h`, `wubu_delta.h` | **WIRED** | Ball SSM selection and recurrence run at `src/wubu_model.c:4976-4986,6062-6084`; DeltaNet-style associative memory is in the same file around `4003-4486`. |
| Hyperbolic FFN, linear, normalization, convolution, positional encoding | `WuBuMath/include/wubu_hyp_ffn.h`, `wubu_hyp_layernorm.h`, `wubu_hyp_posenc.h`, `wubu_hyp_conv1d.h` | **PRESENT-UNWIRED** | No live include. The live model performs Euclidean FFN/norm after tangent-space operations; it has no intrinsic Poincaré FFN, norm, conv, or positional encoding. |
| Hyperbolic MoE and geometric routing | `WuBuMath/include/wubu_hmoe.h:7-14` | **PARTIAL** | `--moe-experts` exists (`src/wubu_main.c:7257-7277`) and `src/wubu_main.c:15` includes the ball-MoE side module; the normal sequence path has no curvature-distinct expert routing. |
| Hyperbolic MLR, Busemann and entailment losses | `WuBuMath/include/wubu_mlr.h`, `wubu_busemann_mlr.h`, `wubu_entail2.h` | **PARTIAL** | Entailment-cone pair loss is wired live behind `--entail-cone-weight/--entail-cone-aperture` (default on, hierarchy spans, CPU+CUDA; [`docs/ENTAILMENT_CONE.md`](ENTAILMENT_CONE.md)). MLR and Busemann output heads remain PRESENT-UNWIRED. |
| Riemannian optimization | `WuBuMath/include/wubu_radam.h:7-17`, `wubu_riemannian_adam.h:6-19` | **PARTIAL** | `--riem-adam` runs `wubu_radam_step` on a one-dimensional curvature parameter (`src/wubu_model.c:9141-9155`). `--riem-embed-adam` (default off) now runs full-vector row-wise Riemannian AdamW on `tok_emb`/untied `lm_w` on CPU and CUDA (`wubu_riem_adamw_rows_step`, `wubu_t_riem_adamw_rows_kernel`); 3-seed CPU pilot neutral, not adopted — see [`docs/RIEMANNIAN_READOUT_ADAM.md`](RIEMANNIAN_READOUT_ADAM.md). |
| Conformal gradient clipping and curvature scaling | `WuBuMath/include/wubu_hclip.h`; `WuBuMath/include/wubu_lrsched.h` | **WIRED** | Live behind `--conformal-lr` (default on, exponent `--conformal-lr-exp`) and `--clip-boundary-invariant` (`--max-tangent-norm`) in `wubu_model_adamw_update_conformal` on CPU and `wubu_t_adamw_kernel` on CUDA; deterministic gate `tests/test_wubu_conformal_opt.c`; matched 3-seed GPU A/B pending (docs/CONFORMAL_LR_BOUNDARY_CLIP.md). |
| HNN++, HGAT, hyperbolic clustering and tree embedding | `WuBuMath/include/wubu_hconv.h:3-10`, `wubu_hgat.h:1-7`, `wubu_htsne.h`, `wubu_tree_embed.h` | **PARTIAL** | Live causal windowed-graph multi-hop message passing is wired at the shared embedding boundary and in ball attention (`--ball-hops`, default 2, CPU+CUDA); the remaining clustering/tree modules stay source-only. See [`docs/MULTIHOP_ATTENTION.md`](MULTIHOP_ATTENTION.md). |
| Flow matching, geodesic ODE, symplectic/leapfrog integration | `WuBuMath/include/wubu_flow_matching.h`, `wubu_geodesic_path.h:7-12`, `wubu_symplectic.h`, `wubu_leapfrog.h` | **PRESENT-UNWIRED** | No call in the live byte-training step. The LLB/LoxoRel side experiments do not make this the default path. |
| Conformal gradient clipping and curvature scaling | `WuBuMath/include/wubu_hclip.h`; `WuBuMath/include/wubu_lrsched.h` | **WIRED** | Tangent clipping is reached at `src/wubu_model.c:9666`; curvature LR scaling is passed into updates at `9718`. |
| HNN++, HGAT, hyperbolic clustering and tree embedding | `WuBuMath/include/wubu_hconv.h:3-10`, `wubu_hgat.h:1-7`, `wubu_htsne.h`, `wubu_tree_embed.h` | **PRESENT-UNWIRED** | No live include/call. These remain standalone source/library constructs. |
| Flow matching, geodesic ODE, symplectic/leapfrog integration | `WuBuMath/include/wubu_flow_matching.h`, `src/wubu_space.c` (`wubu_ball_flow_*`), `wubu_geodesic_path.h:7-12`, `wubu_symplectic.h`, `wubu_leapfrog.h` | **WIRED** | On-manifold ball flow aux is default ON (`--ball-flow-weight/--ball-flow-steps/--ball-flow-noise`) in live CPU+CUDA trainer; Gate FK; matched GPU A/B queued under docs/NOW.md needs-gpu (`docs/BALL_FLOW_MATCHING.md`). |
| Hyperbolic VAE and Poincare KL | `WuBuMath/include/wubu_hvae.h`, `wubu_hvae_kl.h`; `src/wubu_space.c` (`wubu_hvae_*`, `wubu_ball_vae_*`) | **WIRED** | Wrapped-normal ball sampling, conformal-Jacobian log density and closed-form tangent-chart KL; default-ON hidden-state bottleneck (`--ball-vae-weight 0.01`, `--ball-vae-sigma 0.05`) in live CPU+CUDA trainer; Gate EH; GPU A/B queued under docs/NOW.md needs-gpu (`docs/BALL_VAE.md`). |
| Flow matching, geodesic ODE, symplectic/leapfrog integration | `WuBuMath/include/wubu_flow_matching.h`, `src/wubu_space.c` (`wubu_ball_flow_*`), `wubu_geodesic_path.h:7-12`, `wubu_symplectic.h`, `wubu_leapfrog.h` | **WIRED** | On-manifold ball flow aux is default ON (`--ball-flow-weight/--ball-flow-steps/--ball-flow-noise`) in live CPU+CUDA trainer; Gate EF; matched GPU A/B queued under docs/NOW.md needs-gpu (`docs/BALL_FLOW_MATCHING.md`). |
| Quantum, topological, braid and anyon math | `WuBuMath/include/wubu_qpu.h`, `wubu_anyon.h`, `wubu_fibonacci_braid.h`, `wubu_solovay_kitaev.h` | **PRESENT-UNWIRED** | No live model dependency; source-only research library. |
| Signal, image, audio and codec math | `WuBuMath/include/wubu_dct.h`, `wubu_stft.h`, `wubu_yuv420.h`, `wubu_cabac.h`, `wubu_rd_quant.h` | **PARTIAL** | Modality/codec paths exist elsewhere in this tree, including the Omni modules (`src/wubu_main.c:3-4,37-40`), but the G1 text trainer does not use these transforms. |
| Register stacking and packed matrix kernels | `wubu-register-stacking/README.md:401-417`; `WuBuMath/include/wubu_nest_gpt.h` | **WIRED** | Live register packing and quantized layouts are declared at `include/wubu_register.h:4-8,25-105`; model matmul dispatch is at `src/wubu_model.c:101-116`. |
| Tiling, partitioning, SIMD linear algebra and RNG | `WuBuMath/include/wubu_simd.h`, `wubu_parallel.h`, `wubu_rng.h`; current `include/wubu_tiling.h` | **WIRED** | The model calls register-aware tiled GEMM (`src/wubu_model.c:101-116`) and live SIMD kernels; this is performance math, not an accuracy prior. |
| Hive/federation stable-address containers and budgets | `WuBuHIVE/include/wb_hive.h`; `WuBuHIVE/docs/REGISTER_STACKING_MEASURED.md:1-40` | **PARTIAL** | The training host uses its own worker/pool path; the WuBuHIVE stable-address container library is not the tensor allocator of the live LM. Cluster math remains a G2 concern. |
| WuBuCore governance, scoring, gates and Merkle chain | `WuBuCore/src/compass_score/compass_score.h:26-39`, `WuBuCore/src/pennychain/pennychain.h:31-37` | **PRESENT-UNWIRED** | Source-only social/governance math; no path into the language model or its optimizer. |
| Shared input/output manifold decoding | `WuBuMath/include/wubu_hyp_embedding.h`, `wubu_hmlr.h`; live decoder `wubu_geo_logits_fwd/bwd` in `src/wubu_model.c` | **WIRED** | `--geodesic-decode` replaces `lm_head` with `-d_c(exp_0(xf_t), exp_0(emb_w))^2 / tau` over the shared embedding table with a learned positive tau, analytic distance/exp-map gradients and bounded guards; wired in CPU, live decode and CUDA trainer. Tied-Euclidean (`--tie-embeddings`) is the matched control. See `docs/GEODESIC_SHARED_DECODING.md`. |
| Token-level H/E/S curvature routing | `include/wubu_curv_router.h`, `src/wubu_curv_router.c`, `docs/CURVATURE_TOKEN_ROUTER.md` | **PARTIAL** | `--curv-router K` (0/1/2) routes each token residual through top-1/top-2 hyperbolic, Euclidean and spherical branches with learned per-branch curvature, shared Euclidean fallback and a Switch balancing loss, wired CPU+CUDA behind config and default off. Matched-token CPU A/B (seeds 42-44, 2.0M tokens) did not win; see `docs/CURVATURE_TOKEN_ROUTER.md`. |
| Geodesic transport between every layer and shell | `WuBuMath/include/wubu_parallel_transport.h:54-67` | **PARTIAL** | `wubu_curvature_transport_fwd/_bwd` in `src/wubu_space.c` and config flag `layer_transport` (`--layer-transport`, off by default) transport the residual between layer curvatures on the CPU, streaming and CUDA paths; matched CPU A/B was neutral (docs/LAYER_CURVATURE_TRANSPORT.md), GPU A/B pending. |
| Hyperbolic RMSNorm and Poincaré/Riemannian RoPE | `WuBuMath/include/wubu_hyp_posenc.h`, `wubu_hyp_layernorm.h`; live `wubu_model.c` | **PARTIAL** | Live behind `--hyp-rmsnorm` and `--hyp-rope` (CPU + CUDA forward/backward, checkpoint KV, fail-closed old-checkpoint rejection). Matched-token T4 A/B (2.0M tokens, seeds 42-44) negative: norm mean -0.0004 BPC (CI upper +0.0017, ~13% slower), norm+rope +1.9653 BPC; both remain off by default (`docs/MATH_HYP_GEOM.md`). |

Signal, codec, quantum-inspired and register-stacking constructs were deepened at function/equation granularity in [`docs/math/SIGNAL_INVENTORY.md`](math/SIGNAL_INVENTORY.md), with experiment cards in [`research/math_cards_signal.json`](../research/math_cards_signal.json).

## Construct families and completeness

The 279 `WuBuMath` headers group as: hyperbolic/nested geometry (47), signal/video codecs and quantization (28), attention/layers (15), graph/clustering/tree tools (15), quantum/topology (15), optimizers/retractions (13), rotations/quaternions/spheres (12), losses/metrics (10), kernels/linear algebra (6), and supporting runtime/tokenizer/flow/control modules (118). The 148 `src/math` files and all seven design/theory documents were read as the source of the table; the live cross-check searched `src/`, `include/`, `Makefile`, and the CLI help. The decisive gap is not missing low-level primitives — most exist — but missing **live composition** of those primitives into differentiable token-level geometry.

## Kevin Bacon literature map

| Construct | Closest published work | Transferable trick | Local status |
|---|---|---|---|
| Mixture of curvature experts | HELM / HELM-MiCE, [arXiv:2505.24722](https://arxiv.org/abs/2505.24722), [code](https://github.com/Graph-and-Geometric-Learning/helm) | Route tokens to experts with distinct learned curvatures; use geometric router scores and load balancing. | **WIRED (opt-in, not adopted, CPU+CUDA)** via `--curv-moe-experts/--curv-moe-topk` (`src/wubu_curv_moe.c`, `src/wubu_gpu_kernels.cu`, Gate FD). 3-seed matched-token CPU pilot: −0.0739 BPC vs active-matched dense (CI upper −0.0411) but not a Pareto win (resident 0.68% higher) and not significant vs the Euclidean-MoE control (−0.0107); CUDA/CPU parity verified (loss rel ≤ 1.4e-9, param rel ≤ 1e-6); stays disabled ([docs/CURV_MOE_PILOT.md](CURV_MOE_PILOT.md)). |
| Mixed-curvature product spaces | Gu et al., *Learning Mixed-Curvature Representations in Product Spaces* (ICLR 2019), [OpenReview](https://openreview.net/pdf?id=HJxeWnCcF7) | Learn one curvature per factor and use componentwise distances; spherical, hyperbolic and Euclidean factors can coexist. | **PARTIAL** static E/H heads only. |
| Shared input/output geodesic decoding | RiLM, *Parameter-Efficient Language Modeling via Geodesic Decoding*, [arXiv:2609.10305](https://arxiv.org/pdf/2609.10305) | Decode by negative squared geodesic distance between state and the shared token embedding table; remove a separate output matrix. | **MISSING**. |
| Hyperbolic embeddings for LMs | *Hyperbolic Embedding Layers for Language Modeling*, [arXiv:2612.13362](https://arxiv.org/html/2612.13362v1) | Use Riemannian optimization for the hyperbolic embedding parameters while keeping Euclidean Transformer blocks; quantify PPL and predictive entropy. | **PARTIAL**: Poincaré state is live, full Riemannian parameter updates are not. |
| Fully hyperbolic Transformers | HELM-D and HypFormer lineage surveyed in [arXiv:2509.05757](https://arxiv.org/pdf/2509.05757.pdf) | Use hyperbolic RMSNorm, hyperbolic RoPE and intrinsic attention instead of only origin-tangent projections. | **MISSING** for norm/positional encoding. |
| Hyperbolic attention / HNN++ | HNN++ (ICLR 2021) and Lorentz HNN (ACL 2022), [ACL](https://aclanthology.org/2022.acl-long.389.pdf) | Keep similarity and aggregation intrinsic (Poincaré/Lorentz); avoid tangent-space detours that lose curvature. | Ball attention is **PARTIAL/WIRED**; Lorentz attention is source-only. |
| Lorentz / Klein readout | HypLoRA uses the Lorentz model for stable low-rank adaptation, [arXiv:2410.04010](https://arxiv.org/html/2410.04010v1); Klein readout has closed-form midpoint and fast MLR | Lorentz is numerically stable for deep paths; Klein gives closed-form geodesic/readout operations. | **WIRED-DEFAULT-OFF**: `--lorentz-readout` mixes a Lorentz hyperboloid readout with the Poincaré head (`docs/LORENTZ_READOUT.md`); Klein readout is not implemented. |
| Riemannian Adam / AdamW | Bécigneul & Ganea Riemannian Adam; Robust Hyperbolic Learning, [arXiv:2405.13979](https://arxiv.org/pdf/2405.13979) | Parallel-transport moments, use tangent gradients, and test curvature-aware AdamW instead of coordinatewise Euclidean Adam on ball parameters. | **PARTIAL** (one scalar curvature coordinate). |
| Geodesic hierarchy / Poincaré GloVe | Poincaré GloVe, [OpenReview](https://openreview.net/forum?id=Ske5r3AqK7); HiM, [arXiv:2505.18973](https://arxiv.org/pdf/2505.18973v2) | Jointly learn curvature and use hierarchy-aware/geodesic objectives; report per-domain metrics. | **PARTIAL** in loss/distillation, not output geometry. |
| Curvature-adaptive routing | Curvature-Adaptive Transformer, [arXiv:2510.01634](https://arxiv.org/pdf/2510.01634) | Let tokens choose hyperbolic, Euclidean or spherical branches rather than forcing one geometry per layer. | **MISSING**. |
| Hyperbolic scaling/readout | HypTip hyperbolic scaling-law study, [NeurIPS](https://neurips.cc/virtual/2026/poster/148771) | Test the readout independently; hyperbolic readout changes compute-optimal data/parameter tradeoff. | **CANDIDATE**. |

## Ranked experiments by expected BPC gain per engineering cost

The ordering is an engineering prior, **not measured evidence**. Every item requires the matched-token, held-out, seed-controlled GPU A/B in `research/math_cards.json` before adoption.

1. **A/B the already-wired static E/H product head split** (`--product-head-split`). **MEASURED NEGATIVE** — 3 seeds x 2,000,896 tokens from the live Grok checkpoint on a T4: baseline 2.4115 vs split 7.9715 BPC, paired delta +5.5600 (95% CI +5.4886..+5.6314), Pareto NOT A WIN; see `docs/PRODUCT_HEAD_SPLIT_AB.md`. Stays disabled (default 0).
2. **True full-vector Riemannian AdamW/Muon for retained Poincaré parameters.** Existing code only uses Riemannian Adam for one curvature scalar; hooking the tested optimizer into `tok_emb`/`lm_head` is cheaper than new geometry. **Measured (CPU pilot, flag off):** mean paired val BPC +0.0136 (CI [-0.0374, +0.0646]), no domain improved beyond noise; see [`docs/RIEMANNIAN_READOUT_ADAM.md`](RIEMANNIAN_READOUT_ADAM.md).
3. **Geodesic shared input/output decoding.** Reuses the existing vocabulary embeddings and removes a matrix; likely the largest architectural lever, with medium implementation cost and higher risk of early-training instability. Implemented as `--geodesic-decode`; see `docs/GEODESIC_SHARED_DECODING.md` for the matched-token A/B numbers.
4. **Hyperbolic RMSNorm + Poincaré/Riemannian RoPE.** Small parameter cost and a direct hook into every layer; test norm first, then position.
5. **Lorentz readout/state conversion.** Reuses tested WuBuMath operations and gives a numerically stable alternative to Poincaré near the boundary.
6. **Layer-to-layer tangent transport and retraction.** Fixes the current fact that hidden states switch geometry without a parallel update; moderate cost and broad effect.
7. **Curvature-adaptive token routing (H/E/S).** Higher ceiling but higher kernel, routing and load-balance cost; only after readout/norm wins.
8. **Mixed-curvature MoE (HELM-MiCE).** Measured negative at 32k params/2M tokens: beats active-matched dense on BPC but not Pareto-dominant and not significant vs Euclidean-MoE; remains opt-in off ([docs/CURV_MOE_PILOT.md](CURV_MOE_PILOT.md)).
9. **Hyperbolic MLR / Busemann vocabulary head.** Strong prior from hyperbolic classification, but the vocabulary-size cost and log-sum-exp implementation are nontrivial.
10. **SO(4)/quaternion nested shell transitions.** More relevant to G2 merge/nesting; low expected BPC per unit of G1 cost until the preceding readout and transport items are measured.

## Non-claims

No BPC delta is claimed here: the task audited code and literature and created experiment cards. Existing measured findings that remain negative/weak (Poincaré seed-3 loss, per-head curvature no movement, LLB/LoxoRel, Arm5/Arm6) stay reported as such in `docs/POINCARE_ABLATION.md` and `docs/NOW.md`.
## Live geometry invariant audit (G5)

`tests/test_wubu_manifold_ad.c`, `tests/test_wubu_poincare_geom.c` and
`tests/test_hyperbolic_analytics.c` do not exist at HEAD of WuBuPreTrain, so the
gradient/exp/log/transport/curvature invariants they described were re-derived
from closed forms and landed as `include/wubu_geo_audit.h` /
`src/wubu_geo_audit.c` behind `--geo-audit` (default on), the every-N-steps
hook in `src/wubu_model.c` and `src/wubu_gpu_train_loop.c`, the C11 test
`tests/test_wubu_geo_audit.c`, and gate `FE`. The task's `wubu_riem_egrad2rgrad`
name does not exist; the audit targets the real production symbol
`wubu_riem_riemannian_grad`. The GPU parity A/B could not run in the worktree
(no CUDA device, no `data/wubu_train.txt`) and is queued under `## needs-gpu`
in `docs/NOW.md`; numbers and verification are in [`docs/GEO_AUDIT.md`](GEO_AUDIT.md).

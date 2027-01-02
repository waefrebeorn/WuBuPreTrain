# WuBuMath NN/loss/optimizer/scheduler/entropy function inventory

Audit date: 2026-12-30. Scope: all 102 C files under
`/workspace/wubu-sources/WuBuMath/src/{nn,train,model,jax,entropy,io}`
(28 `nn`, 51 `train`, 11 `model`, 6 `jax`, 2 `entropy`, 4 `io`). This is a
function/equation inventory of the owner's math and a live cross-check against
`WuBuPreTrain`; it is not a quality claim. Every BPC/speed/capacity entry is an
engineering prior until the matched-token A/B named in
[`research/math_cards_nn.json`](../../research/math_cards_nn.json) runs.

Status key: **WIRED** = reached by the normal trainer/inference path or a live
CLI flag with forward/backward wiring; **PARTIAL** = a live subset exists, or
the construct is reachable only in a side path; **PRESENT-UNWIRED** =
implementation/tests exist but the live trainer never calls it; **MISSING** =
no equivalent implementation or live operation exists in this tree.

Citation contract: every WuBuPreTrain live-match citation is written as
`` `symbol` `path:line` `` and checked by `tests/test_math_gap_map.py`, which
requires the symbol to occur on the cited line. Tables: 94 data rows total (89
inventory rows in sections 1-4 plus 5 external cross-check rows in section 6),
plus 5 header rows and 5 separator rows.

## Headline findings

- Most named `wubu_hyp_*` NN files are **thin Euclidean stubs with a ball clamp**
  (`wubu_hyp_attention.c:5`, `wubu_hyp_ffn.c:5`, `wubu_hyp_mlr.c:5`,
  `wubu_busemann_mlr.c:4`, `wubu_hyp_layernorm.c:4`). The live model has a much
  stronger Poincare path of its own (`src/wubu_space.c`, `src/wubu_ball_attn.c`,
  `src/wubu_curv_router.c`), so these files are not silent live wins.
- The largest ready-to-wire gaps are **live-trainer composition**, not missing
  primitives: `wubu_curv_moe.c` has checked forward/backward but no live FFN
  caller; `wubu_ball_moe.c` is only called from the `--moe-experts` benchmark;
  `wubu_lr_damped`, `wubu_tangent_flow`, `wubu_ball_barrier` and
  `wubu_curvature_cosine_anneal` are owner math with no live caller.
- Entropy coding (`wubu_ctw_context`, `wubu_cabac_ctx_init`) and the video
  codecs (`quat_codec`, `kseg`, `bframe`, `qflow`) are **not wired into the
  byte-LM trainer**. The live tree uses its own DEFLATE/zlib codec
  (`src/wubu_codec.c`) and BitBall packing (`src/wubu_bitball.c`).
- We stayed honest on D10/D11/D12 and NIAH: nothing in this inventory clears a
  gate; no threshold was loosened.

## 1. Layers and model math (`src/nn` and `src/model`)

| Function or equation | WuBuMath source:line | WuBuPreTrain live match | Status | Expected effect if wired |
|---|---|---|---|---|
| `wubu_linear_forward` / `wubu_hyp_linear` (Euclidean affine) | `src/nn/wubu_nn.c:57`, `src/nn/wubu_hyp_linear.c:2` | `wubu_model_gemm` `src/wubu_model.c:106`; `wubu_fastgemm.c` | **WIRED** (Euclidean), **PARTIAL** (gyrolinear absent) | FP32/BF16 GEMM speed; gyrolinear could change BPC only after geometric parametrization |
| SiLU/GELU/ReLU (`gelu_activation`, `wubu_silu_forward`, `wubu_relu_forward`) | `src/nn/wubu_nn.c:21,79,91,103` | `wubu_swiglu_fwd_simd` `src/wubu_model.c:1302`; `wubu_geglu_fwd` `src/wubu_model.c:1400` | **WIRED** | Activation choice affects BPC and kernel latency |
| `wubu_layer_norm_forward` / `wubu_hyp_layernorm` | `src/nn/wubu_nn.c:147`, `src/nn/wubu_hyp_layernorm.c:4` | `rmsnorm_fwd` `src/wubu_model.c:3783` | **PARTIAL** (Euclidean RMSNorm; no intrinsic Poincare norm) | Intrinsic norm could change L2/laplacian and BPC scaling |
| `wubu_embedding_forward` / `wubu_hyp_embedding` | `src/nn/wubu_nn.c:188`, `src/nn/wubu_hyp_embedding.c:3` | `off_emb` table `src/wubu_model.c:2868`; `wubu_geo_lift_points` `src/wubu_model.c:3623` | **PARTIAL** | Shared ball embeddings could cut parameters and improve rare-token BPC |
| `wubu_softmax`, `wubu_hyp_softmax`, `wubu_cross_entropy_loss` | `src/nn/wubu_nn.c:202,223`, `src/nn/wubu_hyp_softmax.c:3,10` | `wubu_softmax_ce_row_simd` `src/wubu_model.c:1692`; `z_loss` `src/wubu_model.c:7433` | **WIRED** | Core BPC; already vectorized |
| `wubu_mse_loss`, `wubu_bce_with_logits_loss` | `src/nn/wubu_nn.c:244,253` | No LM caller; VHF HSL loss only in WuBuMath (`wubu_vhf_engine.c:694`) | **PRESENT-UNWIRED** (LM) | Modality reconstruction F1/PSNR rather than byte BPC |
| `wubu_clip_grad_norm` | `src/nn/wubu_nn.c:271` | tangent clip `wubu_hclip_tangent` `src/wubu_opt.c:703` | **WIRED** (tangent) / **PARTIAL** (Euclidean norm) | Stability at long context; prevents BPC blowups |
| `wubu_conv2d_forward` / `wubu_group_norm_forward` / `wubu_adaptive_avg_pool2d` | `src/nn/wubu_nn.c:332,387,434` | No byte-LM caller; vision side path | **PRESENT-UNWIRED** | Modality capacity, not G1 text BPC |
| `wubu_mha_forward` (ignores `W_q/W_k/W_v/W_o`, single head) | `src/nn/wubu_nn.c:502` | `wubu_ball_attn_forward` `src/wubu_ball_attn.c:1681`; `wubu_ball_attn_forward` call `src/wubu_model.c:7001` | **PARTIAL** (live replacement is separate) | A real multi-head head path could lower BPC; current file is a stub |
| `wubu_sequential_forward` (fixed 1024 buffer) | `src/nn/wubu_nn.c:583` | `seq_forward_backward_impl` `src/wubu_model.c:5965` (layer loop 6481-7220) | **PRESENT-UNWIRED** | Container bug blocks deep models; not a live path |
| `wubu_hyp_ffn` (ReLU MLP) | `src/nn/wubu_hyp_ffn.c:5` | `wubu_swiglu_fwd_simd` `src/wubu_model.c:7122` | **PARTIAL** (Euclidean FFN) | Intrinsic Moebius FFN could change BPC at equal params |
| `wubu_hyp_attention` / `wubu_hyp_attn_weights` (Euclidean dot/pdist) | `src/nn/wubu_hyp_attention.c:5`, `src/nn/wubu_hyperbolic_attn.c:10` | `wubu_ball_attn_forward` `src/wubu_ball_attn.c:1681` | **PARTIAL** (live ball attention replaces stub) | Geodesic attention bias can improve long-range BPC |
| `wubu_gated_hyp_attn` | `src/nn/wubu_gated_hyp_attn.c:6` | No live caller; attention gate lives in `wubu_ball_attn.c` | **PRESENT-UNWIRED** | Gate could stabilize attention; BPC prior weak |
| `wubu_hyp_linear_attn` (ELU+1 kernel) | `src/nn/wubu_hyp_linear_attn.c:5` | `src/wubu_linear_attn.c:wubu_linear_attn_fwd`, `src/wubu_ball_attn.c:wuba_forward_core` (behind `--linear-attn-mask`, default ON), `src/wubu_gpu_kernels.cu:wubu_t_linattn_fwd_kernel` | **WIRED (ALL-ON default)** | O(T D^2) recurrence, analytic backward, decode state, Gate FQ; GPU A/B queued [`docs/HYP_LINEAR_ATTENTION.md`](../../docs/HYP_LINEAR_ATTENTION.md) |
| `wubu_hyp_posenc` (sin/cos + ball clamp) | `src/nn/wubu_hyp_posenc.c:4` | RoPE in `src/wubu_model.c` attention path | **PARTIAL** | Hyperbolic RoPE could improve long-context BPC (already a card) |
| `wubu_hyp_residual` (Moebius add + project) | `src/nn/wubu_hyp_residual.c:5` | `fast_mobius_add` `src/wubu_model.c:1902`; `wubu_mobius_add_norm2` `src/wubu_model.c:6816` | **WIRED** | Core geometry; affects max_bn2 and stability |
| `wubu_hyp_pool` (Euclidean mean + clamp) | `src/nn/wubu_hyp_pool.c:4` | `wubu_einstein_midpoint_poincare` `src/wubu_space.c:698` | **PARTIAL** (true midpoint exists) | Better pooling for retrieval/consensus, not token BPC |
| `wubu_hyp_mlr` (actually Euclidean softmax) | `src/nn/wubu_hyp_mlr.c:5` | `wubu_geo_logits_fwd` `src/wubu_model.c:3639` (opt-in) | **PARTIAL** | Higher BPC ceiling if MLR margin is used |
| `wubu_busemann_mlr` (Euclidean dot softmax) | `src/nn/wubu_busemann_mlr.c:4` | No live caller | **PRESENT-UNWIRED** | Fast point-to-hyperplane readout could lower readout cost |
| `wubu_hyp_vq` (geodesic codebook lookup) | `src/nn/wubu_hyp_vq.c:4` | No live caller | **PRESENT-UNWIRED** | Memory reduction on embeddings; BPC risk |
| `wubu_hyp_rnn_cell` / `wubu_hyp_gru_step` / `wubu_hyp_lstm_step` | `src/nn/wubu_hyp_rnn.c:4`, `wubu_hyp_gru.c:7`, `wubu_hyp_lstm.c:7` | `wubu_ball_ssm_forward_recurrent` `src/wubu_model.c:7053`; `delta_block_forward` `src/wubu_model.c:4910` | **PARTIAL** (live recurrence is different) | Recurrent state capacity; BPC/local-memory tradeoff |
| `wubu_hyp_conv1d` | `src/nn/wubu_hyp_conv1d.c:3` | `wubu_conv1d_silu_fwd_simd` `src/wubu_model.c:1462` | **PARTIAL** | Local byte mixing; speed/BPC |
| `wubu_hyp_conv2d` | `src/nn/wubu_hyp_conv2d.c:4` | Vision/Omni side paths | **PRESENT-UNWIRED** for G1 | Modality capacity |
| `wubu_hyp_batchnorm` / `wubu_hyp_dropout` | `src/nn/wubu_hyp_batchnorm.c:4`, `src/nn/wubu_hyp_dropout.c:5` | No live LM caller | **PRESENT-UNWIRED** | Stabilization/regularization; weak G1 prior |
| `wubu_init_xavier` / `wubu_init_he` | `src/nn/wubu_init.c:4,9` | `wubu_init` `src/wubu_model.c:3000`; `rng_normal` `src/wubu_model.c:481` | **PARTIAL** | Initialization can reduce steps-to-BPC |
| `wubu_moe_route` (geodesic prototype softmax) | `src/nn/wubu_moe_router.c:6` | `wubu_ball_moe_forward` `src/wubu_ball_moe.c:2026` | **PARTIAL** | Routing / capacity scaling |
| `wubu_nested_transformer` (SO(4) first-4-d rotation) | `src/nn/wubu_nested_transformer.c:7` | `wubu_sphere_stack_init_from_chain` `src/wubu_model.c:11314` behind `--sphere-layers` | **PARTIAL** | Nested shell capacity; G2 merger more than G1 |
| `wubu_hyp_transformer_block` | `src/nn/wubu_hyp_transformer.c:9` | Live blocks `seq_forward_backward_impl` `src/wubu_model.c:5965` | **PRESENT-UNWIRED** | Stub block; not recommend wiring as is |
| `wubu_quat_mul` / `wubu_qpu_forward` | `src/nn/wubu_qpu.c:4,11` | No live caller; `wubu_mp2s.c` has separate quaternion math | **PRESENT-UNWIRED** | Rotation-group capacity; training cost |
| `wubu_ht_forward` (block stack + gyromidpoint pool + prototype head) | `src/model/wubu_htransformer.c:115` | No live caller; live class head absent | **PRESENT-UNWIRED** | Retrieval/classification, not byte-LM BPC |
| `wubu_gpt_init` / `wubu_gpt_forward` / `wubu_gpt_compute_loss` | `src/model/wubu_nest_gpt.c:119,239,425` | `seq_forward_backward_impl` `src/wubu_model.c:5965` | **PRESENT-UNWIRED** | Separate simplified GPT; not a drop-in |
| `wubu_nested_config_image` / `wubu_nested_init` | `src/model/wubu_nested_encoder.c:38,111` | Omni/vision side paths | **PRESENT-UNWIRED** for G1 | Modality compression |
| `poincare_expmap0/logmap0` / `wubu_gaad_encode` / `generate_phi_spiral` / `golden_subdivide` | `src/model/wubu_gaad_encoder.c:27,38,56,77,179` | `wubu_exp_map_zero` `src/wubu_space.c:372`; `wubu_log_map_zero` `src/wubu_space.c:403` | **PARTIAL** | Modality encoding / G6 |
| `wubu_hamilton_encode_procedural` | `src/model/wubu_hamilton_encoder.c:22` | No live caller | **PRESENT-UNWIRED** | Modality latent; no G1 text prior |
| `wubu_beam_*` (sweep canvas/bands) | `src/model/wubu_beam.c:30,104,121,170` | `wubu_flex_infer.c` beam search is different | **PARTIAL** | Inference memory/streaming, not BPC |
| `wubu_canvas_*` / `wubu_extract_vbi` / `wubu_extract_hbi` | `src/model/wubu_canvas.c:27,291,303,317` | Omni canvas side path | **PARTIAL** | Modality layout; G6 |
| `wubu_vhf_encode` / `wubu_vhf_decoder_init` / `vhf_compute_loss` | `src/model/wubu_vhf_audio.c:55`, `wubu_vhf_decoder.c:12`, `wubu_vhf_engine.c:694` | VHF side engine; not byte-LM | **PARTIAL** | Audio/image fidelity and throughput |
| `wubu_mobius_matvec` / `wubu_hyp_tanh` | `src/model/wubu_hyperbolic_conv.c:5,25` | `wubu_mobius_matvec` `src/wubu_space.c:742`; `wubu_fast_tanh_f32_simd` `src/wubu_space.c:2917` | **WIRED** | Core hyperbolic transform; speed and stability |

## 2. Losses, optimizers and schedulers (`src/train`)

| Function or equation | WuBuMath source:line | WuBuPreTrain live match | Status | Expected effect if wired |
|---|---|---|---|---|
| Adam step (`wubu_adam_step`) | `src/train/wubu_adam.c:10` | `wubu_adamw_range_simd` `src/wubu_model.c:1798` | **PARTIAL** (Euclidean) | Standard optimizer; main BPC driver |
| Mixed Euclidean/Riemannian optimizer (`wubu_multi_opt_step`) | `src/train/wubu_multi_opt.c:14` | `wubu_model_adamw_update` `src/wubu_model.c:10367` | **PRESENT-UNWIRED** (module) | Could lower optimization steps if fixed to config curvature |
| Riemannian Adam (`wubu_radam_step`) | `src/train/wubu_riemannian_adam.c:21` | `wubu_radam_step` `src/wubu_space.c:2450`; `wubu_riem_adam_step` `src/wubu_riemann_opt.c:1363` | **PARTIAL** (curvature scalar and opt-in rows) | Riemannian parameter updates; BPC/step |
| Riemannian SGD with momentum (`wubu_sgd_step_hyperbolic`) | `src/train/wubu_riemannian_sgd.c:146` | No live caller; Euclidean SGD in `wubu_opt.c` | **PRESENT-UNWIRED** | Lower memory / higher throughput; BPC risk |
| Gradient clipping (`wubu_grad_clip_norm`) | `src/train/wubu_grad_clip.c:3` | `wubu_hclip_tangent` `src/wubu_opt.c:703` | **WIRED** (tangent clip) | Avoids boundary blowups; BPC stability |
| Cosine/warmup/step schedule (`wubu_lr_cosine`, `wubu_lr_warmup`, `wubu_lr_step`) | `src/train/wubu_lr_schedule.c:4,8,12` | `wubu_lr_warmup_cosine` `src/wubu_opt.c:840` | **WIRED** | Throughput/BPC schedule; no extra params |
| Conformal damped schedule (`wubu_lr_warmup_cosine`, `wubu_lr_damped`, `wubu_lr_schedule_step`) | `src/train/wubu_lrsched.c:14,29,48` | Live schedule has no conformal damping | **PRESENT-UNWIRED** | Boundary-aware LR could lower BPC or steps-to-BPC |
| HSL composite loss (`wubu_compute_loss`) | `src/train/wubu_loss.c:20` | No live LM caller; WuBuMath-only `vhf_compute_loss` | **PARTIAL** (modality) | Image/audio fidelity, not G1 BPC |
| Manifold CLIP geodesic InfoNCE + entailment | `src/train/wubu_manifold_clip.c:46,124,304` | No live LM caller | **PRESENT-UNWIRED** | G6 cross-modal alignment |
| Poincare interpolation / flow (`wubu_poincare_interp`, `wubu_flow_velocity`) | `src/train/wubu_manifold_flow.c:10,19` | No live LM caller | **PRESENT-UNWIRED** | Generative/diffusion modalities |
| Poincare flow matching (`wubu_pf_velocity`, `wubu_pf_step`, `wubu_pf_trajectory`) | `src/train/wubu_pflow.c:51,67,83` | No live LM caller | **PRESENT-UNWIRED** | Diffusion sampling speed/quality |
| Exp/log map flow step (`wubu_fe_step`, `wubu_fe_trajectory`) | `src/train/wubu_flow_exp.c:37,48` | No live LM caller | **PRESENT-UNWIRED** | On-manifold integration; stability |
| Quaternion sphere flow (`wubu_qf_velocity`, `wubu_qf_step`, `wubu_qf_trajectory`) | `src/train/wubu_qflow.c:78,93,107` | No live LM caller | **PRESENT-UNWIRED** | Rotation-latent generation |
| Learned flow model (`wubu_flow_init`, `wubu_flow_project_back`, `wubu_flow_set_learn_curvature`) | `src/train/wubu_flow_matching.c:57,493,571` | No live LM caller | **PRESENT-UNWIRED** | Modality generation |
| Tangent-flow SwiGLU (`wubu_tangent_flow_forward`) | `src/train/wubu_tangent_flow.c:95` | No live caller | **PRESENT-UNWIRED** | Residual modulation; possible BPC gain at low cost |
| Poincare embedding negative sampling (`wubu_pe_train_edge`) | `src/train/wubu_poincare_emb.c:49` | No live caller | **PRESENT-UNWIRED** | Token/KG embedding, not LM BPC direct |
| Hyperbolic autoencoder (`wubu_hae_encode`, `wubu_hae_decode`, `wubu_hae_recon_mse`) | `src/train/wubu_hae.c:64,77,88` | No live caller | **PRESENT-UNWIRED** | Modality bottleneck / G6 |
| Hyperbolic analogy (`wubu_ha_analogy`) | `src/train/wubu_hanalogy.c:46` | No live caller | **PRESENT-UNWIRED** | Retrieval / interpretability |
| Hyperbolic bandit (`wubu_hb_select`, `wubu_hb_update`) | `src/train/wubu_hbandit.c:48,67` | No live caller | **PRESENT-UNWIRED** | Controller exploration, not BPC |
| Hyperbolic logistic regression (`wubu_hlr_train`) | `src/train/wubu_hlogreg.c:51` | No live caller | **PRESENT-UNWIRED** | Classifier baseline |
| Hyperbolic PPO (`wubu_hp_surrogate`) | `src/train/wubu_hppo.c:43` | Live RL in `src/wubu_hyper_rl.c` uses another path | **PARTIAL** | G1 agentic/RL |
| Hyperbolic experience replay (`wubu_rp_add`, `wubu_rp_sample`) | `src/train/wubu_hreplay.c:39,57` | No live caller | **PRESENT-UNWIRED** | Agent memory, not BPC |
| Hyperbolic SupCon (`wubu_hsc_loss`) | `src/train/wubu_hsupcon.c:31` | No live caller | **PRESENT-UNWIRED** | Contrastive representation |
| Hyperbolic TD (`wubu_htd_step`) | `src/train/wubu_htd.c:30` | No live caller | **PRESENT-UNWIRED** | RL value manifold |
| Hyperbolic VAE KL (`wubu_hvae_kl_estimate`) | `src/train/wubu_hvae_kl.c:39` | No live caller | **PRESENT-UNWIRED** | Modality VAE |
| Hyperbolic TransE KG (`wubu_kg_score`, `wubu_kg_train_epoch`) | `src/train/wubu_kgtrans.c:52,75` | No live caller | **PRESENT-UNWIRED** | Knowledge graph, G7 |
| Learned InfoNCE temperature (`wubu_tl_infonce`) | `src/train/wubu_temp_learn.c:25` | No live caller | **PRESENT-UNWIRED** | Cross-modal alignment |
| Hashed text encoder (`wubu_text_encode`) | `src/train/wubu_text_encoder.c:46` | No live caller | **PRESENT-UNWIRED** | G6 caption features |
| Pair dataset (`wubu_pairdata_init`) | `src/train/wubu_pairdata.c:29` | No live caller | **PRESENT-UNWIRED** | G6 synthetic alignment |
| Q-controller adaptive LR (`wubu_q_controller_choose_action`, `_update`) | `src/train/wubu_q_controller.c:37,73` | Live schedule is static | **PRESENT-UNWIRED** | Online LR tuning; BPC/steps |
| Keyframe selection (`wubu_kf_select`) / DP segmentation (`wubu_seg_optimal`) | `src/train/wubu_keyselect.c:25`, `wubu_kseg.c:61` | No live LM caller | **PRESENT-UNWIRED** | Video compression |
| Scene cut / GOP / rate allocation (`wubu_sc_classify`, `wubu_qr_allocate`, `wubu_go_encode`) | `src/train/wubu_scene_cut.c:22`, `wubu_quat_rate.c:33`, `wubu_gop_opt.c:34` | No live LM caller | **PRESENT-UNWIRED** | Video bitrate / resilience |
| B-frame / final quaternion codec / zlib codec | `src/train/wubu_bframe.c:22`, `wubu_qc_final.c:22,80`, `wubu_qc_zlib.c:22,43,125` | Live DEFLATE `src/wubu_codec.c`; BitBall `src/wubu_bitball.c` | **PARTIAL** (live codec is separate) | Disk/memory, not G1 BPC |
| Quaternion codec v2/v3 and codec improvement | `src/train/wubu_codec_v2.c:23`, `wubu_qc_v3.c:34`, `wubu_qc_improve.c:23` | No live LM caller | **PRESENT-UNWIRED** | Video rate/distortion |
| Latent quantization (`wubu_latent_compress`, `wubu_latent_decompress`) | `src/train/wubu_latent_codec.c:79,145` | No live LM caller | **PRESENT-UNWIRED** | Latent memory/disk |
| Learned image codec | `src/train/wubu_learned_codec.c:154,321,431,902` | No live LM caller | **PRESENT-UNWIRED** | Modality PSNR / compression |
| Rate-distortion mode decision / curve | `src/train/wubu_rdomode.c:37`, `wubu_rd_curve.c:16,37,58` | No live LM caller | **PRESENT-UNWIRED** | Codec Pareto |
| Bellman operator | `src/train/wubu_bellman.c:22,35` | No live LM caller | **PRESENT-UNWIRED** | RL value consistency |
| Checkpoint helpers | `src/train/wubu_checkpoint.c:5,12` | `wubu_save` `src/wubu_model.c:15350` | **PARTIAL** | Serialization speed/disk |

## 3. Entropy coding and IO (`src/entropy`, `src/io`)

| Function or equation | WuBuMath source:line | WuBuPreTrain live match | Status | Expected effect if wired |
|---|---|---|---|---|
| CABAC context init `p(qp,slice,ctx)` | `src/entropy/wubu_cabac_ctx_init.c:4` | No live caller | **PRESENT-UNWIRED** | Video/codec bitrate |
| CTW bit-context tree (`wubu_ctw_update`, `wubu_ctw_prob`) | `src/entropy/wubu_ctw_context.c:31,45` | No live caller | **PRESENT-UNWIRED** | Weight/checkpoint compression; potential disk Pareto win |
| Config key/value store (`wubu_config_set/get`) | `src/io/wubu_config.c:5,21` | Live CLI parser `main` `src/wubu_main.c:5431` | **PARTIAL** | Build/serve flexibility |
| Arena pool (`wubu_pool_alloc`) | `src/io/wubu_pool.c:6` | `wubu_scratch_alloc` `src/wubu_model.c:506`; `wubu_scratch_reserve` `src/wubu_model.c:517` | **PARTIAL** | Resident-memory floor |
| Profiler (`wubu_profile_record`, `wubu_profile_print`) | `src/io/wubu_profiler.c:3,7` | Live timing in `src/wubu_model.c` | **PARTIAL** | Speed measurement |
| Byte tokenizer (`wubu_tokenize`, `wubu_detokenize`) | `src/io/wubu_tokenizer.c:3,8` | Live byte-LM token loop | **WIRED** | Tokenization overhead |

## 4. JAX/IR/SIMD support (`src/jax`)

| Function or equation | WuBuMath source:line | WuBuPreTrain live match | Status | Expected effect if wired |
|---|---|---|---|---|
| MLP/MiniGRU policy forward/backward | `src/jax/jax_nn.c:21,68,117,368,451` | No live LM caller | **PRESENT-UNWIRED** | RL policy support |
| Adam/Muon/SGD/clip/decay | `src/jax/jax_opt.c:18,48,81,97,154` | `wubu_model_adamw_update` `src/wubu_model.c:10367`; `wubu_muon_config_default` `src/wubu_model.c:10629`; `wubu_muon_post_fused` `src/wubu_opt.c:2002` | **PARTIAL** | Optimizer speed/quality |
| Lax elementwise/reduction/attention/RMSNorm/top-k | `src/jax/jax_lax.c:22,275,469,629` | `wubu_softmax_ce_row_simd` `src/wubu_model.c:1692`; `src/wubu_opt.c` | **PARTIAL** | Kernel speed; no new math |
| Jaxpr IR + reverse pass (`jax_ir_backward`) | `src/jax/jax_ir.c:110,298` | No live caller | **PRESENT-UNWIRED** | Autodiff tooling, not a direct BPC lever |
| SIMD softmax/CE/layernorm/RMSNorm | `src/jax/jax_simd.c:32,54,71,89,117` | `wubu_softmax_ce_row_simd` `src/wubu_model.c:1692`; `rmsnorm_fwd` `src/wubu_model.c:3783` | **PARTIAL** | Throughput and memory layout |
| Arena/RNG/tensor zero/randn | `src/jax/jax_arena.c:26,33,70` | `wubu_scratch_alloc` `src/wubu_model.c:506`; `wubu_splitmix64` `src/wubu_model.c:151` | **PARTIAL** | Memory / reproducible initialization |

## 5. What is genuinely missing

- A live differentiable **Poincare RMSNorm** or intrinsic **Poincare FFN/conv/attention**
  path. The live model uses tangent-space Euclidean layers plus ball rounding;
  the WuBuMath `wubu_hyp_*` files are largely Euclidean stubs and are not a
  drop-in substitute.
- Live token-level **Poincare MLR/Busemann** readout (only opt-in geodesic
  shared decoding exists at `src/wubu_model.c:3268`).
- **CTW/CABAC entropy coding in the live model path**; the current live codec
  is DEFLATE/zlib (`src/wubu_codec.c`) and BitBall quantization
  (`src/wubu_bitball.c`), not an adaptive arithmetic coder over weights or
  tokens.
- A **live-trainer Mixture-of-Curvature Experts** or **Ball-MoE** path. The
  implementations are in `src/wubu_curv_moe.c` / `src/wubu_ball_moe.c`, with
  forward/backward/tests, but the byte-LM sequence FFN never calls them.
- **Conformal-damped LR scheduling**, **ball barrier loss**, and a live
  **curvature cosine anneal**; owner helpers exist in `src/wubu_space.c` and
  `WuBuMath/src/train/wubu_lrsched.c` with no trainer caller.

See [`research/math_cards_nn.json`](../../research/math_cards_nn.json) for the
ranked, matched-token GPU A/B plans (existing owner math first).

## 6. External cross-check (keenable, 2026-12-30)

These are concrete tricks checked against recent work; no external result is
claimed as a measured WuBu gain here.

| Source | Concrete trick used in the cards |
|---|---|
| [HELM: Hyperbolic LLMs via Mixture-of-Curvature Experts](https://arxiv.org/html/2505.24722) | Per-expert learned curvature, top-k geometric routing, auxiliary load balancing — informs `curv-moe-live-ffn`. |
| [hyperbolix: Hyperbolic Deep Learning in JAX](https://arxiv.org/pdf/2609.28248) | Poincare gyro-RMSNorm and hyperbolic vector quantization modules — the VQ packing recipe informs `hyp-vq-packed-readout`. |
| [Hyper++: Understanding and Improving Hyperbolic Deep RL](https://arxiv.org/pdf/2512.14202) | RMSNorm on the final encoder output and hyperboloid stability — background for norm/readout cards, not a default change. |
| [Hyperbolic Embedding Layers for Language Modeling](https://arxiv.org/html/2612.13362) | Riemannian Adam for hyperbolic parameters while keeping a Euclidean Transformer backbone — informs `riem-adam-all-matrices`. |
| [Geoopt: Riemannian Optimization in PyTorch](https://arxiv.org/html/2005.02819v5) | Tangent-space moment updates, parallel transport and retraction contracts — implementation checklist for the Riemannian optimizer cards. |


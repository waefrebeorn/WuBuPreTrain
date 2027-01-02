# All WuBu designs on by default

Status: `ALL-ON` default configuration as of 2026-12-31 (user order: BPC is
reported, not a keep/drop gate). Every model-level geometric design below is
enabled in `wubu_preset()` (`src/wubu_model.c`), so the CPU trainer, the live
`wubu_step_token` path and the CUDA trainer all read the same
`WuBuConfig` defaults. Previously measured A/B numbers are kept here as
reported evidence, not as a gate.

## Model config defaults

| Design | Flag / config field | Default | CPU+CUDA wiring | Previously measured A/B (reported, not gating) |
|---|---|---|---|---|
| Packed f16 register tiled GEMM + branchless f16 ladder | `--f16-register` / `--no-f16-register` / `f16_register` | ON (`1`) | CPU tiled GEMM (`tcfg.use_register_f16`, `wubu_reg_pack4_f16`/`wubu_reg_dot_f16` fast ladder); CUDA trainer has no register-stack consumer, config KV round-trips | f16 GEMM matches its f16-rounded reference to 1e-5 and stays within 1e-3 of f32 GEMM (`tests/test_wubu_tiling.c`, `docs/REGISTER_KERNELS.md`); ladder all-2^32 exact vs careful; CPU A/B queued under `docs/NOW.md` (`docs/REGISTER_KERNELS.md`) |
| Mixed-curvature product head split | `--product-head-split` / `product_head_split` (Euclidean head curvature `--product-euc-curv` / `product_euc_curv`, default `1e-9`) | ON (`1`) | attention head readout, CPU+CUDA | 3-seed T4: 2.4115 -> 7.9715 BPC (`docs/PRODUCT_HEAD_SPLIT_AB.md`) — **invalidated 2027-01-01**: Euclidean heads used the Poincare `sqrt_c`, `c_h` was hardcoded, split `d_c_h` leaked into alpha, and `--product-head-split 0` could not reset a resumed split; fixed, GPU rerun queued in `docs/NOW.md` |
| Riemannian AdamW on embedding/readout rows | `--riem-embed-adam` / `riem_embed_adam` | ON (`1`) | optimizer row step CPU+CUDA | mean paired +0.0136 BPC, CI [-0.0374,+0.0646] (`docs/RIEMANNIAN_READOUT_ADAM.md`) |
| Riemannian SGD on retained ball rows | `--ball-optimizer rsgd` / `ball_optimizer` (momentum `--rsgd-momentum`, clip `--rsgd-max-grad-norm`) | ON (`1`); control `--ball-optimizer adamw` (`0`) | emb/bigram/untied readout row step CPU+CUDA, momentum in `opt_m` | Gate DF; GPU A/B queued in `docs/NOW.md` (`docs/BALL_OPTIMIZER_RSGD.md`) |
| Riemannian AdamW on layer ball matrices | `--riem-adam-matrices` / `riem_adam_matrices` | ON (`1`); control `--no-riem-adam-matrices` | layer attention/FFN matrices, CPU+CUDA | GPU A/B queued in `docs/NOW.md` (`docs/RIEMANNIAN_MATRIX_ADAM.md`) |
| Geodesic shared input/output decoding | `--geodesic-decode` / `geodesic_decode` | ON (`1`) | replaces `lm_head`, CPU+CUDA | mean paired +0.0083 BPC, CI [0.0040,0.0126]; latency 0.56 -> 0.91 s/tok (`docs/GEODESIC_SHARED_DECODING.md`) |
| Hyperbolic RMSNorm | `--hyp-rmsnorm` / `hyp_rmsnorm` | ON (`1`) | every layer, CPU+CUDA | mean -0.0004 BPC (CI upper +0.0017), ~13% slower (`docs/MATH_HYP_GEOM.md`) |
| Hyperbolic Poincare/Riemannian RoPE | `--hyp-rope` / `hyp_rope` | ON (`1`) | per-head attention, CPU+CUDA | norm+rope +1.9653 BPC (`docs/MATH_HYP_GEOM.md`) |
| Per-level low-rank tangent flow field | `--tangent-flow` / `tangent_flow` | ON (`1`, rank 8, gain 1.0) | level processing before inter-level transition, CPU+CUDA | GPU A/B queued in `docs/NOW.md` (`docs/TANGENT_FLOW_FIELD.md`) |
| Layer-to-layer curvature transport | `--layer-transport` / `layer_transport` | ON (`1`) | residual stream CPU; composes with Huginn and K>1 looped slots (CUDA trainer rejects Huginn and K>1) | 3-seed neutral, latency +1-55% (`docs/LAYER_CURVATURE_TRANSPORT.md`) |
| Learned SO(d) nest transition | `--nest-transition` / `nest_transition` | ON (`1`, learned rotation) | per-slot residual CPU; composes with Huginn and K>1 looped slots (CUDA trainer rejects Huginn and K>1) | A/B kept as evidence only (`docs/NEST_TRANSITION.md`) |
| Level descriptor `ld_i` + spread `sigma_i` | `--nest-descriptor` / `nest_descriptor` | ON (`1`); control `--nest-descriptor-control` (`2`) | per-slot context add + next tangent lift, CPU+CUDA | gate EH; GPU A/B queued in `docs/NOW.md` (`docs/NEST_DESCRIPTOR_SPREAD.md`) |
| Learnable nest boundary points (Eq. 2) | `--nest-boundary` / `nest_boundary`, `--nest-boundary-k` / `nest_boundary_k` | ON (`1`, K=3; K=0 same-param control) | per-slot residual after nest rotation, CPU + CUDA trainer; checkpoint KV/tensor | GPU A/B queued in `docs/NOW.md` needs-gpu (`docs/NEST_BOUNDARY_POINTS.md`) |
| Curvature token router (H/E/S) | `--curv-router 2` / `curv_router` | ON (`2`) | dedicated per-layer router block, CPU+CUDA | 3 seeds, 2M tokens: no win (`docs/CURVATURE_TOKEN_ROUTER.md`) |
| Mixed-curvature MoE FFN | `--curv-moe-experts 2` / `curv_moe_experts` (+ `--curv-moe-hidden F`) | ON (`2`, top1) | FFN experts, CPU+CUDA | -0.0739 BPC vs dense, Pareto false; -0.0107 vs Euclidean MoE (`docs/CURV_MOE_PILOT.md`) |
| Shell curvature ladder | `--shell-scale PHI --shell-spread-lambda 1.0` / `shell_scale`, `shell_spread_lambda` | ON (`PHI`, `1.0`) | curvature init + ladder spread/floor objective, CPU+CUDA | overall -0.0003 BPC CPU; GPU A/B queued under docs/NOW.md needs-gpu (`docs/SHELL_CURVATURE_LADDER.md`) |
| Poincare entailment-cone aux loss | `--entail-cone-weight 0.05 --entail-cone-aperture 0.5` / `entail_cone_weight`, `entail_cone_aperture` | ON (`0.05`, `0.5`) | hierarchy-span pair loss + analytic backward, CPU+CUDA | regression contract passes; GPU A/B queued in `docs/NOW.md` (`docs/ENTAILMENT_CONE.md`) |
| Lorentz hyperboloid readout | `--lorentz-readout` / `lorentz_readout` | ON (`1`) | mixed logits, CPU+CUDA | mean paired +0.0009 BPC (`docs/LORENTZ_READOUT.md`) |
| Nested multi-ball SSM | `--nested-balls 2` / `nested_balls` | ON (`2`) | per-layer nested SSM, CPU+CUDA | paired +0.00007 BPC, latency regression (`docs/NESTED_MULTIBALL_SSM.md`) |
| Hybrid Ball-SSM layers | `--ssm-layers` / `ssm_mask` | ON (all layers) | ball SSM path, CPU+CUDA | WIRED (`docs/WAVE9C_BALL_SSM.md`); contiguous/interleaved mask + DeltaNet sweep harness `scripts/wubu_ssm_attn_schedule_ab.py`, GPU A/B queued in `docs/NOW.md` needs-gpu (`docs/SSM_ATTN_LAYER_SCHEDULE.md`) |
| LLB interior integrator | `--llb` / `llb` | ON (`1`) | hyperbolic head integrator, CPU+CUDA | +0.1029 BPC overall (`docs/LLB_PILOT.md`) |
| Ball-linsep shell router | `--shell-router` / `shell_router` | ON (`1`) | fitted-table hook; the live step counts fitted-table hits vs no-table skips (`wubu_model_shell_router_hits/skips`) | synthetic exact; real embeddings 0.446 vs LM head 0.719 (`docs/BALL_LINSEP_SHELL_ROUTER.md`) |
| Mobius projection head | `--mobius-proj` / `mobius_proj` | ON (`1`) | head readout, CPU+CUDA | WIRED (`docs/MATH_GAP_MAP.md`) |
| Einstein midpoint readout | `--einstein-readout` / `einstein_readout` | ON (`1`) | head consensus, CPU+CUDA | WIRED (`docs/MATH_GAP_MAP.md`) |
| MP-2S optimizer | `--mp2s` / `mp2s` | ON (`1`) | hidden 2D matrix step composed with AdamW | negative same-seed result (`docs/MP2S_PILOT.md`) |
| Epsilon-Loxo-Rel transport | `--loxorel` / `loxorel` | ON (`1`) | attention causal transport | -0.096 BPC, ~2x latency (`docs/NOW.md`) |
| Huginn fixed-point loop training | `--huginn` / `huginn` | ON (`1`, auto-off if `n_layers<3 \|\| n_loops<2`) | recurrent loop; effective state reported via `WuBuModel.huginn_active` + stderr warning | mixed axes, not adopted (`docs/HUGINN_MEDIUM_FOLLOWUP.md`) |
| Attention entropy collapse guard | `--attn-entropy-floor` / `attn_entropy_floor` | ON (`-1` = auto `0.1*log(attn_window)` nats, weight `0.01`) | attention forward/backward + CUDA reduction kernel | CPU smoke + deterministic tests pass; GPU A/B pending (`docs/ATTN_ENTROPY_COLLAPSE_GUARD.md`) |
| sigmaReparam attention spectral cap | `--attn-specnorm` / `attn_specnorm` (iters `--attn-specnorm-iters`) | ON (`2.0`, 8 iterations; `0` = matched control) | post-optimizer projection on live `W_q`/`W_k`, CPU + CUDA power iteration | Gate FO (26/0) + CPU smoke; GPU A/B queued (`docs/ATTN_ENTROPY_COLLAPSE_GUARD.md`) |
| Causal windowed-graph multi-hop attention | `--ball-hops` / `ball_hops` | ON (`2`, edge window 1, tau 0.5) | embedding-boundary graph block + ball-attention hook, CPU+CUDA | deterministic propagation 55/55; GPU A/B queued under `docs/NOW.md` (`docs/MULTIHOP_ATTENTION.md`) |
| Conformal LR damping | `--conformal-lr` / `conformal_lr` | ON (`1`, exp `1.0`) | AdamW segments CPU+CUDA (`wubu_adamw_range_conformal`, `wubu_t_adamw_kernel`) | GPU A/B pending (`docs/CONFORMAL_LR_BOUNDARY_CLIP.md`) |
| Boundary-invariant tangent clip | `--clip-boundary-invariant` / `clip_boundary_invariant` | ON (`1`, `--max-tangent-norm 2.0`) | AdamW segments CPU+CUDA | deterministic test green; GPU A/B pending (`docs/CONFORMAL_LR_BOUNDARY_CLIP.md`) |
| Poincare-ball InfoNCE/SupCon auxiliary loss | `--ball-infonce-weight 0.05 --ball-infonce-temp 0.2 --ball-infonce-stride 8` | ON (`0.05`, `0.2`, `8`) | final RMSNorm states, CPU+CUDA | deterministic gate EH passes; GPU A/B queued (`docs/BALL_INFONCE.md`) |
| On-manifold ball flow matching aux | `--ball-flow-weight` / `ball_flow_weight` | ON (`0.02`, steps 4, noise 0.05) | hidden-state aux, CPU+CUDA | A/B queued under docs/NOW.md needs-gpu (`docs/BALL_FLOW_MATCHING.md`) |
| Power-tower iterated-log radial positional encoding | `--radial-tower 1` / `radial_tower`, `radial_tower_levels` | ON (`1`, levels `4`); `2` = learned positional-embedding control, `0` = off | token input of the nested stack, CPU+CUDA (backward, checkpoint KV + tensors) | UNMEASURED; GPU A/B queued under docs/NOW.md needs-gpu (`docs/RADIAL_TOWER.md`) |
| Gyromidpoint ball-attention value aggregation | `--ball-attn-agg gyromid\|tangent` / `attn_agg` | ON (`1` gyromid; `0` keeps the tangent control) | attention value aggregation, CPU+CUDA | wired + FD gate EJ; GPU A/B queued under `docs/NOW.md` needs-gpu (`docs/BALL_ATTN_AGG.md`) |
| Hyperbolic VAE bottleneck + Poincare KL | `--ball-vae-weight` / `ball_vae_weight`, `--ball-vae-sigma` / `ball_vae_sigma` | ON (`0.01`, sigma `0.05`) | final hidden-state reparameterization + KL, CPU+CUDA | A/B queued under docs/NOW.md needs-gpu (`docs/BALL_VAE.md`) |
| Fused 2x2 complex block query projection | `--complex-block 0|1` / `complex_block` | ON (`1`) | ball-attention query projection residual, CPU+CUDA | parity gate FP 13/0; GPU A/B queued in `docs/NOW.md` (`docs/COMPLEX_BLOCK_GEMM.md`) |
| Causal ELU+1 linear attention layer | `--linear-attn-mask` / `linear_attn_mask` | ON (all layers, mask `0xFFFFFFFF`) | replaces the causal-window ball-attention core on selected layers, CPU+CUDA + decode state, checkpoint KV | analytic backward + causality + W<=16 parity Gate FQ (130/0); GPU A/B queued in `docs/NOW.md` (`docs/HYP_LINEAR_ATTENTION.md`) |
| Dual-nested spatio-temporal WuBu nest (WuBu-S + WuBu-T) | `WuBuOmniUnifyCfg.st_nest` / `st_nest` | ON (`1`) | multimodal omni live path (video + audio frame latents), C11 + CUDA level kernels | CPU synthetic slice: next-frame MSE 0.176616 vs 0.175043 control (not a win); real-slice GPU A/B queued (`docs/ST_NEST.md`) |

`curv_router` and `curv_moe_experts` used to be rejected together because both
lived in the trailing rows of the FFN gate matrix. The router now has its own
per-layer parameter block (`lo_curv_router`), so both paths are active at the
same time.

## Side modules wired into the live interface

| Design | Flag / entry point | Status | Notes |
|---|---|---|---|
| Hebbian fast weights + SHA-256 hash-chained update ledger | `--continual-hebb`, `--continual-ledger` | WIRED (unified live training flow + continual trainer) | default ON after each `--train`: bounded Poincare fast weights learned from the corpus, strict canary BPC improvement required (equal BPC rolls back; canary is the corpus tail, held out only from fast-weight learning), tainted windows skipped, one hash-chained ledger row appended and anchored (`<save>.hebb`, `<save>.hebb.ledger`, or `--continual-hebb-path` / `--continual-ledger`); a ledger/anchor write failure fails the run; support recall 8/8 (`docs/HEBBIAN_FAST_WEIGHTS.md`) |
| On-policy self-distillation continual update (SDFT + iSDFT) | `--continual-update isdft` (default; `sdft`/`sft` selectable) | WIRED (continual trainer CPU, live chat/live/interactive + gated trace interactions) | ICL-probe auto-fallback to SFT; 3-seed rung-0 sequential eval loses to SFT, still enabled (`docs/CONTINUAL_LEARNING.md`) |
| HyperRL GRPO/RLVR reward shaping | `--hyper-rl` | WIRED (unified live training flow default ON after `--train`; `--no-hyper-rl` disables) | geodesic potential + weakest-link objective, verifier reward, KL anchor; standalone `--hyper-rl` stage still available (`docs/HYPER_RL.md`) |
| Poincare-ball memory index (tree embed + hyperbolic k-means + kNN) | `--kv-recall --ball-memory-index <passages.txt>` | WIRED (retrieval subsystem, flag-gated like `--kv-recall`) | Live model encodes passages; deterministic 79-check gate `tests/test_ball_memory.c`; GPU factual-recall A/B queued in `docs/NOW.md` (`docs/BALL_MEMORY_INDEX.md`) |
| WuBuHiveStore fast path (sorted block index, broadword skip scan, validate/clear_with) | `--hive-store-fast` (default ON; `--no-hive-store-fast` control; `--hive-store-max-block-cap`) | WIRED (CPU + CUDA trainers call `wubu_compute_hive_init_ex`) | 100k-slot drop 77.8 ns -> 9.65 ns (8.06x), `test_wubu_hive_store` 100048/0; GPU A/B queued in `docs/NOW.md` (`docs/HIVE_STORE_FAST.md`) |

## Composition audit (2026-12-31)

Flags that were ON in `wubu_preset()` while execution was skipped in the
combined default path, and how they are now composed:

- `layer_transport` and `nest_transition` were gated off whenever `huginn=1`
  or `n_loops>1`. They now run on the CPU path in every slot schedule
  (`wubu_seq_forward_backward`, `wubu_step_token`, live CPU trainer) with
  per-slot pre-state sized `S_total*T*D` so Huginn detached chains cannot
  overflow the buffer. The CUDA trainer still fails closed
  (`wubu_cuda_trainer_config_supported`) for `huginn != 0` and `n_loops > 1`,
  so the combined all-on default model (Huginn + K>1) is **CPU-only** until the
  CUDA layer loop grows multi-slot Huginn support. CUDA does run transport and
  nest forward/backward kernels for the configs it accepts (single pass,
  `huginn == 0`, `n_loops == 1`).
- `nest_transition` defaulted to `0`. It is now `1` (learned SO(d) rotation)
  and receives non-zero gradients through the composed path
  (`tests/test_all_designs_compose.c`).
- `mp2s` was cleared unless `opt_type == MP2S`; it now owns the six hidden
  matrices while AdamW keeps the rest (`use_mp2s` in `apply_optimizer_update`,
  `wubu_model_mp2s_ensure` in both train entry points). The composition test
  proves under Huginn + K>1 that no non-owned parameter moves and that AdamW
  with `muon_active` skips the six matrices.
- Hebbian fast weights + hash-chain ledger and HyperRL only ran in standalone
  modes. They now run by default after every `--train` completion; the Hebbian
  commit requires a **strict** canary BPC improvement (`bpc_after < bpc_before`,
  equal BPC rolls back) and is taint-filtered; the canary is the corpus tail,
  held out only from fast-weight learning. Ledger append + head anchor are
  verified by re-reading the file and a failed write fails the run instead of
  being ignored. HyperRL keeps its KL anchor and verifier verdict.
- CUDA still fails closed (`wubu_cuda_trainer_config_supported`) for configs it
  cannot execute; the supported L-layer path runs transport and nest
  forward/backward kernels.
- Live streaming parity (`wubu_step_token` vs `wubu_seq_logits`) restored under
  the all-on defaults: the streaming path now advances the per-layer Ball-SSM
  recurrence (single ball and nested multi-ball) instead of running attention on
  SSM layers, applies the causal multi-hop graph block at the embedding
  boundary, uses hyp-RMSNorm on the FFN input, matches the Euclidean product
  head exp-map scale and passes a curvature-MoE cache (it previously passed
  `NULL`, silently skipping the FFN).  Streaming parity measured `1.49e-8`
  (`test_omni_bridge` at merged HEAD).
- Physics-scale FFN growth/shrink copies every post-FFN design block (SSM,
  curvature router/MoE, SO(d) nest rotation) and distributes added width per
  MoE expert so `GROW_FFN` stays function-preserving (`max_logit_delta < 1e-4`).
- `wubu_seq_last_token_loss_grad` (RLVR/GRPO policy gradient) skips the
  training-only ball-flow and entailment-cone auxiliary losses, keeping the
  action-likelihood gradient clean.

## Layer-family growth with all designs enabled

`wubu_scale_nest_ball()` copies every per-layer block, including nested SSM,
curvature router, MoE prototypes/curvatures, MLP attention, nest rotation and
the nest descriptor. The inserted shell is function-preserving: its
FFN/MoE/attention outputs and SSM drive are neutralized, its curvature-router
gain is zero, its tangent flow/nest rotation/nest descriptor are re-initialised
to identity (the descriptor context is zero, and its sigma is copied from the
previous shell so the following slot's tangent beta is unchanged), and the old
coda keeps the final slot. Growing a 2-layer looped model sets
`loop_all_layers=1` so the loop schedule remains the exact extension of the
original 2-layer schedule. Curvature-floor-dependent parameters and
layer-indexed SSM bits are remapped to the destination slots.

FFN width growth (`--family-target-ff`) grows each curvature-MoE expert slice in
place (gate/up rows and the down block keep their expert boundaries); the extra
rows get zero down columns, so widening stays function-preserving
(`growth_logits_max_abs = 0`) under all-on defaults. Gate G checks this after
the layer-family round-trip.

## Layer-family growth parity fix (2027-01-02)

Gate G had been failing on main because the copied trained nest-descriptor block
of the inserted shell was left in place: it adds its context vector to the
residual stream after the layer (no output projection in between) and feeds its
sigma to the next slot's tangent beta, so the "identity" shell actually changed
the logits (`growth_logits_max_abs` 4.5e-02 > 1e-4) and the guard rolled the
growth back. `wubu_scale_nest_ball()` now zero-initialises the inserted shell's
nest descriptor and copies the previous shell's sigma raw into it so the
following slot keeps its tangent beta. Measured on the Gate G smoke checkpoint:
`growth_logits_max_abs` 4.514e-02 -> 2.38e-07 (2L/2K -> 3L/2K), shrink back
3L/2K -> 2L/2K ok, FFN widen parity 0.00e+00.
`tests/test_physics_scale.c` (`test_exact_growth`) now poisons the coda's
nest-descriptor block before growing so a regression in the neutralisation
fails the parity check.

## Verification

- `make -j2 wubu-fast` builds cleanly with the all-on defaults.
- `./scripts/check_all_headers.sh` passes.
- `make test_all_designs_compose && ./test_all_designs_compose` proves the
  combined default forward, nest gradient, transport/nest toggles, `wubu_step_token`,
  MP-2S hidden-matrix ownership (AdamW excludes the six matrices), strict
  Hebbian canary acceptance, ledger append/anchor roundtrip, the default
  HyperRL stage, and the CUDA fail-closed/CPU-only claim in this document.
  The doc check rejects assertions that the combined Huginn/looped schedule
  runs on CUDA (the historical slot-schedule enumeration that claimed the
  CUDA layer loop was one of the composed slots); mentioning the CUDA layer
  loop inside the limitation sentence is not an overclaim, and the doc must
  still contain the **CPU-only** statement plus the fail-closed `huginn`/`n_loops`
  limitation.
- `./wubu_fast --train <text> --steps 3 --scale tiny` and `--scale base`
  complete with finite loss and no NaN.
- The live model checkpoint layout changed (dedicated curvature-router block,
  nest rotation block and all-on config hash); retrain starts from scratch and
  the checkpoint format still loads through the normal `--resume` path.
- All-on backward fixes (2026-12-31): curvature transport compacts out-of-ball
  source rows before the log map with the matching backward
  (`tests/test_wubu_space.c`, including the `dc_from`/`dc_to` FD terms);
  Einstein midpoint readout has an exact backward, compacts head inputs to the
  ball, and returns the curvature gradient `dc` (propagated to the layer
  curvature alpha); the obsolete FFN trailing-row mask was removed now that
  the curvature router has its own block; the MoE load-balance aux loss is
  included in the loss when its gradient is applied; the product-head-split
  Euclidean heads use `sqrt(c_h)`; the Huginn prelude keeps the live chain
  gradient when no detached pre-loop is active.
  `test_ball_ssm` (270/0) runs the isolated-core FD
  (`hybrid_ssm_model_fd_max_abs` 9.06e-7) plus an all-on differentiable-subset
  FD over the layer curvature alpha (`allon_model_fd_alpha_c_max_abs`
  1.84e-2 -> 7.46e-5) and per-head curvature
  (`allon_model_fd_alpha_c_heads_max_abs` 4.20e-6).
  (`tests/test_wubu_space.c`); Einstein midpoint readout has a backward and
  compacts head inputs to the ball; the obsolete FFN trailing-row mask was
  removed now that the curvature router has its own block; the MoE
  load-balance aux loss is included in the loss when its gradient is applied;
  the product-head-split Euclidean heads use `sqrt(c_h)` with `c_h = product_euc_curv` (config/CLI, default 1e-9) and contribute no curvature gradient to alpha, on CPU, incremental step path and CUDA; the Huginn prelude
  keeps the live chain gradient when no detached pre-loop is active.
  `test_ball_ssm` (267/0) and the all-on model composition FD drops from
  ~1.9e-1 to the isolated-core gate floor (`hybrid_ssm_model_fd_max_abs`
  9.06e-7).
- `test_ball_ssm` isolates the differentiable Ball-SSM core for its finite-difference
  gradient check (1e-5 threshold unchanged): the all-on preset includes
  non-smooth/stop-gradient forward paths (curvature router / top-1 MoE argmax
  routing, Huginn truncated BPTT) where a finite-difference gradient is not
  defined. The separate all-on differentiable-subset FD keeps Einstein readout,
  layer transport, product head split and nested balls on. Its nested-checkpoint
  control now pins `nested_balls=1` explicitly because the preset defaults to `2`.

## All-on wiring fixes (2027-01-01)

- `tangent_beta` was dead in the live all-on path: `llb=1` (preset) diverted
  every non-Euclidean head into `wubu_llb_step_forward` before the
  `inv_us = 1/sqrt(1 + c_h * tangent_beta * u_n2)` exp-map, so the configurable
  manifold knob no longer changed logits (`test_wubu_pretrain` Test 9,
  `diff=0.000000`).  The same `inv_us` scaling is now applied to the LLB field
  `f_llb` in the sequence forward, the sequence backward (including the
  `d_c_h`/`d_tbeta` chain rule) and the `wubu_step_token` forward, so the knob
  is live and the streamed and batched paths stay in parity.
- `wubu_init` now defaults `euclidparam_radius` to `1.0` when a caller hands it
  a zeroed `WuBuConfig` instead of `wubu_preset()`.  Without it
  `wubu_config_scalars_finite` rejected the config and every
  `wubu_seq_forward_backward` returned `-1.0`, cascading into the Gate CN
  (E_POINCARE) checkpoint/stream/generate FAILs.

## Live retrain (from scratch, all-on defaults)

- Old checkpoints backed up to `/workspace/wubu-live/checkpoints/pre_allon/`.
- Fresh run on `data/wubu_train.txt` (base preset 4L d128 H16 ff256 ctx128,
  896,995 params):
  - 524 steps, 1,073,152 tokens, 1,310.6 tok/s.
  - final train loss 2.8712 (finite), val BPC 3.8358 on `data/wubu_val.txt`.
- Live daemon then resumed the fresh all-on checkpoint through the streaming
  parquet path: step 59,804, train loss 1.4283, 2,374.7 tok/s, finite loss,
  checkpoint saved atomically.

## Audit fixes (2027-01-01, all verified by tests)

- **Curvature router FFN tail mask removed.** The backward pass (`seq_forward_backward_impl`)
  and the generate path (`wubu_step_token`) still zeroed the last
  `WUBU_CURV_ROUTER_PAD_ROWS` (4) SwiGLU channels whenever `curv_router != 0`.
  The router has its own `lo_curv_router` block, so those rows are live: the
  masks are deleted, and `tests/test_all_designs_on.c` asserts the tail channels
  receive gradients and change logits.
- **Duplicate `wubu_nest_rot_init` call removed.** Init called it twice (once
  before the shell curvature init on the same layer). The rotation is canonical
  identity so nothing was nondeterministic, but init is now single-shot; the
  test checks same-seed bitwise determinism.
- **Shell router runtime accounting.** `cfg.shell_router` was on while the
  streaming path never fit a table, so the flag alone claimed the design active.
  `wubu_step_token` now counts fitted-table hits vs no-table skips
  (`wubu_model_shell_router_hits()` / `wubu_model_shell_router_skips()`), and the
  ball_linsep tests assert a skip without a table and a hit after
  `wubu_shell_router_fit` + `wubu_state_install_shell_router`.
- **Huginn degradation is reported.** Small models auto-disable Huginn;
  `wubu_init` now emits a stderr warning and sets `WuBuModel.huginn_active`
  (`n_layers < 3 || n_loops < 2` → 0), and the test checks both tiny (off) and
  base (on).
- **No unmatched win claim.** `val BPC 3.8358` above is an absolute all-on
  integration smoke number; no matched off-preset control exists, so it is not
  an A/B win.

## Resume migration completeness (2027-01-02)

wubu_load_with_all_designs (used by --resume) now also enables ball hops (+window/tau/geo), the entailment-cone aux loss, ball-flow matching and EuclidParam embed/readout, raises n_loops to the preset value when it is below 2 on a model with at least 3 layers so Huginn is not auto-disabled, and the checkpoint loader no longer lets stored mobius_proj / einstein_readout keys override the migration config. Gate: tests/test_all_designs_on.c case 5.

Lorentz readout under geodesic shared decoding: with no separate lm_head, the Lorentz branch scores against the shared tok_emb table (mapped by EuclidParam embed when that flag is on) and its row gradients accumulate into tok_emb. Regression: test_all_designs_on case 6.
## Live streaming parity with all designs on (2027-01-01, G5)

With all designs on by default the sequence path (`wubu_seq_logits`) and the
streaming path (`wubu_step_token`) disagreed, so the Gate P Omni live probes
reported `passed=False` despite passing SNR/PSNR (`logits_parity_max_abs`
0.494 wav / 0.532 rgb vs the 1e-3 contract).

`wubu_step_token` now mirrors the sequence path for every design that changes
the per-layer forward:

- Ball-SSM layers (`ssm_mask`) run the same recurrence per token
  (`wubu_ball_ssm_step` / new `wubu_ball_ssm_nested_step`) on persistent
  per-slot state in `WuBuState`, using the same residual position as the
  sequence path.
- Curvature-MoE layers (`curv_moe_experts`) pass a real cache pointer and use
  the same `hyp_rmsnorm` input normalization as the sequence path.
- Product-head-split heads (`product_head_split`) pin the Euclidean readout
  curvature `c_h = 1e-9` in the streaming readout loop, as the sequence path
  does.
- Causal multi-hop message passing (`ball_hops`) is applied to a bounded
  causal embedding window (`hops * ball_hop_window + 1` rows, 3 rows = 768 B at
  d=64) instead of being skipped in the step path.

Measured (tiny preset, seed 42, 16 tokens): stream/seq `logits_parity_max_abs`
0.356 -> 4.77e-7; Gate P Omni probes wav 0.494 -> 1.07e-4, rgb 0.532 -> 9.54e-7
(threshold 1e-3 unchanged). `test_omni_bridge` 30/0, `test_ball_ssm` 267/0,
`test_standards_gate` 71/71.

## Gate CN fixes (2027-01-02)

- `wubu_save` wrote no `tangent_flow` / `tangent_flow_rank` KVs and the loader
  did not read them, so a checkpoint saved from a zeroed config (tangent flow
  off) reloaded with the preset default (on, rank 8), gaining two phantom
  `L*.tangent_flow` tensors and a mismatched optimizer element count. Both KVs
  (plus gain) are now saved and restored.
- `wubu_init()` sanitises `m->cfg` (e.g. `attn_window` defaults to `ctx_len`
  when `ssm_mask` is on) but the init loop read the caller's `cfg`, so the
  attention tensors (`L*.attn_ln`, `w_q..w_o`, `alpha_c_attn`, `log_beta_attn`)
  stayed exactly zero on the all-on preset. `cfg` is rebound to `&m->cfg`
  after sanitisation, so they are seeded (ln_attn=1 etc.).
- The two streaming-parity checks in Gate CN now pass the model's
  `cfg.n_loops` to `wubu_seq_logits` (the preset loops twice) and the
  warm-load tensor count expects the all-on manifest (37 per-layer tensors,
  78 for a 2-layer model).
- The Z-loss + geodesic-RoPE FD check uses the smooth dense corpus config
  (zeroed `WuBuConfig` + the fields under test) because the all-on preset
  mixes top-1 MoE argmax routing where a central FD is undefined.

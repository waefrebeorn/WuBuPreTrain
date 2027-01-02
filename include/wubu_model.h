/*
 * wubu_model.h -- WuBu: Live-Use, Live-Testing, Cluster-Resumable ~ WuBu ~ Base Model (Pure C11).
 *
 * Built directly on Plato's Key nesting across all 4 scales:
 *   - Level 0 (WuBuRegister): f16-packed weight export & register microkernels
 *   - Level 1 (WuBuTiling):   AVX2+FMA 4x8 Z-order tiled GEMM for batched projections
 *   - Level 2 (WuBuSpace):    Multi-layer Product-of-Poincare-Balls SSM (H x B_{c_l}^{d_h})
 *                             with learnable golden-ratio-initialized curvatures c_l
 *   - Level 3 (WuBuHive):     Persistent pthread worker swarm + atomic FNV-1a .wubu checkpoints
 *   - Streaming Engine:       Zero-download bounded-RAM ring buffer (--stream-stdin) for
 *                             infinite-horizon Parquet streaming via WuBuNamedBudget
 *   - Live Environment:       Live val BPC + live probe sampling during training, plus
 *                             --live interactive score + generate + online adapt loop
 *   - WuBuMath Optimizers:    Warmup+Cosine LR, Conformal-Aware Hyperbolic Tangent Clipping,
 *                             Holographic Gradient Decomposition telemetry, AdamW.
 */
#ifndef WUBU_MODEL_H
#define WUBU_MODEL_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>

#include "wubu_ball_attn.h"
#include "wubu_opt.h"
#include "wubu_sphere_layers.h"
#include "wubu_vision.h"

#define WUBU_MAGIC      "WUBUWUBU"
#define WUBU_MODEL_CONV_K     4u
#define WUBU_MODEL_VOCAB      256u
#define WUBU_MODEL_MAX_VOCAB  32768u
#define WUBU_MODEL_MAX_LAYERS 36u
#define WUBU_MODEL_MAX_LOOPS  8u
#define WUBU_MODEL_MAX_MTP_STEPS  8u
#define WUBU_MODEL_MAX_NGRAM_BUCKETS 65536u
#define WUBU_MODEL_MAX_PATCH_SIZE 16u
#define WUBU_CKPT_MAX_BYTES (16ULL * 1024ULL * 1024ULL * 1024ULL)

typedef enum {
    WUBU_SCALE_TINY    = 0,  /* 2L, d=64,  H=8,  ff=128, ctx=64  (~107K params) */
    WUBU_SCALE_BASE    = 1,  /* 4L, d=128, H=16, ff=256, ctx=128 (~657K params, WuBu default) */
    WUBU_SCALE_CLUSTER = 2,  /* 8L, d=256, H=32, ff=512, ctx=256 (~4.33M params, WuBu cluster) */
    WUBU_SCALE_THIN16  = 3   /* 16L, d=96, H=6,  ff=256, ctx=64  (deep-thin 16-layer tiny) */
} WuBuScalePreset;

typedef struct WuBuConfig {
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t vocab_size;
    uint32_t ctx_len;
    uint32_t euclidean_mode; /* 0 = WuBu Nested Poincare (default), 1 = matched Euclidean baseline */
    uint32_t n_loops;           /* 0 or 1 means a single loop pass (CLI --loops) */
    uint32_t loop_all_layers;   /* 1 = loop every layer per pass; preserves grown small-model schedules */
    float    loop_alpha;        /* scaled x_0 input injection weight (default 0.25, CLI --loop-alpha) */
    float    contrastive_gamma; /* mid-loop contrastive decoding strength (0 disables, CLI --contrastive-loop) */
    float    lambda_conf;       /* conformal-volume interior regularizer (default 0.005, CLI --lambda-conf) */
    float    tangent_beta;      /* curvature-scaled tangent lift beta (default 0.55, CLI --tangent-beta) */
    float    c_min_base;        /* base curvature floor c_min_0 (default 0.05, CLI --c-min-base) */
    float    c_min_ratio;       /* per-shell curvature floor ratio (default phi, CLI --c-min-ratio) */
    /* Atomic Poincare Ball Attention (defaults set only in wubu_preset) */
    uint32_t attn_window;       /* 0 = off, >0 = causal window W */
    float    attn_c_init;       /* initial bounded curvature c_attn */
    float    attn_c_min;        /* curvature lower bound */
    float    attn_c_max;        /* curvature upper bound */
    float    attn_temp;         /* initial inverse-temperature scale */
    float    attn_tangent_beta; /* tangent lift beta_tau */
    float    attn_nest_decay;   /* nested summary ball decay rho */
    float    attn_entropy_floor;  /* per-head attention entropy floor (nats); <0 = auto 0.1*log(W), 0 = off */
    float    attn_entropy_weight; /* hinge entropy-floor penalty weight; <=0 off */
    float    attn_specnorm;       /* sigmaReparam spectral cap on live W_q/W_k (power iteration); <=0 off */
    uint32_t attn_specnorm_iters; /* power-iteration steps for the W_q/W_k spectral norm estimate */
    uint32_t ball_hops;         /* causal graph message-passing hops (0 = off) */
    uint32_t ball_hop_window;   /* positions spanned by one graph edge */
    float    ball_hop_tau;      /* hop softmax temperature (>0) */
    float    ball_hop_geo;      /* squared-distance weight in hop logits (>=0) */
    uint32_t attn_agg;          /* ball attention value aggregation: 0=tangent, 1=gyromidpoint (default) */
    uint32_t hyperbolic_kv_cache; /* 1 = full-history Poincare KV cache in single-token decode (CLI --hyperbolic-kv-cache) */
    float    hyperbolic_kv_tau;   /* >0 = fixed score temperature; <=0 = learned per-head inverse beta */
    uint32_t hyperbolic_kv_cap;   /* retained tokens per head (0 = ctx_len) */
    /* Pretraining core upgrades */
    float    z_loss;            /* logit z-loss coefficient (default 0.0f, CLI --z-loss) */
    uint32_t opt_type;          /* 0=AdamW, 1=Muon (default 0, CLI --opt adamw|muon) */
    float    muon_lr;           /* Muon orthogonalized LR (default 0.02f, CLI --muon-lr) */
    float    muon_beta;         /* Muon Nesterov momentum (default 0.95f, CLI --muon-mom) */
    uint32_t ns_steps;          /* Newton-Schulz iterations (default 5u, CLI --muon-ns-steps) */
    float    ns_a;              /* NS coefficient a */
    float    ns_b;              /* NS coefficient b */
    float    ns_c;              /* NS coefficient c */
    uint32_t lr_schedule;       /* 0=Cosine, 1=WSD (default 0, CLI --schedule) */
    float    warmup_frac;       /* WSD warmup fraction (default 0.05f) */
    float    decay_frac;        /* WSD decay fraction (default 0.10f, CLI --wsd-decay-frac) */
    float    min_lr_ratio;      /* WSD min LR fraction (default 0.05f) */
    float    rope_base;         /* Geodesic RoPE base (default 10000.0f, <=0 disables) */
    float    ctx_scale;         /* Geodesic context phase scale (default 1.0f, CLI --rope-scale) */
    uint32_t hyp_rmsnorm;       /* 1 = curvature-aware Poincare RMSNorm (default 0, CLI --hyp-rmsnorm) */
    uint32_t hyp_rope;          /* 1 = curvature-aware Riemannian per-head RoPE (default 0, CLI --hyp-rope) */
    uint32_t radial_tower;      /* 0=off, 1=iterated-log radial feature, 2=learned positional control (CLI --radial-tower) */
    uint32_t radial_tower_levels;/* iterated-log depth K for the radial positional encoding (CLI --radial-tower-levels) */
    uint32_t fmatrix_mix;       /* 0=off, 1=replace the chosen block's output projection with the fixed Fibonacci F-matrix butterfly (CLI --fmatrix-mix) */
    uint32_t fmatrix_mix_block; /* physical block whose output projection the butterfly replaces (UINT32_MAX = last block) */
    uint32_t fmatrix_mix_power; /* F-matrix power k applied by the butterfly (odd k -> F, even k -> I) */
    uint32_t mtp_steps;            /* default 1; 2..8 enables K-1 auxiliary MTP heads */
    float    mtp_weight;           /* default 0.3f */
    uint32_t patch_size;           /* default 1; 2..16 enables byte-to-patch Poincare nesting */
    float    patch_entropy_thresh; /* default 0.0f; >0 enables dynamic entropy boundary hook */
    uint32_t patch_mode;           /* 0 = fixed byte patches, 1 = entropy-driven dynamic patches */
    uint32_t patch_max_bytes;      /* max bytes per dynamic patch (0 = patch_size) */
    float    patch_ctx_scale;      /* byte-window scale vs ctx_len in entropy mode (<=1 = off) */
    uint32_t delta_mem;         /* 0 = off (default), 1 = enable Gated DeltaNet-2 associative memory */
    uint32_t delta_rank;        /* per-head state rank R (0 = default d_model/n_heads, max 32) */
    float    delta_beta_init;   /* initial write strength in (0,1), default 0.15f */
    float    logit_softcap;     /* Gemma-style cap*tanh(z/cap) on logits (0 disables, CLI --logit-softcap) */
    float    rope_yarn_scale;   /* YaRN context scaling factor (>1.0 enables, CLI --rope-yarn-scale) */
    uint32_t rope_yarn_orig_ctx;/* YaRN original context length (0=ctx_len, CLI --rope-yarn-orig-ctx) */
    float    delta_state_clip;  /* Per-head DeltaNet-2 Frobenius norm cap (<=0 disables, CLI --delta-state-clip) */
    uint32_t doc_reset_byte;    /* Document boundary reset byte 1..255 (0 disables, CLI --doc-reset-byte) */
    /* Wave 3B long-context memory knobs (defaults 0.0f = disabled) */
    float    delta_slow_decay;  /* Dual fast/slow recurrent state EMA decay gamma in (0,1) (W2500-1251) */
    float    delta_slow_mix;    /* Blend weight for slow state readout in [0,1] (0 disables, W2500-1251) */
    float    delta_surprise_gate; /* Titans surprise-gated write gain (>0 enables, W2500-1272, W2500-1458) */
    /* Wave 2A architecture, tiny-SLM, and byte-patch/MTP upgrades */
    uint32_t per_head_curv;         /* 0=shared layer c, 1=per-head learnable Poincare curvature */
    uint32_t adaptive_tangent_beta; /* 0=global tangent_beta, 1=learnable per-layer tangent_beta */
    uint32_t orth_inject;           /* 0=additive loop x0 inject, 1=Gram-Schmidt orthogonal inject */
    uint32_t res_init_scale;        /* 0=default, 1=1/sqrt(2*L) depth scale, 2=zero-init residual out */
    uint32_t attn_qk_norm;          /* 0=off, 1=per-head RMS QK-Norm with learnable qk_scale[H] */
    uint32_t complex_block;         /* 0=off, 1=fused 2x2 complex-block query projection (default on) */
    float    attn_score_softcap;    /* 0=off, >0=tanh score softcap in Atomic Ball Attention */
    uint32_t head_gate;             /* 0=off, 1=data-dependent sigmoid per-head hyperbolic readout gate */
    uint32_t value_res;             /* 0=off, 1=ResFormer value residual from layer 0 readout */
    uint32_t res_scale;             /* 0=off, 1=learnable per-layer residual branch scale (LayerScale) */
    uint32_t tie_embeddings;        /* 0=untied, 1=tie off_lm_w to off_emb (no WD on tied emb) */
    uint32_t ffn_act;               /* 0=SwiGLU, 1=ReGLU */
    uint32_t mtp_tie_head;          /* 0=independent MTP heads, 1=tie MTP readout to off_lm_w/off_lm_b */
    uint32_t patch_local_rec;       /* 0=mean-pool inner dec, 1=causal byte-local conv+EMA+gated dec */
    /* Wave 3A architecture upgrades (all zero by default) */
    float    loop_curv_exp;         /* loop curvature schedule exponent */
    float    conf_readout_exp;      /* conformal readout exponent */
    uint32_t curv_delta_res;        /* cumulative-sum raw curvature parameterization */
    float    gyro_norm_clip;        /* gyrovector norm clipping radius (0 disables) */
    uint32_t loop_exp_inject;       /* Poincare non-origin exp loop injection */
    float    loop_early_eps;        /* early-exit relative hidden delta threshold */
    uint32_t share_every2;          /* share physical layers across logical pairs */
    uint32_t lm_rank;               /* low-rank lm_head factorization rank */
    uint32_t loop_attn_res;         /* softmax-weighted loop output residual */
    float    loop_emb_inject;       /* token-embedding injection into loop input */
    uint32_t emb_unit_norm;         /* unit-normalize token embeddings */
    uint32_t bigram_emb;            /* additive 1024-entry hashed bigram embedding */
    uint32_t ngram_buckets;         /* >0 enables hashed 2/3/4-gram byte embeddings (CLI --ngram-buckets) */
    uint32_t attn_diff;             /* differential paired-head attention */
    uint32_t patch_causal_ent;      /* causal entropy byte-patch segmentation */
    float    patch_ent_ema;         /* EMA beta for causal byte entropy */
    uint32_t patch_max_len;         /* max patch length (0=patch_size) */
    uint32_t patch_min_len;         /* min patch length (0=1) */
    uint32_t patch_utf8_align;      /* force/suppress boundaries on UTF-8 boundaries */
    float    patch_ws_bias;         /* boundary bias for whitespace/punctuation bytes */
    uint32_t patch_attn_pool;       /* learned attention pooling in patch encoder */
    uint32_t mtp_seq;               /* sequential MTP depth chaining */
    float    mtp_depth_decay;       /* per-depth MTP loss decay exponent */
    /* Wave 4B core architecture, optimizer, byte-patch, and long-context upgrades (all 0 by default) */
    uint32_t mobius_proj;           /* 1 = Mobius matvec projection on head readout (W2500-0026) */
    uint32_t einstein_readout;      /* 1 = Einstein midpoint polar readout across heads (W2500-0076) */
    uint32_t lorentz_readout;       /* 1 = opt-in Lorentz hyperboloid readout mixed with the Poincare head */
    float    lorentz_curv;          /* Lorentz hyperboloid curvature c > 0 (default 1.0) */
    float    lorentz_mix_init;      /* initial mixture logit g = sigmoid(mix) (default -6.0) */
    uint32_t product_head_split;    /* K > 0: heads 0..K-1 flat Euclidean, K..H-1 Poincare (W2500-0108) */
    float    product_euc_curv;      /* curvature of product_head_split Euclidean heads (config/CLI, default 1e-9) */
    uint32_t riem_embed_adam;       /* 1 = full-vector Riemannian AdamW on embedding/readout rows */
    uint32_t ball_optimizer;        /* retained ball rows: 0 = AdamW control, 1 = WuBuMath RSGD */
    float    ball_rsgd_momentum;    /* RSGD momentum factor (0 <= m < 1) */
    float    ball_rsgd_max_grad_norm; /* RSGD per-row Euclidean gradient clip (<=0 = off) */
    uint32_t riem_adam_matrices;    /* 1 = Riemannian AdamW on layer attention/FFN ball matrices */
    uint32_t euclidparam_embed;     /* 1 = map tok_emb rows z->ball at read time (EuclidParam) */
    uint32_t euclidparam_readout;   /* 1 = map lm_w rows z->ball at read time (EuclidParam) */
    float    euclidparam_radius;    /* ball radius R > 0 (curvature c = 1/R^2, default 1.0) */
    uint32_t geo_audit;             /* 1 = run the WuBuMath geometry invariant audit every N steps */
    uint32_t geo_audit_every;       /* steps between geometry audits (0 = every step, default 100) */
    float    geo_audit_tol;         /* relative-error tolerance for the geometry audit (default 1e-4) */
    uint32_t block_probe;           /* 1 = live transformer-block invariant probe (default on) */
    uint32_t block_probe_steps;     /* >0: steps between block probes (0 = start only, default 1000) */
    float    block_probe_dist_min;  /* anti-oversmoothing mean pairwise distance ratio floor (0.10) */
    float    block_probe_tol;       /* CPU/GPU max-abs parity tolerance (<= 1e-5) */
    uint32_t block_probe_seq_len;   /* deterministic probe sequence length (default 8) */
    uint64_t block_probe_seed;      /* deterministic probe token generator seed */
    uint32_t shell_topk;            /* K > 0: sparse top-K head/shell routing per token (W2500-0156) */
    uint32_t curv_router;           /* 0 off, 1 top-1, 2 top-2 hyperbolic/Euclidean/spherical token routing */
    float    curv_router_bal;       /* curvature-router balancing loss coefficient (Switch form) */
    float    curv_router_curv_max;  /* upper bound on the learned per-branch curvature */
    float    curv_router_curv_lo;   /* lower bound on the learned per-branch curvature */
    float    curv_router_curv_init; /* initial hyperbolic / spherical branch curvature */
    uint32_t attn_kv_groups;        /* G > 0: GQA KV groups in Atomic Ball Attention (W2500-0256) */
    uint32_t ternary_proj;          /* 1 = BitNet-1.58b ternary w_in + STE backward (W2500-0303, W2500-0306) */
    uint32_t mup_base_width;        /* W0 > 0: muP init & width-ratio LR transfer (W2500-0668, W2500-0669) */
    uint32_t patch_bigram_ent;      /* 1 = static bigram entropy table warmup (W2500-1003) */
    float    patch_ent_quantile;    /* Q in (0,1): per-batch entropy quantile threshold (W2500-1005) */
    uint32_t patch_ent_learn_bias;  /* 1 = learnable entropy threshold bias parameter (W2500-1010) */
    float    patch_len_reg;         /* >0: patch count regularizer toward target length (W2500-1011) */
    uint32_t patch_halo;            /* 1 = causal 1-byte halo overlap between patches (W2500-1026) */
    float    delta_integral_mix;    /* >0: integral-history accumulator channel mix (W2500-1252) */
    uint32_t delta_decoupled_gates; /* 1 = decouple DeltaNet-2 erase and write gates (W2500-1258) */
    uint32_t delta_decay_write_scale; /* 1 = scale DeltaNet-2 write by (1-alpha) (W2500-1260) */
    uint32_t attn_mix_gate;         /* 1 = learned gate mixing window & global output (W2500-1355) */
    uint32_t attn_hyp_evict;        /* 1 = hyperbolic-distance KV eviction score (W2500-1452) */
    /* Wave 5B: 1M context, 512K output, & Domain 01/02/05 knobs (all default 0/1.0 = exact parity) */
    uint32_t max_ctx;               /* dynamic YaRN/NTK RoPE & KVFS context cap up to 1048576 (0=ctx_len) */
    uint32_t max_gen;               /* streaming generation cap up to 524288 (0=default) */
    uint32_t attn_head_dim;         /* W2500-0252: first-class attention head_dim knob (0=d_model/n_heads) */
    float    lm_output_scale;       /* W2500-0271: shared scalar output scale on logits (<=0 or 1.0 = off) */
    float    emb_weight_decay;      /* W2500-0276: separate positive embedding weight decay (0=off) */
    uint32_t emb_rms_scale;         /* W2500-0277: token embedding RMS scaling by sqrt(d_model) (0=off) */
    float    emb_dropout;           /* W2500-0280: byte embedding dropout during training (0=off) */
    float    curv_grad_cap;         /* W2500-0005: curvature gradient norm cap in AdamW update (0=off) */
    float    curv_prior_lambda;     /* W2500-0008: curvature prior penalty toward golden target (0=off) */
    /* Wave 6B tiny-SLM, byte-patch & long-context knobs (all 0/false = exact default parity) */
    uint32_t fast_silu;             /* W2500-0291: rational SiLU approximation in gated FFN */
    uint32_t ffn_topk;              /* W2500-0295: top-k sparse FFN activation (0=off) */
    uint32_t patch_const_guard;     /* W2500-1040: constant-run patch merging guard */
    uint32_t patch_hash_tiebreak;   /* W2500-1036: deterministic FNV tiebreak for entropy ties */
    uint32_t kaiming_conv_init;     /* W2500-1095: Kaiming-scaled depthwise conv init */
    /* Multi-Head Latent Attention (MLA) compressed KV cache */
    uint32_t mla_rank;      /* 0 = standard full attention; >0 = latent KV rank R */
    uint32_t mla_rope_dim;  /* decoupled RoPE key width (0 = derive from mla_rank) */
    /* Hybrid Ball-SSM / Ball-Attention layer selection (0 = disabled) */
    uint32_t ssm_mask;      /* bit l = 1 selects linear-time Ball-SSM layer l */
    float    ssm_curvature; /* 0 => reuse the layer's Poincare curvature */
    /* Causal ELU+1 linear-attention layer selection (replaces ball attention) */
    uint32_t linear_attn_mask; /* bit l = 1 selects causal ELU+1 linear attention layer l */
    uint32_t nested_balls;  /* K nested Poincare SSM balls (1 = single ball) */
    float    muon_curv;     /* Riemannian weight-ball curvature (0 => derived) */
    uint32_t fastpath;      /* 0 = scalar baseline hot path, 1 = fused fastpath dispatch */
    float    curv_init_frac; /* curvature init as a fraction of the bounded upper limit (0 = legacy 2*floor) */
    uint32_t mp2s;           /* 1 = two-sided Kronecker MP-2S(p=1/2) 2D-matrix optimizer (opt-in) */
    float    mp2s_crms;      /* MP-2S Moonlight RMS scale (default 0.45) */
    uint32_t loxorel;        /* 1 = opt-in passive epsilon-Loxo-Rel causal transport (default 0) */
    float    loxorel_eps;    /* mixed-state floor eps_rel > 0 (default 1e-3) */
    float    loxorel_gamma;  /* isotropic decay Gamma_h >= 0 (default 0.1) */
    float    loxorel_eta;    /* per-plane rapidity scale, |eta| <= Gamma (default 0.0) */
    float    loxorel_omega;  /* rotary frequency scale vs RoPE base (default 1.0) */
    float    loxorel_beta;   /* attention inverse temperature (default 1.0) */
    uint32_t huginn;             /* 1 = opt-in Huginn fixed-point loop training (default 0) */
    float    huginn_gamma_m;     /* per-cycle main-state relaxation gamma_m (default 1.0) */
    float    huginn_gamma_a;     /* per-cycle anchor relaxation gamma_a (default 1.0) */
    float    huginn_lambda_anc;  /* per-cycle anchor coupling lambda_anc (default 0.25) */
    uint32_t huginn_pre_max;     /* max detached pre-loop cycles r_pre (default 5) */
    uint32_t huginn_bptt;        /* fixed full-BPTT core cycles r_bptt (default 2) */
    uint32_t huginn_bridge;      /* 1 = stationary SO(d_head) cycle bridge enabled */
    float    huginn_bridge_angle;/* bridge Givens angle in radians (0 = identity) */
    uint32_t llb;                /* 1 = opt-in Spin Transformer Sec4 LLB interior integrator (default 0) */
    float    llb_dt;             /* LLB integration step dt (default 1.0) */
    float    llb_omega;          /* gyroscopic precession rate omega (default 1.0) */
    float    llb_vtilde_max;     /* boost tangent cap vtilde_max (default 0.40) */
    float    llb_gamma_h;        /* boost field gain gamma_h (default 1.0) */
    float    llb_lambda_anc;     /* anchor coupling lambda_anc (default 0.25) */
    float    llb_lambda_par;     /* longitudinal relaxation rate lambda_par (default 0.15) */
    float    llb_m_e2_raw;       /* raw logit for equilibrium squared purity (init 0.45) */
    float    llb_e_cap;          /* exponent cap E_cap (default 4.0) */
    float    llb_q_max;          /* L16 trapping ceiling q_max (default 0.90) */
    float    llb_stem_r0;        /* stem anchor shell radius r0 (default 0.75) */
    uint32_t layer_transport;    /* 1 = transport residual stream B_{c_l}->B_{c_{l+1}} (default 0) */
    uint32_t f16_register;       /* 1 = packed f16 register tiled GEMM + branchless f16 ladder (default 1, CLI --f16-register) */
    /* Per-level low-rank tangent flow field F_i(v) = v + MLP_i(v) on the
     * tangent space at the origin, applied before the inter-level transition.
     * 1 = learned bottleneck MLP, 2 = identity-flow matched-parameter control,
     * 0 = off.  tangent_flow_rank sets the bottleneck rank and
     * tangent_flow_gain scales the flow residual. */
    uint32_t tangent_flow;
    uint32_t tangent_flow_rank;
    float    tangent_flow_gain;
    /* Golden-ratio nested-shell curvature ladder (off by default: shell_scale=1.0).
     * shell_scale > 0 and != 1 initializes per-shell curvature c_l = 2*c_min_base*shell_scale^l
     * (preserving the layer curvature floor), and shell_spread_lambda > 0 adds an exact
     * objective over the log-capital ratio spread, a schedule target and the floor. */
    float    shell_scale;           /* per-shell curvature scale factor (1.0 = off, --shell-scale) */
    float    shell_spread_lambda;   /* spread/floor objective weight (0 = off, --shell-spread-lambda) */
    uint32_t shell_schedule_warmup; /* curvature schedule warmup steps (0 = no warmup) */
    float    shell_schedule_decay;  /* per-step exponential schedule decay (0 = off) */
    /* Learned isometric SO(d) per-slot hidden transition (default 0 = off).
     * 1 = learned Householder/quaternion rotation, 2 = identity matched-param control. */
    uint32_t nest_transition;
    /* Learnable level descriptor ld_i and spread sigma_i (WuBu_Nesting 3.2.7/3.2.8).
     * 1 = on (default, all designs on), 2 = matched-parameter control (zero
     * descriptor, constant sigma = 1). */
    uint32_t nest_descriptor;
    /* Per-level learnable boundary points (Eq. 2 of WuBu_Nesting.md).
     * nest_boundary = 1 enables the boundary residual, 0 removes the block.
     * nest_boundary_k = number of origin-tangent boundary vectors per level;
     * 0 is the matched-parameter identity control (block allocated with
     * WUBU_NEST_BOUNDARY_CTRL_K vectors but not evaluated). Default ON K=3. */
    uint32_t nest_boundary;
    uint32_t nest_boundary_k;
    /* Optional Poincare-ball linear-separability shell router (off by default).
     * When enabled, wubu_step_token adds shell_router_bias to the logits of
     * the tokens in the router's predicted byte class.  The scorer table is
     * installed into WuBuState by wubu_state_install_shell_router(). */
    uint32_t shell_router;      /* 1 = route each token through the fitted shell scorer */
    float    shell_router_bias; /* logit bias added to the predicted byte class */
    /* GAP-D030: pairwise Poincare entailment-cone auxiliary loss over
     * parent/child spans inferred from byte-stream document hierarchy.
     * weight > 0 enables the term (default on); aperture is the cone
     * half-angle in radians, clamped to (0, pi/2]. */
    float    entail_cone_weight;    /* auxiliary loss weight (default 0.05) */
    float    entail_cone_aperture;  /* cone half-angle radians (default 0.5) */
    float    entail_cone_grad_cap;  /* per-pair gradient norm cap (default 10, <=0 off) */
    /* G7 long-output decode controls. All 0 / 1.0 = exact default parity, and
     * every buffer is sized from config so generation cost stays flat in the
     * output length. */
    uint32_t output_repeat_window;     /* N>0: bounded trailing-token ring (tokens) */
    float    output_repeat_penalty;    /* >1.0: divide seen-token logits (CTRL-style) */
    float    output_frequency_penalty; /* >0.0: subtract k * seen-count per token */
    uint32_t output_ngram_ban;         /* n>=2: hard-ban already-emitted n-grams */
    float    output_drift_clip;        /* >0.0: L2 ceiling on carried hidden state */
    uint32_t output_drift_interval;    /* >0: enforce the drift clip every K steps */
    /* Mixture-of-curvature sparse FFN (HELM-MiCE). All 0 = exact parity. */
    uint32_t curv_moe_experts;         /* E > 0: routed Poincare experts per layer */
    uint32_t curv_moe_topk;            /* k active experts per token (0 -> 1) */
    uint32_t curv_moe_hidden;          /* per-expert FFN width (0 -> d_ff / E) */
    uint32_t curv_moe_euclid;          /* 1: Euclidean-MoE control arm */
    float    curv_moe_temp;            /* router temperature (> 0, default 1) */
    float    curv_moe_balance;         /* auxiliary load-balance weight */
    float    curv_moe_curv_init;       /* initial expert curvature (0 -> floor) */
    float    curv_moe_bias_rate;       /* aux-loss-free bias step rate (>0 enables) */
    /* Ball-MoE sequence FFN (wubu_ball_moe engine: Poincare geodesic prototype
     * routing, Einstein-midpoint combination, aux-loss-free router bias).
     * ball_moe_experts == 0 keeps the existing dense / curv-moe FFN path. */
    uint32_t ball_moe_experts;         /* E > 0: routed Ball-MoE experts per layer */
    uint32_t ball_moe_topk;            /* k active experts per token (0 -> 1) */
    uint32_t ball_moe_hidden;          /* per-expert hidden width F (0 -> d_ff) */
    uint32_t ball_moe_shared;          /* always-on shared experts (0 default) */
    uint32_t ball_moe_euclid;          /* 1: equal-parameter Euclidean router control */
    float    ball_moe_temp;            /* router temperature (> 0, default 1) */
    float    ball_moe_balance;         /* router z-loss weight */
    float    ball_moe_bias_rate;       /* aux-loss-free bias step rate (>0 enables) */
    /* Shared input/output Poincare geodesic vocabulary decoding (off by default).
     * logits[t,v] = -d_c(exp_0^c(xf_t), exp_0^c(emb_v))^2 / tau with a learned
     * positive tau = exp(log_tau) clamped to [tau_min, tau_max] and a squared
     * geodesic-distance clamp. Replaces the separate lm_head matrix. */
    uint32_t geodesic_decode;          /* 1 = geodesic readout on the shared token table */
    float    geodesic_curv;            /* readout curvature c>0 (0 = layer-0 learned curvature) */
    float    geodesic_tau_init;        /* initial tau for the learned log-temperature */
    float    geodesic_tau_min;         /* lower clamp for the learned tau */
    float    geodesic_tau_max;         /* upper clamp for the learned tau */
    float    geodesic_max_dist2;       /* squared-geodesic-distance clamp for logits */
    /* Poincare-ball InfoNCE/SupCon contrastive auxiliary objective over the
     * final hidden states.  Anchor t is paired with t+stride inside the same
     * document; negatives are the other sampled anchors of that document. */
    float    ball_infonce_weight;      /* auxiliary loss weight (0 disables) */
    float    ball_infonce_temp;        /* InfoNCE temperature tau (> 0) */
    uint32_t ball_infonce_stride;      /* anchor/positive stride in tokens */
    /* On-manifold ball flow-matching auxiliary objective (all-designs default ON). */
    float    ball_flow_weight;         /* auxiliary loss weight (0 disables, CLI --ball-flow-weight) */
    uint32_t ball_flow_steps;          /* Heun integration steps (CLI --ball-flow-steps) */
    float    ball_flow_noise;          /* tangent-noise sigma on the ball (CLI --ball-flow-noise) */
    /* Hyperbolic variational bottleneck on the final hidden state
     * (all-designs default ON): reparameterize h -> exp_mu(sigma*eps) on the
     * ball and add the closed-form Poincare KL to the loss. */
    float    ball_vae_weight;          /* KL loss weight (0 disables, CLI --ball-vae-weight) */
    float    ball_vae_sigma;           /* tangent-noise sigma on the ball (CLI --ball-vae-sigma) */
} WuBuConfig;

/* Optional post-forward logit bias hook (e.g. Hebbian fast-weight readout).
 * `ctx` is the trailing context ending at the current position; the callback
 * may add to `logits[vocab]` in place.  Used by generation and inference eval,
 * never by training. */
typedef int (*WuBuLogitBiasFn)(void *user, const uint8_t *ctx, size_t ctx_len,
                               double gain, float *logits, uint32_t vocab);

typedef struct WuBuModel {
    WuBuConfig cfg;
    size_t         n_params;
    float         *params;
    float         *opt_m;
    float         *opt_v;
    float         *ema_params;
    uint64_t       ema_steps;
    float         *opt_muon;    /* lazily allocated momentum buffer for Muon 2D hidden matrices */
    void          *mp2s_ctx;    /* lazily allocated MP-2S two-sided Kronecker state */
    double        *loxo_gamma;  /* [n_heads] Loxo-Rel Gamma_h (loxorel only) */
    double        *loxo_eta;    /* [n_heads * d_head/2] per-plane rapidity */
    double        *loxo_omega;  /* [n_heads * d_head/2] per-plane rotary frequency */
    uint64_t       step;
    uint64_t       tokens_seen;
    uint64_t       sampler_rng;         /* W2500-1754: persisted sampler RNG cursor */
    uint64_t       schedule_steps_done; /* W2500-1755: consumed-step LR schedule offset */
    uint32_t       saved_num_workers;   /* W2500-1775: saved worker topology metadata */
    uint64_t       created_unix;        /* provenance timestamp preserved across reload/resave */
    bool           opt_cold_start;      /* W2500-1758: cold optimizer recovery after state-less load */
    uint8_t        huginn_active;       /* effective Huginn state after wubu_init degradation (1 = running) */
    double         best_val_bpc;
    uint64_t       best_val_step;       /* W2500-2267: step stamp for best_val_bpc */
    double         last_train_loss;
    uint64_t       shuffle_seed;        /* W2500-1757: persisted data-order permutation seed */
    uint64_t       data_fp;             /* W2500-2011: dataset fingerprint provenance */
    uint64_t       hive_sync_rounds;    /* W2500-1776: Hive membership sync rounds */
    float          last_lr_max;         /* W2500-2010: echoed training hyperparameters */
    float          last_weight_decay;
    float          last_grad_clip;
    /* Parameter offsets inside params[] */
    size_t         off_emb;
    size_t         off_layers;
    size_t         layer_stride;
    size_t         off_ln_f;
    size_t         off_lm_w;
    size_t         off_lm_b;
    /* Offsets within each layer */
    size_t         lo_ln1;
    size_t         lo_conv_w;
    size_t         lo_conv_b;
    size_t         lo_w_in;
    size_t         lo_w_decay;
    size_t         lo_b_decay;
    size_t         lo_w_out;
    size_t         lo_alpha_c;
    size_t         lo_ln2;
    size_t         lo_w_gate;
    size_t         lo_w_up;
    size_t         lo_w_down;
    /* Per-layer attention offsets (valid only when cfg.attn_window > 0) */
    size_t         lo_ln_attn;
    size_t         lo_w_q;
    size_t         lo_w_k;
    size_t         lo_w_v;
    size_t         lo_w_o;
    size_t         lo_alpha_c_attn;
    size_t         lo_log_beta_attn;
    /* Per-layer learned SO(d) nest transition parameters (SIZE_MAX when off) */
    size_t         lo_nest_rot;
    /* Per-layer low-rank tangent flow parameters (SIZE_MAX when off) */
    size_t         lo_tangent_flow;
    /* Per-layer level descriptor / spread parameter block (SIZE_MAX when off) */
    size_t         lo_nest_desc;
    /* Per-layer fused 2x2 complex-block query projection (SIZE_MAX when off) */
    size_t         lo_complex_q;
    /* Per-layer learnable boundary tangent vectors + 3 gate weights (SIZE_MAX when off) */
    size_t         lo_nest_boundary;
    /* Per-layer MLA latent KV projections (SIZE_MAX when cfg.mla_rank == 0) */
    size_t         lo_mla_w_dkv;   /* [R * D] */
    size_t         lo_mla_w_uk;    /* [D * R] */
    size_t         lo_mla_w_uv;    /* [D * R] */
    size_t         lo_mla_w_kr;    /* [mla_rope_dim * D] */
    /* Gated DeltaNet-2 associative memory offsets (present only when cfg.delta_mem != 0) */
    size_t         lo_delta_wk;
    size_t         lo_delta_wq;
    size_t         lo_delta_wv;
    size_t         lo_delta_wa;
    size_t         lo_delta_ba;
    size_t         lo_delta_wb;
    size_t         lo_delta_bb;
    size_t         lo_delta_wo;
    /* Multi-Token Prediction offsets (0/1 when mtp_steps <= 1) */
    size_t         off_mtp;
    size_t         mtp_stride;     /* D (ln) + D*2*D (w_proj) + V*D (w_head) + V (bias) */
    size_t         mo_ln, mo_w_proj, mo_w_head, mo_bias;
    /* Wave 2A per-layer offsets (SIZE_MAX when disabled) */
    size_t         lo_alpha_c_heads;    /* H when per_head_curv != 0 */
    size_t         lo_tangent_beta_raw; /* 1 when adaptive_tangent_beta != 0 */
    size_t         lo_qk_scale_attn;    /* H when attn_window > 0 && attn_qk_norm != 0 */
    size_t         lo_w_hgate;          /* H * D when head_gate != 0 */
    size_t         lo_b_hgate;          /* H when head_gate != 0 */
    size_t         lo_vres_alpha;       /* 1 when value_res != 0 */
    size_t         lo_fmatrix_gate;     /* always allocated (uniform layout): zero-init residual gate, unused when fmatrix_mix is off */
    size_t         lo_res_ssm;          /* D when res_scale != 0 */
    size_t         lo_res_ffn;          /* D when res_scale != 0 */
    /* Byte-to-Patch Poincare nesting offsets (0 when patch_size <= 1) */
    size_t         off_patch_enc_w_in;
    size_t         off_patch_enc_c_raw;
    size_t         off_patch_enc_pos;
    size_t         off_patch_dec_w_out;
    size_t         off_patch_dec_pos;
    /* Wave 2A causal byte-local inner decoder offsets (0 when patch_size <= 1 || !patch_local_rec) */
    size_t         off_patch_dec_conv_w;
    size_t         off_patch_dec_conv_b;
    size_t         off_patch_dec_rec_a;
    size_t         off_patch_dec_w_gate;
    /* Wave 3A offsets */
    size_t         off_lm_up;              /* lm_rank * D when factored */
    size_t         off_lm_dn;              /* V * lm_rank when factored */
    size_t         off_loop_res_w;         /* n_loops when loop_attn_res */
    size_t         off_bigram_emb;         /* 1024 * D when bigram_emb */
    size_t         off_ngram_emb;          /* 3 * ngram_buckets * D when ngram_buckets > 0 */
    size_t         off_patch_pool_w;       /* D when patch_attn_pool */
    size_t         lo_diff_lambda_attn;    /* H/2 when attn_diff active (per physical layer) */
    /* Wave 4B optional per-layer & global parameter offsets (SIZE_MAX if disabled) */
    size_t         lo_attn_mix_logit;    /* optional [1] attn/SSM mix gate logit (W2500-1355) */
    size_t         lo_shell_gate_w;      /* optional [H] per-head shell routing logits (W2500-0156) */
    size_t         lo_delta_be;          /* optional [H] decoupled DeltaNet-2 erase bias (W2500-1258) */
    size_t         off_patch_ent_bias;   /* optional [1] learnable patch entropy bias (W2500-1010) */
    size_t         off_geo_tau;          /* optional [1] log-temperature when geodesic_decode != 0 */
    size_t         off_mobius_proj;      /* optional [D] Mobius translation of the ball readout */
    /* Lorentz readout mixture scalars (always allocated so A/B arms match parameter count) */
    size_t         off_lorentz_mix;      /* [1] mixture logit g = sigmoid(param) */
    size_t         off_lorentz_scale;    /* [1] multiplicative logit scale for the Lorentz branch */
    /* On-manifold ball flow matching velocity network offsets (SIZE_MAX when off) */
    size_t         off_flow_w;           /* [D * D] velocity linear map */
    size_t         off_flow_b;           /* [D] velocity bias */
    /* Power-tower radial positional encoding offsets (SIZE_MAX when off) */
    size_t         off_radial_proj;      /* [D * K] K -> D projection for the radial features */
    size_t         off_radial_pos;       /* [ctx_len * K] learned positional table (control only) */
    size_t         off_flow_wt;          /* [D] time-conditional velocity slope */
    /* Hybrid Ball-SSM per-layer parameter offsets (SIZE_MAX when cfg.ssm_mask == 0) */
    size_t         lo_ssm_contraction_w;
    size_t         lo_ssm_contraction_b;
    size_t         lo_ssm_decay_w;
    size_t         lo_ssm_decay_b;
    size_t         lo_ssm_gate_w;
    size_t         lo_ssm_gate_b;
    size_t         lo_ssm_in_w;
    size_t         lo_ssm_in_b;
    /* Mixture-of-curvature expert router offsets (SIZE_MAX when disabled) */
    size_t         lo_curv_router;       /* ceil((3*D+8)/D)*D dedicated curvature-router block */
    size_t         lo_moe_proto;         /* E * D expert centroids */
    size_t         lo_moe_curv;          /* E raw expert curvatures */
    /* Ball-MoE sequence FFN block base (SIZE_MAX when ball_moe_experts == 0) */
    size_t         lo_ball_moe;
    /* Nested multi-ball SSM per-layer offsets (SIZE_MAX when nested_balls == 1) */
    size_t         lo_ssm_nested_curv;
    size_t         lo_ssm_nested_gate;
    bool           borrowed_params;      /* W2500-2065: true when params points to externally owned/mapped buffer */
    /* Mother-seed provenance (Plato's Key absorption of external teacher tensors) */
    char           mother_seed_repo[192];
    char           mother_seed_license[96];
    uint32_t       mother_seed_tensors_absorbed;
    float          mother_seed_spectral_energy;
    void          *distill;              /* Plato's Key manifold distillation state (NULL when off) */
    /* Optional live logit-bias readout hook (runtime only; never serialized). */
    WuBuLogitBiasFn logit_bias_fn;
    void           *logit_bias_user;
    double          logit_bias_gain;
    uint32_t        logit_bias_ctx_window;
} WuBuModel;

/* Install or clear the runtime logit-bias hook.  `ctx_window` is the number of
 * trailing context bytes passed to the callback (0 = no context). */
void wubu_model_set_logit_bias(WuBuModel *m, WuBuLogitBiasFn fn, void *user,
                               double gain, uint32_t ctx_window);

/* ------------------------------------------------------------------------- *
 * Plato's Key Manifold Distillation ("Manifold Theft").
 *
 * A live student absorbs the geometry and predictive distribution of an
 * arbitrary teacher checkpoint:
 *     L =          CE(student, y)
 *       + alpha * T^2 * KL(softmax(z_T/T) || softmax(z_S/T))
 *       + beta  * HyperbolicInfoNCE(exp_0(h_S), exp_0(P h_T))
 * P is a learned tangent-space alignment projection [d_student x d_teacher]
 * so teacher and student may use different d_model / n_layers.
 * ------------------------------------------------------------------------- */

typedef struct {
    double alpha;          /* weight on T^2 * KL logit distillation [0,1]      */
    double temperature;    /* softmax temperature T (> 0)                      */
    double infonce;        /* beta: weight on hyperbolic InfoNCE (>= 0)        */
    double infonce_temp;   /* InfoNCE temperature tau (> 0)                    */
    double curvature;      /* distillation ball curvature (> 0; 0 = layer-0 c) */
    double proj_lr;        /* learning rate for the tangent alignment matrix   */
    size_t infonce_neg;    /* negatives per anchor (> 0)                       */
} WuBuDistillConfig;

void   wubu_distill_default_cfg(WuBuDistillConfig *cfg);
int    wubu_model_distill_attach(WuBuModel *m, const WuBuModel *teacher,
                                 const WuBuDistillConfig *cfg);
void   wubu_model_distill_detach(WuBuModel *m);
bool   wubu_model_distill_active(const WuBuModel *m);
double wubu_model_distill_last_loss(const WuBuModel *m, double *out_kl,
                                    double *out_infonce);
/* Snapshot of the learned tangent alignment projection [d_student x d_teacher].
 * These are diagnostic accessors; both are safe to call while hive workers run. */
size_t wubu_model_distill_proj_elems(const WuBuModel *m);
int    wubu_model_distill_proj_read(const WuBuModel *m, float *out, size_t out_len);

typedef struct {
    int    steps;
    int    lr_horizon;        /* Total LR schedule horizon across resumes (0 => steps) */
    double max_seconds;
    int    batch_size;
    int    num_workers;
    bool   hive_store_fast;           /* HIVE store fast path: sorted block index + broadword scan */
    size_t hive_store_max_block_cap;  /* geometric block growth ceiling (0 => auto) */
    double lr_max;
    double lr_min;
    int    warmup_steps;
    double weight_decay;
    double grad_clip;
    double hclip_riem;
    bool   conformal_lr;             /* geometric LR scale (1-c||p||^2)^exp (CLI --conformal-lr) */
    double conformal_lr_exp;         /* conformal LR exponent; 0 disables the scaling */
    bool   clip_boundary_invariant;  /* per-coordinate conformal tangent clip */
    double max_tangent_norm;         /* Riemannian tangent clip bound (<=0 disables) */
    double conformal_lr_floor;       /* positive floor on (1 - c x^2); prevents freezing */
    int    eval_every;
    int    eval_batches;
    uint64_t seed;
    bool   save_opt_state;
    bool   live_probes;       /* emit live probe completions during eval ticks */
    bool   stoch_loops;       /* sample loop depth uniformly in 1..max_k per step */
    double ema_decay;         /* EMA shadow weight decay in (0,1), 0 disables (CLI --ema-decay) */
    const char *save_path;
    int            grad_accum;     /* <=1 means 1, CLI --grad-accum */
    WuBuLrSchedule lr_schedule;
    double         warmup_frac;
    double         decay_frac;
    double         min_lr_ratio;
    bool           anneal_only;
    double         z_loss;
    WuBuOptType    opt_type;
    double         muon_lr;
    double         muon_beta;
    int            ns_steps;
    double         ns_a;
    double         ns_b;
    double         ns_c;
    int            hive_rank;
    int            hive_world;
    const char    *hive_peers;
    double         zclip_z;          /* ZClip adaptive EMA z-score threshold (<=0 disables, CLI --zclip-z) */
    double         zclip_ema;        /* ZClip EMA smoothing factor in (0,1), default 0.97 */
    int            muon_mom_warmup;  /* Muon momentum warmup steps 0.85->muon_beta (<=0 disables) */
    bool           muon_rms_match;   /* Match Muon update RMS to AdamW (0.2*sqrt(max(rows,cols))) */
    uint32_t       mup_base_width;   /* muP base width d_0 for width-ratio LR scaling (0 disables) */
    double         curv_lr_scale;    /* Decoupled LR multiplier for curvature alpha_c (<=0 means 1.0) */
    size_t         eval_stride;      /* W2500-2252: eval window stride in bytes (0 => default ctx_len) */
    bool           dual_slot_save;   /* W2500-1752: alternate <base>.a.wubu / <base>.b.wubu on save */
    /* Wave 3B optimizer & stability knobs */
    bool           muon_polar_express;  /* Per-step Polar Express NS coefficients (W2500-0503) */
    bool           cautious_opt;        /* Cautious sign-agreement mask on updates (W2500-0515) */
    bool     riem_adam;         /* Wire wubu_radam_step for hyperbolic ball params (W2500-0538..0541) */
    bool     muon_gram_ns;      /* Gram Newton-Schulz on small square Gram matrix (W2500-0502) */
    bool           normuon;             /* NorMuon per-row variance normalization (W2500-0514) */
    double         muon_soft_alpha;     /* Soft-Muon blend with raw momentum in [0,1] (W2500-0512) */
    bool           muon_aspect_scale;   /* Scale Muon updates by sqrt(max(1, rows/cols)) (W2500-0509) */
    double         muon_io_clip;        /* Norm-aware MuonIO row RMS cap for emb/lm_head (W2500-0519) */
    double         curv_max;            /* Hard curvature ceiling projection (<=0 disables, W2500-0541/0542) */
    double         spike_rollback_mult; /* Loss spike rollback threshold + LR halving (<=0 disables, W2500-0719/0721) */
    double         max_bn2_guard;       /* Hard max_ball_norm2 guard threshold in (0,1) (<=0 disables, W2500-0731) */
    int            mtp_warmup_steps; /* Linearly ramp effective mtp_weight 0->cfg.mtp_weight */
    int            accum_steps;      /* W2500-1802: explicit micro-step count (overrides grad_accum if >1) */
    bool           async_step;       /* bounded delayed gradient pipeline (PipeDream-2BW style) */
    int            async_delay;      /* pipeline depth in parameter versions (1 or 2) */
    int            async_max_staleness; /* drop delayed gradients older than this many versions */
    double         async_stale_decay;   /* per-version downweight factor for stale gradients (1.0 = none) */
    double         async_grad_clip;     /* gradient clip under delay (<=0 falls back to grad_clip) */
    bool           async_ef;         /* optimizer-agnostic Error Feedback update correction */
    bool           sphere_layers;    /* per-layer sphere-stack learning over WUBU_MAX_SHELLS layers */
    bool           sphere_sync;      /* sync ablation for the sphere-stack per-layer merge */
    const char    *eval_history_path;/* W2500-2273: optional JSONL path for per-tick eval history */
    uint64_t       shuffle_seed;     /* W2500-1757: data-order permutation seed */
    bool           mp2s;             /* opt-in two-sided Kronecker MP-2S(p=1/2) 2D optimizer */
    double         mp2s_crms;        /* MP-2S Moonlight RMS scale (default 0.45) */
    const char    *ctx_schedule;     /* comma-separated ctx_len stages, e.g. "128,512,2048"; NULL = fixed */
} WuBuTrainConfig;

/* Resolve the Arm-8 async staleness budget. A zero-initialized config uses the
 * documented default of one version so programmatic callers match the CLI; a
 * negative field explicitly disables staleness dropping. */
static inline int wubu_async_max_staleness_resolve(const WuBuTrainConfig *tcfg)
{
    if (!tcfg) return 0;
    if (tcfg->async_max_staleness < 0) return 0;
    if (tcfg->async_max_staleness == 0) return 1;
    return tcfg->async_max_staleness;
}

/* Shared AdamW hyperparameters for the production CPU optimizer and the GPU
 * model step. Every field is config/CLI supplied; wubu_adamw_config_default()
 * returns the production training-loop defaults so no caller bakes in its own
 * optimizer literals. */
typedef struct {
    double beta1;         /* first-moment decay */
    double beta2;         /* second-moment decay */
    double eps;           /* denominator epsilon */
    double weight_decay;  /* decoupled weight-decay coefficient (<=0 disables) */
    double conformal_lr_exp;   /* conformal LR damping exponent (<=0 disables) */
    double max_tangent_norm;   /* conformal tangent clip bound (<=0 disables) */
    double conformal_lr_floor; /* positive lower clamp on (1 - c x^2) */
} WuBuAdamWConfig;

/* Muon / Riemannian-Muon hyperparameters shared by the CPU training loop and
 * the GPU model step. Every field is config/CLI supplied; the constructors
 * below read the model config (and optional training config overrides) so no
 * caller bakes in its own optimizer literals. */
typedef struct {
    double   muon_lr;           /* orthogonalized update LR */
    double   muon_beta;         /* Nesterov momentum decay in [0,1) */
    int      ns_steps;          /* Newton-Schulz iterations */
    double   ns_a;              /* Newton-Schulz quintic coefficient a */
    double   ns_b;              /* Newton-Schulz quintic coefficient b */
    double   ns_c;              /* Newton-Schulz quintic coefficient c */
    int      muon_mom_warmup;   /* momentum warmup ramp steps (<=0 disables) */
    bool     muon_rms_match;    /* match Muon update RMS to AdamW */
    bool     muon_polar_express;/* per-step Polar Express NS coefficients */
    bool     cautious_opt;      /* cautious sign-agreement mask */
    bool     normuon;           /* NorMuon per-row variance normalization */
    bool     muon_gram_ns;      /* Gram Newton-Schulz for rectangular matrices */
    double   muon_soft_alpha;   /* soft-Muon blend weight in (0,1), 0 disables */
    bool     muon_aspect_scale; /* rectangular aspect scale sqrt(max(1,rows/cols)) */
    double   lr_max;            /* schedule peak LR for Muon LR ratio (<=0 => 1.0) */
    uint32_t mup_base_width;    /* muP base width for width-ratio LR transfer */
} WuBuMuonConfig;

typedef struct {
    uint64_t steps_done;
    uint64_t total_tokens;
    uint64_t stream_bytes_read;
    size_t   ring_budget_bytes;
    double   elapsed_sec;
    double   tok_per_sec;
    double   final_train_loss;
    double   best_val_loss;
    double   best_val_bpc;
    double   best_val_ppl;
    double   final_val_loss;
    double   final_val_bpc;
    double   final_val_ppl;
    double   curvatures[WUBU_MODEL_MAX_LAYERS];
    double   max_ball_norm2;
    double   last_grad_norm;
    double   max_grad_norm;          /* largest pre-clip gradient norm over all steps */
    uint64_t escaped_ball_alarms;    /* W2500-2348: count of max_bn2 > 1.0 alarms */
    uint64_t attn_collapse_rows;     /* attention entropy rows below floor (CPU path) */
    bool     stopped_by_signal;      /* W2500-1769: true if SIGTERM/SIGINT drained loop cleanly */
    uint64_t sphere_steps;           /* sphere-stack per-layer merge steps completed */
    double   sphere_final_loss;      /* final per-layer sphere merge loss */
    double   sphere_max_bn2;         /* max squared norm seen by the sphere stack */
    double   sphere_layer_loss[WUBU_SPHERE_MAX_LAYERS];
} WuBuTrainStats;

#define WUBU_EVAL_ERR_TOO_SHORT (-2)
#define WUBU_CKPT_FORMAT_REV    1u
#define WUBU_CKPT_ENDIAN_MAGIC  0x01020304u
#define WUBU_CKPT_TENSOR_ALIGN  64u

typedef struct {
    double   loss;
    double   bpc;
    double   ppl;
    size_t   tokens_evaluated;
    double   eval_tok_per_sec;
    double   max_ball_norm2;
    double   bpc_var;           /* W2500-2266: per-window BPC variance */
    double   worst_window_bpc;  /* W2500-2266: worst-window BPC */
    double   bpc_ci95_lo;       /* W2500-2254: bootstrap 95% CI lower bound */
    double   bpc_ci95_hi;       /* W2500-2254: bootstrap 95% CI upper bound */
    int      err_code;          /* W2500-2260: 0=ok, WUBU_EVAL_ERR_TOO_SHORT=-2 */
} WuBuEvalStats;

/* W2500-2251 & W2500-2257: Per-byte predictive entropy / MI & byte-class BPC breakdown */
typedef struct {
    double   mean_ce_bits;      /* cross-entropy in bits/byte */
    double   mean_pred_ent_bits;/* predictive entropy H(p_t) in bits/byte */
    double   calibration_gap;   /* CE - H(p_t) (expected KL divergence) */
    double   class_bpc[4];      /* [0]=letters, [1]=digits, [2]=punct, [3]=whitespace/other */
    size_t   class_counts[4];
    size_t   total_scored;
} WuBuEvalDiagnostics;

typedef struct {
    WuBuConfig cfg;
    float         *h_state;
    float         *conv_state;
    float         *delta_state;      /* O(1) recurrent DeltaNet-2 fast state: n_slots * H * R * R */
    float         *delta_slow_state; /* Dual slow recurrent state slab when delta_slow_mix > 0 (W2500-1251) */
    float         *scratch;
    size_t         n_state_slots;
    WuBuBallAttnSlotState *attn_slots; /* [n_state_slots] when attn_window > 0 */
    WuBuMlaSlotState *mla_slots;       /* [n_state_slots] when MLA is enabled */
    size_t         pos;                /* running token position for Geodesic RoPE */
    /* Byte-to-patch streaming state (allocated when cfg.patch_size > 1) */
    float         *patch_ctx;     /* D: shifted outer context C[m] */
    float         *patch_sum;     /* D: running sum of e_dec within current patch */
    float         *patch_work;    /* 8*D scratch */
    double        *patch_enc_work;/* 8*D double scratch for the inner encoder */
    uint8_t       *patch_bytes;   /* P: raw bytes of current patch */
    uint32_t       patch_len;     /* bytes currently accumulated in the patch */
    float         *patch_conv_state; /* (CONV_K-1)*D when patch_local_rec != 0 */
    float         *patch_rec_state;  /* D when patch_local_rec != 0 */
    uint8_t        prev_tok;         /* previous token byte for bigram embedding / patch */
    uint8_t        ngram_hist[4];    /* last <=3 bytes for hashed 2/3/4-gram embeddings */
    uint32_t       ngram_hist_len;   /* number of valid bytes in ngram_hist (0..3) */
    float         *hop_ring;         /* [hop_cap * D] causal embedding window for step multihop */
    float         *hop_out;          /* [hop_cap * D] multihop output scratch (last row read) */
    size_t         hop_cap;          /* ring capacity = ball_hops * ball_hop_window + 1 */
    size_t         hop_len;          /* rows currently buffered (<= hop_cap) */
    void          *ssm_states;       /* [n_state_slots] WuBuBallSsmState (ssm_mask != 0) */
    uint32_t       ssm_dim;          /* d_model used to size the ssm state slab */
    float         *loop_out;         /* n_loops * D scratch for loop attention residual */
    float         *loop_prev;        /* D snapshot for loop early-exit check */
    float         *last_hidden;      /* D ln_f-normalized trunk output (speculative drafting) */
    float         *loxo_ring;        /* [n_state_slots * loxo_cap * D] raw keys (loxorel only) */
    uint32_t      *loxo_count;       /* [n_state_slots] filled slots (loxorel only) */
    uint32_t       loxo_cap;         /* ring capacity per slot (ctx_len) */
    double        *ssm_tangent;      /* [n_state_slots * D] Ball-SSM recurrent tangent state */
    WuBuBallLinsep *shell_router;    /* optional fitted shell scorer (NULL when off) */
} WuBuState;

WuBuConfig wubu_preset(WuBuScalePreset preset);
size_t         wubu_count_params(const WuBuConfig *cfg);
int            wubu_init(WuBuModel *m, const WuBuConfig *cfg, uint64_t seed);
void           wubu_free(WuBuModel *m);
double         wubu_layer_curvature(const WuBuModel *m, uint32_t layer);
double         wubu_layer_attn_curvature(const WuBuModel *m, uint32_t layer);
/* MLA compressed KV cache accounting: elements stored per token and ratio vs full MHA. */
size_t wubu_model_mla_kv_elements(const WuBuConfig *cfg, size_t seq_len);
double wubu_model_mla_kv_ratio(const WuBuConfig *cfg);
uint64_t wubu_model_io_clip_event_count(void);
void wubu_model_io_clip_event_reset(void);

/* Exact dynamic shared-memory footprint of the CUDA ball-InfoNCE backward
 * kernel (the larger of the fwd/bwd kernels): 32 reduction doubles, 5*D
 * vector doubles and K logit doubles.  K = (ctx_len - 1) / stride anchors.
 * The portable per-block limit without explicit opt-in is 48 KiB. */
#define WUBU_BALL_INFONCE_CUDA_CTX_LIMIT 49152u
static inline size_t wubu_ball_infonce_cuda_smem_bytes(uint32_t d_model,
                                                       uint32_t stride,
                                                       uint32_t ctx_len)
{
    if (stride == 0u || ctx_len <= stride) return 0u;
    const size_t K = ((size_t)ctx_len - 1u) / (size_t)stride;
    if (K < 2u) return 0u;
    return (32u + 5u * (size_t)d_model + K) * sizeof(double);
}
static inline int wubu_ball_infonce_cuda_smem_fits(uint32_t d_model,
                                                   uint32_t stride,
                                                   uint32_t ctx_len)
{
    const size_t bytes = wubu_ball_infonce_cuda_smem_bytes(d_model, stride, ctx_len);
    return bytes == 0u || bytes <= (size_t)WUBU_BALL_INFONCE_CUDA_CTX_LIMIT;
}

double wubu_seq_forward_backward(const WuBuModel *m,
                                      const uint8_t *tokens,
                                      size_t seq_len,
                                      double *grad_accum,
                                      double *out_max_ball_norm2);

/* Eval hidden state of the final ln_f-normalized layer for a sequence.  When
 * the Ball-VAE bottleneck is on this is the deterministic bottleneck mean
 * mu = proj_ball(h/sqrt(D)) used by eval/decode (grad_accum == NULL branch).
 * Returns 0 on success, -1 on invalid input. */
int wubu_seq_eval_hidden(const WuBuModel *m,
                         const uint8_t *tokens,
                         size_t seq_len,
                         float *out_hidden,
                         size_t hidden_cap,
                         double *out_max_ball_norm2);

/* Mean wrapped-normal log density of the last live Ball-VAE bottleneck forward
 * (NaN when the bottleneck did not run). */
double wubu_model_last_vae_log_density(void);

double wubu_seq_forward_backward_loops(const WuBuModel *m,
                                            const uint8_t *tokens,
                                            size_t seq_len,
                                            uint32_t active_loops,
                                            double *grad_accum,
                                            double *out_max_ball_norm2);

/* One training sequence through the joint CE + manifold distillation loss.
 * Falls back to plain CE when the model has no attached teacher. */
double wubu_seq_distill_grad(const WuBuModel *m,
                             const uint8_t *tokens,
                             size_t seq_len,
                             uint32_t active_loops,
                             double *grad_accum,
                             double *out_max_ball_norm2,
                             double mtp_weight_override,
                             float **scratch_buf,
                             size_t *scratch_cap);

/* One distillation sequence against caller-supplied blended teacher logits
 * ([seq_len x vocab], row-major float).  Reuses the temperature-scaled KL
 * path so a Poincare-ball teacher blend can drive the student gradient. */
double wubu_seq_distill_target_grad(const WuBuModel *m,
                                    const uint8_t *tokens,
                                    size_t seq_len,
                                    uint32_t active_loops,
                                    const float *target_logits,
                                    double temperature,
                                    double *grad_accum,
                                    double *out_max_ball_norm2,
                                    float **scratch_buf,
                                    size_t *scratch_cap,
                                    double *out_kl);

/* On-policy reverse KL(student || teacher) gradient with respect to the
 * student logits, evaluated on the supplied sequence.  `teacher_logits` is
 * [seq_len x vocab] row-major and aligned so row t is the teacher
 * distribution for predicting tokens[t+1].  Optional `position_mask`
 * (length seq_len, 1 = include) restricts the loss to on-policy rollouts.
 * Returns the differentiated mean loss, `temperature^2 *
 * KL(softmax(z/T) || softmax(z_t/T))` in nats (0.0 if no position is
 * selected), matching the gradient returned in `grad_accum`; `out_kl`
 * receives the same scaled value. */
double wubu_seq_reverse_kl_grad(const WuBuModel *m,
                                const uint8_t *tokens,
                                size_t seq_len,
                                uint32_t active_loops,
                                const float *teacher_logits,
                                const uint8_t *position_mask,
                                double temperature,
                                double *grad_accum,
                                double *out_max_ball_norm2,
                                double *out_kl);

/* Gradient of the single final-position cross-entropy loss:
 *   -log p(tokens[n_tokens-1] | tokens[0..n_tokens-2]).
 * Only the last prediction contributes to grad_accum (useful for RL policy
 * gradients / GRPO updates where earlier prompt positions carry no reward). */
double wubu_seq_last_token_loss_grad(const WuBuModel *m,
                                     const uint8_t *tokens,
                                     size_t n_tokens,
                                     double *grad_accum,
                                     double *out_max_ball_norm2);

/* Analytic final-position logits for a sequence (used for parity checks). */
int wubu_seq_logits(const WuBuModel *m,
                         const uint8_t *tokens,
                         size_t seq_len,
                         uint32_t active_loops,
                         float *out_logits_256);

/* Analytic all-position logits [seq_len x vocab] for ensemble distillation. */
int wubu_seq_logits_all(const WuBuModel *m,
                        const uint8_t *tokens,
                        size_t seq_len,
                        uint32_t active_loops,
                        float *out_logits_all);

/* OMNI-020: expose the final ln_f hidden state as a Rectified-Flow condition
 * vector (class/prompt embedding) for the vision velocity head. */
int wubu_model_rectified_flow_condition(const WuBuModel *m,
                                        const uint8_t *tokens, size_t seq_len,
                                        float *cond_out, size_t cond_cap);

/* OMNI-020: evaluate the vision velocity head conditioned on this model's
 * hidden state for a token/context sequence (Transfusion bridge). */
int wubu_model_rectified_flow_velocity(const WuBuModel *m,
                                       const WuBuRectifiedFlowHead *head,
                                       const float *x_t, double t,
                                       const uint8_t *tokens, size_t seq_len,
                                       float *v_out);

/* Geometric boundary pressure (max c_h ||h||^2 over the hyperbolic state). */
int wubu_probe_geometric_bn2(const WuBuModel *m,
                             const uint8_t *tokens, size_t seq_len,
                             double *out_bn2);

/* GAP-D030: Poincare entailment-cone geometry and hierarchy span helpers. */
#define WUBU_ENTAIL_MAX_PAIRS 32u
double wubu_entail_cone_aperture_f64(double c, const float *parent, size_t dim);
int    wubu_entail_cone_entailed_f64(double c, double aperture_override,
                                     const float *parent, const float *child,
                                     size_t dim);
double wubu_entail_cone_pair_loss_grad(double c, double aperture_override,
                                       size_t dim, const float *parent,
                                       const float *child, float *grad_parent,
                                       float *grad_child);
double wubu_entail_cone_pair_loss_grad_capped(double c, double aperture_override,
                                              size_t dim, const float *parent,
                                              const float *child,
                                              float *grad_parent,
                                              float *grad_child,
                                              double grad_cap);
size_t wubu_hierarchy_span_pairs(const uint8_t *tokens, size_t seq_len,
                                 uint32_t *parent_start, uint32_t *parent_end,
                                 uint32_t *child_start, uint32_t *child_end,
                                 size_t max_pairs);
double wubu_entail_cone_seq_loss_grad(const WuBuConfig *cfg,
                                      const uint8_t *tokens, size_t T,
                                      size_t D, const float *xf,
                                      float *dxf, double curvature);

int wubu_eval_bytes(const WuBuModel *m,
                         const uint8_t *data,
                         size_t data_len,
                         int max_seqs,
                         WuBuEvalStats *out);

/* Effective per-window byte length used by wubu_eval_bytes_ex. */
size_t wubu_eval_byte_window(const WuBuConfig *cfg);

/* W2500-2252 & W2500-2275: strided / loop-depth-configurable evaluation */
int wubu_eval_bytes_ex(const WuBuModel *m,
                       const uint8_t *data,
                       size_t data_len,
                       int max_seqs,
                       size_t eval_stride,
                       uint32_t active_loops,
                       WuBuEvalStats *out);

/* W2500-2271: deterministic eval self-check (returns -1 if repeated window diff > 1e-9) */
int wubu_eval_determinism_check(const WuBuModel *m,
                                const uint8_t *data,
                                size_t data_len,
                                double *out_diff);

/* W2500-2301 & W2500-2304: per-layer curvature probe & collapse detector */
int  wubu_curvature_probe(const WuBuModel *m, double out_c[WUBU_MODEL_MAX_LAYERS]);
bool wubu_curvature_collapse_check(const WuBuModel *m,
                                   double *out_min,
                                   double *out_max,
                                   double *out_mean);

/* W2500-2351 & W2500-2375: 8-gram repetition detector & aggregate slop verdict */
typedef struct {
    double rep_8gram_ratio;
    double shannon_entropy;
    double unigram_kl;
    double self_bpc;
    int    slop_score; /* 0..4; >= 2 flags slop */
} WuBuSlopReport;

double wubu_detect_8gram_rep(const uint8_t *buf, size_t len,
                             size_t *out_repeated, size_t *out_total);
int    wubu_slop_verdict(const WuBuModel *m, const uint8_t *buf, size_t len,
                         WuBuSlopReport *out);

/* W2500-1769: SIGTERM/SIGINT graceful train-loop drain */
void wubu_install_signal_handlers(void);
void wubu_request_stop(void);
bool wubu_stop_requested(void);

/* Production AdamW hyperparameter defaults (beta1/beta2/eps/weight_decay) used
 * by both the CPU training loop and the GPU model step. Header-inline so
 * C/C++ translation units (including the standalone CUDA kernel build) get
 * the single production definition without linking wubu_model.c. */
static inline WuBuAdamWConfig wubu_adamw_config_default(void)
{
    WuBuAdamWConfig cfg;
    cfg.beta1 = 0.9;
    cfg.beta2 = 0.95;
    cfg.eps = 1e-8;
    cfg.weight_decay = 0.01;
    cfg.conformal_lr_exp = 0.0;
    cfg.max_tangent_norm = 0.0;
    cfg.conformal_lr_floor = 0.0;
    return cfg;
}

/* Apply the production AdamW update over the model's parameter-segment layout:
 * bias-corrected moments plus decoupled weight decay on weight matrices, with
 * no decay on embedding, norm and bias segments. Shared by the CPU training
 * loop and the GPU model step so the two cannot drift apart. */
void wubu_model_adamw_update(WuBuModel *m, const double *grad, double lr,
                             double clip_scale, const WuBuAdamWConfig *cfg,
                             bool muon_active, bool use_riem_muon,
                             double mup_width_scale, double curv_lr_scale,
                             bool riem_adam);

/* Variant that applies the WuBuMath conformal LR damping and boundary-invariant
 * tangent clip per parameter coordinate.  conformal_lr_exp <= 0 disables the
 * LR damping; max_tangent_norm <= 0 disables the conformal clip.  The plain
 * wubu_model_adamw_update above is exactly this variant with both disabled. */
/* Returns 0 on success and the negative optimizer error code when a
 * Riemannian row step fails (invalid lr/eps/moments or allocation failure). */
int wubu_model_adamw_update_conformal(WuBuModel *m, const double *grad,
                                      double lr, double clip_scale,
                                      const WuBuAdamWConfig *cfg,
                                      bool muon_active, bool use_riem_muon,
                                      double mup_width_scale,
                                      double curv_lr_scale, bool riem_adam,
                                      double conformal_lr_exp,
                                      double max_tangent_norm);

/* Muon / Riemannian-Muon hyperparameter constructors. The defaults read from
 * the model config only; the *_from_train variant layers the CLI training
 * overrides on top with the same fallbacks the CPU loop used. */
WuBuMuonConfig wubu_muon_config_default(const WuBuConfig *cfg);
WuBuMuonConfig wubu_muon_config_from_train(const WuBuConfig *cfg,
                                           const WuBuTrainConfig *tcfg);

/* Shared Muon matrix update (Nesterov momentum + Newton-Schulz
 * orthogonalization) over the hidden 2D matrices, and the Riemannian-Muon
 * spectral-norm step over the layer matrices. Both are called by the CPU
 * training loop and the GPU model step so the two cannot drift. */
void wubu_model_muon_update(WuBuModel *m, const double *grad, double lr,
                            double clip_scale, double weight_decay,
                            const WuBuMuonConfig *cfg);
void wubu_model_riem_muon_update(WuBuModel *m, const double *grad, double lr,
                                 double clip_scale, const WuBuMuonConfig *cfg);
/* MP-2S(p=1/2) two-sided Kronecker 2D-matrix step. Consumes the raw
 * activation/output-gradient second moments captured by the forward/backward
 * pass; shares the Muon LR/width-ratio schedule. */
void wubu_model_mp2s_update(WuBuModel *m, const double *grad, double lr,
                            double clip_scale, double weight_decay,
                            const WuBuMuonConfig *cfg);
int  wubu_model_mp2s_ensure(WuBuModel *m);

/* Hand a loaded checkpoint to a different optimizer (for example a Muon
 * checkpoint resumed on the AdamW-only CUDA device trainer). Resets the
 * surviving AdamW moments and drops optimizer state that the target cannot
 * use, so the handoff is deterministic. Returns 0 on success. */
int  wubu_model_convert_optimizer(WuBuModel *m, WuBuOptType opt_type);

/* Attention entropy collapse telemetry (CPU live path). */
void     wubu_model_attn_collapse_reset(void);
uint64_t wubu_model_attn_collapse_rows(void);
void     wubu_model_attn_collapse_add(uint64_t n);
/* Effective per-head entropy floor in nats (resolves negative "auto"). */
double   wubu_attn_entropy_floor_eff(const WuBuConfig *cfg);

/* Per-head mean attention entropy accumulator drained into the JSONL
 * telemetry written by --eval-history. */
void     wubu_attn_entropy_telemetry_reset(void);
void     wubu_attn_entropy_telemetry_add(double mean, const double *per_head,
                                         uint32_t n_heads, size_t rows);
double   wubu_attn_entropy_telemetry_mean(void);
double   wubu_attn_entropy_telemetry_min_head(void);
double   wubu_attn_entropy_telemetry_head_mean(uint32_t h);
size_t   wubu_attn_entropy_telemetry_rows(void);

/* sigmaReparam spectral cap (WuBuMath specnorm power iteration): rescale a
 * square attention matrix in place so sigma(W) <= sigma_cap. Both functions
 * return the applied scale: 1.0 when the cap is inactive (sigma <= cap or
 * sigma_cap <= 0), 0.0 on invalid input (NULL / zero dimension), and project
 * returns the applied scale after rescaling W in place. */
double   wubu_attn_specnorm_project(float *W, size_t rows, size_t cols,
                                    uint32_t iters, double sigma_cap);
double   wubu_attn_specnorm_scale(const float *W, size_t rows, size_t cols,
                                  uint32_t iters, double sigma_cap);

int wubu_train(WuBuModel *m,
                    const uint8_t *train_data, size_t train_len,
                    const uint8_t *val_data,   size_t val_len,
                    const WuBuTrainConfig *tcfg,
                    WuBuTrainStats *out_stats);

/* Live WuBuMath geometry audit hook: runs the invariant audit against the
 * model's current curvature when cfg.geo_audit is set. Returns 0 on pass,
 * 1 on audit failure, -1 on invalid state. Never mutates model parameters. */
int wubu_model_geo_audit_hook(WuBuModel *m, uint64_t step);

/* Live transformer-block invariant probe hook: runs the real block forward on
 * a deterministic seeded tensor when cfg.block_probe is set. Returns 0 on
 * pass, 1 on violation, -1 on invalid state. Read-only. */
int wubu_model_block_probe_hook(WuBuModel *m, uint64_t step);

/* Zero-download bounded-RAM streaming pretraining from stdin/pipe (Parquet -> UTF-8) */
int wubu_train_stream(WuBuModel *m,
                           FILE *stream_in,
                           size_t ring_bytes,
                           const uint8_t *val_data, size_t val_len,
                           const WuBuTrainConfig *tcfg,
                           WuBuTrainStats *out_stats);

/* Live online adaptation step on a newly observed text buffer (returns pre/post BPC + max_bn2) */
int wubu_adapt_online(WuBuModel *m,
                           const uint8_t *text,
                           size_t text_len,
                           int adapt_steps,
                           double lr,
                           double *out_bpc_before,
                           double *out_bpc_after,
                           double *out_max_ball_norm2);

int  wubu_state_init(WuBuState *st, const WuBuConfig *cfg);
void wubu_state_reset(WuBuState *st);
void wubu_state_free(WuBuState *st);
/* Install a fitted Poincare shell scorer on the live per-token path
 * (requires cfg.shell_router != 0).  Deep-copies the table into the state. */
int  wubu_state_install_shell_router(WuBuState *st, const WuBuBallLinsep *bl);
/* Fit a 4-class Poincare shell scorer from the first n_tokens hidden states
 * of a text buffer (fresh state; deterministic). */
int  wubu_shell_router_fit(const WuBuModel *m, const uint8_t *text,
                           size_t text_len, size_t n_tokens,
                           WuBuBallLinsep *out_bl);
/* Runtime shell-router accounting on the live per-token path: hits = a fitted
 * table was applied to logits; skips = cfg.shell_router != 0 but no table was
 * installed in the state (the streaming path itself cannot fit one). */
uint64_t wubu_model_shell_router_hits(void);
uint64_t wubu_model_shell_router_skips(void);
void     wubu_model_shell_router_reset_counters(void);
/* Serialize / deserialize recurrent WuBuState for long-context resume (W2500-1283). */
int  wubu_state_save(const WuBuState *st, const char *path);
int  wubu_state_load(WuBuState *st, const char *path);

/* Cross-chunk recurrent state carryover byte evaluation (W2500-1284). */
int  wubu_eval_bytes_carry(const WuBuModel *m,
                           const uint8_t *data,
                           size_t data_len,
                           size_t max_tokens,
                           WuBuEvalStats *out);

/* Needle-in-haystack retrieval eval harness (W2500-1491):
 * Compares needle BPC after haystack context vs cold-start needle BPC. */
int  wubu_eval_needle_retrieval(const WuBuModel *m,
                                const char *needle,
                                size_t haystack_len,
                                double *out_needle_bpc,
                                double *out_cold_bpc);

void wubu_step_token(const WuBuModel *m, WuBuState *st,
                          uint8_t tok, float *out_logits_256);

/* Vocab-bounded argmax: never inspects entries at or beyond vocab. */
int  wubu_logit_argmax_vocab(const float *logits, uint32_t vocab);

int  wubu_generate(const WuBuModel *m,
                        const char *prompt,
                        int max_new_tokens,
                        double temperature,
                        double top_p,
                        uint64_t seed,
                        char *out_buf,
                        size_t out_buf_cap,
                        double *out_tok_per_sec);

/* W2500-1751: Journaled pre-rename checkpoint transaction record */
typedef struct {
    uint64_t step;
    uint64_t tokens_seen;
    uint64_t param_crc;
    uint64_t opt_crc;
    uint32_t committed;
    uint32_t reserved;
} WuBuJournalRecord;

/* W2500-1753 & W2500-2030: 64-bit FNV-1a config fingerprint */
uint64_t wubu_config_fingerprint(const WuBuConfig *cfg);
/* Fingerprint as hashed before entail_cone_grad_cap joined the entail branch
 * (pre-9e024e2). Accepted at load so non-default weight/aperture checkpoints
 * saved before the cap existed still load. */
uint64_t wubu_config_fingerprint_pre_entail_cap(const WuBuConfig *cfg);
/* Legacy fingerprint (pre mtp_tie_head/mtp_seq/ngram_buckets fields) for resuming
 * checkpoints written before those fields joined the fingerprint. New saves use
 * wubu_config_fingerprint(); genuine architecture mismatches still fail both. */
uint64_t wubu_config_fingerprint_legacy(const WuBuConfig *cfg);

/* Golden-ratio nested-shell curvature initialization and exact spread/floor objective. */
double wubu_shell_curvature_init(const WuBuConfig *cfg, uint32_t layer);
double wubu_shell_curvature_objective(const WuBuConfig *cfg, const double *curv,
                                      double *grad_curv, uint32_t n_layers,
                                      uint64_t step);

/* Atomic journaled checkpoint save + FNV-1a checksummed load & mmap zero-copy load */
int wubu_save(const WuBuModel *m, const char *path, bool include_opt_state);
int wubu_load(WuBuModel *m, const char *path);
int wubu_load_mmap(WuBuModel *m, const char *path);

/* EuclidParam checkpoint reparameterisation of tok_emb / lm_w rows.
 * dir = +1 materialises the read-time map: p = phi(z) (raw z -> ball rows),
 *          clearing the matching euclidparam_* map flags;
 * dir = -1 recovers the unconstrained parameters z = phi^{-1}(p) from ball
 *          rows, enabling the matching euclidparam_* map flags.
 * The decoded ball rows are preserved in both directions (rows beyond the
 * tanh saturation edge clip to the boundary margin).  Returns the number of
 * converted rows, or -1 when the checkpoint's flag state does not match the
 * requested direction. */
int wubu_model_euclidparam_reparam(WuBuModel *m, int dir);

/* W2500-1752: Dual-generation checkpoint slot rotation (<base>.a.wubu / <base>.b.wubu) */
int wubu_save_dual_slot(const WuBuModel *m, const char *base_path, bool include_opt_state);
int wubu_load_dual_slot(WuBuModel *m, const char *base_path);
/* Warm-start: initialize with override_cfg (or checkpoint metadata), then copy
 * every matching (name, numel) tensor; newly added tensors stay cleanly initialized. */
int wubu_load_warm(WuBuModel *m, const char *path,
                   const WuBuConfig *override_cfg,
                   size_t *out_loaded, size_t *out_total);

/* Warm-start load: when cfg_override != NULL it replaces the checkpoint's stored config,
 * initializing any newly enabled MTP/patch tensors and skipping tensors no longer present. */
int wubu_load_with_config(WuBuModel *m, const char *path, const WuBuConfig *cfg_override);
/* Enable every WuBu design flag on an existing config; returns true if changed. */
bool wubu_config_enable_all_designs(WuBuConfig *cfg);
/* Load a checkpoint and migrate its config to all WuBu designs on. */
int wubu_load_with_all_designs(WuBuModel *m, const char *path);
/* Shannon entropy (natural log) of a 256-way softmax distribution over logits. */
double wubu_logits_entropy(const float *logits_256);

/* Causal dynamic byte-patch segmentation boundaries (Wave 3A). out_boundaries[t]=1
 * marks the start of a new patch at position t (strictly causal in tokens[0..t]). */
size_t wubu_compute_patch_boundaries(const WuBuConfig *cfg, const uint8_t *tokens,
                                     size_t T, uint8_t *out_boundaries);

/* Self-speculative greedy MTP draft-and-verify decoder (token-identical to greedy generate). */
int wubu_generate_speculative(const WuBuModel *m, const char *prompt, int max_new_tokens,
                              char *out_buf, size_t out_buf_cap,
                              double *out_tok_per_sec, double *out_accept_rate);

/* Load a checkpoint while overriding DeltaNet-2 memory config (warm-start base tensors
 * from a non-delta checkpoint into a delta-enabled model; delta tensors freshly initialized). */
int wubu_load_with_delta(WuBuModel *m, const char *path,
                         uint32_t delta_mem, uint32_t delta_rank,
                         float delta_beta_init);

/* Wave 4C: Central config validation, function-preserving growth, and FNV-1a file hash */
int      wubu_validate_config(const WuBuConfig *cfg, char *err_buf, size_t err_cap);
int      wubu_grow_width(WuBuModel *m, uint32_t target_d);
int      wubu_grow_depth(WuBuModel *m, uint32_t add_layers);

/* Wave 5C: Domain 08/09/10 checkpoint integrity, provenance, SIGUSR1, and eval diagnostics */
uint32_t wubu_crc32c(const void *data, size_t len);
uint64_t wubu_dataset_fingerprint(const uint8_t *data, size_t len);
uint64_t wubu_splitmix64(uint64_t x);
int      wubu_write_sidecar_json(const WuBuModel *m, const char *ckpt_path);
int      wubu_load_quarantine(WuBuModel *m, const char *path);
void     wubu_install_sigusr1_handler(void);
bool     wubu_sigusr1_consume(void);
bool     wubu_update_best_val(WuBuModel *m, double val_bpc, uint64_t step);
int      wubu_eval_diagnostics(const WuBuModel *m, const uint8_t *data, size_t data_len,
                               size_t max_bytes, WuBuEvalDiagnostics *out);
uint64_t wubu_fnv1a_file(const char *path, size_t *out_len);


/* Wave 5B: SwiGLU 8/3 fan-out helper (W2500-0258), Patch Pooling & Telemetry (W2500-1001, 1012, 1014, 1020, 1028),
 * & Streaming 512K-token Generation */
typedef struct {
    size_t   n_patches;
    size_t   total_bytes;
    double   mean_len;
    uint32_t min_len;
    uint32_t max_len;
    double   compression_ratio;
    uint32_t len_hist[WUBU_MODEL_MAX_PATCH_SIZE + 1u];
} WuBuPatchStats;

uint32_t wubu_swiglu_fanout(uint32_t d_model, uint32_t align);
size_t   wubu_detect_entropy_patch_boundaries(const uint8_t *tokens, size_t T,
                                              double ent_thresh, uint32_t min_len, uint32_t max_len,
                                              uint8_t *out_boundaries);
void     wubu_patch_pool_mean(const float *byte_embs, size_t patch_len, size_t d_model, float *out);
void     wubu_patch_pool_max(const float *byte_embs, size_t patch_len, size_t d_model, float *out);
void     wubu_patch_compute_stats(const uint8_t *boundaries, size_t T, WuBuPatchStats *out);
int      wubu_patch_format_hist(const WuBuPatchStats *st, char *buf, size_t cap);

/* Streaming O(1)-output-RAM generation supporting up to 524,288 tokens (--max-gen) */
typedef void (*WuBuTokenEmitFn)(uint8_t tok, void *user_ctx);

/* G7 long-output decode telemetry: all counters are O(1) and never grow with
 * the number of generated tokens. */
typedef struct {
    uint64_t steps;              /* decoded tokens observed by the guards */
    uint64_t repeat_penalized;   /* steps whose logits were adjusted */
    uint64_t ngram_banned;       /* candidate logits hard-banned by the n-gram set */
    uint64_t drift_clamps;       /* steps where the hidden-state norm was clipped */
    double   max_hidden_norm;    /* worst observed carried hidden-state L2 norm */
    double   mean_hidden_norm;   /* mean observed carried hidden-state L2 norm */
    double   segment_tok_per_s[4]; /* tok/s in each quarter of the generated run */
    uint32_t hist_cap;           /* effective trailing-token ring capacity */
    uint32_t repeat_window;      /* effective window for repeat/frequency penalties */
} WuBuStreamGuardStats;

int wubu_generate_stream(const WuBuModel *m,
                         const char *prompt,
                         uint32_t max_new_tokens,
                         double temperature,
                         double top_p,
                         uint64_t seed,
                         WuBuTokenEmitFn emit_fn,
                         void *user_ctx,
                         uint32_t *out_generated,
                         double *out_tok_per_sec);

int wubu_generate_stream_ex(const WuBuModel *m,
                            const char *prompt,
                            uint32_t max_new_tokens,
                            double temperature,
                            double top_p,
                            uint64_t seed,
                            WuBuTokenEmitFn emit_fn,
                            void *user_ctx,
                            uint32_t *out_generated,
                            double *out_tok_per_sec,
                            WuBuStreamGuardStats *out_guard);


/* =====================================================================
 * Wave 6C: C11 Replay Ring, Tensor Directory & Modularity, Ball Plugin ABI,
 *          Gradient-Free / Sliding-Window / Hive Eval & Safety Probes
 * ============================================================================ */

/* W2500-0781: C11 power-of-two replay ring in stream path */
typedef struct {
    uint8_t *buf;
    size_t   cap;        /* strict power of two */
    size_t   mask;       /* cap - 1 */
    size_t   write_pos;
    size_t   filled;
} WuBuReplayRing;

int  wubu_replay_ring_init(WuBuReplayRing *r, size_t min_cap_bytes);
void wubu_replay_ring_free(WuBuReplayRing *r);
void wubu_replay_ring_push(WuBuReplayRing *r, const uint8_t *data, size_t len);
int  wubu_replay_ring_sample_window(const WuBuReplayRing *r, uint64_t rng,
                                    uint8_t *out_buf, size_t win_len);

/* W2500-2003, 2004, 2005, 2031, 2032, 2035, 2037, 2039: Tensor Directory & Modularity */
typedef enum {
    WUBU_DTYPE_F32  = 0,
    WUBU_DTYPE_F16  = 1,
    WUBU_DTYPE_BF16 = 2,
    WUBU_DTYPE_INT8 = 3,
    WUBU_DTYPE_F64  = 4
} WuBuTensorDtype;

#define WUBU_TENSOR_FLAG_FROZEN (1u << 0)

typedef struct {
    char            name[96];
    uint64_t        offset;
    uint64_t        byte_len;
    uint64_t        numel;
    uint32_t        rank;
    uint64_t        shape[4];
    WuBuTensorDtype dtype;
    uint32_t        flags;
} WuBuTensorDirEntry;

typedef struct {
    WuBuTensorDirEntry *entries;
    size_t              count;
    size_t              cap;
} WuBuTensorDir;

typedef struct {
    const char *old_name;
    const char *new_name;
} WuBuTensorAlias;

uint64_t wubu_align_up_64(uint64_t offset);
bool     wubu_tensor_name_valid_prefix(const char *name);
int      wubu_tensor_dir_init(WuBuTensorDir *dir, size_t init_cap);
void     wubu_tensor_dir_free(WuBuTensorDir *dir);
int      wubu_tensor_dir_add(WuBuTensorDir *dir, const WuBuTensorDirEntry *entry);
void     wubu_tensor_dir_sort_canonical(WuBuTensorDir *dir);
bool     wubu_tensor_dir_is_canonical(const WuBuTensorDir *dir);
const WuBuTensorDirEntry *wubu_tensor_dir_find(const WuBuTensorDir *dir, const char *name);
bool     wubu_tensor_is_frozen(const WuBuTensorDirEntry *entry);
int      wubu_tensor_format_shape_kv(const WuBuTensorDirEntry *entry, char *out_buf, size_t out_cap);
const char *wubu_tensor_resolve_alias(const char *name, const WuBuTensorAlias *aliases, size_t n_aliases);

/* W2500-2065: Borrowed params pointer mode */
int wubu_model_attach_borrowed_params(WuBuModel *m, const WuBuConfig *cfg,
                                      float *ext_params, size_t ext_n_params);

/* W2500-2183, 2189, 2207: Ball Plugin Ops Interface, ABI Version & Tangent-Space LoRA Plugin */
#define WUBU_PLUGIN_ABI 1u

typedef struct WuBuBallPluginOps {
    const char *name;
    uint32_t    abi_version;
    int  (*forward)(void *plugin_state, const float *in_tangent, float *out_tangent, size_t dim);
    int  (*backward)(void *plugin_state, const float *in_tangent, const float *dout_tangent,
                     float *din_tangent, size_t dim, double lr);
    size_t (*state_size)(const void *plugin_state);
    int  (*save)(const void *plugin_state, uint8_t *buf, size_t cap, size_t *out_written);
    int  (*load)(void *plugin_state, const uint8_t *buf, size_t len);
} WuBuBallPluginOps;

bool wubu_ball_plugin_validate_abi(const WuBuBallPluginOps *ops);

typedef struct {
    size_t  dim;
    size_t  rank;
    double  alpha;
    float  *A; /* [rank x dim] */
    float  *B; /* [dim x rank] */
} WuBuLoRABallPlugin;

int  wubu_lora_ball_plugin_init(WuBuLoRABallPlugin *p, size_t dim, size_t rank, double alpha, uint64_t seed);
void wubu_lora_ball_plugin_free(WuBuLoRABallPlugin *p);
const WuBuBallPluginOps *wubu_lora_ball_plugin_ops(void);

/* W2500-2253, 2261, 2265, 2269, 2270, 2274, 2326, 2338, 2431: Eval & Safety Probes */
#define WUBU_LOAD_ERR_CONFIG_MISMATCH (-7)

typedef struct {
    double loss;
    double bpc;
    double ppl;
    size_t scored_bytes;
    size_t n_windows;
    double p50_ms;
    double p95_ms;
} WuBuSlidingEvalStats;

typedef struct {
    double mean_norm2;
    double min_norm2;
    double max_norm2;
    double contained_fraction; /* fraction of positions strictly < 1.0 - eps */
    size_t positions_checked;
} WuBuBallContainmentReport;

/* Per-layer routed-token load report for the curv_moe sparse experts. */
int wubu_ball_moe_load_probe(const WuBuModel *m, const uint8_t *data, size_t data_len,
                             int max_seqs, double *out_loads, size_t cap);
int wubu_curv_moe_load_probe(const WuBuModel *m, const uint8_t *data, size_t data_len,
                             int max_seqs, double *out_loads, size_t cap);

int wubu_eval_bytes_nograd(const WuBuModel *m,
                           const uint8_t *data,
                           size_t data_len,
                           int max_seqs,
                           WuBuEvalStats *out);

int wubu_eval_sliding_window(const WuBuModel *m,
                             const uint8_t *data,
                             size_t data_len,
                             size_t warmup_len,
                             size_t score_stride,
                             int max_windows,
                             WuBuSlidingEvalStats *out);

int wubu_eval_bytes_hive(const WuBuModel *m,
                         const uint8_t *data,
                         size_t data_len,
                         int max_seqs,
                         int num_workers,
                         WuBuEvalStats *out);

int wubu_verify_logits_loss_parity(const WuBuModel *m,
                                   const uint8_t *tokens,
                                   size_t seq_len,
                                   double *out_logits_loss,
                                   double *out_fb_loss,
                                   double *out_abs_diff);

int wubu_probe_ball_containment(const WuBuModel *m,
                                const uint8_t *tokens,
                                size_t seq_len,
                                double boundary_eps,
                                WuBuBallContainmentReport *out);

int wubu_verify_step_seq_parity(const WuBuModel *m,
                                const uint8_t *tokens,
                                size_t seq_len,
                                double *out_max_logit_diff,
                                double *out_max_norm2_diff);

int wubu_load_strict_config(WuBuModel *m, const char *path, const WuBuConfig *expected_cfg);

/* Live per-layer FFN tangent-input capture for calibrated physics folding. */
void   wubu_probe_begin_ffn_capture(float *buf, size_t cap_rows, size_t dim, uint32_t n_layers);
void   wubu_probe_end_ffn_capture(void);
size_t wubu_probe_ffn_capture_rows(uint32_t layer);

/* Live transformer-block probe support (G5): capture the real block forward
 * states into caller-owned buffers [max_layers x seq_len x dim].  Each buffer
 * may be NULL to skip that slot.  Capture is read-only and never alters the
 * forward computation; when inactive only a single NULL check runs. */
void   wubu_block_probe_begin_capture(float *in_buf, float *attn_buf,
                                      float *ffn_buf, float *out_buf,
                                      size_t seq_len, size_t dim,
                                      uint32_t max_layers);
void   wubu_block_probe_end_capture(void);
uint32_t wubu_block_probe_captured_layers(void);

/* Probe-only residual branch scale (default 1.0f = exact live training math).
 * Setting it to 0 exercises the live residual combine with alpha = 0.  It is
 * thread-local and only touched by the probe between forward calls. */
void   wubu_block_probe_set_res_alpha(float alpha);

/* Live embedding-dropout scale shared by the training forward and the block
 * probe.  rate <= 0 (or >= 0.9) is an exact identity returning 1.0f. */
float  wubu_emb_dropout_scale(float rate, uint64_t step, size_t pos, uint8_t tok);

/* Run the real WuBuPreTrain block forward (seq_forward_backward_impl) without
 * gradients or RNG consumption; returns the loss or -1.0 on invalid input. */
double wubu_model_block_probe_forward(const WuBuModel *m,
                                      const uint8_t *tokens, size_t seq_len);

/* Wave 6B tiny-SLM pretraining helpers (W2500-0286, 0287, 0291, 0406) */
void   wubu_embedding_norm_stats(const float *emb, size_t vocab, size_t dim,
                                 double *out_mean, double *out_max);
double wubu_emb_cosine_penalty(const float *emb, size_t n_rows, size_t dim,
                               double *grad_out);
float  wubu_fast_silu_scalar(float g);
double wubu_default_beta2_for_steps(int steps);
size_t wubu_ffn_topk_mask(const float *m, size_t rows, size_t cols, uint32_t k,
                          uint8_t *mask_out);
void   wubu_ffn_act_fwd(uint32_t act, const float *g, const float *up, float *out, size_t n);
void   wubu_ffn_act_bwd(uint32_t act, const float *g, const float *up,
                        float *df_gate, float *df_up, size_t n);
void   wubu_rmsnorm_fwd_f32(const float *x, const float *w, float *y, float *rrms_out,
                            size_t T, size_t D);
void   wubu_rmsnorm_bwd_f32(const float *x, const float *w, const float *rrms,
                            const float *dy, float *dx, double *dw, size_t T, size_t D);
void   wubu_hyp_rmsnorm_fwd_f32(const float *x, const float *w, float *y,
                                float *rrms_out, size_t T, size_t D,
                                double c, double qmax);
void   wubu_hyp_rmsnorm_bwd_f32(const float *x, const float *w, const float *dy,
                                float *dx, double *dw, size_t T, size_t D,
                                double c, double qmax, double *dc_acc);
void   wubu_hyp_rope_fwd_f32(float *u, size_t T, size_t H, size_t DH,
                             size_t pos_offset, float rope_base, float ctx_scale,
                             float yarn_scale, uint32_t yarn_orig_ctx,
                             uint32_t fallback_ctx, uint32_t max_ctx,
                             double c, double qmax, int inverse);
void   wubu_hyp_rope_bwd_f32(const float *u, float *du, size_t T, size_t H, size_t DH,
                             size_t pos_offset, float rope_base, float ctx_scale,
                             float yarn_scale, uint32_t yarn_orig_ctx,
                             uint32_t fallback_ctx, uint32_t max_ctx,
                             double c, double qmax, double *dc_acc);

/* Wave 6B byte-patch & MTP helpers (W2500-1031, 1036, 1037, 1039, 1045, 1095, 1142) */
double   wubu_entropy_bits_clamped(const float *probs, size_t n);
uint32_t wubu_patch_tiebreak_hash(uint32_t pos, uint32_t seed);
void     wubu_trigram_entropy_build(const uint8_t *data, size_t len,
                                    float *table, size_t table_size);
void     wubu_patch_reset_boundary_mask(uint8_t *mask, size_t T);
void     wubu_build_mtp_targets(const uint8_t *tokens, size_t T, uint32_t mtp_steps,
                                uint8_t bos, uint8_t *out_targets, uint8_t *out_valid);
double   wubu_kaiming_conv_init_scale(size_t kernel, size_t channels);
double   wubu_byte_entropy_floor(const uint8_t *data, size_t len,
                                 double *out_unigram_bits, double *out_bigram_bits);

/* Wave 6B long-context memory helpers (W2500-1264, 1267, 1268, 1273, 1274, 1275, 1287, 1292) */
void   wubu_state_topk_write(const float *u, const float *h_prev, float *h_out,
                             size_t d, size_t k);
void   wubu_state_boundary_reflect(double c, double *p, size_t d);
void   wubu_state_velocity_step(double gamma, double *vel, float *h,
                                const float *h_prev, size_t d);
double wubu_delta_surprise_score(const float *logits, uint8_t target, size_t V);
bool   wubu_delta_novelty_gate(double c, const double *u, const double *h,
                               size_t d, double delta_min);
double wubu_state_trust_region_scale(double step_norm, double prev_norm, double rho_max);
void   wubu_state_magnitude_telemetry(const float *state, size_t n,
                                      double *out_mean_abs, double *out_max_abs);
void   wubu_delta_per_head_decay(const float *raw_logits, double *out_decay,
                                 size_t n_heads);

/* Shared Poincare geodesic vocabulary readout (geodesic_decode). Logits are
 * -d_c(h_t, e_v)^2 / tau with learned positive tau and a squared-distance
 * clamp; the backward pass is the exact analytic derivative through the
 * exponential map and the distance. */
int    wubu_geo_logits_fwd(const float *xf, const float *emb,
                           size_t T, size_t V, size_t D,
                           double c, double tau, double max_d2, float *logits);
int    wubu_geo_logits_bwd(const float *xf, const float *emb,
                           size_t T, size_t V, size_t D,
                           double c, double tau, double max_d2,
                           const float *dlogits, float *dxf_out,
                           double *grad_emb, double *d_logtau);

void wubu_lorentz_mix_rows(const WuBuModel *m, const float *hid, size_t T,
                           float *logits, float *base_out, float *lor_out,
                           double *g_out, double *scale_out);
void wubu_lorentz_backward(const WuBuModel *m, const float *xf, size_t T,
                           const float *dlor, float *dxf_acc, double *grad_accum);
void wubu_lorentz_mix_host(WuBuModel *m, const float *hid, size_t T,
                           float *logits, float *base_out, float *lor_out);
void wubu_lorentz_backward_host(WuBuModel *m, const float *xf, size_t T,
                                const float *dlor, float *dxf_acc, float *grad_f32);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_MODEL_H */


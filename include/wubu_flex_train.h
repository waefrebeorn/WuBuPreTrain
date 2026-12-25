/*
 * wubu_flex_train.h -- Self-contained flexible training primitives on nested
 * Poincare balls: Multi-head Latent Attention (MLA) with decoupled GyroRoPE,
 * Multi-Token Prediction (MTP), Group Relative Policy Optimization (GRPO)
 * with verifiable reward oracles, and CanvasGPT pages nested inside balls.
 *
 * Pure C11 (libc + libm only). Timeless naming; no version-coded filenames,
 * symbols, or macros. Every curvature, radius, scale, threshold, schedule and
 * geometry value is supplied by a caller-owned config struct or tensor; the
 * *_default_cfg helpers only provide starting points.
 */
#ifndef WUBU_FLEX_TRAIN_H
#define WUBU_FLEX_TRAIN_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Deterministic RNG and scalar/vector helpers
 * ========================================================================== */

uint64_t wubu_flex_splitmix64(uint64_t *state);
double   wubu_flex_uniform01(uint64_t *state);
double   wubu_flex_gaussian(uint64_t *state);

double wubu_flex_dot(const double *a, const double *b, size_t n);
double wubu_flex_norm_sq(const double *a, size_t n);
int    wubu_flex_all_finite(const double *x, size_t n);
int    wubu_flex_softmax(const double *logits, size_t n, double *probs);
int    wubu_flex_argmax(const double *x, size_t n, size_t *out_idx);

/* Rank-k SVD reconstruction of a dense m x n matrix (n <= dims). Truncated
 * rank is supplied by the caller; out_singular_values may be NULL. Returns
 * relative Frobenius reconstruction error ||A - A_k||_F / ||A||_F. */
int wubu_flex_svd_rank_k(const double *a, size_t m, size_t n, size_t k,
                         double *out_approx, double *out_rel_err,
                         double *out_singular_values);

/* ==========================================================================
 * Poincare ball primitives (exact double precision, curvature c > 0)
 * ========================================================================== */

void   wubu_flex_mobius_add(double c, const double *u, const double *v,
                            double *out, size_t d);
void   wubu_flex_exp0(double c, const double *v, double *out, size_t d);
void   wubu_flex_log0(double c, const double *y, double *out, size_t d);
void   wubu_flex_ball_project(double c, double *x, size_t d, double max_norm_sq);
double wubu_flex_poincare_dist(double c, const double *u, const double *v, size_t d);
double wubu_flex_max_norm_sq(const double *x, size_t n, size_t dim);

/* ==========================================================================
 * Multi-head Latent Attention (MLA) on the Poincare ball with decoupled
 * GyroRoPE positional keys
 * ========================================================================== */

typedef struct {
    size_t d_model;
    size_t n_heads;
    size_t d_head;
    size_t d_latent;      /* low-rank KV latent width */
    size_t d_rope;        /* decoupled positional key width (even) */
    double c;             /* Poincare curvature */
    double ball_radius_sq;/* interior closure bound on ||x||^2 */
    double rope_base;     /* GyroRoPE base frequency */
    double rope_scale;    /* GyroRoPE position scale */
    double lift_scale;    /* tangent -> ball lift scale */
    double content_scale; /* content score scale */
    double position_scale;/* positional score scale */
    double init_std;
    int    causal;
} WuBuMlaCfg;

typedef struct {
    WuBuMlaCfg cfg;
    double *w_dkv; /* [d_latent x d_model] */
    double *w_uk;  /* [n_heads*d_head x d_latent] */
    double *w_uv;  /* [n_heads*d_head x d_latent] */
    double *w_q;   /* [n_heads*d_head x d_model] */
    double *w_qr;  /* [n_heads*d_rope x d_model] */
    double *w_kr;  /* [d_rope x d_model] */
    double *w_o;   /* [d_model x n_heads*d_head] */
} WuBuMla;

void   wubu_mla_default_cfg(WuBuMlaCfg *cfg);
int    wubu_mla_init(WuBuMla *mla, const WuBuMlaCfg *cfg, uint64_t seed);
void   wubu_mla_destroy(WuBuMla *mla);
double wubu_mla_kv_compression_ratio(const WuBuMlaCfg *cfg);
size_t wubu_mla_kv_cache_elements(const WuBuMlaCfg *cfg);
int    wubu_mla_compress(const WuBuMla *mla, const double *h, double *latent);
int    wubu_mla_expand_kv(const WuBuMla *mla, const double *latent,
                          double *k, double *v);
int    wubu_mla_dense_kv(const WuBuMla *mla, const double *h,
                         double *k, double *v);
double wubu_mla_reconstruction_error(const WuBuMla *mla,
                                     const double *h, size_t T);
int    wubu_mla_gyro_rope_tangent(const WuBuMlaCfg *cfg, const double *key,
                                  size_t pos, double *out_tangent);
int    wubu_mla_gyro_rope(const WuBuMla *mla, const double *key, size_t pos,
                          double *out_point);
int    wubu_mla_forward(const WuBuMla *mla, const double *h, size_t T,
                        double *out, double *out_max_bn2);

/* ==========================================================================
 * Multi-Token Prediction (MTP) with D sequential heads and analytical grads
 * ========================================================================== */

typedef struct {
    size_t vocab_size;
    size_t d_model;
    size_t n_heads;        /* prediction depths D (>= 3 supported) */
    size_t context_window; /* causal context window over preceding tokens */
    double loss_weight;    /* joint loss multiplier */
    double init_std;
} WuBuMtpCfg;

typedef struct {
    WuBuMtpCfg cfg;
    double *embed;      /* [vocab_size * d_model] */
    double *ctx_w;      /* [context_window * d_model] causal depthwise kernel */
    double *w_head;     /* [n_heads * vocab_size * d_model] */
    double *b_head;     /* [n_heads * vocab_size] */
    double *g_embed;
    double *g_ctx_w;
    double *g_w_head;
    double *g_b_head;
    double *adam_m;
    double *adam_v;
    uint64_t adam_t;
} WuBuMtp;

void wubu_mtp_default_cfg(WuBuMtpCfg *cfg);
int  wubu_mtp_init(WuBuMtp *m, const WuBuMtpCfg *cfg, uint64_t seed);
void wubu_mtp_destroy(WuBuMtp *m);
int  wubu_mtp_zero_grad(WuBuMtp *m);
int  wubu_mtp_forward(const WuBuMtp *m, const uint32_t *tokens, size_t T,
                      double *out_loss, double *out_per_head);
int  wubu_mtp_loss_and_grad(WuBuMtp *m, const uint32_t *tokens, size_t T,
                            double *out_loss, double *out_per_head);
int  wubu_mtp_adam_step(WuBuMtp *m, double lr, double beta1, double beta2,
                        double eps, double weight_decay);

/* ==========================================================================
 * GRPO RL with verifiable reward oracles, PPO clip, and KL penalty
 * ========================================================================== */

typedef enum {
    WUBU_REWARD_OP_ADD = 0,
    WUBU_REWARD_OP_SUB = 1,
    WUBU_REWARD_OP_MUL = 2
} WuBuRewardOp;

typedef struct {
    uint32_t left;
    uint32_t right;
    WuBuRewardOp op;
    uint32_t target; /* canonical answer value in [0, n_values) */
} WuBuRlPrompt;

typedef struct {
    size_t n_values;
    double w_arithmetic;
    double w_format;
    double w_logic;
} WuBuRewardCfg;

typedef struct {
    double total;
    double arithmetic;
    double format;
    double logic;
} WuBuRewardBreakdown;

void     wubu_reward_default_cfg(WuBuRewardCfg *cfg);
uint32_t wubu_reward_reference_value(const WuBuRlPrompt *prompt, size_t n_values);
int      wubu_reward_oracle(const WuBuRewardCfg *cfg, const WuBuRlPrompt *prompt,
                            size_t action, WuBuRewardBreakdown *out);

typedef struct {
    size_t n_prompts;
    size_t n_values;      /* action space = 2 * n_values (raw + formatted) */
    size_t d_state;
    double c;
    double ball_radius_sq;
    double logit_scale;
    double init_std;
    size_t n_features;    /* 0: per-prompt free state; >0: shared feature encoder */
} WuBuGrpoPolicyCfg;

typedef struct {
    WuBuGrpoPolicyCfg cfg;
    size_t n_actions;
    double *state;      /* [n_prompts * d_state], ball-embedded */
    double *action;     /* [n_actions * d_state], ball-embedded */
    double *feature_w;  /* [n_actions * n_features] shared linear prompt head */
    uint64_t rng;
} WuBuGrpoPolicy;

size_t wubu_grpo_prompt_feature_count(size_t n_values);
int    wubu_grpo_prompt_features(const WuBuRlPrompt *prompt, size_t n_values,
                                 double *out_features);

void   wubu_grpo_policy_default_cfg(WuBuGrpoPolicyCfg *cfg);
int    wubu_grpo_policy_init(WuBuGrpoPolicy *p, const WuBuGrpoPolicyCfg *cfg,
                             uint64_t seed);
void   wubu_grpo_policy_destroy(WuBuGrpoPolicy *p);
int    wubu_grpo_policy_logits(const WuBuGrpoPolicy *p, size_t prompt,
                               double *logits);
int    wubu_grpo_policy_probs(const WuBuGrpoPolicy *p, size_t prompt,
                              double *probs);
double wubu_grpo_expected_reward(const WuBuGrpoPolicy *p,
                                 const WuBuRlPrompt *prompts, size_t n_prompts,
                                 const WuBuRewardCfg *reward_cfg);
double wubu_grpo_policy_max_bn2(const WuBuGrpoPolicy *p);
int    wubu_grpo_policy_all_finite(const WuBuGrpoPolicy *p);

double wubu_ppo_clipped_surrogate(double ratio, double advantage, double clip_eps);
int    wubu_grpo_kl_divergence(const double *p, const double *p_ref, size_t n,
                               double *out_kl);
int    wubu_grpo_group_advantages(const double *rewards, size_t n, double eps,
                                  double *out_adv);

typedef struct {
    size_t group_size;
    size_t ppo_epochs;
    double clip_eps;
    double kl_coef;
    double lr;
    double advantage_eps;
    double grad_clip;
    double max_norm_sq;
} WuBuGrpoStageCfg;

typedef struct {
    double mean_reward;
    double mean_kl;
    double clip_fraction;
    double loss;
    double max_bn2;
    int    finite;
    size_t iterations;
} WuBuGrpoStats;

typedef struct {
    size_t iterations;
    WuBuGrpoStageCfg stage;
} WuBuGrpoStage;

void wubu_grpo_stage_default_cfg(WuBuGrpoStageCfg *cfg);
int  wubu_grpo_update(WuBuGrpoPolicy *policy,
                      const WuBuRlPrompt *prompts, size_t n_prompts,
                      const WuBuRewardCfg *reward_cfg,
                      const WuBuGrpoStageCfg *stage_cfg,
                      const double *ref_state, const double *ref_action,
                      WuBuGrpoStats *stats);
int  wubu_grpo_run_stage(WuBuGrpoPolicy *policy,
                         const WuBuRlPrompt *prompts, size_t n_prompts,
                         const WuBuRewardCfg *reward_cfg,
                         const WuBuGrpoStage *stage,
                         const double *ref_state, const double *ref_action,
                         WuBuGrpoStats *out_stats);
int  wubu_grpo_cold_start(WuBuGrpoPolicy *policy,
                          const WuBuRlPrompt *prompts, const uint32_t *targets,
                          size_t n_prompts, double lr, size_t steps,
                          double max_norm_sq);

/* ==========================================================================
 * CanvasGPT: 2D spatial canvas pages nested inside Poincare balls
 * ========================================================================== */

typedef struct {
    size_t grid_w;
    size_t grid_h;
    size_t cell_dim;       /* RGB = 3, token = 1, or arbitrary */
    size_t coord_dim;      /* 2D coordinate ball embedding width (even >= 4) */
    size_t max_pages;
    size_t max_depth;
    size_t max_children;
    double c_root;         /* root ball curvature */
    double c_depth_decay;  /* c(depth) = c_root * c_depth_decay^depth */
    double ball_radius_sq; /* interior closure bound */
    double coord_scale;
    double coord_harmonic_decay;
    double coord_freq;
    double attn_temperature;
} WuBuCanvasCfg;

typedef struct {
    size_t id;
    size_t parent;      /* SIZE_MAX for the root */
    size_t depth;
    size_t grid_w;
    size_t grid_h;
    size_t cell_dim;
    size_t coord_dim;
    double c;           /* ball curvature at this depth */
    double anchor_x;    /* 2D anchor coordinate in [-1, 1]^2 root frame */
    double anchor_y;
    size_t cursor_x;
    size_t cursor_y;
    double *cells;      /* [grid_h * grid_w * cell_dim] */
    double *coords;     /* [grid_h * grid_w * coord_dim] ball embeddings */
} WuBuCanvasPage;

typedef struct {
    WuBuCanvasCfg cfg;
    WuBuCanvasPage *pages;   /* [max_pages] indexed by page id */
    size_t *children;        /* [max_pages * max_children], SIZE_MAX sentinel */
    size_t *n_children;      /* [max_pages] */
    size_t n_pages;
} WuBuCanvas;

typedef struct {
    size_t page_id;
    size_t grid_w;
    size_t grid_h;
    size_t cell_dim;
    double *cells;
    double *coords;
} WuBuCanvasSnapshot;

typedef struct {
    double x;
    double y;
    size_t depth;
} WuBuCanvasQuery;

void wubu_canvas_default_cfg(WuBuCanvasCfg *cfg);
int  wubu_canvas_init(WuBuCanvas *cv, const WuBuCanvasCfg *cfg);
void wubu_canvas_destroy(WuBuCanvas *cv);
int  wubu_canvas_add_page(WuBuCanvas *cv, size_t parent, double anchor_x,
                          double anchor_y, size_t *out_id);
int  wubu_canvas_coord_embed(const WuBuCanvas *cv, double c, double x, double y,
                             double *out_coord);
int  wubu_canvas_cursor_set(WuBuCanvas *cv, size_t page_id, size_t x, size_t y);
int  wubu_canvas_patch_write(WuBuCanvas *cv, size_t page_id, size_t x, size_t y,
                             size_t w, size_t h, const double *data);
int  wubu_canvas_patch_read(const WuBuCanvas *cv, size_t page_id, size_t x,
                            size_t y, size_t w, size_t h, double *out);
int  wubu_canvas_cursor_patch_write(WuBuCanvas *cv, size_t page_id, size_t w,
                                    size_t h, const double *data);
int  wubu_canvas_cursor_patch_read(const WuBuCanvas *cv, size_t page_id, size_t w,
                                   size_t h, double *out);
int  wubu_canvas_cell_write(WuBuCanvas *cv, size_t page_id, size_t x, size_t y,
                            const double *cell);
int  wubu_canvas_cell_read(const WuBuCanvas *cv, size_t page_id, size_t x,
                           size_t y, double *cell);
int  wubu_canvas_snapshot_take(const WuBuCanvas *cv, size_t page_id,
                               WuBuCanvasSnapshot *snap);
void wubu_canvas_snapshot_destroy(WuBuCanvasSnapshot *snap);
int  wubu_canvas_snapshot_restore(WuBuCanvas *cv, const WuBuCanvasSnapshot *snap);
int  wubu_canvas_diff(const WuBuCanvasSnapshot *snap, const WuBuCanvas *cv,
                      size_t page_id, double *out_cell_diff,
                      uint8_t *out_changed_mask);
int  wubu_canvas_retrieve(const WuBuCanvas *cv, const WuBuCanvasQuery *query,
                          size_t *out_page);
int  wubu_canvas_spatial_attention_fwd(const WuBuCanvasPage *page,
                                       const double *query_coord,
                                       double temperature, double *out_attended,
                                       double *out_weights);
int  wubu_canvas_spatial_attention_bwd(const WuBuCanvasPage *page,
                                       const double *query_coord,
                                       double temperature,
                                       const double *d_attended,
                                       double *d_query, double *d_cells);
double wubu_canvas_max_coord_bn2(const WuBuCanvas *cv, size_t page_id);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_FLEX_TRAIN_H */

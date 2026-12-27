/*
 * wubu_flex_infer.h -- Unified multi-mode inference & decoding engine for ~ WuBu ~.
 *
 * Pure C11, self-contained (libc + libm only). Timeless naming, no version
 * suffixes in symbols, no hardcoded manifold constants or hyperparameters:
 * every curvature, temperature, threshold, and controller gain is supplied via
 * runtime configuration structs.
 *
 * Decoding modes:
 *   1. Autoregressive sampler suite: greedy, temperature, top-k, top-p,
 *      min-p, typical-p, Mirostat v2, DRY/repetition penalties, and exact
 *      CFG/JSON-grammar constrained masking.
 *   2. Speculative / MTP parallel draft-verify decoding with exact rejection
 *      sampling (lossless target distribution).
 *   3. Masked diffusion / rectified-flow parallel canvas unmasking for token
 *      grids and RGB canvases.
 *   4. Test-time compute: beam search, hyperbolic MCTS, and Best-of-N
 *      geodesic consensus decoding.
 *   5. Adaptive looped-ball early-exit pondering.
 *
 * Usage modes:
 *   1. Streaming chat / completion
 *   2. Fill-in-the-Middle (FIM) bidirectional infilling
 *   3. CanvasGPT 2D spatial page editing (patch/cursor operations)
 *   4. Structured JSON / tool-call constrained generation
 *   5. Hyperbolic embedding / geodesic retrieval / reranking
 *   6. Omni multimodal unified I/O dispatcher (text, Zephyr audio, RGB, video)
 */
#ifndef WUBU_FLEX_INFER_H
#define WUBU_FLEX_INFER_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ======================================================================== */
/* 1. Deterministic RNG and probability primitives                          */
/* ======================================================================== */

typedef struct {
    uint64_t state;
    uint64_t inc;
} WuBuFlexRng;

void     wubu_flex_rng_seed(WuBuFlexRng *rng, uint64_t seed);
uint32_t wubu_flex_rng_u32(WuBuFlexRng *rng);
double   wubu_flex_rng_f64(WuBuFlexRng *rng);

double wubu_logsumexp(const float *logits, uint32_t n);
int    wubu_softmax(const float *logits, uint32_t n, float temperature, float *probs);
double wubu_entropy_nats(const float *probs, uint32_t n);
double wubu_entropy_bits(const float *probs, uint32_t n);
double wubu_total_variation(const float *p, const float *q, uint32_t n);
double wubu_kl_divergence(const float *p, const float *q, uint32_t n);
int    wubu_argmax(const float *values, uint32_t n, uint32_t *out);
int    wubu_sample_probs(const float *probs, uint32_t n, WuBuFlexRng *rng, uint32_t *out);

/* ======================================================================== */
/* 2. Autoregressive sampler suite                                          */
/* ======================================================================== */

typedef enum {
    WUBU_SAMPLE_GREEDY   = 0,
    WUBU_SAMPLE_STOCHASTIC = 1,
    WUBU_SAMPLE_MIROSTAT = 2
} WuBuSamplerKind;

typedef struct {
    WuBuSamplerKind kind;
    float    temperature;         /* <= 0 forces greedy */
    uint32_t top_k;               /* 0 disables */
    float    top_p;               /* 1.0 disables */
    float    min_p;               /* 0.0 disables */
    float    typical_p;           /* 1.0 disables */
    float    repetition_penalty;  /* 1.0 disables */
    float    frequency_penalty;   /* 0.0 disables */
    float    presence_penalty;    /* 0.0 disables */
    float    dry_multiplier;      /* 0.0 disables */
    float    dry_base;            /* exponential base for DRY penalty */
    uint32_t dry_allowed_length;  /* free repeat length before DRY fires */
    uint32_t dry_max_exponent;    /* clamp on DRY exponent */
    float    mirostat_tau;        /* target surprise in bits */
    float    mirostat_eta;        /* controller learning rate */
    float    mirostat_max_surprise;
} WuBuSamplerConfig;

void wubu_sampler_config_default(WuBuSamplerConfig *cfg);

typedef struct {
    double   mu;
    double   tau;
    double   eta;
    uint64_t steps;
    double   surprise_sum;
} WuBuMirostatState;

void wubu_mirostat_init(WuBuMirostatState *st, const WuBuSamplerConfig *cfg);

typedef struct {
    uint32_t token;
    uint32_t candidates;
    float    prob;
    float    entropy_bits;
    float    surprise_bits;
    uint8_t  greedy;
} WuBuSampleInfo;

int wubu_sample_logits(const float *logits, uint32_t vocab,
                       const WuBuSamplerConfig *cfg,
                       const uint32_t *history, uint32_t history_len,
                       WuBuMirostatState *mirostat,
                       WuBuFlexRng *rng,
                       const uint8_t *token_mask,
                       uint32_t *out_token, WuBuSampleInfo *info);

/* ======================================================================== */
/* 3. Exact CFG / JSON grammar constrained masking                          */
/* ======================================================================== */

typedef struct {
    uint32_t vocab;
    uint32_t n_states;
    uint32_t start_state;
    uint32_t accept_state;
    const uint8_t  *allowed;    /* n_states * vocab: 1 = allowed */
    const uint32_t *next_state; /* n_states * vocab: next state or UINT32_MAX */
    uint32_t state;
} WuBuCfgGrammar;

void     wubu_cfg_grammar_init(WuBuCfgGrammar *g, uint32_t vocab, uint32_t n_states,
                               uint32_t start_state, uint32_t accept_state,
                               const uint8_t *allowed, const uint32_t *next_state);
uint32_t wubu_cfg_grammar_mask(const WuBuCfgGrammar *g, uint8_t *mask_out);
int      wubu_cfg_grammar_accept(WuBuCfgGrammar *g, uint32_t token);

typedef struct {
    uint32_t vocab;
    uint32_t max_depth;
    uint32_t depth;
    uint8_t *containers;    /* max_depth entries: 0 = object, 1 = array */
    uint32_t phase;
    uint8_t  string_is_key;
    uint8_t  escape;
    uint8_t  unicode_left;
    uint8_t  number_state;
    uint8_t  literal_id;
    uint8_t  literal_pos;
    uint8_t  started;
    uint8_t  finished;
} WuBuJsonGrammar;

int  wubu_json_grammar_init(WuBuJsonGrammar *g, uint32_t vocab, uint32_t max_depth);
void wubu_json_grammar_free(WuBuJsonGrammar *g);
int  wubu_json_grammar_mask(const WuBuJsonGrammar *g, uint8_t *mask_out);
int  wubu_json_grammar_accept(WuBuJsonGrammar *g, uint32_t token);
int  wubu_json_grammar_done(const WuBuJsonGrammar *g);

/* ======================================================================== */
/* 4. Speculative / MTP parallel draft-verify decoding                      */
/* ======================================================================== */

typedef struct {
    uint64_t draft_tokens;
    uint64_t accepted;
    uint64_t rejected;
    uint64_t target_calls;
    uint64_t emitted_tokens;
    double   acceptance_rate;
    double   speedup;
} WuBuSpecStats;

/*
 * draft_probs  : n_draft * vocab, distribution q_i over the drafted token.
 * target_probs : (n_draft + 1) * vocab, target distribution p_i.
 * The emitted sequence is provably distributed as the target model.
 */
int wubu_speculative_verify(const float *draft_probs,
                            const float *target_probs,
                            uint32_t n_draft,
                            uint32_t vocab,
                            WuBuFlexRng *rng,
                            uint32_t *out_tokens,
                            uint32_t out_cap,
                            uint32_t *out_count,
                            WuBuSpecStats *stats);

/*
 * Greedy-exact verifier over the same row layout.  Each drafted token is
 * accepted only when it equals the target argmax; the first mismatch emits
 * the target argmax in its place and stops the chain.  If every drafted token
 * matches, the bonus target argmax is appended.  The emitted sequence is
 * token-identical to verifier-only greedy decoding.
 */
int wubu_speculative_verify_greedy(const float *draft_probs,
                                   const float *target_probs,
                                   uint32_t n_draft,
                                   uint32_t vocab,
                                   uint32_t *out_tokens,
                                   uint32_t out_cap,
                                   uint32_t *out_count,
                                   WuBuSpecStats *stats);

/* Maximum number of draft tokens verified in a single MTP speculative pass. */
#define WUBU_MTP_DRAFT_MAX 16u

/*
 * MTP draft logits callback: fills ``vocab`` unnormalized logits for the
 * token following ``ctx_tokens[0..n_ctx)``.  Implementations must be
 * deterministic.  The MTP draft path turns these logits into per-step draft
 * distributions and verifies them against the target model.
 */
typedef int (*WuBuMtpDraftLogitsFn)(void *ctx,
                                    const uint32_t *ctx_tokens, uint32_t n_ctx,
                                    float *logits_out);

/*
 * MLA latent-KV budget: full multi-head KV stores K and V for every head
 * (2 * n_heads * d_head elements per token per layer); the latent path stores
 * the compressed latent plus the decoupled RoPE key
 * (d_latent + d_rope elements per token per layer).
 */
typedef struct {
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t d_head;
    uint32_t d_latent;
    uint32_t d_rope;
    uint32_t max_seq;
    uint32_t bytes_per_elem;
} WuBuMlaKvBudgetConfig;

typedef struct {
    uint64_t full_bytes_per_token;
    uint64_t latent_bytes_per_token;
    uint64_t full_total_bytes;
    uint64_t latent_total_bytes;
    uint64_t saved_total_bytes;
    double   compression_ratio;
} WuBuMlaKvBudget;

void wubu_mla_kv_budget_config_default(WuBuMlaKvBudgetConfig *cfg);
int  wubu_mla_kv_budget(const WuBuMlaKvBudgetConfig *cfg, WuBuMlaKvBudget *out);

typedef struct {
    uint32_t max_new_tokens;
    uint32_t n_draft;            /* draft tokens per verifier pass */
    WuBuMtpDraftLogitsFn draft_logits;
    void    *draft_ctx;
    uint8_t  greedy;             /* 1 = exact greedy verify (default) */
    uint8_t  has_stop_token;
    uint32_t stop_token;
    /* Optional MLA latent-KV budget tracked alongside decoding. */
    const WuBuMlaKvBudgetConfig *mla_kv;
} WuBuMtpSpecConfig;

typedef struct {
    uint64_t verifier_passes;
    uint64_t draft_tokens;
    uint64_t accepted_tokens;
    uint64_t rejected_tokens;
    uint64_t emitted_tokens;
    uint64_t target_calls;
    double   acceptance_rate;    /* accepted_tokens / draft_tokens */
    double   accepted_per_pass;  /* accepted_tokens / verifier_passes */
    double   speedup;            /* emitted_tokens / verifier_passes */
    uint64_t full_kv_bytes;
    uint64_t latent_kv_bytes;
    double   kv_compression_ratio;
    uint32_t n_processed_tokens;
} WuBuMtpSpecStats;

void wubu_mtp_spec_config_default(WuBuMtpSpecConfig *cfg);

/* KV cache storage layouts for the full-KV baseline and the MLA latent path. */
typedef struct {
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t d_head;
    uint32_t d_latent;
    uint32_t d_rope;
    uint32_t cap_tokens;
    uint32_t bytes_per_elem;
    uint8_t  latent_kv;          /* 0 = full K/V, 1 = MLA latent + RoPE */
} WuBuFlexKvCacheConfig;

typedef struct {
    uint8_t *storage;
    size_t   bytes;
    uint32_t cap_tokens;
    uint32_t per_token_bytes;
    uint8_t  latent_kv;
} WuBuFlexKvCache;

void wubu_flex_kv_cache_config_default(WuBuFlexKvCacheConfig *cfg);
int  wubu_flex_kv_cache_init(WuBuFlexKvCache *cache, const WuBuFlexKvCacheConfig *cfg);
void wubu_flex_kv_cache_free(WuBuFlexKvCache *cache);

/* ======================================================================== */
/* 5. Masked diffusion / rectified-flow parallel canvas unmasking           */
/* ======================================================================== */

#define WUBU_DIFFUSION_HISTORY_MAX 128u

typedef struct {
    uint32_t vocab;
    uint32_t steps;
    uint32_t mask_token;
    float    unmask_fraction;     /* fraction of masked positions per step */
    uint32_t min_unmask;          /* minimum positions unmasked per step */
    float    temperature;
    uint32_t confidence_mode;     /* 0 = max prob, 1 = negative entropy */
    uint32_t rows;                /* 2D CanvasGPT page rows (0 => 1D line) */
    uint32_t cols;                /* 2D CanvasGPT page cols (0 => 1D line) */
} WuBuDiffusionConfig;

typedef struct {
    uint32_t steps_used;
    uint32_t initial_masked;
    uint32_t unmasked_total;
    uint32_t remaining_masked;
    double   mean_confidence;
    double   final_entropy_bits;
    uint32_t history_len;
    uint32_t step_masked[WUBU_DIFFUSION_HISTORY_MAX];
    uint32_t step_unmasked[WUBU_DIFFUSION_HISTORY_MAX];
    uint32_t step_remaining[WUBU_DIFFUSION_HISTORY_MAX];
    double   step_confidence[WUBU_DIFFUSION_HISTORY_MAX];
    double   step_entropy[WUBU_DIFFUSION_HISTORY_MAX];
    /* Mean conditional log-likelihood (nats) of the tokens revealed at each
     * unmask step, scored under the model's own (unit-temperature) softmax. */
    double   step_cond_loglik[WUBU_DIFFUSION_HISTORY_MAX];
    double   mean_cond_loglik;
} WuBuDiffusionStats;

typedef void (*WuBuDiffusionLogitsFn)(const uint32_t *grid, uint32_t n_pos,
                                      uint32_t step, uint32_t steps,
                                      void *ctx, float *logits_out);

int wubu_diffusion_unmask(const WuBuDiffusionConfig *cfg,
                          const uint32_t *initial_grid, uint32_t n_pos,
                          WuBuDiffusionLogitsFn fn, void *ctx,
                          WuBuFlexRng *rng,
                          uint32_t *out_grid, WuBuDiffusionStats *stats);

/* 2D CanvasGPT page diffusion (row-major R x C page nested inside the WuBu ball). */
int wubu_canvas_diffusion_unmask(const WuBuDiffusionConfig *cfg,
                                 const uint32_t *initial_page,
                                 WuBuDiffusionLogitsFn fn, void *ctx,
                                 WuBuFlexRng *rng,
                                 uint32_t *out_page, WuBuDiffusionStats *stats);

/* Ball coordinate norm^2 of a 2D page cell, using the configured curvature. */
double wubu_canvas_page_ball_norm2(uint32_t role_row, uint32_t col,
                                   uint32_t rows, uint32_t cols,
                                   double curvature);
double wubu_canvas_page_mean_ball_norm2(uint32_t rows, uint32_t cols, double curvature);

typedef void (*WuBuFlowVelocityFn)(const float *x, uint32_t n, float t,
                                   void *ctx, float *v_out);

int wubu_rectified_flow_integrate(const float *x_init, uint32_t n, uint32_t steps,
                                  WuBuFlowVelocityFn fn, void *ctx,
                                  float *x_out, double *rmse_out);

/* ======================================================================== */
/* 6. Adaptive looped-ball early-exit pondering                             */
/* ======================================================================== */

typedef struct {
    uint32_t max_loops;
    uint32_t min_loops;
    float    entropy_tol_bits;
    float    delta_tol;
    uint32_t hidden_dim;
} WuBuPonderConfig;

typedef struct {
    uint32_t token;
    uint32_t loop;
    uint32_t hidden_dim;
    const uint32_t *context;
    uint32_t n_ctx;
    const float *prev_hidden;
} WuBuPonderInput;

typedef void (*WuBuPonderFn)(const WuBuPonderInput *in, void *ctx,
                             float *hidden_out, float *logits_out);

typedef struct {
    uint32_t loops_used;
    float    final_entropy_bits;
    float    final_delta;
    uint8_t  early_exit;
    uint32_t token;
} WuBuPonderStats;

int wubu_ponder_decode(const WuBuPonderConfig *cfg, uint32_t token, uint32_t vocab,
                       const uint32_t *context, uint32_t n_ctx,
                       WuBuPonderFn fn, void *ctx, WuBuFlexRng *rng,
                       uint32_t *out_token, WuBuPonderStats *stats);

/* ======================================================================== */
/* 7. Test-time compute: beam, hyperbolic MCTS, Best-of-N consensus         */
/* ======================================================================== */

typedef void (*WuBuSeqLogitsFn)(void *ctx, const uint32_t *seq, uint32_t len,
                                float *logits_out);

typedef struct {
    uint32_t vocab;
    uint32_t max_len;
    uint32_t beam_width;
    float    length_penalty;
    uint32_t eos_token;
    uint8_t  has_eos;
    float    temperature;
} WuBuBeamConfig;

int wubu_beam_search(const WuBuBeamConfig *cfg,
                     const uint32_t *prompt, uint32_t prompt_len,
                     WuBuSeqLogitsFn fn, void *ctx,
                     uint32_t *out_seq, uint32_t out_cap,
                     uint32_t *out_len, double *out_score);

typedef float (*WuBuMctsRewardFn)(const uint32_t *actions, uint32_t depth, void *ctx);

typedef struct {
    uint32_t n_actions;
    uint32_t max_depth;
    uint32_t n_sims;
    float    exploration;
    float    curvature;
    float    discount;
    uint64_t seed;
} WuBuMctsConfig;

typedef struct {
    uint32_t simulations;
    uint32_t nodes_allocated;
    float    best_reward;
    uint32_t best_depth;
    double   mean_hyperbolic_radius;
} WuBuMctsStats;

int wubu_hyperbolic_mcts(const WuBuMctsConfig *cfg,
                         WuBuMctsRewardFn reward_fn, void *ctx,
                         uint32_t *best_actions, uint32_t *best_len,
                         float *best_reward, WuBuMctsStats *stats);

/* ======================================================================== */
/* 8. Hyperbolic embedding / geodesic retrieval / reranking                 */
/* ======================================================================== */

typedef struct {
    float curvature;
    float tangent_beta;
    float distance_weight;
    float base_weight;
} WuBuGeoConfig;

void wubu_geo_config_default(WuBuGeoConfig *cfg);

double wubu_poincare_inner(const float *a, const float *b, uint32_t dim);
double wubu_poincare_norm(const float *x, uint32_t dim);
int    wubu_poincare_exp0(const float *tangent, uint32_t dim, float curvature, float *out);
int    wubu_poincare_log0(const float *point, uint32_t dim, float curvature, float *out);
int    wubu_poincare_mobius_add(const float *a, const float *b, uint32_t dim,
                                float curvature, float *out);
int    wubu_poincare_distance(const float *a, const float *b, uint32_t dim,
                              float curvature, double *out);
int    wubu_poincare_frechet_mean(const float *points, uint32_t n_points, uint32_t dim,
                                  float curvature, uint32_t max_iters, float step,
                                  float *mean_out);

int wubu_geodesic_rerank(const float *query, const float *candidates,
                         const float *base_scores, uint32_t n_candidates,
                         uint32_t dim, const WuBuGeoConfig *cfg,
                         uint32_t *order_out, float *scores_out);

typedef struct {
    uint32_t n_candidates;
    uint32_t dim;
    uint32_t max_iters;
    float    step;
} WuBuConsensusConfig;

typedef struct {
    uint32_t best_index;
    float    best_combined;
    float    best_score;
    double   best_distance;
    uint32_t n_candidates;
} WuBuConsensusResult;

int wubu_best_of_n_consensus(const float *candidates, const float *scores,
                             uint32_t n_candidates, uint32_t dim,
                             const WuBuGeoConfig *geo, const WuBuConsensusConfig *cfg,
                             WuBuConsensusResult *result);

/* ======================================================================== */
/* 9. CanvasGPT 2D spatial page editing                                     */
/* ======================================================================== */

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t vocab;
    uint32_t *cells;
    uint32_t cursor_x;
    uint32_t cursor_y;
} WuBuCanvas2D;

typedef enum {
    WUBU_CANVAS_OP_PUT = 0,
    WUBU_CANVAS_OP_ERASE,
    WUBU_CANVAS_OP_FILL_ROW,
    WUBU_CANVAS_OP_COPY,
    WUBU_CANVAS_OP_MOVE_CURSOR
} WuBuCanvasOp;

typedef struct {
    WuBuCanvasOp op;
    uint32_t x, y, w, h;
    uint32_t src_x, src_y;
    uint32_t token;
    int32_t  dx, dy;
} WuBuCanvasOpDesc;

int      wubu_flex_canvas_init(WuBuCanvas2D *c, uint32_t width, uint32_t height, uint32_t vocab);
void     wubu_flex_canvas_free(WuBuCanvas2D *c);
int      wubu_flex_canvas_apply(WuBuCanvas2D *c, const WuBuCanvasOpDesc *op);
int      wubu_flex_canvas_get_patch(const WuBuCanvas2D *c, uint32_t x, uint32_t y,
                               uint32_t w, uint32_t h, uint32_t *out);
int      wubu_flex_canvas_put_patch(WuBuCanvas2D *c, uint32_t x, uint32_t y,
                               uint32_t w, uint32_t h, const uint32_t *patch);
uint64_t wubu_flex_canvas_hash(const WuBuCanvas2D *c);

/* ======================================================================== */
/* 10. Omni multimodal unified I/O dispatcher                               */
/* ======================================================================== */

typedef enum {
    WUBU_FLEX_MOD_TEXT = 0,
    WUBU_FLEX_MOD_ZEPHYR_AUDIO = 1,
    WUBU_FLEX_MOD_PIXEL_RGB = 2,
    WUBU_FLEX_MOD_VIDEO = 3,
    WUBU_FLEX_MOD_COUNT = 4
} WuBuFlexModality;

typedef int (*WuBuOmniHandlerFn)(void *handler_ctx, const void *payload, uint32_t n_bytes,
                                 uint32_t *tokens_out, uint32_t token_cap,
                                 uint32_t *n_tokens_out);

typedef struct {
    WuBuOmniHandlerFn handlers[WUBU_FLEX_MOD_COUNT];
    void             *handler_ctx[WUBU_FLEX_MOD_COUNT];
    uint64_t          dispatch_count[WUBU_FLEX_MOD_COUNT];
    uint64_t          token_count[WUBU_FLEX_MOD_COUNT];
    uint32_t          max_tokens;
} WuBuOmniDispatcher;

typedef struct {
    WuBuFlexModality modality;
    uint32_t n_tokens;
    uint64_t checksum;
    double   payload_energy;
} WuBuOmniDispatchStats;

int wubu_omni_dispatcher_init(WuBuOmniDispatcher *d, uint32_t max_tokens);
int wubu_omni_dispatcher_register(WuBuOmniDispatcher *d, WuBuFlexModality modality,
                                  WuBuOmniHandlerFn fn, void *ctx);
int wubu_omni_dispatcher_dispatch(WuBuOmniDispatcher *d, WuBuFlexModality modality,
                                  const void *payload, uint32_t n_bytes,
                                  uint32_t *tokens_out, uint32_t token_cap,
                                  uint32_t *n_tokens_out, WuBuOmniDispatchStats *stats);

uint32_t wubu_omni_encode_text(const uint8_t *bytes, uint32_t n_bytes, uint32_t *tokens_out);
uint32_t wubu_omni_decode_text(const uint32_t *tokens, uint32_t n_tokens, uint8_t *bytes_out);
uint32_t wubu_omni_encode_zephyr_audio(const float *samples, uint32_t n_samples,
                                       uint32_t quant_levels, uint32_t *tokens_out);
uint32_t wubu_omni_decode_zephyr_audio(const uint32_t *tokens, uint32_t n_tokens,
                                       uint32_t quant_levels, float *samples_out);
uint32_t wubu_omni_encode_rgb(const uint8_t *rgb, uint32_t n_pixels, uint32_t *tokens_out);
uint32_t wubu_omni_decode_rgb(const uint32_t *tokens, uint32_t n_tokens, uint8_t *rgb_out);
uint32_t wubu_omni_encode_video(const uint8_t *frames, uint32_t n_frames,
                                uint32_t pixels_per_frame, uint32_t *tokens_out);

/* ======================================================================== */
/* 11. Unified model interface, generation, FIM, and engine dispatcher      */
/* ======================================================================== */

typedef int (*WuBuLogitsFn)(void *ctx, const uint32_t *tokens, uint32_t n_tokens,
                            float *logits_out);
typedef int (*WuBuMaskedLogitsFn)(void *ctx, const uint32_t *tokens, uint32_t n_tokens,
                                  const uint8_t *masked, float *logits_out);
typedef void (*WuBuStreamTokenFn)(void *stream_ctx, uint32_t token,
                                  const WuBuSampleInfo *info);

typedef struct {
    uint32_t vocab;
    uint32_t max_ctx;
    void    *ctx;
    WuBuLogitsFn next_logits;
    WuBuMaskedLogitsFn masked_logits;
} WuBuFlexModel;

typedef struct {
    uint32_t max_new_tokens;
    uint32_t stop_token;
    uint8_t  has_stop_token;
    WuBuSamplerConfig sampler;
    WuBuStreamTokenFn stream_fn;
    void *stream_ctx;
} WuBuGenConfig;

typedef struct {
    uint32_t n_generated;
    uint32_t n_prompt;
    double   total_surprise_bits;
    double   mean_entropy_bits;
    uint32_t n_ponder_loops;
} WuBuGenStats;

int wubu_flex_generate(const WuBuFlexModel *model,
                       const uint32_t *prompt, uint32_t prompt_len,
                       const WuBuGenConfig *cfg, WuBuFlexRng *rng,
                       uint32_t *out_tokens, uint32_t out_cap,
                       uint32_t *out_len, WuBuGenStats *stats);

/*
 * MTP speculative decoding: draft ``n_draft`` tokens with ``draft_logits``
 * (or the target itself when no draft callback is supplied), verify them
 * against ``target``, and emit the exact target tokens.  In greedy mode the
 * output is token-identical to verifier-only greedy decoding.
 */
int wubu_mtp_spec_decode(const WuBuFlexModel *target,
                         const uint32_t *prompt, uint32_t prompt_len,
                         const WuBuMtpSpecConfig *cfg,
                         WuBuFlexRng *rng,
                         uint32_t *out_tokens, uint32_t out_cap,
                         uint32_t *out_len, WuBuMtpSpecStats *stats);

typedef struct {
    uint32_t steps;
    uint32_t mask_token;
    float    confidence_threshold;
} WuBuFimConfig;

typedef struct {
    uint32_t steps_used;
    uint32_t filled;
    double   mean_confidence;
} WuBuFimStats;

int wubu_flex_fim(const WuBuFlexModel *model,
                  const uint32_t *prefix, uint32_t prefix_len,
                  const uint32_t *suffix, uint32_t suffix_len,
                  uint32_t infill_len, const WuBuFimConfig *cfg,
                  uint32_t *out_infill, WuBuFimStats *stats);

typedef struct {
    uint32_t max_new_tokens;
    uint32_t max_depth;
    WuBuSamplerConfig sampler;
} WuBuToolCallConfig;

int wubu_flex_tool_call(const WuBuFlexModel *model, const char *tool_name,
                        const uint32_t *prompt, uint32_t prompt_len,
                        const WuBuToolCallConfig *cfg, WuBuFlexRng *rng,
                        char *json_out, uint32_t json_cap, uint32_t *json_len,
                        WuBuGenStats *stats);

typedef enum {
    WUBU_FLEX_MODE_STREAM_CHAT = 0,
    WUBU_FLEX_MODE_COMPLETION,
    WUBU_FLEX_MODE_FIM,
    WUBU_FLEX_MODE_CANVAS_EDIT,
    WUBU_FLEX_MODE_STRUCTURED_JSON,
    WUBU_FLEX_MODE_TOOL_CALL,
    WUBU_FLEX_MODE_GEODESIC_RETRIEVE,
    WUBU_FLEX_MODE_OMNI_DISPATCH,
    WUBU_FLEX_MODE_SPECULATIVE,
    WUBU_FLEX_MODE_DIFFUSION,
    WUBU_FLEX_MODE_BEAM_SEARCH,
    WUBU_FLEX_MODE_HYPERBOLIC_MCTS,
    WUBU_FLEX_MODE_BEST_OF_N,
    WUBU_FLEX_MODE_PONDER,
    WUBU_FLEX_MODE_COUNT
} WuBuFlexMode;

const char *wubu_flex_mode_name(WuBuFlexMode mode);

typedef struct {
    WuBuFlexModel    model;
    WuBuSamplerConfig sampler;
    WuBuPonderConfig ponder;
    WuBuPonderFn     ponder_fn;
    void            *ponder_ctx;
    WuBuGenConfig    gen;
    uint32_t         grammar_max_depth;
} WuBuFlexEngine;

int  wubu_flex_engine_init(WuBuFlexEngine *engine, const WuBuFlexModel *model);
void wubu_flex_engine_free(WuBuFlexEngine *engine);
int  wubu_flex_engine_generate(WuBuFlexEngine *engine, WuBuFlexMode mode,
                               const uint32_t *prompt, uint32_t prompt_len,
                               WuBuFlexRng *rng,
                               uint32_t *out_tokens, uint32_t out_cap,
                               uint32_t *out_len, WuBuGenStats *stats);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_FLEX_INFER_H */

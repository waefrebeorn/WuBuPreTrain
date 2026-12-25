/*
 * wubu_v001.h -- WuBu v0.01: Live-Use, Live-Testing, Cluster-Resumable ~ WuBu ~ Base Model (Pure C11).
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
#ifndef WUBU_V001_H
#define WUBU_V001_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>

#define WUBU_V001_MAGIC      "WUBU0001"
#define WUBU_V001_CONV_K     4u
#define WUBU_V001_VOCAB      256u
#define WUBU_V001_MAX_LAYERS 16u
#define WUBU_V001_MAX_LOOPS  8u

typedef enum {
    WUBU_SCALE_TINY    = 0,  /* 2L, d=64,  H=8,  ff=128, ctx=64  (~107K params) */
    WUBU_SCALE_BASE    = 1,  /* 4L, d=128, H=16, ff=256, ctx=128 (~657K params, v0.01 default) */
    WUBU_SCALE_CLUSTER = 2   /* 8L, d=256, H=32, ff=512, ctx=256 (~4.33M params, v0.01 cluster) */
} WuBuScalePreset;

typedef struct {
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t vocab_size;
    uint32_t ctx_len;
    uint32_t euclidean_mode; /* 0 = WuBu Nested Poincare (default), 1 = matched Euclidean baseline */
    uint32_t n_loops;           /* 0 or 1 means a single loop pass (CLI --loops) */
    float    loop_alpha;        /* scaled x_0 input injection weight (default 0.25, CLI --loop-alpha) */
    float    contrastive_gamma; /* mid-loop contrastive decoding strength (0 disables, CLI --contrastive-loop) */
    float    lambda_conf;       /* conformal-volume interior regularizer (default 0.005, CLI --lambda-conf) */
    float    tangent_beta;      /* curvature-scaled tangent lift beta (default 0.55, CLI --tangent-beta) */
    float    c_min_base;        /* base curvature floor c_min_0 (default 0.05, CLI --c-min-base) */
    float    c_min_ratio;       /* per-shell curvature floor ratio (default phi, CLI --c-min-ratio) */
} WuBuV001Config;

typedef struct {
    WuBuV001Config cfg;
    size_t         n_params;
    float         *params;
    float         *opt_m;
    float         *opt_v;
    uint64_t       step;
    uint64_t       tokens_seen;
    double         best_val_bpc;
    double         last_train_loss;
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
} WuBuV001Model;

typedef struct {
    int    steps;
    double max_seconds;
    int    batch_size;
    int    num_workers;
    double lr_max;
    double lr_min;
    int    warmup_steps;
    double weight_decay;
    double grad_clip;
    double hclip_riem;
    int    eval_every;
    int    eval_batches;
    uint64_t seed;
    bool   save_opt_state;
    bool   live_probes;       /* emit live probe completions during eval ticks */
    bool   stoch_loops;       /* sample loop depth uniformly in 1..max_k per step */
    const char *save_path;
} WuBuV001TrainConfig;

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
    double   curvatures[WUBU_V001_MAX_LAYERS];
    double   max_ball_norm2;
} WuBuV001TrainStats;

typedef struct {
    double   loss;
    double   bpc;
    double   ppl;
    size_t   tokens_evaluated;
    double   eval_tok_per_sec;
    double   max_ball_norm2;
} WuBuV001EvalStats;

typedef struct {
    WuBuV001Config cfg;
    float         *h_state;
    float         *conv_state;
    float         *scratch;
    size_t         n_state_slots;
} WuBuV001State;

WuBuV001Config wubu_v001_preset(WuBuScalePreset preset);
size_t         wubu_v001_count_params(const WuBuV001Config *cfg);
int            wubu_v001_init(WuBuV001Model *m, const WuBuV001Config *cfg, uint64_t seed);
void           wubu_v001_free(WuBuV001Model *m);
double         wubu_v001_layer_curvature(const WuBuV001Model *m, uint32_t layer);

double wubu_v001_seq_forward_backward(const WuBuV001Model *m,
                                      const uint8_t *tokens,
                                      size_t seq_len,
                                      double *grad_accum,
                                      double *out_max_ball_norm2);

double wubu_v001_seq_forward_backward_loops(const WuBuV001Model *m,
                                            const uint8_t *tokens,
                                            size_t seq_len,
                                            uint32_t active_loops,
                                            double *grad_accum,
                                            double *out_max_ball_norm2);

/* Analytic final-position logits for a sequence (used for parity checks). */
int wubu_v001_seq_logits(const WuBuV001Model *m,
                         const uint8_t *tokens,
                         size_t seq_len,
                         uint32_t active_loops,
                         float *out_logits_256);

int wubu_v001_eval_bytes(const WuBuV001Model *m,
                         const uint8_t *data,
                         size_t data_len,
                         int max_seqs,
                         WuBuV001EvalStats *out);

int wubu_v001_train(WuBuV001Model *m,
                    const uint8_t *train_data, size_t train_len,
                    const uint8_t *val_data,   size_t val_len,
                    const WuBuV001TrainConfig *tcfg,
                    WuBuV001TrainStats *out_stats);

/* Zero-download bounded-RAM streaming pretraining from stdin/pipe (Parquet -> UTF-8) */
int wubu_v001_train_stream(WuBuV001Model *m,
                           FILE *stream_in,
                           size_t ring_bytes,
                           const uint8_t *val_data, size_t val_len,
                           const WuBuV001TrainConfig *tcfg,
                           WuBuV001TrainStats *out_stats);

/* Live online adaptation step on a newly observed text buffer (returns pre/post BPC + max_bn2) */
int wubu_v001_adapt_online(WuBuV001Model *m,
                           const uint8_t *text,
                           size_t text_len,
                           int adapt_steps,
                           double lr,
                           double *out_bpc_before,
                           double *out_bpc_after,
                           double *out_max_ball_norm2);

int  wubu_v001_state_init(WuBuV001State *st, const WuBuV001Config *cfg);
void wubu_v001_state_reset(WuBuV001State *st);
void wubu_v001_state_free(WuBuV001State *st);
void wubu_v001_step_token(const WuBuV001Model *m, WuBuV001State *st,
                          uint8_t tok, float *out_logits_256);

int  wubu_v001_generate(const WuBuV001Model *m,
                        const char *prompt,
                        int max_new_tokens,
                        double temperature,
                        double top_p,
                        uint64_t seed,
                        char *out_buf,
                        size_t out_buf_cap,
                        double *out_tok_per_sec);

/* Atomic checkpoint save (writes .tmp then rename()) + FNV-1a checksummed load */
int wubu_v001_save(const WuBuV001Model *m, const char *path, bool include_opt_state);
int wubu_v001_load(WuBuV001Model *m, const char *path);

#endif /* WUBU_V001_H */

/*
 * wubu_omni_reason.h -- Self-contained Omni multimodal reasoning, training
 * stability, streaming ingestion, and generation support (OMNI-079 .. OMNI-098).
 *
 * Pure C11 (libc + libm only). Timeless naming; no version-coded filenames,
 * symbols, or macros. Every curvature, weight, threshold, schedule ratio, tile
 * geometry, and budget is supplied by a caller-owned config struct or tensor;
 * the *_default_cfg helpers only provide starting points.
 *
 * Closed gaps (OMNI-079 .. OMNI-098):
 *   OMNI-079 per-modality Z-loss + logit softcap
 *   OMNI-080 Transfusion AR cross-entropy + flow-matching loss balancer
 *   OMNI-081 stochastic per-sample modality dropout / missing-modality robustness
 *   OMNI-082 progressive four-stage Omni pretraining curriculum
 *   OMNI-083 per-modality ZClip adaptive spike detection
 *   OMNI-084 modality parameter-group LR multipliers + freeze/warmup schedules
 *   OMNI-085 Muon orthogonalization routing for conv kernels and modality heads
 *   OMNI-086 text-forgetting replay floor + DoReMi modality weights
 *   OMNI-087 heterogeneous modality-aware microbatch accumulation
 *   OMNI-088 per-modality EMA shadow decay rates
 *   OMNI-089 dead-codebook + Zephyr phase-collapse recovery probe
 *   OMNI-090 conformal-aware hyperbolic gradient clipping
 *   OMNI-091 binary Omni framing for zero-download Parquet streams
 *   OMNI-092 streaming PCM16 -> WuBuZephyr RGB tile pipeline
 *   OMNI-093 zero-bloat C11 media decoders (PPM/BMP/PNG/WAV + JPEG probe)
 *   OMNI-094 hierarchical temporal slice ingestion
 *   OMNI-095 Best-Fit-Decreasing interleaved Omni sequence packer
 *   OMNI-096 perceptual image hashing + acoustic fingerprint + dedup index
 *   OMNI-097 corrupt-media / blank-frame / clipped-audio hygiene filter
 *   OMNI-098 cross-modal DoReMi + Deficit Round-Robin token scheduler
 */
#ifndef WUBU_OMNI_REASON_H
#define WUBU_OMNI_REASON_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_REASON_MAX_MODALITIES 6u
#define WUBU_REASON_MAX_STAGES     4u

typedef enum {
    WUBU_REASON_MOD_TEXT   = 0,
    WUBU_REASON_MOD_IMAGE  = 1,
    WUBU_REASON_MOD_ZEPHYR = 2,
    WUBU_REASON_MOD_AUDIO  = 3,
    WUBU_REASON_MOD_VIDEO  = 4,
    WUBU_REASON_MOD_ACTION = 5
} WuBuReasonModality;

const char *wubu_reason_modality_name(WuBuReasonModality mod);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-079: per-modality Z-loss and logit softcap
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double z_loss_weight;
    double logit_softcap;
} WuBuReasonHeadCfg;

void   wubu_reason_head_default_cfg(WuBuReasonHeadCfg *cfg);

/* z_loss = weight_m * (log sum_j exp(logit_j))^2, numerically stable. */
double wubu_reason_z_loss(const double *logits, size_t n_classes,
                          const WuBuReasonHeadCfg *cfg);

/* softcap(x) = cap * tanh(x / cap); cap <= 0 leaves logits untouched. */
double wubu_reason_softcap_scalar(double logit, double cap);
int    wubu_reason_softcap(double *logits, size_t n, double cap);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-080: Transfusion AR + flow-matching loss balancer
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double lambda_target;  /* desired ratio lambda*flow / ar          */
    double variance_floor; /* numerical floor for variance-normalizer */
    double lambda_min;
    double lambda_max;
    double timestep_mean;  /* logit-normal location                   */
    double timestep_std;   /* logit-normal scale                      */
    double timestep_eps;   /* clamp for sigmoid sampling              */
    double flow_ema;       /* running flow MSE for variance estimate  */
    double ema_beta;
} WuBuReasonFlowCfg;

void   wubu_reason_flow_default_cfg(WuBuReasonFlowCfg *cfg);

/* Samples t = sigmoid(mean + std * z) with z ~ N(0,1), deterministic RNG. */
double wubu_reason_flow_sample_timestep(const WuBuReasonFlowCfg *cfg,
                                        uint64_t *rng);

double wubu_reason_flow_matching_loss(const double *target_velocity,
                                      const double *pred_velocity,
                                      size_t n);

/* Returns lambda_flow that equalizes the two gradient-value scales:
 * lambda = clamp(target * (ar_ce + floor) / (flow_mse + floor)). */
double wubu_reason_flow_lambda(const WuBuReasonFlowCfg *cfg, double ar_ce,
                               double flow_mse);

/* Updates cfg->flow_ema from the observed flow MSE (returns the new EMA). */
double wubu_reason_flow_observe(WuBuReasonFlowCfg *cfg, double flow_mse);

double wubu_reason_transfusion_loss(double ar_ce, double flow_mse,
                                    double lambda_flow);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-081: stochastic per-sample modality dropout
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double rate[WUBU_REASON_MAX_MODALITIES];
    uint32_t n_modalities;
    bool   keep_at_least_one;
    uint64_t seed;
} WuBuReasonDropoutCfg;

void   wubu_reason_dropout_default_cfg(WuBuReasonDropoutCfg *cfg,
                                       uint32_t n_modalities);
uint64_t wubu_reason_rng_next(uint64_t *state);
double wubu_reason_rng_uniform(uint64_t *state);

/* present_mask marks modalities available for the sample. Writes keep_mask
 * (1 = modality survives) and drop_mask (1 = modality removed). At least one
 * present modality is kept when keep_at_least_one is set. Returns kept count. */
uint32_t wubu_reason_modality_dropout_sample(const WuBuReasonDropoutCfg *cfg,
                                             uint32_t sample_idx,
                                             const uint8_t *present_mask,
                                             uint64_t *rng,
                                             uint8_t *keep_mask,
                                             uint8_t *drop_mask);

/* Penalty for a partial-modality pass that is worse than the full pass. */
double wubu_reason_missing_modality_penalty(const double *full_loss,
                                            const double *partial_loss,
                                            uint32_t n_modalities,
                                            double weight);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-082: progressive four-stage pretraining curriculum
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double stage_end[WUBU_REASON_MAX_STAGES]; /* cumulative progress bounds */
    double modality_mix[WUBU_REASON_MAX_STAGES][WUBU_REASON_MAX_MODALITIES];
    double backbone_lr[WUBU_REASON_MAX_STAGES];
    double vision_lr[WUBU_REASON_MAX_STAGES];
    double audio_lr[WUBU_REASON_MAX_STAGES];
    double codec_lr[WUBU_REASON_MAX_STAGES];
} WuBuReasonCurriculumCfg;

typedef struct {
    uint32_t stage;
    double   mix[WUBU_REASON_MAX_MODALITIES];
    double   backbone_lr_mult;
    double   vision_lr_mult;
    double   audio_lr_mult;
    double   codec_lr_mult;
} WuBuReasonCurriculumPlan;

void wubu_reason_curriculum_default_cfg(WuBuReasonCurriculumCfg *cfg);

uint32_t wubu_reason_curriculum_stage(double progress,
                                      const WuBuReasonCurriculumCfg *cfg);
int  wubu_reason_curriculum_plan(double progress,
                                 const WuBuReasonCurriculumCfg *cfg,
                                 WuBuReasonCurriculumPlan *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-083: per-modality ZClip adaptive spike detection
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t n_modalities;
    double alpha;         /* EMA decay toward observed gradient norm       */
    double var_alpha;     /* EMA decay for variance estimation             */
    double z_threshold;   /* z-score spike trigger                         */
    double variance_floor;/* floor on per-modality std-dev                 */
    double clip_floor;    /* minimum returned clip factor                  */
    double global_guard;  /* extra cap applied when a global spike fires   */
    double global_z;      /* z-threshold for the global guard              */
} WuBuReasonZClipCfg;

typedef struct {
    WuBuReasonZClipCfg cfg;
    double ema[WUBU_REASON_MAX_MODALITIES];
    double var[WUBU_REASON_MAX_MODALITIES];
    uint64_t seen[WUBU_REASON_MAX_MODALITIES];
    double global_ema;
    double global_var;
    uint64_t global_seen;
} WuBuReasonZClip;

void wubu_reason_zclip_default_cfg(WuBuReasonZClipCfg *cfg,
                                   uint32_t n_modalities);
void wubu_reason_zclip_init(WuBuReasonZClip *st,
                            const WuBuReasonZClipCfg *cfg);

/* Returns a multiplicative clip factor in [clip_floor, 1]. Spike statistics
 * are updated with the clipped norm so a corrupt batch cannot pollute EMA. */
double wubu_reason_zclip_update(WuBuReasonZClip *st, uint32_t mod,
                                double grad_norm);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-084: parameter-group LR multipliers with freeze/warmup schedules
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef enum {
    WUBU_REASON_GROUP_BACKBONE = 0,
    WUBU_REASON_GROUP_VISION   = 1,
    WUBU_REASON_GROUP_AUDIO    = 2,
    WUBU_REASON_GROUP_CODEC    = 3,
    WUBU_REASON_GROUP_EMBED    = 4,
    WUBU_REASON_GROUP_COUNT    = 5
} WuBuReasonParamGroup;

typedef struct {
    double   mult[WUBU_REASON_GROUP_COUNT];
    uint64_t unfreeze_step[WUBU_REASON_GROUP_COUNT];
    uint64_t warmup_steps[WUBU_REASON_GROUP_COUNT];
} WuBuReasonGroupLrCfg;

void   wubu_reason_group_lr_default_cfg(WuBuReasonGroupLrCfg *cfg);

/* 0 before unfreeze_step, linear ramp over warmup_steps, then mult. */
double wubu_reason_group_lr_mult(const WuBuReasonGroupLrCfg *cfg,
                                 WuBuReasonParamGroup group, uint64_t step);
double wubu_reason_group_lr(const WuBuReasonGroupLrCfg *cfg,
                            WuBuReasonParamGroup group, uint64_t step,
                            double base_lr);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-085: Muon orthogonalization routing for conv kernels and heads
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef enum {
    WUBU_REASON_ROUTE_ADAMW      = 0,
    WUBU_REASON_ROUTE_MUON_MATRIX = 1,
    WUBU_REASON_ROUTE_MUON_CONV   = 2,
    WUBU_REASON_ROUTE_MUON_HEAD   = 3
} WuBuReasonMuonRoute;

typedef struct {
    size_t rank;
    size_t dims[4];
    bool   is_modality_head;
} WuBuReasonTensorSpec;

typedef struct {
    size_t   min_matrix_dim;
    size_t   conv_rank;
    uint32_t ns_iters;
    double   ns_eps;
    double   rms_gamma;
} WuBuReasonMuonCfg;

void wubu_reason_muon_default_cfg(WuBuReasonMuonCfg *cfg);

WuBuReasonMuonRoute wubu_reason_muon_route(const WuBuReasonTensorSpec *spec,
                                           const WuBuReasonMuonCfg *cfg);

/* Conv kernel [C_out, C_in, kH, kW] -> matrix [C_out, C_in*kH*kW]. */
int wubu_reason_muon_reshape_conv(const double *kernel, size_t c_out,
                                  size_t c_in, size_t k_h, size_t k_w,
                                  double *out);

/* Newton-Schulz orthogonalization of a row-major matrix. */
int wubu_reason_muon_orthogonalize(const double *mat, size_t rows,
                                   size_t cols,
                                   const WuBuReasonMuonCfg *cfg,
                                   double *out);

/* RMS-matched scale factor between a reference tensor and a reshaped tensor. */
double wubu_reason_muon_rms_scale(const double *ref, size_t ref_n,
                                  const double *mat, size_t mat_n,
                                  const WuBuReasonMuonCfg *cfg);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-086: replay floor and DoReMi modality weights
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double eta;
    double weight_floor;
    double weight_ceil;
    bool   renormalize;
} WuBuReasonDoReMiCfg;

typedef struct {
    uint32_t n_modalities;
    double   weight[WUBU_REASON_MAX_MODALITIES];
    WuBuReasonDoReMiCfg cfg;
} WuBuReasonDoReMi;

void wubu_reason_doremi_default_cfg(WuBuReasonDoReMiCfg *cfg);
int  wubu_reason_doremi_init(WuBuReasonDoReMi *st, uint32_t n_modalities,
                             const double *initial_weights,
                             const WuBuReasonDoReMiCfg *cfg);

/* excess_loss[m] = per-modality excess loss. Moves mass toward hard
 * modalities, clamps weights, and renormalizes so sum == 1. */
int wubu_reason_doremi_update(WuBuReasonDoReMi *st, const double *excess_loss);

/* Ensures mix[anchor_mod] >= min_fraction by rebalancing the remaining mass.
 * mix is normalized in place; returns 0 on success, -1 on invalid input. */
int wubu_reason_enforce_replay_floor(double *mix, uint32_t n_modalities,
                                     uint32_t anchor_mod, double min_fraction);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-087: heterogeneous modality-aware microbatch accumulation
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t slot;        /* 0 .. grad_accum-1                 */
    uint32_t modality;
    uint32_t token_count;
} WuBuReasonMicroBatch;

/* Plans one optimizer macro-step of exactly grad_accum homogeneous
 * microbatches. mod_tokens[m] is the per-modality token budget for the step;
 * token_target caps a single microbatch. Returns the number of microbatches
 * written, or -1 on invalid input. */
int wubu_reason_microbatch_plan(uint32_t grad_accum,
                                const uint32_t *mod_tokens,
                                uint32_t n_modalities,
                                uint32_t token_target,
                                WuBuReasonMicroBatch *plan,
                                size_t plan_cap);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-088: per-modality EMA shadow decay rates
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double base_decay;         /* backbone decay (slow)                  */
    double adapter_multiplier; /* >1 => faster adapter EMA               */
    double min_decay;
    double max_decay;
} WuBuReasonEmaCfg;

void   wubu_reason_ema_default_cfg(WuBuReasonEmaCfg *cfg);
double wubu_reason_ema_decay(const WuBuReasonEmaCfg *cfg, uint32_t modality);
int    wubu_reason_ema_update(double *shadow, const double *param,
                              size_t n, double decay);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-089: dead-codebook and Zephyr phase-collapse recovery probe
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double min_perplexity_ratio; /* dead if perplexity < ratio * n_codes  */
    double phase_rbar_collapse;  /* alert if circular R_bar exceeds this  */
    uint64_t reseed_seed;
} WuBuReasonCodecCfg;

typedef struct {
    double   perplexity;
    uint32_t reseeded;
    double   phase_rbar;
    bool     codebook_dead;
    bool     phase_collapsed;
    bool     rollback_alert;
} WuBuReasonCollapseReport;

void wubu_reason_codec_default_cfg(WuBuReasonCodecCfg *cfg);

/* Perplexity = exp(entropy) of code usage counts. */
double wubu_reason_codebook_perplexity(const uint32_t *codes, size_t n,
                                       uint32_t n_codes);

/* Re-seeds centroids whose usage is zero from the caller-supplied pool.
 * Returns the number of re-seeded centroids (or -1 on invalid input). */
int wubu_reason_codebook_reseed(double *centroids, size_t n_codes,
                                size_t dim, const uint32_t *usage,
                                const double *pool, size_t n_pool,
                                const WuBuReasonCodecCfg *cfg,
                                uint32_t *reseeds_out);

/* Circular mean resultant length R_bar in [0,1]; 1 => constant phase. */
double wubu_reason_circular_rbar(const double *angles, size_t n);

/* Combined probe: evaluates codebook perplexity and Zephyr G/B phase R_bar. */
int wubu_reason_collapse_probe(const uint32_t *codes, size_t n_codes_entries,
                               uint32_t n_codes, const double *phase_angles,
                               size_t n_angles,
                               const WuBuReasonCodecCfg *cfg,
                               WuBuReasonCollapseReport *report);
int    wubu_reason_phase_collapse_probe(const double *angles, size_t n,
                                        const WuBuReasonCodecCfg *cfg,
                                        double *rbar_out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-090: conformal-aware hyperbolic gradient clipping
 * ═══════════════════════════════════════════════════════════════════════════ */

/* lambda_c(x) = 2 / (1 - c * ||x||^2). */
double wubu_reason_conformal_factor(double curvature, const double *x,
                                    size_t dim);

/* Gradients live in the tangent space where ||g||_x = ||g||_E / lambda_c(x).
 * Returns min(1, hclip / ||g||_x) so the clipped Riemannian norm <= hclip. */
double wubu_reason_conformal_clip_scale(double curvature, const double *x,
                                        size_t dim, double hclip,
                                        double grad_norm);

/* Applies the per-modality clip factor in place; returns the resulting
 * Riemannian gradient norm. */
double wubu_reason_conformal_clip(double curvature, const double *x,
                                  size_t dim, double hclip, double *grad,
                                  size_t grad_dim);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-091: binary Omni frame protocol for streaming ingestion
 * ═══════════════════════════════════════════════════════════════════════════ */

#define WUBU_REASON_FRAME_MAGIC 0x57424F4Du /* "WBOM" */

typedef struct {
    uint32_t magic;
    uint32_t crc32c;
    uint64_t item_id;
    uint16_t modality;
    uint16_t flags;
    uint32_t payload_len;
    uint32_t token_count;
} WuBuReasonFrameHeader;

#define WUBU_REASON_FRAME_HEADER_BYTES 28u

uint32_t wubu_reason_crc32c(const uint8_t *data, size_t len);

/* Serializes a fixed header plus payload. Returns total bytes written, or 0
 * when cap is insufficient. CRC32C covers the header (with CRC zeroed) and
 * the payload. */
size_t wubu_reason_frame_encode(const WuBuReasonFrameHeader *hdr,
                                const uint8_t *payload, uint8_t *out,
                                size_t cap);

/* Validates magic, length, and CRC32C. On success points payload at the
 * frame buffer and fills hdr. Returns 0 on success, -1 on malformed input. */
int wubu_reason_frame_decode(const uint8_t *in, size_t len,
                             WuBuReasonFrameHeader *hdr,
                             const uint8_t **payload);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-092: PCM16 -> WuBuZephyr RGB tile pipeline
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t tile_cols;
    uint32_t frames_per_col;
    double   clip_limit;
    double   phase_stride;
    double   sr_target_db;
} WuBuReasonZephyrCfg;

void wubu_reason_zephyr_default_cfg(WuBuReasonZephyrCfg *cfg);

/* Decodes little-endian signed PCM16 into [-1, 1) doubles. Returns samples. */
int wubu_reason_pcm16_decode(const uint8_t *bytes, size_t n_bytes,
                             double *out, size_t cap);

/* Encodes consecutive windows into tile_cols RGB cells:
 *   R = (max + 1)/2, G = (min + 1)/2, B = RMS amplitude. */
int wubu_reason_zephyr_encode_tile(const double *pcm, size_t n_samples,
                                   const WuBuReasonZephyrCfg *cfg,
                                   double *tile_out);

/* Recovers per-window amplitude from encoded R/G cells and reports SNR in dB
 * against the raw block RMS. */
double wubu_reason_zephyr_tile_fidelity_db(const double *pcm, size_t n_samples,
                                           const WuBuReasonZephyrCfg *cfg);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-093: pure-C11 media decoders
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint8_t *pixels;
    size_t   n_pixels;
} WuBuReasonImage;

typedef struct {
    uint32_t sample_rate;
    uint32_t channels;
    uint32_t bits_per_sample;
    size_t   n_frames;
    double  *samples;
    size_t   n_samples;
} WuBuReasonAudio;

void wubu_reason_image_free(WuBuReasonImage *img);
void wubu_reason_audio_free(WuBuReasonAudio *audio);

int wubu_reason_ppm_decode(const uint8_t *data, size_t len,
                           WuBuReasonImage *out);
int wubu_reason_bmp_decode(const uint8_t *data, size_t len,
                           WuBuReasonImage *out);
int wubu_reason_png_decode(const uint8_t *data, size_t len,
                           WuBuReasonImage *out);
int wubu_reason_jpeg_probe(const uint8_t *data, size_t len,
                           uint32_t *width_out, uint32_t *height_out);
int wubu_reason_png_has_iend(const uint8_t *data, size_t len);

int wubu_reason_wav_decode(const uint8_t *data, size_t len,
                           WuBuReasonAudio *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-094: hierarchical temporal slice ingestion
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t level;
    uint64_t bucket;
    uint64_t start_ns;
    uint64_t end_ns;
    uint32_t frame_count;
    uint32_t payload_begin; /* index into the ordered payload stream */
    uint32_t parent_index;  /* index into the next level, or UINT32_MAX */
} WuBuReasonTemporalSlice;

/* Builds nested temporal slices from non-decreasing timestamps. level_durations_ns
 * is ordered finest-to-coarsest. Slices are laid out level by level. The
 * ordered payload ids are written to payload_order (size n). Returns total
 * slice count, or -1 on invalid input. */
int wubu_reason_temporal_hierarchy(const uint64_t *timestamps_ns,
                                   const uint32_t *payload_ids, size_t n,
                                   const uint64_t *level_durations_ns,
                                   uint32_t n_levels,
                                   WuBuReasonTemporalSlice *slices,
                                   size_t slices_cap,
                                   uint32_t *n_slices_out,
                                   uint32_t *payload_order);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-095: Best-Fit-Decreasing interleaved Omni sequence packer
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t item_id;
    uint32_t modality;
    uint32_t tokens;
} WuBuReasonPackItem;

typedef struct {
    uint32_t sequence_index;
    uint32_t offset;
    uint32_t tokens;
    uint32_t item_id;
    uint32_t modality;
} WuBuReasonPackSlot;

typedef struct {
    uint32_t n_sequences;
    uint32_t total_tokens;
    uint32_t total_padding;
    double   fill_ratio;
} WuBuReasonPackResult;

int wubu_reason_pack_bfd(const WuBuReasonPackItem *items, size_t n_items,
                         uint32_t budget, WuBuReasonPackSlot *slots,
                         size_t slots_cap, WuBuReasonPackResult *result);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-096: perceptual hashing, acoustic fingerprints, bounded dedup index
 * ═══════════════════════════════════════════════════════════════════════════ */

/* 64-bit DCT perceptual hash over a 32x32 low-frequency luminance grid. */
uint64_t wubu_reason_phash(const double *gray, uint32_t width, uint32_t height);
uint32_t wubu_reason_phash_distance(uint64_t a, uint64_t b);

/* Acoustic fingerprint: n_bands * n_frames <= 64 Goertzel energies, bits set
 * against the global mean energy. */
uint64_t wubu_reason_acoustic_fingerprint(const double *pcm, size_t n_samples,
                                          uint32_t sample_rate,
                                          const double *band_freqs,
                                          uint32_t n_bands,
                                          uint32_t n_frames);

typedef struct {
    size_t   capacity;
    uint32_t n_modalities;
    uint8_t *modalities;
    uint64_t *hashes;
    uint64_t *phashes;
    uint8_t  *has_phash;
    size_t   count;
    size_t   next_evict;
} WuBuReasonDedupIndex;

int  wubu_reason_dedup_init(WuBuReasonDedupIndex *idx, size_t capacity,
                            uint32_t n_modalities);
void wubu_reason_dedup_free(WuBuReasonDedupIndex *idx);

/* Returns 1 when an exact text/hash duplicate is present, else stores it. */
int wubu_reason_dedup_text(WuBuReasonDedupIndex *idx, uint32_t modality,
                           uint64_t hash);
/* Returns 1 when a pHash within max_hamming exists, else stores it. */
int wubu_reason_dedup_phash(WuBuReasonDedupIndex *idx, uint32_t modality,
                            uint64_t phash, uint32_t max_hamming);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-097: corrupt-media / blank-frame / clipped-audio hygiene filter
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t min_width;
    uint32_t min_height;
    double   max_aspect_ratio;
    double   min_variance;
    double   max_abs_value;
    double   max_clipped_fraction;
    double   clip_level;
    double   min_rms;
    double   max_dc_offset;
    size_t   min_container_bytes;
} WuBuReasonHygieneCfg;

void wubu_reason_hygiene_default_cfg(WuBuReasonHygieneCfg *cfg);

/* Return true when the item passes all hygiene gates. */
bool wubu_reason_image_hygiene(const double *gray, uint32_t width,
                               uint32_t height,
                               const WuBuReasonHygieneCfg *cfg);
bool wubu_reason_audio_hygiene(const double *pcm, size_t n_samples,
                               const WuBuReasonHygieneCfg *cfg);
bool wubu_reason_container_hygiene(const uint8_t *bytes, size_t len,
                                   const WuBuReasonHygieneCfg *cfg);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-098: token-budgeted DRR + DoReMi modality scheduler
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t n_modalities;
    double   deficit[WUBU_REASON_MAX_MODALITIES];
    double   quantum[WUBU_REASON_MAX_MODALITIES];    /* tokens per round */
    double   token_cost[WUBU_REASON_MAX_MODALITIES]; /* tokens per item  */
    uint8_t  entered[WUBU_REASON_MAX_MODALITIES];
    uint32_t cursor;
} WuBuReasonDrr;

void wubu_reason_drr_default_cfg(WuBuReasonDrr *st, uint32_t n_modalities);

/* quantum and token_cost are per-modality effective-token budgets. */
int wubu_reason_drr_init(WuBuReasonDrr *st, uint32_t n_modalities,
                         const double *quanta, const double *token_cost);

/* Picks the next modality to serve, subtracting its effective token cost from
 * the deficit. Returns 0 on success, -1 when no modality can make progress. */
int wubu_reason_drr_next(WuBuReasonDrr *st, uint32_t *modality_out,
                         double *cost_out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OMNI_REASON_H */
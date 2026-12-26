/*
 * wubu_byte_patch.h -- Self-contained byte-latent patching (BLT-on-Ball)
 * primitives for WuBu.
 *
 * The module streams bytes through an adaptive entropy model, discovers
 * global and monotonic entropy-jump patch boundaries, preserves UTF-8/code/
 * binary/Pixel-RGB boundaries, hashes n-grams into Poincare-ball embeddings,
 * pools variable-length patches with Einstein midpoints, runs byte<->patch
 * cross-attention, adaptively controls patch size, verifies lossless
 * roundtrips, and benchmarks throughput.
 *
 * Every geometry and policy value comes from WuBuBytePatchCfg or caller-owned
 * tensors. There are no global hyperparameters, mutable globals, or
 * versioned names.
 */
#ifndef WUBU_BYTE_PATCH_H
#define WUBU_BYTE_PATCH_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    WUBU_BYTE_CLASS_TEXT = 0,
    WUBU_BYTE_CLASS_CODE = 1,
    WUBU_BYTE_CLASS_BINARY = 2,
    WUBU_BYTE_CLASS_PIXEL_RGB = 3,
    WUBU_BYTE_CLASS_AUTO = 4,
    WUBU_BYTE_CLASS_COUNT = 4
} WuBuByteClass;

typedef enum {
    WUBU_CLASS_FLAG_TEXT = 1u << 0,
    WUBU_CLASS_FLAG_CODE = 1u << 1,
    WUBU_CLASS_FLAG_BINARY = 1u << 2,
    WUBU_CLASS_FLAG_RGB = 1u << 3
} WuBuByteClassFlags;

typedef enum {
    WUBU_BOUNDARY_NONE = 0,
    WUBU_BOUNDARY_ENTROPY_JUMP,
    WUBU_BOUNDARY_ADAPTIVE_LIMIT,
    WUBU_BOUNDARY_UTF8,
    WUBU_BOUNDARY_CODE,
    WUBU_BOUNDARY_BINARY,
    WUBU_BOUNDARY_RGB,
    WUBU_BOUNDARY_END,
    WUBU_BOUNDARY_COUNT
} WuBuBoundaryKind;

typedef struct {
    uint32_t dim;
    uint32_t ngram_order;
    uint32_t hash_buckets;
    uint64_t hash_salt;
    double hash_weight;

    uint32_t min_patch_bytes;
    uint32_t target_patch_bytes;
    uint32_t max_patch_bytes;

    double curvature;
    double max_norm_ratio;
    double eps;

    double entropy_smoothing;
    double entropy_jump_sigma;
    double entropy_jump_min_bits;
    double entropy_threshold_bits;
    double entropy_prior_weight;

    double code_symbol_ratio;
    double utf8_printable_ratio;
    double binary_control_ratio;

    double attention_temperature;
    uint32_t attention_window;
    double pooling_temperature;

    double controller_rate;

    uint32_t class_flags;
    uint32_t binary_alignment;
    uint32_t rgb_channels;

    double init_scale;
    uint64_t seed;
} WuBuBytePatchCfg;

typedef struct {
    uint64_t counts[256];
    uint64_t total;
    uint64_t steps;
    double bits;
    double previous_bits;
    double ema_bits;
    double last_jump;
} WuBuByteEntropyModel;

typedef struct {
    uint32_t start;
    uint32_t length;
    WuBuByteClass byte_class;
    WuBuBoundaryKind boundary;
    double entropy_bits;
    double boundary_score;
} WuBuBytePatch;

typedef struct {
    WuBuBytePatch *patches;
    size_t count;
    size_t capacity;
    size_t total_bytes;
} WuBuBytePatchPlan;

typedef struct {
    size_t patches;
    size_t class_counts[WUBU_BYTE_CLASS_COUNT];
    size_t boundary_counts[WUBU_BOUNDARY_COUNT];
    uint32_t min_length;
    uint32_t max_length;
    double mean_length;
    double bytes_per_patch;
} WuBuBytePatchStats;

typedef struct {
    uint32_t dim;
    uint32_t buckets;
    uint64_t salt;
    double *table;
} WuBuByteHashEmbedder;

typedef struct {
    double target_bytes;
    double ema_entropy;
    uint32_t min_bytes;
    uint32_t max_bytes;
    uint32_t last_patch_bytes;
    uint64_t updates;
} WuBuBytePatchController;

typedef struct {
    size_t bytes;
    size_t patches;
    uint64_t source_hash;
    uint64_t rebuilt_hash;
    uint64_t mismatches;
    double elapsed_seconds;
    int lossless;
} WuBuBytePatchRoundtrip;

typedef struct {
    double elapsed_seconds;
    double bytes_per_second;
    double patches_per_second;
    size_t bytes;
    size_t patches;
    uint32_t repeats;
} WuBuBytePatchBenchReport;

void wubu_byte_patch_default_cfg(WuBuBytePatchCfg *cfg);
int  wubu_byte_patch_cfg_validate(const WuBuBytePatchCfg *cfg);

void   wubu_byte_patch_entropy_init(WuBuByteEntropyModel *model);
void   wubu_byte_patch_entropy_reset(WuBuByteEntropyModel *model);
int    wubu_byte_patch_entropy_observe(WuBuByteEntropyModel *model,
                                       const WuBuBytePatchCfg *cfg,
                                       uint8_t byte, double *surprise_out);
double wubu_byte_patch_entropy_bits(const WuBuByteEntropyModel *model);
double wubu_byte_patch_entropy_ema(const WuBuByteEntropyModel *model);
int    wubu_byte_patch_entropy_series(const WuBuBytePatchCfg *cfg,
                                      const uint8_t *data, size_t len,
                                      double *out_entropy,
                                      double *out_surprise);
int    wubu_byte_patch_entropy_global_boundaries(
    const WuBuBytePatchCfg *cfg, const uint8_t *data, size_t len,
    uint32_t *out_positions, size_t capacity, size_t *out_count);
int    wubu_byte_patch_entropy_monotonic_boundaries(
    const WuBuBytePatchCfg *cfg, const uint32_t *positions, size_t count,
    size_t len, uint32_t *out_positions, size_t capacity, size_t *out_count);

/* BLT-style conditional next-byte entropy: H(byte_t | n-gram context) using a
 * hashed n-gram context model interpolated with the running unigram prior.
 * out_entropy (len doubles) receives the causal entropy estimate for each
 * byte; the estimate at position t uses only bytes [0..t-1]. */
int    wubu_byte_patch_entropy_conditional_series(
    const WuBuBytePatchCfg *cfg, const uint8_t *data, size_t len,
    double *out_entropy);

/* Dynamic entropy patching plan: cut at high-entropy byte boundaries while
 * merging predictable runs, respecting min/max bytes, UTF-8/code/binary/RGB
 * boundary policy. This is the live segmentation used by the WuBu model. */
int    wubu_byte_patch_plan_build_entropy(const WuBuBytePatchCfg *cfg,
                                          const uint8_t *data, size_t len,
                                          WuBuByteClass hint,
                                          WuBuBytePatchPlan *plan);

int wubu_byte_patch_classify(const WuBuBytePatchCfg *cfg,
                             const uint8_t *data, size_t len,
                             WuBuByteClass hint, WuBuByteClass *out_class);
int wubu_byte_patch_utf8_boundary(const uint8_t *data, size_t len, size_t pos);
int wubu_byte_patch_code_boundary(const uint8_t *data, size_t len, size_t pos);
int wubu_byte_patch_binary_boundary(const WuBuBytePatchCfg *cfg, size_t pos);
int wubu_byte_patch_rgb_boundary(const WuBuBytePatchCfg *cfg, size_t pos);
int wubu_byte_patch_boundary_allowed(const WuBuBytePatchCfg *cfg,
                                     WuBuByteClass byte_class,
                                     const uint8_t *data, size_t len,
                                     size_t pos);
int wubu_byte_patch_snap_boundary(const WuBuBytePatchCfg *cfg,
                                  WuBuByteClass byte_class,
                                  const uint8_t *data, size_t len,
                                  size_t low, size_t high, size_t pos,
                                  size_t *out_pos);

void wubu_byte_patch_plan_init(WuBuBytePatchPlan *plan);
void wubu_byte_patch_plan_free(WuBuBytePatchPlan *plan);
int  wubu_byte_patch_plan_build(const WuBuBytePatchCfg *cfg,
                                const uint8_t *data, size_t len,
                                WuBuByteClass hint,
                                WuBuBytePatchPlan *plan);
int  wubu_byte_patch_plan_validate(const WuBuBytePatchPlan *plan, size_t len);
int  wubu_byte_patch_plan_is_monotonic(const WuBuBytePatchPlan *plan);
int  wubu_byte_patch_plan_stats(const WuBuBytePatchPlan *plan,
                                WuBuBytePatchStats *stats);

int  wubu_byte_patch_embedder_init(const WuBuBytePatchCfg *cfg,
                                   WuBuByteHashEmbedder *embedder);
void wubu_byte_patch_embedder_free(WuBuByteHashEmbedder *embedder);
uint64_t wubu_byte_patch_hash_index(const WuBuBytePatchCfg *cfg,
                                    const uint8_t *data, size_t len,
                                    size_t pos);
int  wubu_byte_patch_hash_embedding(const WuBuByteHashEmbedder *embedder,
                                    const WuBuBytePatchCfg *cfg,
                                    const uint8_t *data, size_t len,
                                    size_t pos, double *out);
int  wubu_byte_patch_embed_to_ball(const WuBuBytePatchCfg *cfg,
                                   const double *tangent, double *out_ball);
int  wubu_byte_patch_mobius_add(const WuBuBytePatchCfg *cfg,
                                const double *left, const double *right,
                                double *out);
int  wubu_byte_patch_einstein_midpoint(const WuBuBytePatchCfg *cfg,
                                       const double *points,
                                       const double *weights,
                                       size_t count, double *out);
int  wubu_byte_patch_pool_patches(const WuBuBytePatchCfg *cfg,
                                  const WuBuByteHashEmbedder *embedder,
                                  const uint8_t *data, size_t len,
                                  const WuBuBytePatchPlan *plan,
                                  double *out_embeddings);
int  wubu_byte_patch_cross_attention_bytes_to_patches(
    const WuBuBytePatchCfg *cfg,
    const double *byte_embeddings, size_t len,
    const double *patch_embeddings,
    const WuBuBytePatchPlan *plan,
    double *out_patch_embeddings);
int  wubu_byte_patch_cross_attention_patches_to_bytes(
    const WuBuBytePatchCfg *cfg,
    const double *patch_embeddings, size_t patch_count,
    const double *byte_embeddings, size_t len,
    const WuBuBytePatchPlan *plan,
    double *out_byte_embeddings);

void     wubu_byte_patch_controller_init(const WuBuBytePatchCfg *cfg,
                                         WuBuBytePatchController *controller);
void     wubu_byte_patch_controller_reset(const WuBuBytePatchCfg *cfg,
                                          WuBuBytePatchController *controller);
uint32_t wubu_byte_patch_controller_size(
    const WuBuBytePatchController *controller);
uint32_t wubu_byte_patch_controller_observe(
    const WuBuBytePatchCfg *cfg, WuBuBytePatchController *controller,
    uint32_t patch_bytes, double patch_entropy, double global_entropy,
    uint32_t patch_jumps);

int wubu_byte_patch_reconstruct(const WuBuBytePatchPlan *plan,
                                const uint8_t *data, size_t len,
                                uint8_t *out);
int wubu_byte_patch_roundtrip_verify(const WuBuBytePatchPlan *plan,
                                     const uint8_t *data, size_t len,
                                     WuBuBytePatchRoundtrip *report);
int wubu_byte_patch_benchmark(const WuBuBytePatchCfg *cfg,
                              const uint8_t *data, size_t len,
                              uint32_t repeats,
                              WuBuBytePatchBenchReport *report);

/*
 * Double-precision differentiable BLT pipeline used for exact finite-difference
 * gradient verification:
 *   local byte encoder (byte embeddings -> Einstein/tangent pooling per patch)
 *   -> Poincare ball transformer layer (log_c -> linear -> exp_c)
 *   -> local byte decoder (cross-attention over patch latents -> 256-way CE).
 *
 * Parameter layout in the flat array (all doubles):
 *   [0]                 byte_emb  : vocab * dim
 *   [+vocab*dim]        enc_w     : dim * dim
 *   [+dim*dim]          ball_w    : dim * dim
 *   [+dim*dim]          ball_b    : dim
 *   [+dim]              dec_w     : vocab * dim
 *   [+vocab*dim]        dec_b     : vocab
 * Returns 0 on success and writes the scalar loss and the analytical gradient
 * (same length as params) when out_grad is non-NULL. */
typedef struct {
    uint32_t dim;
    uint32_t vocab;
    uint32_t patch_len;
    double   curvature;
} WuBuByteBltSpec;

size_t wubu_byte_patch_blt_param_count(const WuBuByteBltSpec *spec);
int    wubu_byte_patch_blt_loss_grad(const WuBuByteBltSpec *spec,
                                     const uint8_t *tokens, size_t len,
                                     const double *params,
                                     double *out_loss,
                                     double *out_grad);

#endif /* WUBU_BYTE_PATCH_H */

/*
 * wubu_omni.h — Omni ~ WuBu ~ Multimodal + WuBuZephyr Pure-C11 Foundation
 *
 * Pure C11 (libc + libm only, zero external dependencies).
 * Timeless naming, zero hardcoded manifold constants (all curvatures & knobs
 * live in runtime config structs with clean defaults).
 *
 * Implements Wave 4A foundational Omni multimodal capabilities:
 *   - Reserved Omni control tokens (256..319) extending raw UTF-8 bytes
 *   - Unified typed token-stream envelope (WuBuOmniToken / WuBuOmniStream)
 *   - NaViT-style multi-item sequence packing with per-item isolation
 *   - Shared Vision + WuBuZephyr Poincare Ball stem (2x2 pixel-unshuffle + MLP)
 *     and WuBuModalityRouter dispatch across text/image/zephyr/video/action
 *   - 16px-aligned NaViT/AnyRes dynamic-resolution RGB patchifier
 *   - 2D Axial MRoPE & 3D Time-Aligned Geodesic TMRoPE (t, y, x) before exp_0
 *   - Span-aware attention masks (bidirectional image, column-causal Zephyr,
 *     frame-causal video, cross-item NaViT isolation)
 *   - Native pure-C11 WuBuZephyr audio<->image codec bridge:
 *     9 mel-warped basins, 140 dB log-mag R + (sin phi, cos phi) G/B,
 *     16px self-describing ZS header strip, right exact peak-amplitude bar,
 *     streaming micro-tiles (160-500 ms), circular phase loss + grad,
 *     and header/peak-bar protection masks
 *   - WuBuOmniManifoldTree: modality Poincare sub-balls nested inside a shared
 *     Omni parent ball via exact cross-curvature Mobius transport, plus
 *     active dimensionless operating-point telemetry (sqrt(c) * rho)
 *   - Per-modality token/entropy-normalized loss weighting & EMA GradNorm
 */
#ifndef WUBU_OMNI_H
#define WUBU_OMNI_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ═══════════════════════════════════════════════════════════════════════════
 * 1. Reserved Omni Control Tokens (OMNI-001)
 *    0..255   : lossless raw UTF-8 / byte tokens
 *    256..319 : reserved Omni modality framing & stream sync control tokens
 * ═══════════════════════════════════════════════════════════════════════════ */

#define WUBU_OMNI_BYTE_VOCAB      256u
#define WUBU_OMNI_CTRL_BASE       256u
#define WUBU_OMNI_CTRL_COUNT       64u
#define WUBU_OMNI_VOCAB_SIZE      320u

typedef enum {
    WUBU_TOK_MOD_TEXT          = 256u,  /* <|mod:text|>          */
    WUBU_TOK_MOD_IMG           = 257u,  /* <|mod:img|>           */
    WUBU_TOK_MOD_ZEPHYR        = 258u,  /* <|mod:zephyr|>        */
    WUBU_TOK_MOD_RAW_AUDIO     = 259u,  /* <|mod:raw_audio|>     */
    WUBU_TOK_MOD_VIDEO         = 260u,  /* <|mod:video|>         */
    WUBU_TOK_MOD_ACTION        = 261u,  /* <|mod:action|>        */
    WUBU_TOK_END_MOD           = 262u,  /* <|end_mod|>           */
    WUBU_TOK_ZEPHYR_TILE_START = 263u,  /* <|zephyr_tile_start|> */
    WUBU_TOK_ZEPHYR_TILE_END   = 264u,  /* <|zephyr_tile_end|>   */
    WUBU_TOK_FRAME_TICK        = 265u,  /* <|frame_tick|>        */
    WUBU_TOK_SPEAKER_TURN      = 266u,  /* <|speaker_turn|>      */
    WUBU_TOK_STREAM_SYNC       = 267u,  /* <|stream_sync|>       */
    WUBU_TOK_EOT               = 268u,  /* <|eot|>               */
    WUBU_TOK_BOS               = 269u,  /* <|bos|>               */
    WUBU_TOK_PAD               = 270u   /* <|pad|>               */
} WuBuOmniCtrlToken;

const char *wubu_omni_ctrl_token_name(uint32_t tok_id);
bool        wubu_omni_is_ctrl_token(uint32_t tok_id);

/* ═══════════════════════════════════════════════════════════════════════════
 * 2. Unified Typed Token-Stream Envelope & NaViT Packing (OMNI-002, OMNI-007)
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef enum {
    WUBU_MOD_TEXT         = 0,
    WUBU_MOD_IMAGE        = 1,
    WUBU_MOD_ZEPHYR_AUDIO = 2,
    WUBU_MOD_RAW_AUDIO    = 3,
    WUBU_MOD_VIDEO        = 4,
    WUBU_MOD_ACTION       = 5,
    WUBU_MOD_COUNT        = 6
} WuBuModalityId;

const char *wubu_omni_modality_name(WuBuModalityId mod);

typedef struct {
    int32_t t;  /* wall-clock / frame / sequence time index  */
    int32_t y;  /* spatial row or Zephyr mel-basin row index */
    int32_t x;  /* spatial col or Zephyr STFT column index   */
} WuBuOmniCoord;

typedef struct {
    WuBuModalityId modality;
    uint32_t       span_id;        /* contiguous modality span identifier    */
    uint32_t       item_id;        /* NaViT packed sequence item identifier  */
    uint32_t       discrete_id;    /* 0..319 discrete token (text/ctrl/code) */
    const float   *continuous;     /* optional continuous patch/feature vec  */
    uint32_t       continuous_dim; /* dimension of continuous[] (0 if none)  */
    WuBuOmniCoord  coord;          /* 3D (t, y, x) coordinate tuple          */
} WuBuOmniToken;

typedef struct {
    WuBuOmniToken *tokens;
    size_t         len;
    size_t         cap;
    float         *arena;          /* owned continuous payload storage       */
    size_t         arena_len;
    size_t         arena_cap;
} WuBuOmniStream;

int  wubu_omni_stream_init(WuBuOmniStream *s, size_t init_cap, size_t arena_cap);
void wubu_omni_stream_reset(WuBuOmniStream *s);
void wubu_omni_stream_free(WuBuOmniStream *s);
int  wubu_omni_stream_push_discrete(WuBuOmniStream *s, WuBuModalityId mod,
                                    uint32_t span_id, uint32_t item_id,
                                    uint32_t discrete_id, WuBuOmniCoord coord);
int  wubu_omni_stream_push_continuous(WuBuOmniStream *s, WuBuModalityId mod,
                                      uint32_t span_id, uint32_t item_id,
                                      const float *vec, uint32_t dim,
                                      WuBuOmniCoord coord);

/* OMNI-007: Pack multiple variable-length streams into one fixed-capacity
 * destination stream, assigning distinct item_id per input stream.
 * Returns number of streams packed (<= n_inputs), or -1 on error. */
int wubu_omni_pack_streams(const WuBuOmniStream *inputs, size_t n_inputs,
                           size_t max_tokens, WuBuOmniStream *packed_out);

/* ═══════════════════════════════════════════════════════════════════════════
 * 3. Span-Aware Attention Mask Builder (OMNI-022, OMNI-034, OMNI-007)
 *    Builds a T x T binary mask (1 = query q may attend to key k, 0 = blocked):
 *    - Cross-item (item_id differs): strictly 0 (NaViT isolation)
 *    - Different spans: standard causal (k <= q)
 *    - Same WUBU_MOD_IMAGE span: bidirectional (all k in span)
 *    - Same WUBU_MOD_ZEPHYR_AUDIO span: time-column causal, frequency-bidir
 *      (k.coord.x <= q.coord.x)
 *    - Same WUBU_MOD_VIDEO span: frame-causal, intra-frame bidirectional
 *      (k.coord.t <= q.coord.t)
 *    - Same TEXT / RAW_AUDIO / ACTION span: causal (k <= q)
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_omni_build_attn_mask(const WuBuOmniToken *tokens, size_t T,
                              uint8_t *mask_out /* T * T */);

/* ═══════════════════════════════════════════════════════════════════════════
 * 4. 2D Axial MRoPE & 3D Time-Aligned Geodesic TMRoPE (OMNI-016, OMNI-046)
 *    Applied in tangent space at origin before Poincare exp_0.
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double theta_base;     /* rotary frequency base (default 10000.0)       */
    double scale_t;        /* wall-clock / frame time axis scale            */
    double scale_y;        /* spatial row / mel-basin axis scale            */
    double scale_x;        /* spatial col / STFT column axis scale          */
    uint32_t pairs_t;      /* rotary dim pairs for t (0 = auto split)       */
    uint32_t pairs_y;      /* rotary dim pairs for y (0 = auto split)       */
    uint32_t pairs_x;      /* rotary dim pairs for x (0 = auto split)       */
} WuBuOmniTMRoPECfg;

void wubu_omni_tmrope_default_cfg(WuBuOmniTMRoPECfg *cfg);

/* Apply 3D TMRoPE (or 2D MRoPE when pairs_t==0 / coord.t==0) to v[head_dim]. */
void wubu_omni_tmrope_apply(const WuBuOmniTMRoPECfg *cfg,
                            const WuBuOmniCoord *coord,
                            uint32_t head_dim,
                            const float *in, float *out);

/* Exact transpose/adjoint backward of wubu_omni_tmrope_apply (R^T * d_out). */
void wubu_omni_tmrope_backward(const WuBuOmniTMRoPECfg *cfg,
                               const WuBuOmniCoord *coord,
                               uint32_t head_dim,
                               const float *d_out, float *d_in);

/* ═══════════════════════════════════════════════════════════════════════════
 * 5. Pure-C11 16px-Aligned NaViT/AnyRes Patchifier + Shared 2x2 Pixel-Unshuffle
 *    Vision+Zephyr Stem + WuBuModalityRouter (OMNI-017, OMNI-018, OMNI-006)
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t patch_size;      /* default 16 (aligned to Zephyr ladder)      */
    uint32_t align_multiple;  /* default 16px dynamic resolution alignment  */
    uint32_t max_patches;     /* cap on emitted patches per tile            */
    uint32_t unshuffle_r;     /* pixel-unshuffle stride (default 2 -> 2x2)  */
} WuBuOmniPatchCfg;

void wubu_omni_patch_default_cfg(WuBuOmniPatchCfg *cfg);

/* Snap (H, W) to nearest positive multiple of align_multiple. */
void wubu_omni_align_dims(uint32_t H, uint32_t W, uint32_t align_multiple,
                          uint32_t *out_H, uint32_t *out_W);

/* Patchify an RGB8 image or WuBuZephyr tile into a WuBuOmniStream.
 * Each emitted patch has dim = 3 * patch_size * patch_size normalized to [0,1]
 * and coordinate (t = time_index, y = patch_row, x = patch_col).
 * Returns number of patches emitted, or -1 on error. */
int wubu_omni_patchify_rgb(const WuBuOmniPatchCfg *cfg,
                           const uint8_t *rgb, uint32_t H, uint32_t W,
                           WuBuModalityId mod, uint32_t span_id,
                           uint32_t item_id, int32_t time_index,
                           WuBuOmniStream *stream_out);

/* Shared Vision + WuBuZephyr stem (OMNI-018):
 * 2x2 pixel-unshuffle pooling (reducing patch_size x patch_size x 3 into
 * sub-grid features) followed by shared linear projection into d_model. */
typedef struct {
    uint32_t patch_size;      /* e.g. 16 (must be divisible by unshuffle_r) */
    uint32_t unshuffle_r;     /* default 2                                  */
    uint32_t stem_in_dim;     /* 3 * unshuffle_r * unshuffle_r              */
    uint32_t d_model;
    float   *w_proj;          /* [d_model, stem_in_dim]                     */
    float   *b_proj;          /* [d_model]                                  */
} WuBuVisionZephyrStem;

int  wubu_vision_zephyr_stem_init(WuBuVisionZephyrStem *stem,
                                  uint32_t patch_size, uint32_t unshuffle_r,
                                  uint32_t d_model, uint64_t seed);
void wubu_vision_zephyr_stem_free(WuBuVisionZephyrStem *stem);

/* Forward: patch[3 * patch_size * patch_size] -> out[d_model]. */
void wubu_vision_zephyr_stem_forward(const WuBuVisionZephyrStem *stem,
                                     const float *patch, float *out);

/* Analytical backward: accumulates d_w_proj, d_b_proj and writes d_patch. */
void wubu_vision_zephyr_stem_backward(const WuBuVisionZephyrStem *stem,
                                      const float *patch, const float *d_out,
                                      float *d_patch,
                                      double *d_w_proj, double *d_b_proj);

/* Modality Router (OMNI-006):
 * Routes TEXT discrete tokens via text_emb, shares VisionZephyrStem across
 * IMAGE and ZEPHYR_AUDIO, and routes VIDEO/ACTION/RAW_AUDIO via dedicated
 * linear projections into unified d_model tangent vectors. */
typedef struct {
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t action_dim;
    uint32_t raw_audio_dim;
    float   *text_emb;        /* [vocab_size, d_model]                      */
    WuBuVisionZephyrStem vis_zephyr_stem; /* shared IMAGE + ZEPHYR_AUDIO    */
    float   *action_w;        /* [d_model, action_dim]                      */
    float   *action_b;        /* [d_model]                                  */
    float   *raw_audio_w;     /* [d_model, raw_audio_dim]                   */
    float   *raw_audio_b;     /* [d_model]                                  */
    float   *mod_type_emb;    /* [WUBU_MOD_COUNT, d_model] modality bias    */
} WuBuModalityRouter;

int  wubu_modality_router_init(WuBuModalityRouter *r,
                               uint32_t vocab_size, uint32_t d_model,
                               uint32_t patch_size, uint32_t unshuffle_r,
                               uint32_t action_dim, uint32_t raw_audio_dim,
                               uint64_t seed);
void wubu_modality_router_free(WuBuModalityRouter *r);

int  wubu_modality_router_forward(const WuBuModalityRouter *r,
                                  const WuBuOmniToken *tokens, size_t T,
                                  float *out /* [T, d_model] */);

/* ═══════════════════════════════════════════════════════════════════════════
 * 6. Native Pure-C11 WuBuZephyr Audio<->Image Codec Bridge
 *    (OMNI-031, OMNI-032, OMNI-033, OMNI-035)
 *    - Radix-2 FFT + Hann STFT/ISTFT
 *    - 9 mel-warped basins, 140 dB log-mag R + (sin phi, cos phi) G/B
 *    - 16px self-describing 'Z','S' header strip + right exact peak bar
 *    - Short-window streaming micro-tiles (160-500 ms)
 *    - Circular unit-circle phase loss + analytical gradient
 *    - Header-strip & peak-bar protection mask + deterministic re-stamp
 * ═══════════════════════════════════════════════════════════════════════════ */

#define WUBU_ZEPHYR_N_BASINS   9u
#define WUBU_ZEPHYR_HEADER_H  16u
#define WUBU_ZEPHYR_DB_SPAN  140.0f

typedef struct {
    uint32_t sample_rate;     /* e.g. 48000 or 16000                        */
    float    duration_secs;   /* e.g. 4.0f (full tile) or 0.25f (microtile) */
    uint32_t res;             /* square tile edge (multiple of 16)          */
    uint32_t n_fft;           /* power-of-two FFT size (>= 256)             */
    uint32_t header_h;        /* top header strip height (default 16)       */
    uint32_t peak_bar_w;      /* right peak-amplitude sidebar width         */
    uint32_t chroma_h;        /* bottom chroma strip height (0 = pure spec) */
    uint32_t gl_iters;        /* optional Griffin-Lim polish iterations     */
    float    db_span;         /* magnitude dynamic range in dB (140.0f)     */
} WuBuZephyrCfg;

typedef struct {
    uint32_t res;
    uint32_t sample_rate;
    uint32_t n_fft;
    uint32_t duration_ms;
    uint32_t n_basins;
    uint32_t flags;
    float    peak_amp;
    bool     valid;
} WuBuZephyrHeader;

void wubu_zephyr_default_cfg(WuBuZephyrCfg *cfg);

/* OMNI-035: Configure a short-window causal streaming micro-tile (160..500 ms). */
void wubu_zephyr_microtile_cfg(WuBuZephyrCfg *cfg, uint32_t sample_rate,
                               uint32_t duration_ms, uint32_t res);

/* Shared pure-C11 radix-2 Cooley-Tukey FFT (inverse=0 forward, 1 inverse). */
void wubu_zephyr_fft(float *re, float *im, uint32_t n, int inverse);

/* Encode mono PCM float32 samples into RGB8 tile [res * res * 3]. */
int  wubu_zephyr_encode_rgb(const WuBuZephyrCfg *cfg,
                            const float *samples, size_t n_samples,
                            uint8_t *rgb_out);

/* Parse self-describing 'Z','S' 16px header strip & right peak-amplitude bar. */
int  wubu_zephyr_read_header(const uint8_t *rgb, uint32_t res,
                             uint32_t header_h, uint32_t peak_bar_w,
                             WuBuZephyrHeader *hdr_out);

/* Decode RGB8 tile [res * res * 3] back to mono PCM float32 samples.
 * Writes min(n_out, expected_samples) samples and sets *out_written if non-NULL. */
int  wubu_zephyr_decode_rgb(const WuBuZephyrCfg *cfg,
                            const uint8_t *rgb,
                            float *samples_out, size_t n_out,
                            size_t *out_written);

/* Compute waveform SNR in dB between reference and reconstructed audio. */
double wubu_zephyr_snr_db(const float *ref, const float *rec, size_t n);

/* OMNI-032: Circular unit-circle (sin phi, cos phi) phase-consistent loss +
 * analytical gradient on predicted RGB float pixels in [0, 1] (or G/B in [-1, 1]).
 * Inputs: pred_rgb[N*3], tgt_rgb[N*3] normalized to [0, 1], optional pixel_mask[N]
 * (1 = active spectrogram pixel, 0 = protected header/peak-bar pixel).
 * Loss per active pixel:
 *   L = w_mag * (r_p - r_t)^2
 *     + w_phase * (mag_floor + r_t) * (1 - cos(phi_p - phi_t))
 *     + w_unit * (g_p^2 + b_p^2 - 1)^2
 * where g = 2*G - 1, b = 2*B - 1.
 * Writes analytical gradient d_pred_rgb[N*3] (if non-NULL). Returns mean loss. */
typedef struct {
    double w_mag;       /* R-channel log-magnitude L2 weight (default 1.0)  */
    double w_phase;     /* circular cosine phase loss weight (default 1.0)  */
    double w_unit;      /* unit-circle norm penalty weight (default 0.25)   */
    double mag_floor;   /* minimum phase weight floor (default 0.05)        */
    double eps;         /* numerical stability floor (default 1e-6)         */
} WuBuZephyrPhaseLossCfg;

void   wubu_zephyr_phase_loss_default_cfg(WuBuZephyrPhaseLossCfg *cfg);
double wubu_zephyr_phase_loss_grad(const WuBuZephyrPhaseLossCfg *cfg,
                                   const float *pred_rgb, const float *tgt_rgb,
                                   const uint8_t *pixel_mask, size_t n_pixels,
                                   float *d_pred_rgb);

/* OMNI-033: Build pixel protection mask [res * res] where 0 = protected
 * (top 16px ZS header strip + right peak-amplitude sidebar) and 1 = active. */
int  wubu_zephyr_build_protection_mask(const WuBuZephyrCfg *cfg,
                                       uint8_t *mask_out /* res * res */);

/* Deterministically re-stamp valid ZS header strip & peak bar onto a tile. */
int  wubu_zephyr_enforce_header_peak(const WuBuZephyrCfg *cfg, float peak_amp,
                                     uint8_t *rgb_inout /* res * res * 3 */);

/* ═══════════════════════════════════════════════════════════════════════════
 * 7. WuBuOmniManifoldTree & Active Operating-Point Guard (OMNI-061, OMNI-064)
 *    Nests modality-specific Poincare sub-balls (c_m) inside a shared Omni
 *    parent ball (c_parent) via exact cross-curvature Mobius transport, with
 *    active dimensionless operating-point telemetry (sqrt(c) * rho).
 * ═══════════════════════════════════════════════════════════════════════════ */

/* Time-is-a-WuBu-ball hierarchy: PIXEL -> CANVAS -> TEMPORAL -> ROOT */
typedef enum {
    WUBU_OMNI_LEVEL_PIXEL    = 0,
    WUBU_OMNI_LEVEL_CANVAS   = 1,
    WUBU_OMNI_LEVEL_TEMPORAL = 2,
    WUBU_OMNI_LEVEL_ROOT     = 3,
    WUBU_OMNI_LEVEL_COUNT    = 4
} WuBuOmniLevel;

typedef struct {
    double c_parent;                    /* shared Omni parent curvature > 0  */
    double c_mod[WUBU_MOD_COUNT];       /* per-modality sub-ball curvatures  */
    double c_level[WUBU_OMNI_LEVEL_COUNT]; /* PIXEL/CANVAS/TEMPORAL/ROOT     */
    double c_min;                       /* learnable curvature floor         */
    double c_max;                       /* learnable curvature ceiling       */
    double op_warn_thresh;              /* warn when sqrt(c)*rho >= thresh   */
    double op_crit_thresh;              /* pull-back when >= crit_thresh     */
    double op_pullback_strength;        /* soft radial damping factor        */
} WuBuOmniManifoldCfg;

typedef struct {
    double op_max[WUBU_MOD_COUNT];      /* max sqrt(c_m)*rho_m per modality  */
    double op_mean[WUBU_MOD_COUNT];     /* mean sqrt(c_m)*rho_m per modality */
    double op_parent_max;               /* max sqrt(c_p)*rho_p in parent     */
    uint32_t n_warn;                    /* count of tokens >= warn_thresh    */
    uint32_t n_crit;                    /* count of tokens >= crit_thresh    */
    uint32_t count[WUBU_MOD_COUNT];
} WuBuOmniOperatingPoint;

void wubu_omni_manifold_default_cfg(WuBuOmniManifoldCfg *cfg);

/* Lift tangent vector v[d] into modality sub-ball B_{c_m}, then transport into
 * shared Omni parent ball B_{c_parent} via exact cross-curvature Mobius map:
 *   x_sub    = exp_0^{c_m}(v)
 *   x_parent = exp_0^{c_parent}( sqrt(c_m / c_parent) * log_0^{c_m}(x_sub) )
 *            = (sqrt(c_m / c_parent)) * x_sub  (exact conformal ball rescaling!)
 * Plus optional smooth radial pullback when operating point exceeds crit. */
void wubu_omni_manifold_lift_to_parent(const WuBuOmniManifoldCfg *cfg,
                                       WuBuModalityId mod, uint32_t dim,
                                       const float *v_tangent,
                                       float *x_sub_out,
                                       float *x_parent_out);

/* Analytical backward for wubu_omni_manifold_lift_to_parent (parent -> tangent). */
void wubu_omni_manifold_lift_backward(const WuBuOmniManifoldCfg *cfg,
                                      WuBuModalityId mod, uint32_t dim,
                                      const float *v_tangent,
                                      const float *d_x_parent,
                                      float *d_v_tangent);

/* Exact inverse cross-curvature transport from Omni parent ball to sub-ball. */
void wubu_omni_manifold_parent_to_sub(const WuBuOmniManifoldCfg *cfg,
                                      WuBuModalityId mod, uint32_t dim,
                                      const float *x_parent,
                                      float *x_sub_out);

/* OMNI-064: Active dimensionless operating-point telemetry & pullback guard. */
void wubu_omni_operating_point_reset(WuBuOmniOperatingPoint *op);
void wubu_omni_operating_point_probe(const WuBuOmniManifoldCfg *cfg,
                                     WuBuModalityId mod, uint32_t dim,
                                     float *x_sub_inout,
                                     const float *x_parent,
                                     bool apply_pullback,
                                     WuBuOmniOperatingPoint *op);

/* ═══════════════════════════════════════════════════════════════════════════
 * 8. Per-Modality Loss Weighting & EMA GradNorm Controller (OMNI-076, OMNI-077)
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double ema_decay;                   /* EMA decay for entropy & grad norm */
    double gradnorm_alpha;              /* asymmetry restoring force alpha   */
    double weight_lr;                   /* step size for modality weights    */
    double w_min;                       /* floor on modality weight          */
    double w_max;                       /* ceiling on modality weight        */
    double eps;
    /* State */
    double weights[WUBU_MOD_COUNT];
    double ema_entropy[WUBU_MOD_COUNT];
    double ema_grad_norm[WUBU_MOD_COUNT];
    double init_loss[WUBU_MOD_COUNT];
    bool   init_loss_set[WUBU_MOD_COUNT];
} WuBuOmniLossBalancer;

void wubu_omni_loss_balancer_init(WuBuOmniLossBalancer *lb);

/* OMNI-076: Compute token-count & entropy-normalized weighted total loss and
 * effective per-modality loss multipliers eff_mult_out[WUBU_MOD_COUNT]. */
double wubu_omni_loss_balance(WuBuOmniLossBalancer *lb,
                              const double mod_loss_sum[WUBU_MOD_COUNT],
                              const size_t mod_tok_count[WUBU_MOD_COUNT],
                              const double mod_entropy[WUBU_MOD_COUNT],
                              double eff_mult_out[WUBU_MOD_COUNT]);

/* OMNI-077: Update adaptive modality weights from observed per-modality
 * gradient L2 norms and mean losses (GradNorm controller), keeping mean weight
 * across active modalities normalized to 1.0. */
void wubu_omni_gradnorm_step(WuBuOmniLossBalancer *lb,
                             const double mod_grad_norm[WUBU_MOD_COUNT],
                             const double mod_mean_loss[WUBU_MOD_COUNT],
                             const size_t mod_tok_count[WUBU_MOD_COUNT]);


/* ═══════════════════════════════════════════════════════════════════════════
 * 9. Text-as-RGB Pixel Triplet Codec & Conditional RGB Channel Head
 *    Credit: @summerAI_O (https://github.com/Summer110622/Pixel;
 *            permanent mirror: https://github.com/waefrebeorn/pixel-ref)
 *    Packs every 3 UTF-8 bytes into 1 RGB pixel [R, G, B] in [0, 1]^3 with
 *    lossless byte_length preservation (including trailing NULs and partial
 *    final triplets marked with -100 ignore targets).
 *    Conditional RGB factorization head computes exact:
 *      log P(R, G, B | h) = log P(R | h) + log P(G | h, R) + log P(B | h, R, G)
 * ═══════════════════════════════════════════════════════════════════════════ */

#define WUBU_OMNI_IGNORE_TARGET (-100)

typedef struct {
    size_t   byte_length;   /* exact original byte count (preserves trailing NULs) */
    size_t   n_pixels;      /* ceil(byte_length / 3)                               */
    float   *rgb;           /* [n_pixels * 3] normalized to [0, 1]^3               */
    int32_t *targets;       /* [n_pixels * 3] in 0..255, or -100 for padded slots  */
} WuBuOmniPixelText;

int  wubu_omni_bytes_to_rgb(const uint8_t *bytes, size_t byte_length,
                            WuBuOmniPixelText *out);
void wubu_omni_pixel_text_free(WuBuOmniPixelText *pt);

/* Losslessly decode RGB [0, 1]^3 triplets back to exact original bytes.
 * Returns number of bytes written (== byte_length), or -1 on error. */
int  wubu_omni_rgb_to_bytes(const float *rgb, size_t n_pixels,
                            size_t byte_length, uint8_t *bytes_out,
                            size_t out_cap);

/* Exact Conditional RGB Channel Factorization Head:
 *   logits_R = W_r * h + b_r
 *   logits_G = W_g * h + E_gr[R] + b_g
 *   logits_B = W_b * h + E_br[R] + E_bg[G] + b_b
 * where R, G, B in 0..255 (respecting -100 ignore targets). */
typedef struct {
    uint32_t d_model;
    float   *w_r;    /* [256, d_model] */
    float   *b_r;    /* [256]          */
    float   *w_g;    /* [256, d_model] */
    float   *e_gr;   /* [256, 256] conditioning table for G given R */
    float   *b_g;    /* [256]          */
    float   *w_b;    /* [256, d_model] */
    float   *e_br;   /* [256, 256] conditioning table for B given R */
    float   *e_bg;   /* [256, 256] conditioning table for B given G */
    float   *b_b;    /* [256]          */
} WuBuOmniRGBHead;

int  wubu_omni_rgb_head_init(WuBuOmniRGBHead *head, uint32_t d_model, uint64_t seed);
void wubu_omni_rgb_head_free(WuBuOmniRGBHead *head);

/* Compute exact conditional log-probabilities log P(R|h), log P(G|h,R),
 * log P(B|h,R,G) and their sum log P(R,G,B|h) for one triplet (r, g, b).
 * Any channel with target == WUBU_OMNI_IGNORE_TARGET contributes 0.0. */
double wubu_omni_rgb_head_logprob(const WuBuOmniRGBHead *head, const float *h,
                                  int32_t tgt_r, int32_t tgt_g, int32_t tgt_b,
                                  double *out_lp_r, double *out_lp_g,
                                  double *out_lp_b);

/* Compute mean NLL loss over N pixel triplets and exact analytical gradient
 * d_h[N * d_model] (ignoring channels marked WUBU_OMNI_IGNORE_TARGET). */
double wubu_omni_rgb_head_loss_grad(const WuBuOmniRGBHead *head,
                                    const float *h_seq, /* [N, d_model] */
                                    const int32_t *targets, /* [N * 3] */
                                    size_t n_pixels,
                                    float *d_h_seq /* [N, d_model], optional */);

/* ═══════════════════════════════════════════════════════════════════════════
 * 10. Unified RGB-on-Poincare Canvas (VBI + HBI + Visible)
 *     Credit: WuBuMath/include/wubu_canvas.h (VBI + HBI + Visible raster)
 *             + @summerAI_O Pixel (Text-as-RGB)
 *             + WuBuZephyr (Audio-as-RGB)
 *     One universal RGB-to-Poincare encoder lifts ANY modality's RGB pixel or
 *     patch stream straight onto nested Poincare sub-balls B_{c_m}^d and the
 *     shared Omni parent ball B_{c_parent}^d.
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef enum {
    WUBU_CANVAS_REGION_VBI     = 0,  /* vertical blanking metadata/sync strip */
    WUBU_CANVAS_REGION_HBI     = 1,  /* horizontal blanking/sidebar strip     */
    WUBU_CANVAS_REGION_VISIBLE = 2   /* active visible RGB content region     */
} WuBuOmniCanvasRegion;

typedef struct {
    uint32_t width;      /* full canvas width  (visible_w + hbi_w) */
    uint32_t height;     /* full canvas height (vbi_h + visible_h) */
    uint32_t vbi_h;      /* top vertical blanking rows (e.g. 16px) */
    uint32_t hbi_w;      /* right horizontal blanking cols         */
} WuBuOmniCanvasLayout;

WuBuOmniCanvasRegion wubu_omni_canvas_region(const WuBuOmniCanvasLayout *lay,
                                             uint32_t y, uint32_t x);

/* Universal RGB-to-Poincare encoder:
 * Lifts any modality's RGB float stream (either 3-float RGB pixels OR
 * 3*ps*ps RGB patches) via the shared Vision+Zephyr stem (or 3->d_model
 * projection for single RGB pixels) and nests it onto both the modality
 * Poincare sub-ball B_{c_m}^d and shared Omni parent ball B_{c_parent}^d. */
int wubu_omni_rgb_to_poincare(const WuBuVisionZephyrStem *stem,
                              const WuBuOmniManifoldCfg *mcfg,
                              WuBuModalityId mod,
                              const float *rgb_in, size_t n_items,
                              uint32_t item_floats, /* 3 or 3*ps*ps */
                              float *x_sub_out,     /* [n_items, d_model], optional */
                              float *x_parent_out,  /* [n_items, d_model] */
                              WuBuOmniOperatingPoint *op_out /* optional */);


/* ═══════════════════════════════════════════════════════════════════════════
 * 11. Time-is-a-WuBu-Ball Layer: Movie-In / Movie-Out
 *     Hierarchy: PIXEL ball -> FRAME/CANVAS ball -> TEMPORAL/MOVIE ball
 *                -> OMNI ROOT ball
 *     Nests sequential VBI+HBI+Visible RGB canvases into a causal temporal
 *     Poincare ball via cross-curvature Mobius transport + geodesic TMRoPE,
 *     and unfolds temporal states back into RGB canvases.
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_omni_level_transport(const WuBuOmniManifoldCfg *cfg,
                               WuBuOmniLevel from_level,
                               WuBuOmniLevel to_level,
                               uint32_t dim,
                               const float *x_in,
                               float *x_out);

typedef struct {
    WuBuOmniManifoldCfg   mcfg;
    WuBuOmniTMRoPECfg     tmrope;
    WuBuOmniCanvasLayout  canvas;
    uint32_t              d_model;
    uint32_t              frame_floats;   /* H * W * 3                       */
    double                temporal_decay; /* causal state decay in (0, 1)    */
    uint32_t              frame_count;
    float                *temporal_ball;  /* [d_model] current temporal state*/
    float                *enc_w;          /* [d_model, frame_floats]         */
    float                *dec_w;          /* [frame_floats, d_model]         */
    float                *dec_b;          /* [frame_floats]                  */
} WuBuOmniMovieState;

int  wubu_omni_movie_init(WuBuOmniMovieState *st,
                          const WuBuOmniManifoldCfg *mcfg,
                          const WuBuOmniCanvasLayout *canvas,
                          uint32_t d_model, double temporal_decay,
                          uint64_t seed);
void wubu_omni_movie_reset(WuBuOmniMovieState *st);
void wubu_omni_movie_free(WuBuOmniMovieState *st);

/* Movie-In: lift RGB canvas [H * W * 3] in [0,1]^3 through
 * PIXEL -> CANVAS -> (TMRoPE) -> causal TEMPORAL ball -> OMNI ROOT ball. */
int  wubu_omni_movie_push_frame(WuBuOmniMovieState *st,
                                const float *rgb_canvas,
                                uint32_t H, uint32_t W,
                                int32_t frame_idx,
                                float *x_temporal_out, /* [d_model], optional */
                                float *x_root_out,     /* [d_model], optional */
                                double *max_bn2_out    /* optional */);

/* Movie-Out: unfold a TEMPORAL ball state [d_model] back through
 * TEMPORAL -> CANVAS -> inverse TMRoPE -> PIXEL -> RGB canvas [H * W * 3]. */
int  wubu_omni_movie_decode_frame(const WuBuOmniMovieState *st,
                                  const float *x_temporal,
                                  int32_t frame_idx,
                                  float *rgb_out,
                                  uint32_t H, uint32_t W);

#ifdef __cplusplus
}
#endif


/* ═══════════════════════════════════════════════════════════════════════════
 * 12. Looped Omni Ball-Spin Attention (Wave 5A + OMNI-075)
 *     One shared atomic hyperbolic attention + DeltaNet-2 block spinning in
 *     a loop across nested Poincare balls (PIXEL -> CANVAS -> TEMPORAL -> ROOT)
 *     with learned per-spin curvature c_spin, geodesic TMRoPE rotation,
 *     cross-modal orthogonal x_0 injection (OMNI-075), and fixed-point
 *     convergence early-stop ||x_{k+1} - x_k||_hyp < conv_eps.
 * ═══════════════════════════════════════════════════════════════════════════ */

#define WUBU_OMNI_MAX_SPINS 16u

typedef struct {
    uint32_t          d_model;
    uint32_t          max_spins;
    double            conv_eps;          /* early-stop threshold ||dx||_hyp  */
    double            residual_alpha;    /* loop update damping in (0, 1]    */
    double            x0_inject_beta;    /* OMNI-075 orthogonal x_0 weight   */
    double            delta_decay;       /* DeltaNet-2 recurrent decay (0,1) */
    double            attn_temp;         /* attention softmax temperature    */
    double            max_norm_ratio;    /* ball interior clamp in (0, 1)    */
    double            eps;
    bool              early_stop;        /* stop when step_hyp < conv_eps    */
    WuBuOmniTMRoPECfg tmrope;
    WuBuOmniLevel     level_schedule[WUBU_OMNI_MAX_SPINS];
} WuBuOmniBallSpinCfg;

typedef struct {
    WuBuOmniBallSpinCfg cfg;
    double             *c_spin;          /* [max_spins] learned curvatures   */
    float              *wq;              /* [d_model, d_model]               */
    float              *wk;              /* [d_model, d_model]               */
    float              *wv;              /* [d_model, d_model]               */
    float              *wo;              /* [d_model, d_model]               */
    float              *wd_gate;         /* [d_model, d_model] DeltaNet gate */
    float              *wd_val;          /* [d_model, d_model] DeltaNet val  */
} WuBuOmniBallSpinBlock;

typedef struct {
    uint32_t seq_len;
    uint32_t d_model;
    uint32_t max_spins;
    uint32_t spins_run;
    double   max_bn2;
    double   spin_deltas[WUBU_OMNI_MAX_SPINS];
    /* Per-spin saved activations for exact analytical backward */
    float   *x_hist;        /* [(max_spins + 1) * T * D] ball states         */
    float   *u_hist;        /* [max_spins * T * D] log_0^{c_k}(x_k)          */
    float   *u_rot_hist;    /* [max_spins * T * D] TMRoPE(u_k)               */
    float   *q_hist;        /* [max_spins * T * D]                           */
    float   *k_hist;        /* [max_spins * T * D]                           */
    float   *v_hist;        /* [max_spins * T * D]                           */
    float   *attn_w_hist;   /* [max_spins * T * T] causal softmax weights    */
    float   *attn_ctx_hist; /* [max_spins * T * D] attn_w * V                */
    float   *dg_hist;       /* [max_spins * T * D] DeltaNet sigmoid gate     */
    float   *dv_hist;       /* [max_spins * T * D] DeltaNet tanh value       */
    float   *ds_hist;       /* [max_spins * T * D] DeltaNet recurrent state  */
    float   *v_next_hist;   /* [max_spins * T * D] pre-exp_0 tangent output  */
    float   *u0;            /* [T * D] initial sensory anchor tangent vector */
} WuBuOmniBallSpinCache;

typedef struct {
    double *dc_spin;        /* [max_spins]                                   */
    float  *dwq;            /* [d_model, d_model]                            */
    float  *dwk;            /* [d_model, d_model]                            */
    float  *dwv;            /* [d_model, d_model]                            */
    float  *dwo;            /* [d_model, d_model]                            */
    float  *dwd_gate;       /* [d_model, d_model]                            */
    float  *dwd_val;        /* [d_model, d_model]                            */
} WuBuOmniBallSpinGrads;

void wubu_omni_ball_spin_default_cfg(WuBuOmniBallSpinCfg *cfg, uint32_t d_model, uint32_t max_spins);
int  wubu_omni_ball_spin_init(WuBuOmniBallSpinBlock *blk, const WuBuOmniBallSpinCfg *cfg,
                              const double *init_curvatures, uint64_t seed);
void wubu_omni_ball_spin_free(WuBuOmniBallSpinBlock *blk);
int  wubu_omni_ball_spin_cache_init(WuBuOmniBallSpinCache *cache, uint32_t seq_len,
                                    uint32_t d_model, uint32_t max_spins);
void wubu_omni_ball_spin_cache_free(WuBuOmniBallSpinCache *cache);
int  wubu_omni_ball_spin_grads_init(WuBuOmniBallSpinGrads *grads, uint32_t d_model, uint32_t max_spins);
void wubu_omni_ball_spin_grads_zero(WuBuOmniBallSpinGrads *grads, uint32_t d_model, uint32_t max_spins);
void wubu_omni_ball_spin_grads_free(WuBuOmniBallSpinGrads *grads);

int wubu_omni_ball_spin_forward(const WuBuOmniBallSpinBlock *blk,
                                uint32_t seq_len,
                                const float *x_in,
                                const WuBuOmniCoord *coords,
                                float *x_out,
                                WuBuOmniBallSpinCache *cache);

int wubu_omni_ball_spin_backward(const WuBuOmniBallSpinBlock *blk,
                                 const WuBuOmniBallSpinCache *cache,
                                 const WuBuOmniCoord *coords,
                                 const float *dx_out,
                                 float *dx_in,
                                 WuBuOmniBallSpinGrads *grads);

/* ═══════════════════════════════════════════════════════════════════════════
 * 13. Wave 5A Omni Foundation Gaps (20 queued OMNI-xxx capabilities)
 *     OMNI-003, OMNI-010, OMNI-014, OMNI-019, OMNI-023, OMNI-028, OMNI-036,
 *     OMNI-048, OMNI-051, OMNI-062, OMNI-063, OMNI-065, OMNI-067, OMNI-068,
 *     OMNI-071, OMNI-075, OMNI-081, OMNI-091, OMNI-092, OMNI-109
 * ═══════════════════════════════════════════════════════════════════════════ */

/* OMNI-003: Finite Scalar Quantization (FSQ) discrete codec */
typedef struct {
    uint32_t n_dims;          /* latent channels (<= 8)                      */
    uint32_t levels[8];       /* quantization levels per dim (e.g. 5,5,5,5)  */
    uint32_t codebook_size;   /* product of levels[0..n_dims-1]              */
} WuBuOmniFSQCfg;

int      wubu_omni_fsq_init(WuBuOmniFSQCfg *cfg, const uint32_t *levels, uint32_t n_dims);
uint32_t wubu_omni_fsq_encode(const WuBuOmniFSQCfg *cfg, const float *z_in, float *z_quant_out);
int      wubu_omni_fsq_decode(const WuBuOmniFSQCfg *cfg, uint32_t code, float *z_out);
void     wubu_omni_fsq_backward_ste(const WuBuOmniFSQCfg *cfg, const float *z_in,
                                    const float *dz_quant, float *dz_in);

/* OMNI-010: Binary length-prefixed Omni framing protocol ("WBOF") */
#define WUBU_OMNI_FRAME_MAGIC 0x464F4257u /* 'W','B','O','F' little-endian */
#define WUBU_OMNI_FRAME_HDR_BYTES 32u

typedef struct {
    uint32_t magic;
    uint32_t modality;
    uint32_t flags;
    uint32_t payload_len;
    uint64_t timestamp_ms;
    uint32_t meta_w;
    uint32_t meta_h;
    uint32_t meta_sr;
} WuBuOmniFrameHdr;

bool wubu_omni_frame_is_framed(const uint8_t *buf, size_t len);
int  wubu_omni_frame_encode(const WuBuOmniFrameHdr *hdr, const uint8_t *payload,
                            uint8_t *out_buf, size_t out_cap, size_t *out_written);
int  wubu_omni_frame_decode(const uint8_t *buf, size_t len,
                            WuBuOmniFrameHdr *hdr_out,
                            const uint8_t **payload_out, size_t *consumed_out);

/* OMNI-014: Raw binary file & WuBuZephyr 'ZS' tile header auto-recognition */
typedef enum {
    WUBU_MEDIA_UNKNOWN      = 0,
    WUBU_MEDIA_TEXT_RAW     = 1,
    WUBU_MEDIA_PNG          = 2,
    WUBU_MEDIA_JPEG         = 3,
    WUBU_MEDIA_WAV          = 4,
    WUBU_MEDIA_MP4          = 5,
    WUBU_MEDIA_ZEPHYR_TILE  = 6,
    WUBU_MEDIA_OMNI_FRAME   = 7
} WuBuOmniMediaKind;

WuBuOmniMediaKind wubu_omni_sniff_media(const uint8_t *buf, size_t len,
                                        uint32_t raw_rgb_res,
                                        uint32_t zephyr_hdr_h,
                                        uint32_t zephyr_peak_w);

/* OMNI-019: Active-operating-point hyperbolic visual-text entailment cones */
double wubu_omni_entailment_cone_loss_grad(double c, double cone_K, uint32_t dim,
                                           const float *x_parent,
                                           const float *x_child,
                                           float *grad_parent,
                                           float *grad_child,
                                           bool *op_active_out);

/* OMNI-023: 2D spatial-to-1D Z-order (Morton) & GAAD phi-spiral serialization */
int wubu_omni_morton_order(uint32_t h, uint32_t w, uint32_t *order_out);
int wubu_omni_gaad_phi_order(uint32_t h, uint32_t w, uint32_t *order_out);

/* OMNI-028: Visual token compression via hyperbolic Einstein-midpoint pooling */
int wubu_omni_visual_einstein_pool(double c, uint32_t h, uint32_t w, uint32_t dim,
                                   const float *patches_ball,
                                   const float *entropy_scores,
                                   float entropy_thresh,
                                   float *out_patches,
                                   size_t out_cap,
                                   size_t *out_count);

/* OMNI-036: Complex-domain resizing & phase-safe augmentation for Zephyr tiles */
int wubu_omni_zephyr_complex_resize(const uint8_t *src_rgb, uint32_t src_h, uint32_t src_w,
                                    uint8_t *dst_rgb, uint32_t dst_h, uint32_t dst_w,
                                    uint32_t header_h, uint32_t peak_bar_w);
int wubu_omni_zephyr_spec_augment(uint8_t *rgb, uint32_t h, uint32_t w,
                                  uint32_t header_h, uint32_t peak_bar_w,
                                  uint32_t mask_t0, uint32_t mask_tw,
                                  uint32_t mask_b0, uint32_t mask_bh);

/* OMNI-048: Adaptive frame-rate & keyframe-delta token compression */
int wubu_omni_video_keyframe_delta(const uint8_t *prev_rgb, const uint8_t *curr_rgb,
                                   uint32_t h, uint32_t w, uint32_t block_size,
                                   float keyframe_thresh, float block_thresh,
                                   bool *is_keyframe_out,
                                   uint8_t *changed_mask_out,
                                   size_t *n_changed_out,
                                   float *mean_sad_out);

/* OMNI-051: Synchronized A/V interleaved chunking (video + WuBuZephyr strips) */
int wubu_omni_av_interleave_chunk(WuBuOmniStream *dst,
                                  uint32_t item_id,
                                  int32_t slice_t,
                                  const float *video_patches, size_t n_video,
                                  const float *zephyr_patches, size_t n_zephyr,
                                  uint32_t patch_dim);

/* OMNI-062: Per-modality learnable curvature floors & golden-ratio schedules */
typedef struct {
    double c_mod[WUBU_MOD_COUNT];
    double c_floor[WUBU_MOD_COUNT];
    double c_ceil;
    double curv_lr_scale;
} WuBuOmniCurvSchedule;

void wubu_omni_curv_schedule_init(WuBuOmniCurvSchedule *cs, double base_c,
                                  double c_ceil, double curv_lr_scale);
void wubu_omni_curv_schedule_step(WuBuOmniCurvSchedule *cs,
                                  const double grad_c[WUBU_MOD_COUNT],
                                  double base_lr);

/* OMNI-063: Exact cross-curvature Mobius transport T_{c1->c2}(x) + backward */
int wubu_omni_cross_curv_transport_fwd(double c1, double c2, uint32_t dim,
                                       const float *r_mat,
                                       const float *x_in,
                                       float *y_out);
int wubu_omni_cross_curv_transport_bwd(double c1, double c2, uint32_t dim,
                                       const float *r_mat,
                                       const float *x_in,
                                       const float *dy_out,
                                       float *dx_in,
                                       float *dr_mat,
                                       double *dc1_out,
                                       double *dc2_out);

/* OMNI-065: Separating angular alignment from radial generality ordering */
double wubu_omni_angular_radial_loss_grad(double c, uint32_t dim,
                                          const float *x_abstract,
                                          const float *x_specific,
                                          double radial_margin,
                                          double w_ang, double w_rad,
                                          float *grad_abstract,
                                          float *grad_specific,
                                          double *loss_ang_out,
                                          double *loss_rad_out);

/* OMNI-067: Cross-modal hyperbolic Einstein-midpoint fusion block */
int wubu_omni_einstein_fuse(double c, uint32_t dim,
                            size_t n_modalities,
                            const float *const *x_mods,
                            const double *conf_weights,
                            float *x_fused_out);

/* OMNI-068: Cross-modal hyperbolic SigLIP contrastive alignment head */
double wubu_omni_siglip_loss_grad(double c, size_t batch, uint32_t dim,
                                  const float *u_ball,
                                  const float *v_ball,
                                  double tau, double bias,
                                  float *grad_u,
                                  float *grad_v);

/* OMNI-071: Per-modality adaptive tangent-lift beta */
double wubu_omni_adaptive_tangent_lift(double beta_raw, double beta_min, double beta_max,
                                       double c, double max_norm_ratio,
                                       uint32_t dim,
                                       const float *v_in,
                                       float *x_ball_out,
                                       double *beta_eff_out);

/* OMNI-081: Stochastic modality dropout & missing-modality robustness */
int wubu_omni_modality_dropout(const WuBuOmniStream *stream,
                               const double drop_prob[WUBU_MOD_COUNT],
                               uint64_t seed,
                               uint8_t *keep_mask_out);

/* OMNI-092: On-the-fly streaming WAV/PCM -> WuBuZephyr RGB tile pipeline */
int wubu_omni_wav_parse_pcm16(const uint8_t *wav_bytes, size_t wav_len,
                              uint32_t *sample_rate_out,
                              uint16_t *channels_out,
                              float *pcm_mono_out, size_t pcm_cap,
                              size_t *n_samples_out);
int wubu_omni_pcm_to_zephyr_tiles(const WuBuZephyrCfg *zcfg,
                                  const float *pcm, size_t n_samples,
                                  uint8_t *tiles_rgb_out, size_t max_tiles,
                                  size_t *n_tiles_out);

/* OMNI-109: Modality-tagged self-describing .wubu checkpoint sections
 * Namespaces: mod.text.*, mod.vision_zephyr.*, mod.audio_rvq.*,
 *             mod.video.*, mod.action.* (hot-swap / graft any modality ball) */
#define WUBU_OMNI_CKPT_MAGIC "WUBUOMNI"

typedef struct {
    char     name[96];       /* e.g. "mod.vision_zephyr.stem_w"              */
    uint32_t modality;       /* WuBuModalityId                               */
    uint32_t ndim;
    uint32_t shape[4];
    size_t   numel;
    float   *data;           /* owned float payload                          */
} WuBuOmniCkptTensor;

typedef struct {
    WuBuOmniCkptTensor *tensors;
    size_t              count;
    size_t              cap;
    char                kv_meta[512]; /* self-describing key=value metadata  */
} WuBuOmniCkptBundle;

void wubu_omni_ckpt_bundle_init(WuBuOmniCkptBundle *b, const char *kv_meta);
void wubu_omni_ckpt_bundle_free(WuBuOmniCkptBundle *b);
int  wubu_omni_ckpt_bundle_add(WuBuOmniCkptBundle *b, WuBuModalityId mod,
                               const char *local_name,
                               const uint32_t *shape, uint32_t ndim,
                               const float *data);
int  wubu_omni_ckpt_save(const WuBuOmniCkptBundle *b, const char *path);
int  wubu_omni_ckpt_load(WuBuOmniCkptBundle *b, const char *path,
                         int filter_modality /* < 0 for all modalities */);
int  wubu_omni_ckpt_graft(WuBuOmniCkptBundle *dst, const WuBuOmniCkptBundle *src,
                          WuBuModalityId mod);
const char *wubu_omni_modality_namespace(WuBuModalityId mod);

#endif /* WUBU_OMNI_H */



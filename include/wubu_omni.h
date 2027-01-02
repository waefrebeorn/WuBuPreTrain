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

#include "wubu_bands.h"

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
 *    - Radix-2 FFT + Hann 50%-overlap COLA STFT/ISTFT
 *    - Packed complex-STFT stream in the RGB active area: per-frame linear
 *      magnitude + uniform phase with adaptive bit depth, zero-loss bin layout
 *      (no mel warping) and a stream checksum
 *    - 16px self-describing 'Z','S' header strip + right exact peak bar
 *    - Short-window streaming micro-tiles (160-500 ms)
 *    - Circular unit-circle phase loss + analytical gradient
 *    - Header-strip & peak-bar protection mask + deterministic re-stamp
 * ═══════════════════════════════════════════════════════════════════════════ */

#define WUBU_ZEPHYR_N_BASINS   9u
#define WUBU_ZEPHYR_HEADER_H  16u
#define WUBU_ZEPHYR_DB_SPAN  140.0f

/* Header strip flag bits (vals[9] upper nibble of the 'Z','S' header). */
#define WUBU_ZEPHYR_FLAG_KODAK_LAYOUT 0x10u
#define WUBU_ZEPHYR_FLAG_AUDIO_BANDS  0x20u

typedef struct {
    uint32_t sample_rate;     /* e.g. 48000 or 16000                        */
    float    duration_secs;   /* e.g. 4.0f (full tile) or 0.25f (microtile) */
    uint32_t res;             /* square tile edge (multiple of 16)          */
    uint32_t n_fft;           /* power-of-two FFT size (>= 256)             */
    uint32_t header_h;        /* top header strip height (default 16)       */
    uint32_t peak_bar_w;      /* right peak-amplitude sidebar width         */
    uint32_t chroma_h;        /* bottom chroma strip height (0 = pure spec) */
    uint32_t gl_iters;        /* optional Griffin-Lim polish iterations         */
    float    db_span;         /* magnitude dynamic range in dB (140.0f)     */
    double   min_roundtrip_snr_db; /* end-to-end decode SNR gate (>= 0 dB)  */
    bool     kodak_layout;    /* phase-exact Kodak tile layout (default ON)  */
    bool     audio_bands;     /* 5-band perceptual split (default ON)        */
    double   band_hi_hz[WUBU_BAND_COUNT]; /* band upper edges, Hz; <=0 = Nyquist */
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

/* G6: read the header flag bits of an encoded tile. Return 1 when the flag is
 * set, 0 when clear, -1 when the header is missing/invalid. */
int  wubu_zephyr_tile_audio_bands(const uint8_t *rgb, const WuBuZephyrCfg *cfg);
int  wubu_zephyr_tile_kodak_layout(const uint8_t *rgb, const WuBuZephyrCfg *cfg);

/* Decode RGB8 tile [res * res * 3] back to mono PCM float32 samples.
 * Writes min(n_out, expected_samples) samples and sets *out_written if non-NULL. */
int  wubu_zephyr_decode_rgb(const WuBuZephyrCfg *cfg,
                            const uint8_t *rgb,
                            float *samples_out, size_t n_out,
                            size_t *out_written);

/* Compute waveform SNR in dB between reference and reconstructed audio. */
double wubu_zephyr_snr_db(const float *ref, const float *rec, size_t n);

/* Pearson correlation between reference and reconstructed audio in [-1, 1]. */
double wubu_zephyr_corr(const float *ref, const float *rec, size_t n);

/* G6: 5-band perceptual split energies from a waveform (linear and
 * normalized to unit max) using the same STFT geometry as the codec. */
int wubu_zephyr_band_energies(const WuBuZephyrCfg *cfg,
                              const float *samples, size_t n_samples,
                              float energy_out[5], float norm_out[5]);

/* GAP-0756: One STFT codec contract shared by encode/decode and phase loss.
 * It records the exact frame-time alignment, validates Hann COLA/NOLA windows
 * (sum_m w(n-mH)=1, sum_m w(n-mH)^2>0), and carries the end-to-end roundtrip
 * SNR gate.  A lossless float STFT/ISTFT reconstructs at >138 dB (stft-rs);
 * this quantized RGB container is gated honestly by min_roundtrip_snr_db. */
typedef struct {
    uint32_t n_fft;
    uint32_t hop;
    uint32_t frames;
    uint32_t bins;
    uint32_t res;
    uint32_t header_h;
    uint32_t chroma_h;
    uint32_t peak_bar_w;
    uint32_t active_w;
    uint32_t active_h;
    uint32_t active_pixels;
    int32_t  first_frame_start; /* sample index of frame 0 start (= -hop)    */
    double   cola_sum;          /* max |sum_m w(n - m*hop) - 1|              */
    double   nola_min;          /* min_n sum_m w(n - m*hop)^2                */
    double   min_roundtrip_snr_db;
    bool     cola_ok;
    bool     nola_ok;
    bool     valid;
} WuBuZephyrCodecContract;

int  wubu_zephyr_codec_contract_init(const WuBuZephyrCfg *cfg,
                                     WuBuZephyrCodecContract *out);
int  wubu_zephyr_codec_roundtrip_gate(const WuBuZephyrCodecContract *contract,
                                      const float *ref, const float *rec,
                                      size_t n, double *snr_out);

/* Caller-provided 64-byte aligned bounded scratch for encode/decode.  Both
 * directions share one layout; zero heap traffic per call when supplied. */
size_t wubu_zephyr_codec_scratch_bytes(const WuBuZephyrCfg *cfg);
int  wubu_zephyr_encode_rgb_scratch(const WuBuZephyrCfg *cfg,
                                    const float *samples, size_t n_samples,
                                    uint8_t *rgb_out,
                                    void *scratch, size_t scratch_bytes);
int  wubu_zephyr_decode_rgb_scratch(const WuBuZephyrCfg *cfg,
                                    const uint8_t *rgb,
                                    float *samples_out, size_t n_out,
                                    size_t *out_written,
                                    void *scratch, size_t scratch_bytes);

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

/* Packed 64-byte aligned tile scratch variant (bounded, zero per-call alloc).
 * tile_grad validates the RGB tile geometry/time alignment against the codec
 * contract before invoking the same packed loss/gradient kernel. */
size_t wubu_zephyr_phase_loss_scratch_bytes(void);
double wubu_zephyr_phase_loss_grad_scratch(const WuBuZephyrPhaseLossCfg *cfg,
                                           const float *pred_rgb,
                                           const float *tgt_rgb,
                                           const uint8_t *pixel_mask,
                                           size_t n_pixels,
                                           float *d_pred_rgb,
                                           void *scratch,
                                           size_t scratch_bytes);
double wubu_zephyr_phase_loss_tile_grad(const WuBuZephyrCodecContract *contract,
                                        const WuBuZephyrPhaseLossCfg *cfg,
                                        const float *pred_rgb,
                                        const float *tgt_rgb,
                                        const uint8_t *pixel_mask,
                                        float *d_pred_rgb,
                                        void *scratch,
                                        size_t scratch_bytes);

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
 * 9b. WUBU-0901..0905: Config-Guarded Tokens-as-RGB UTF-8 Byte Encoder
 *     Research basis: Pixel is All You Need (arXiv:2611.22820). Prior work
 *     credit: @summerAI_O / Summer110622 Pixel (tokens-as-RGB reference,
 *     backup fork https://github.com/waefrebeorn/pixel-ref, README line 489).
 *     Adds config-selected limits, fail-closed error codes, golden-fixture
 *     parity, NDJSON telemetry, .wubu metadata, and fault injection.
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef enum {
    WUBU_OMNI_RGB_FMT_RGB8 = 0
} WuBuOmniRgbFormat;

typedef enum {
    WUBU_OMNI_RGB_OK = 0,
    WUBU_OMNI_RGB_ERR_INVALID_ARG = 1,
    WUBU_OMNI_RGB_ERR_MISSING_TENSOR = 2,
    WUBU_OMNI_RGB_ERR_INVALID_MODALITY = 3,
    WUBU_OMNI_RGB_ERR_UNSUPPORTED_FORMAT = 4,
    WUBU_OMNI_RGB_ERR_TOO_LARGE = 5,
    WUBU_OMNI_RGB_ERR_TRUNCATED = 6,
    WUBU_OMNI_RGB_ERR_NONFINITE = 7,
    WUBU_OMNI_RGB_ERR_INVALID_UTF8 = 8,
    WUBU_OMNI_RGB_ERR_MISSING_CHANNEL = 9,
    WUBU_OMNI_RGB_ERR_CONFIG_MISMATCH = 10,
    WUBU_OMNI_RGB_ERR_CORRUPT_META = 11
} WuBuOmniRgbErr;

typedef struct {
    uint32_t format;                 /* WuBuOmniRgbFormat, only RGB8      */
    uint32_t max_input_bytes;        /* hard limit on UTF-8 byte count   */
    uint32_t max_pixels;             /* hard limit on RGB pixels         */
    uint32_t budget_tokens;          /* max RGB tokens emitted           */
    uint32_t channels;               /* must be 3 (RGB)                  */
    uint32_t allowed_modality_mask;  /* bit mask of WuBuModalityId       */
    uint8_t  allow_partial;          /* pad final triplet with -100      */
    uint8_t  strict_utf8;            /* validate UTF-8 sequences         */
    uint8_t  fail_on_nonfinite;      /* decode rejects NaN/Inf samples   */
    uint8_t  reserved;
} WuBuOmniTokensRgbCfg;

void     wubu_omni_tokens_rgb_default_cfg(WuBuOmniTokensRgbCfg *cfg);
uint64_t wubu_omni_tokens_rgb_config_digest(const WuBuOmniTokensRgbCfg *cfg);
const char *wubu_omni_tokens_rgb_err_name(WuBuOmniRgbErr err);

int wubu_omni_tokens_rgb_encode(const WuBuOmniTokensRgbCfg *cfg,
                                WuBuModalityId modality,
                                const uint8_t *bytes, size_t byte_length,
                                WuBuOmniPixelText *out,
                                WuBuOmniRgbErr *err_out);
int wubu_omni_tokens_rgb_decode(const WuBuOmniTokensRgbCfg *cfg,
                                WuBuModalityId modality,
                                const float *rgb, size_t n_pixels,
                                size_t byte_length,
                                uint8_t *bytes_out, size_t out_cap,
                                WuBuOmniRgbErr *err_out);
int wubu_omni_tokens_rgb_stream_encode(const WuBuOmniTokensRgbCfg *cfg,
                                       WuBuModalityId modality,
                                       const uint8_t *bytes, size_t byte_length,
                                       uint32_t span_id, uint32_t item_id,
                                       WuBuOmniStream *stream,
                                       WuBuOmniRgbErr *err_out);

/* --- WUBU-0903: NDJSON telemetry --- */
#define WUBU_OMNI_TOKENS_RGB_LAT_CAP 256u

typedef struct {
    uint64_t input_bytes;
    uint64_t token_count;
    uint64_t modality_counts[WUBU_MOD_COUNT];
    uint64_t failures;
    uint64_t samples;
    double   queue_delay_ms;
    double   boundary_norm;
    double   latencies_ms[WUBU_OMNI_TOKENS_RGB_LAT_CAP];
    uint32_t latency_count;
    uint32_t latency_pos;
} WuBuOmniTokensRgbTelemetry;

void   wubu_omni_tokens_rgb_telemetry_init(WuBuOmniTokensRgbTelemetry *t);
void   wubu_omni_tokens_rgb_telemetry_observe(WuBuOmniTokensRgbTelemetry *t,
                                              WuBuModalityId modality,
                                              size_t input_bytes,
                                              size_t token_count,
                                              double latency_ms,
                                              double queue_delay_ms,
                                              double boundary_norm,
                                              WuBuOmniRgbErr status);
double wubu_omni_tokens_rgb_telemetry_percentile(const WuBuOmniTokensRgbTelemetry *t,
                                                 double p);
uint64_t wubu_omni_tokens_rgb_replay_hash(const float *rgb, size_t n_pixels,
                                          size_t byte_length);
int    wubu_omni_tokens_rgb_telemetry_emit_ndjson(const WuBuOmniTokensRgbTelemetry *t,
                                                  uint64_t seed,
                                                  const WuBuOmniTokensRgbCfg *cfg,
                                                  uint64_t replay_hash,
                                                  bool replay_hash_match,
                                                  char *line_out, size_t line_cap);

/* --- WUBU-0904: config and .wubu metadata --- */
#define WUBU_OMNI_RGB_META_MAGIC   0x57424752u /* 'R','G','B','W' */
#define WUBU_OMNI_RGB_META_VERSION 1u
#define WUBU_OMNI_RGB_META_BYTES   64u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t format;
    uint32_t modality;
    uint32_t channels;
    uint32_t max_input_bytes;
    uint32_t max_pixels;
    uint32_t budget_tokens;
    uint32_t flags;
    uint64_t config_digest;
    uint64_t seed;
    uint32_t crc32;
    uint32_t allowed_modality_mask;
} WuBuOmniTokensRgbMeta;

void     wubu_omni_tokens_rgb_meta_default(WuBuOmniTokensRgbMeta *meta,
                                           const WuBuOmniTokensRgbCfg *cfg,
                                           WuBuModalityId modality,
                                           uint64_t seed);
uint32_t wubu_omni_tokens_rgb_crc32(const uint8_t *buf, size_t len);
int      wubu_omni_tokens_rgb_meta_serialize(const WuBuOmniTokensRgbMeta *meta,
                                             uint8_t *out, size_t out_cap,
                                             size_t *written);
int      wubu_omni_tokens_rgb_meta_deserialize(const uint8_t *buf, size_t len,
                                               WuBuOmniTokensRgbMeta *meta,
                                               WuBuOmniRgbErr *err_out);
int      wubu_omni_tokens_rgb_meta_partial_load(const uint8_t *buf, size_t len,
                                                WuBuOmniTokensRgbCfg *cfg,
                                                uint64_t *seed_out,
                                                bool *loaded_out,
                                                WuBuOmniRgbErr *err_out);
int      wubu_omni_tokens_rgb_meta_warm_start(const uint8_t *buf, size_t len,
                                              WuBuOmniTokensRgbCfg *cfg,
                                              uint64_t *seed_out,
                                              WuBuOmniRgbErr *err_out);
int      wubu_omni_tokens_rgb_meta_verify(const WuBuOmniTokensRgbMeta *meta,
                                          const WuBuOmniTokensRgbCfg *cfg,
                                          WuBuOmniRgbErr *err_out);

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

/* Bounded ring-buffer diagnostics for the movie frame cache. */
int  wubu_omni_movie_cache_stats(const WuBuOmniMovieState *st,
                                 uint32_t *frames_cached_out,
                                 uint32_t *ring_capacity_out,
                                 size_t *cached_bytes_out,
                                 size_t *raw_frame_bytes_out);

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

/* OMNI-136: Unified Omni RGB-patch bridge.
 * WuBuZephyr audio tiles and Pixel RGB images are patchified through the real
 * 16px-aligned NaViT/AnyRes patchifier and quantized into a discrete Omni
 * token stream that can be fed straight into the live WuBuModel ball tokens
 * (RGB-as-tokens credit: @summerAI_O / Summer110622 Pixel). */
typedef struct {
    uint32_t patch_size;      /* spatial patch edge (default 16)            */
    uint32_t align_multiple;  /* dynamic-resolution alignment (default 16)  */
    uint32_t max_patches;     /* hard cap on emitted patches (default 4096) */
    uint32_t unshuffle_r;     /* pixel-unshuffle stride (default 2)         */
    uint32_t quant_levels;    /* per-channel quant levels; clamped to vocab */
    uint32_t max_tokens;      /* hard cap on emitted discrete tokens        */
    double   min_snr_db;      /* WuBuZephyr round-trip SNR gate (dB)        */
    /* G6 hyperbolic residual VQ latent codec (staged geodesic k-means +
     * CABAC). hpq_stages == 0 keeps the legacy mean-RGB quant_levels path. */
    uint32_t hpq_stages;      /* residual VQ stages L (default 2)           */
    uint32_t hpq_codewords;   /* codewords per stage K (default 8)          */
    uint32_t hpq_iters;       /* codebook k-means refinement iterations     */
    float    hpq_curvature;   /* Poincare curvature of the latent ball      */
    float    hpq_cap_frac;    /* ball cap fraction of 1/sqrt(curvature)     */
    bool     audio_bands;     /* emit 5-band energy aux audio tokens (ON)   */
    bool     kodak_layout;    /* use the phase-exact Kodak tile layout (ON) */
} WuBuOmniBridgeCfg;

typedef struct {
    uint32_t n_patches;       /* number of RGB patches emitted              */
    uint32_t n_tokens;        /* number of quantized Omni tokens emitted    */
    uint32_t rows;            /* patch grid rows                            */
    uint32_t cols;            /* patch grid cols                            */
    uint32_t patch_size;      /* resolved patch edge                        */
    uint32_t quant_levels;    /* resolved per-channel quant levels          */
    double   quant_psnr_db;   /* patch-mean colour quantization PSNR        */
    double   zephyr_snr_db;   /* waveform round-trip SNR (audio only)       */
    double   zephyr_corr;     /* waveform round-trip correlation            */
    double   audio_band_energy[5];      /* linear 5-band RMS energies       */
    double   audio_band_energy_norm[5]; /* unit-max normalized band energy  */
    uint32_t n_band_tokens;   /* auxiliary band tokens appended (0 or 5)    */
    bool     snr_ok;          /* true when zephyr SNR cleared the gate      */
    /* G6 HPQ latent codec diagnostics (0 when the path is disabled) */
    uint32_t hpq_stages;      /* stages used                                */
    uint32_t hpq_codewords;   /* codewords per stage used                   */
    double   hpq_distortion;  /* mean squared latent reconstruction error   */
    double   hpq_geodesic;    /* mean geodesic reconstruction distance      */
    double   hpq_bits_per_vector; /* measured CABAC stream bits per vector  */
    double   hpq_stream_bytes;    /* serialized stream bytes (incl. header) */
    uint32_t hpq_eval_vectors;    /* vectors in the distortion/PSNR split   */
    bool     hpq_heldout;         /* true when distortion is held-out       */
} WuBuOmniBridgeReport;

void wubu_omni_bridge_default_cfg(WuBuOmniBridgeCfg *cfg, uint32_t vocab_size);

/* Parse a binary P6 or ASCII P3 PPM image into a newly allocated RGB8 buffer.
 * Caller owns *out_rgb (free()). Returns 0 on success. */
int wubu_omni_ppm_parse(const uint8_t *data, size_t len,
                        uint32_t *out_h, uint32_t *out_w, uint8_t **out_rgb);

/* Quantize an RGB8 image through real patchification into Omni tokens. */
int wubu_omni_rgb_to_tokens(const WuBuOmniBridgeCfg *cfg,
                            const uint8_t *rgb, uint32_t H, uint32_t W,
                            WuBuModalityId mod, uint32_t span_id,
                            uint32_t item_id, uint32_t vocab_size,
                            uint32_t *tokens_out, size_t token_cap,
                            WuBuOmniBridgeReport *report);

/* Quantize a pre-rendered RGB tile (e.g. a WuBuZephyr tile) into tokens. */
int wubu_omni_tile_to_tokens(const WuBuOmniBridgeCfg *cfg,
                             const uint8_t *tile_rgb, uint32_t H, uint32_t W,
                             WuBuModalityId mod, uint32_t span_id,
                             uint32_t item_id, uint32_t vocab_size,
                             uint32_t *tokens_out, size_t token_cap,
                             WuBuOmniBridgeReport *report);

/* Parse a PCM16 WAV, run the WuBuZephyr Hann 50%-COLA STFT-to-RGB codec,
 * verify round-trip SNR, patchify the tile and emit quantized Omni tokens. */
int wubu_omni_wav_to_tokens(const WuBuOmniBridgeCfg *cfg,
                            const WuBuZephyrCfg *zcfg,
                            const uint8_t *wav_bytes, size_t wav_len,
                            uint32_t vocab_size,
                            uint32_t *tokens_out, size_t token_cap,
                            WuBuOmniBridgeReport *report);

/* G6 HPQ latent codec: encode an RGB tile's per-patch latents through the
 * staged geodesic residual-VQ codebook into a CABAC stream (and the discrete
 * Omni tokens). Decode reconstructs an RGB tile from that stream. */
int wubu_omni_tile_hpq_encode(const WuBuOmniBridgeCfg *cfg,
                              const uint8_t *tile_rgb, uint32_t H, uint32_t W,
                              uint32_t vocab_size,
                              uint32_t *tokens_out, size_t token_cap,
                              uint8_t *stream_out, size_t stream_cap,
                              size_t *stream_bytes_out,
                              WuBuOmniBridgeReport *report);
int wubu_omni_tile_hpq_decode(const uint8_t *stream, size_t stream_bytes,
                              uint32_t H, uint32_t W, uint32_t patch_size,
                              uint32_t align_multiple,
                              uint8_t *rgb_out);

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

/* ═══════════════════════════════════════════════════════════════════════════
 * 14. Wave 6A Omni Expansion
 *     Vision (020/021/024), Audio/WuBuZephyr (038/039/040/044),
 *     Video/Temporal (047/050/053/058/060), Action (126/128),
 *     Cross-modal manifold routing (069/073), Training (080),
 *     Checkpointing (110/111/112/114), Multimodal evals (121/122/125/129)
 * ═══════════════════════════════════════════════════════════════════════════ */
#ifdef __cplusplus
extern "C" {
#endif

/* --- OMNI-020: Continuous Rectified-Flow / Flow-Matching generation head --- */
typedef struct {
    uint32_t d_model;
    uint32_t patch_dim;
    uint32_t n_freq;       /* sinusoidal time-embedding frequencies */
    double   loss_weight;
    uint64_t seed;
} WuBuOmniFlowCfg;

typedef struct {
    WuBuOmniFlowCfg cfg;
    float *w_v;            /* [patch_dim, patch_dim + d_model + 2*n_freq] */
    float *b_v;            /* [patch_dim]                                 */
} WuBuOmniFlowHead;

void wubu_omni_flow_default_cfg(WuBuOmniFlowCfg *cfg, uint32_t patch_dim, uint32_t d_model);
int  wubu_omni_flow_head_init(WuBuOmniFlowHead *head, const WuBuOmniFlowCfg *cfg);
void wubu_omni_flow_head_free(WuBuOmniFlowHead *head);
int  wubu_omni_flow_velocity(const WuBuOmniFlowHead *head, const float *x_t,
                             double t, const float *h, float *v_out);
double wubu_omni_flow_loss_grad(const WuBuOmniFlowHead *head,
                                const float *x0, const float *x1,
                                double t, const float *h,
                                float *d_x0, float *d_x1, float *d_h);
int  wubu_omni_flow_sample(const WuBuOmniFlowHead *head, const float *x_init,
                           const float *h, uint32_t n_steps, float *x_out);

/* --- OMNI-021: Pure-C11 2D patch decoder + stored-deflate PNG emitter --- */
int wubu_omni_patch_decode_rgb(const float *patches, size_t n_patches,
                               uint32_t patch_size, uint32_t rows, uint32_t cols,
                               float *rgb_out);
int wubu_omni_png_encode_rgb(const uint8_t *rgb, uint32_t H, uint32_t W,
                             uint8_t *out, size_t out_cap, size_t *out_len);

/* --- OMNI-024: High-resolution OCR / document / chart sub-crop routing --- */
typedef struct {
    uint32_t grid_div;
    double   energy_thresh;
    uint32_t top_k;
    uint32_t min_side_px;
    double   overlap_frac;
} WuBuOmniSubCropCfg;

typedef struct {
    uint32_t y0, x0, h, w;
    double   energy;
    uint32_t rank;
} WuBuOmniSubCrop;

void wubu_omni_subcrop_default_cfg(WuBuOmniSubCropCfg *cfg);
int  wubu_omni_subcrop_route(const WuBuOmniSubCropCfg *cfg,
                             const uint8_t *rgb, uint32_t H, uint32_t W,
                             uint32_t span_id, uint32_t item_id,
                             WuBuOmniSubCrop *out_crops, size_t out_cap,
                             WuBuOmniStream *stream_out);

/* --- OMNI-038: Thinker-Talker dual-stream architecture --- */
typedef struct {
    uint32_t d_model;
    uint32_t talker_dim;
    double   cross_scale;
    uint64_t seed;
} WuBuThinkerTalkerCfg;

typedef struct {
    WuBuThinkerTalkerCfg cfg;
    float *w_think;        /* [d_model, d_model]                */
    float *b_think;        /* [d_model]                         */
    float *w_talk;         /* [talker_dim, d_model]             */
    float *b_talk;         /* [talker_dim]                      */
    float *w_cross;        /* [talker_dim, d_model]             */
} WuBuThinkerTalker;

void wubu_thinker_talker_default_cfg(WuBuThinkerTalkerCfg *cfg, uint32_t d_model, uint32_t talker_dim);
int  wubu_thinker_talker_init(WuBuThinkerTalker *tt, const WuBuThinkerTalkerCfg *cfg);
void wubu_thinker_talker_free(WuBuThinkerTalker *tt);
int  wubu_thinker_talker_forward(const WuBuThinkerTalker *tt,
                                 const float *think_in, const float *talk_curr,
                                 float *think_out, float *talk_out);
double wubu_thinker_talker_loss_grad(const WuBuThinkerTalker *tt,
                                     const float *think_in, const float *talk_curr,
                                     const float *think_target, const float *talk_target,
                                     double lambda_think,
                                     float *d_think_in, float *d_talk_curr,
                                     float *d_w_think, float *d_w_talk, float *d_w_cross);

/* --- OMNI-039: Multi-stage Residual Vector Quantization (RVQ) fallback --- */
typedef struct {
    uint32_t n_stages;
    uint32_t codebook_size;
    uint32_t dim;
    double   commitment;
    uint64_t seed;
} WuBuOmniRVQCfg;

typedef struct {
    WuBuOmniRVQCfg cfg;
    float *codebooks;      /* [n_stages * codebook_size * dim] */
} WuBuOmniRVQ;

void wubu_omni_rvq_default_cfg(WuBuOmniRVQCfg *cfg, uint32_t n_stages, uint32_t codebook_size, uint32_t dim);
int  wubu_omni_rvq_init(WuBuOmniRVQ *rvq, const WuBuOmniRVQCfg *cfg);
void wubu_omni_rvq_free(WuBuOmniRVQ *rvq);
int  wubu_omni_rvq_encode(const WuBuOmniRVQ *rvq, const float *x, uint32_t *codes_out);
int  wubu_omni_rvq_decode(const WuBuOmniRVQ *rvq, const uint32_t *codes, float *x_out);
double wubu_omni_rvq_loss_grad(const WuBuOmniRVQ *rvq, const float *x,
                               uint32_t *codes_out, float *d_codebooks, float *d_x);

/* --- OMNI-040: Full-duplex listen+speak with barge-in --- */
typedef enum {
    WUBU_DUPLEX_IDLE      = 0,
    WUBU_DUPLEX_LISTENING = 1,
    WUBU_DUPLEX_SPEAKING  = 2,
    WUBU_DUPLEX_BARGE_IN  = 3
} WuBuDuplexStateId;

typedef struct {
    uint32_t sample_rate;
    uint32_t frame_ms;
    double   barge_in_rms;
    uint32_t hangover_frames;
    uint32_t barge_in_cooldown;
    uint64_t seed;
} WuBuDuplexCfg;

typedef struct {
    WuBuDuplexCfg    cfg;
    WuBuDuplexStateId state;
    uint32_t silence_run;
    uint32_t utterance_frames;
    uint32_t simultaneous_frames;
    uint32_t barge_in_count;
    uint32_t turn_count;
    uint32_t frames_processed;
    uint32_t cooldown_left;
} WuBuDuplexState;

void wubu_duplex_default_cfg(WuBuDuplexCfg *cfg, uint32_t sample_rate);
int  wubu_duplex_init(WuBuDuplexState *st, const WuBuDuplexCfg *cfg);
int  wubu_duplex_step(WuBuDuplexState *st, double listen_rms, bool speak_pending,
                      bool *speak_emitted_out, uint32_t *tokens_out, size_t token_cap);

/* --- OMNI-044: Joint ASR + TTS + Music-Caption interleaved alignment --- */
typedef enum {
    WUBU_OMNI_TASK_ASR           = 0,
    WUBU_OMNI_TASK_TTS           = 1,
    WUBU_OMNI_TASK_MUSIC_CAPTION = 2,
    WUBU_OMNI_TASK_COUNT         = 3
} WuBuOmniAudioTask;

typedef struct {
    WuBuOmniAudioTask task;
    uint32_t tile_start;
    uint32_t tile_count;
    uint32_t text_start;
    uint32_t text_count;
    double   t0_s;
    double   t1_s;
    double   alignment_score;
} WuBuOmniAlignSeg;

typedef struct {
    double   tiles_per_second;
    uint32_t min_text_tokens;
    double   min_align_score;
} WuBuOmniAlignCfg;

void wubu_omni_align_default_cfg(WuBuOmniAlignCfg *cfg);
int  wubu_omni_joint_align(const WuBuOmniAlignCfg *cfg,
                           const WuBuOmniStream *stream,
                           const WuBuOmniAudioTask *task_order, size_t n_tasks,
                           WuBuOmniAlignSeg *out_segs, size_t out_cap);

/* --- OMNI-047: 3D causal spatiotemporal tubelet patching (T x H x W) --- */
typedef struct {
    uint32_t kt, kh, kw;
    uint32_t st, sh, sw;
    uint32_t channels;
    bool     causal_time;
} WuBuOmniTubeletCfg;

typedef struct {
    int32_t  t, y, x;
    uint32_t index;
} WuBuOmniTubeletCoord;

void wubu_omni_tubelet_default_cfg(WuBuOmniTubeletCfg *cfg, uint32_t kt, uint32_t kh, uint32_t kw);
int  wubu_omni_tubelet_count(const WuBuOmniTubeletCfg *cfg, uint32_t T, uint32_t H, uint32_t W);
int  wubu_omni_tubelet_patchify(const WuBuOmniTubeletCfg *cfg,
                                const float *video, uint32_t T, uint32_t H, uint32_t W,
                                float *patches_out, WuBuOmniTubeletCoord *coords_out);
int  wubu_omni_tubelet_backward(const WuBuOmniTubeletCfg *cfg,
                                const float *d_patches, uint32_t T, uint32_t H, uint32_t W,
                                float *d_video);

/* --- OMNI-050: Causal next-frame latent world-model prediction head --- */
typedef struct {
    uint32_t d_model;
    uint32_t latent_dim;
    double   residual_scale;
    uint64_t seed;
} WuBuOmniWorldModelCfg;

typedef struct {
    WuBuOmniWorldModelCfg cfg;
    float *w_pred;         /* [latent_dim, d_model] */
    float *b_pred;         /* [latent_dim]          */
} WuBuOmniWorldModelHead;

void wubu_omni_world_model_default_cfg(WuBuOmniWorldModelCfg *cfg, uint32_t d_model, uint32_t latent_dim);
int  wubu_omni_world_model_init(WuBuOmniWorldModelHead *wm, const WuBuOmniWorldModelCfg *cfg);
void wubu_omni_world_model_free(WuBuOmniWorldModelHead *wm);
double wubu_omni_world_model_loss_grad(const WuBuOmniWorldModelHead *wm, uint32_t T,
                                       const float *h, const float *z_next,
                                       float *d_h, float *d_w, float *d_b);
int  wubu_omni_world_model_rollout(const WuBuOmniWorldModelHead *wm,
                                   const float *h, uint32_t T, float *z_out);

/* --- OMNI-053: Fast/Slow dual-pathway spatial-temporal token budgeter --- */
typedef struct {
    uint32_t min_tokens_per_frame;
    uint32_t max_tokens_per_frame;
    double   motion_gain;
    double   slow_ratio;
} WuBuOmniBudgetCfg;

typedef struct {
    uint32_t fast_tokens;
    uint32_t slow_tokens;
    double   motion;
} WuBuOmniFrameBudget;

void wubu_omni_budget_default_cfg(WuBuOmniBudgetCfg *cfg);
int  wubu_omni_video_token_budget(const WuBuOmniBudgetCfg *cfg,
                                  const uint8_t *frames, uint32_t T, uint32_t H, uint32_t W,
                                  uint32_t total_budget,
                                  WuBuOmniFrameBudget *out_per_frame);

/* --- OMNI-058: Causal-temporal + bidirectional-spatial hybrid video mask --- */
typedef struct {
    uint32_t window_t;
    uint32_t window_h;
    uint32_t window_w;
    bool     same_frame_bidirectional;
} WuBuOmniVideoMaskCfg;

void wubu_omni_video_mask_default_cfg(WuBuOmniVideoMaskCfg *cfg);
int  wubu_omni_video_hybrid_mask(const WuBuOmniVideoMaskCfg *cfg,
                                 uint32_t T, uint32_t H, uint32_t W,
                                 uint8_t *mask_out);

/* --- OMNI-060: Episodic keyframe retrieval memory --- */
typedef struct {
    uint32_t capacity;
    uint32_t dim;
    double   curvature;
    float   *keys;         /* [capacity, dim] */
    double  *times;
    uint32_t *frame_ids;
    uint8_t  *valid;
    uint32_t head;
    uint32_t count;
} WuBuOmniEpisodicMemory;

int  wubu_omni_episodic_init(WuBuOmniEpisodicMemory *mem, uint32_t capacity,
                             uint32_t dim, double curvature);
void wubu_omni_episodic_free(WuBuOmniEpisodicMemory *mem);
int  wubu_omni_episodic_insert(WuBuOmniEpisodicMemory *mem, const float *key_ball,
                               double time_s, uint32_t frame_id);
int  wubu_omni_episodic_retrieve(const WuBuOmniEpisodicMemory *mem, const float *query_ball,
                                 uint32_t k, double recency_lambda,
                                 uint32_t *out_slots, float *out_scores, double *out_times);

/* --- OMNI-069: Modality-invariant hyperbolic prototype anchor routing --- */
typedef struct {
    uint32_t n_prototypes;
    uint32_t dim;
    double   curvature;
    double   temperature;
    double   eps;
    uint64_t seed;
} WuBuProtoRouterCfg;

typedef struct {
    WuBuProtoRouterCfg cfg;
    float *prototypes;     /* [n_prototypes, dim] on Poincare ball */
} WuBuProtoRouter;

void wubu_proto_router_default_cfg(WuBuProtoRouterCfg *cfg, uint32_t n_prototypes, uint32_t dim);
int  wubu_proto_router_init(WuBuProtoRouter *r, const WuBuProtoRouterCfg *cfg);
void wubu_proto_router_free(WuBuProtoRouter *r);
double wubu_proto_router_forward(const WuBuProtoRouter *r, const float *x_ball,
                                 float *weights_out, float *out_tangent,
                                 double *entropy_out);
double wubu_proto_router_loss_grad(const WuBuProtoRouter *r, const float *x_ball,
                                   uint32_t target_proto, float *d_x,
                                   float *d_prototypes, float *weights_out);

/* --- OMNI-073: Cross-modal Atomic Ball Attention with modality-pair bias --- */
typedef struct {
    uint32_t n_tokens;
    uint32_t dim;
    uint32_t n_modalities;
    double   curvature;
    double   scale;
    double   eps;
} WuBuCrossModalAttnCfg;

double wubu_omni_cross_modal_attn_fwd(const WuBuCrossModalAttnCfg *cfg,
                                      const float *x_ball,
                                      const uint32_t *modality,
                                      const float *bias,
                                      float *out,
                                      float *attn_weights_out);
double wubu_omni_cross_modal_attn_bwd(const WuBuCrossModalAttnCfg *cfg,
                                      const float *x_ball,
                                      const uint32_t *modality,
                                      const float *bias,
                                      const float *d_out,
                                      float *d_x_ball,
                                      float *d_bias);

/* --- OMNI-080: Transfusion joint AR CE + Flow-Matching loss balancer --- */
typedef struct {
    double lambda_ar;
    double lambda_flow;
    double balance_ema;
    double min_scale;
    double max_scale;
} WuBuTransfusionCfg;

typedef struct {
    WuBuTransfusionCfg cfg;
    double ce_ema;
    double flow_ema;
    double w_ar;
    double w_flow;
} WuBuTransfusionBalancer;

void wubu_transfusion_default_cfg(WuBuTransfusionCfg *cfg);
void wubu_transfusion_init(WuBuTransfusionBalancer *b, const WuBuTransfusionCfg *cfg);
double wubu_omni_transfusion_loss_balance(WuBuTransfusionBalancer *b,
                                          const WuBuOmniFlowHead *flow_head,
                                          uint32_t n_tok, uint32_t vocab,
                                          const float *logits, const uint32_t *targets,
                                          const float *f_x0, const float *f_x1,
                                          double f_t, const float *f_h,
                                          float *grad_logits,
                                          float *grad_f_x0, float *grad_f_x1, float *grad_f_h,
                                          double *ce_out, double *flow_out);

/* --- OMNI-111: Mixed-precision f16 / int8 register packing --- */
typedef struct {
    size_t   rows, cols;
    uint16_t *f16;
    float    *row_scales;
} WuBuOmniPackF16;

typedef struct {
    size_t  rows, cols;
    int8_t *q;
    float  *row_scales;
} WuBuOmniPackInt8;

int  wubu_omni_pack_f16(WuBuOmniPackF16 *p, const float *w, size_t rows, size_t cols);
void wubu_omni_pack_f16_free(WuBuOmniPackF16 *p);
void wubu_omni_pack_f16_matvec(const WuBuOmniPackF16 *p, const float *x, float *y);
int  wubu_omni_pack_int8(WuBuOmniPackInt8 *p, const float *w, size_t rows, size_t cols);
void wubu_omni_pack_int8_free(WuBuOmniPackInt8 *p);
void wubu_omni_pack_int8_matvec(const WuBuOmniPackInt8 *p, const float *x, float *y);

/* --- OMNI-112: Zero-copy mmap media & Zephyr-tile ring buffer --- */
typedef struct {
    int            fd;
    void          *map;
    size_t         size;
    const uint8_t *data;
} WuBuOmniMmap;

int  wubu_omni_mmap_open(WuBuOmniMmap *m, const char *path);
void wubu_omni_mmap_close(WuBuOmniMmap *m);

typedef struct {
    uint32_t res;
    uint32_t tile_bytes;
    uint32_t capacity;
    uint32_t head;
    uint32_t count;
    uint8_t *storage;
    uint8_t *valid;
} WuBuZephyrRing;

int  wubu_zephyr_ring_init(WuBuZephyrRing *ring, uint32_t res, uint32_t capacity);
void wubu_zephyr_ring_free(WuBuZephyrRing *ring);
uint8_t *wubu_zephyr_ring_begin_write(WuBuZephyrRing *ring);
void     wubu_zephyr_ring_commit(WuBuZephyrRing *ring);
const uint8_t *wubu_zephyr_ring_peek(const WuBuZephyrRing *ring, uint32_t age);

/* --- OMNI-114: Activation checkpointing / rematerialization --- */
typedef struct {
    uint32_t d_model;
    uint32_t hidden;
    uint32_t seg_len;
    uint64_t seed;
} WuBuOmniActCkptCfg;

typedef struct {
    WuBuOmniActCkptCfg cfg;
    float *w1;   /* [hidden, d_model] */
    float *b1;   /* [hidden]          */
    float *w2;   /* [d_model, hidden] */
    float *b2;   /* [d_model]         */
} WuBuOmniActCkpt;

typedef struct {
    uint32_t seg_len;
    uint32_t n_seg;
    uint32_t total_tokens;
    uint32_t d_model;
    float   *seg_in;       /* [(n_seg + 1) * seg_len * d_model] */
    uint32_t *seg_tokens;
} WuBuOmniActCkptTape;

void wubu_omni_act_ckpt_default_cfg(WuBuOmniActCkptCfg *cfg, uint32_t d_model, uint32_t hidden);
int  wubu_omni_act_ckpt_init(WuBuOmniActCkpt *ck, const WuBuOmniActCkptCfg *cfg);
void wubu_omni_act_ckpt_free(WuBuOmniActCkpt *ck);
int  wubu_omni_act_ckpt_forward_ref(const WuBuOmniActCkpt *ck, uint32_t T,
                                    const float *x, float *y);
int  wubu_omni_act_ckpt_backward_ref(const WuBuOmniActCkpt *ck, uint32_t T,
                                     const float *x, const float *dy,
                                     float *dx, float *dw1, float *db1,
                                     float *dw2, float *db2);
int  wubu_omni_act_ckpt_forward_remat(const WuBuOmniActCkpt *ck, uint32_t T,
                                      const float *x, float *y,
                                      WuBuOmniActCkptTape *tape);
int  wubu_omni_act_ckpt_backward_remat(const WuBuOmniActCkpt *ck,
                                       const WuBuOmniActCkptTape *tape,
                                       const float *dy,
                                       float *dx, float *dw1, float *db1,
                                       float *dw2, float *db2);
void wubu_omni_act_ckpt_tape_free(WuBuOmniActCkptTape *tape);

/* --- OMNI-122: WuBuZephyr EBU SQAM audio fidelity & phase coherence gate --- */
typedef struct {
    double min_snr_db;
    double min_phase_coherence;
    double max_clip_fraction;
    double min_spectral_corr;
} WuBuAudioQualityCfg;

typedef struct {
    double snr_db;
    double phase_coherence;
    double clip_fraction;
    double spectral_corr;
    bool   passed;
} WuBuAudioQualityReport;

void wubu_audio_quality_default_cfg(WuBuAudioQualityCfg *cfg);
int  wubu_audio_quality_eval(const WuBuAudioQualityCfg *cfg,
                             const float *ref, const float *rec, size_t n,
                             WuBuAudioQualityReport *out);

/* --- OMNI-125: Cross-modal hyperbolic retrieval & taxonomy entailment --- */
typedef struct {
    double min_r_at_1;
    double min_entailment_acc;
    double curvature;
} WuBuRetrievalCfg;

typedef struct {
    double   r_at_1;
    double   r_at_5;
    double   mrr;
    double   entailment_accuracy;
    double   chi2_stat;
    double   chi2_pvalue;
    uint32_t n_queries;
    uint32_t n_candidates;
    bool     passed;
} WuBuRetrievalReport;

void wubu_retrieval_default_cfg(WuBuRetrievalCfg *cfg);
int  wubu_omni_hyperbolic_retrieval_eval(const WuBuRetrievalCfg *cfg,
                                         uint32_t n_queries, uint32_t n_candidates,
                                         uint32_t dim,
                                         const float *queries, const float *candidates,
                                         const uint32_t *gold_idx,
                                         WuBuRetrievalReport *out);
int  wubu_omni_taxonomy_entailment_eval(uint32_t n_pairs, uint32_t dim, double curvature,
                                        const float *parents, const float *children,
                                        double *accuracy_out);

/* --- OMNI-126: GUI / DOM screen-understanding action token stream --- */
#define WUBU_GUI_ACTION_TOKEN_BASE 288u

typedef enum {
    WUBU_ACT_NONE   = 0,
    WUBU_ACT_CLICK  = 1,
    WUBU_ACT_TYPE   = 2,
    WUBU_ACT_SCROLL = 3,
    WUBU_ACT_KEY    = 4,
    WUBU_ACT_CLOSE  = 5
} WuBuGuiActionKind;

typedef struct {
    uint32_t coord_bins;
    uint32_t viewport_w;
    uint32_t viewport_h;
    uint32_t max_text_len;
} WuBuGuiActionCfg;

typedef struct {
    WuBuGuiActionKind kind;
    float    x_norm;
    float    y_norm;
    int32_t  dx;
    int32_t  dy;
    uint32_t key_code;
    char     text[64];
} WuBuGuiAction;

void wubu_gui_action_default_cfg(WuBuGuiActionCfg *cfg, uint32_t viewport_w, uint32_t viewport_h);
int  wubu_gui_action_encode_stream(const WuBuGuiActionCfg *cfg, const WuBuGuiAction *act,
                                   uint32_t span_id, uint32_t item_id, int32_t t,
                                   WuBuOmniStream *stream);
int  wubu_gui_action_decode_stream(const WuBuOmniStream *stream, uint32_t tok_index,
                                   WuBuGuiAction *act_out);

/* --- OMNI-128: Structured tool-call / code-execution / sensor framing --- */
#define WUBU_TOOL_FRAME_MAGIC 0x4C4F4F54u /* 'TOOL' little-endian */

typedef enum {
    WUBU_TOOL_CALL           = 0,
    WUBU_TOOL_CODE_EXEC      = 1,
    WUBU_TOOL_SENSOR_TELEMETRY = 2
} WuBuToolFrameKind;

typedef struct {
    uint32_t kind;
    uint32_t seq;
    uint32_t name_len;
    uint32_t payload_len;
    uint32_t n_sensors;
    double   timestamp_s;
} WuBuToolFrameHdr;

typedef struct {
    WuBuToolFrameHdr hdr;
    char     name[64];
    float    sensors[16];
    uint8_t *payload;
} WuBuToolFrame;

void wubu_tool_frame_init(WuBuToolFrame *f);
void wubu_tool_frame_free(WuBuToolFrame *f);
int  wubu_tool_frame_encode(const WuBuToolFrame *f, uint8_t *out, size_t out_cap, size_t *written);
int  wubu_tool_frame_decode(const uint8_t *buf, size_t len, WuBuToolFrame *out);

/* --- OMNI-129: Cross-modal hallucination & grounding regression gate --- */
typedef struct {
    double min_f1;
    double max_hallucination_rate;
} WuBuGroundingCfg;

typedef struct {
    double precision;
    double recall;
    double f1;
    double hallucination_rate;
    double yes_rate;
    bool   passed;
} WuBuGroundingReport;

void wubu_grounding_default_cfg(WuBuGroundingCfg *cfg);
int  wubu_omni_grounding_eval(const WuBuGroundingCfg *cfg,
                              const uint8_t *pred_yes, const uint8_t *label_yes,
                              size_t n, WuBuGroundingReport *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OMNI_H */



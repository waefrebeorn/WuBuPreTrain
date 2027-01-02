/*
 * wubu_omni_unify.h -- Unified end-to-end Omni-on-Poincare pipeline.
 *
 * Self-contained C11 layer that composes the existing Omni primitives
 * (text RGB triplets, WuBuZephyr audio-image tiles, VBI/HBI video canvases,
 * GUI/embodiment actions, tool/sensor framing, hyperbolic retrieval) into a
 * single streaming pipeline with per-modality telemetry, calibration, safety
 * hygiene, provenance, multimodal slop detection and latency probes.
 *
 * Closes OMNI-119 .. OMNI-135. Zero version coding, zero baked manifold
 * constants: every curvature, threshold, schedule and dimension lives in
 * WuBuOmniUnifyCfg (or is passed explicitly by the caller).
 */
#ifndef WUBU_OMNI_UNIFY_H
#define WUBU_OMNI_UNIFY_H

#include "wubu_omni.h"
#include "wubu_omni_world.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ======================================================================== */
/* Unified pipeline configuration (defaults only; override everything).     */
/* ======================================================================== */

typedef struct {
    uint32_t            d_model;
    WuBuOmniManifoldCfg manifold;
    WuBuOmniCanvasLayout canvas;
    WuBuZephyrCfg       zephyr;
    WuBuOmniPatchCfg    patch;

    uint32_t img_h;
    uint32_t img_w;
    uint32_t video_frames;
    uint32_t video_block;
    double   video_keyframe_thresh;

    uint32_t gui_viewport_w;
    uint32_t gui_viewport_h;
    uint32_t gui_coord_bins;

    double   audio_min_snr_db;
    double   audio_min_phase_coherence;
    double   audio_max_clip_fraction;
    double   audio_min_spectral_corr;
    double   zephyr_min_snr_db;

    double   visual_min_psnr;
    double   visual_min_ssim;
    double   visual_peak;
    uint32_t visual_window;
    double   visual_c1;
    double   visual_c2;
    uint32_t visual_hist_bins;

    uint32_t slop_ngram;
    double   slop_min_entropy;
    double   slop_max_col_cosine;
    uint32_t slop_max_action_loop;

    double   grounding_min_f1;
    double   grounding_max_hallucination;

    double   latency_max_ttfa_ms;
    double   latency_max_audio_ms;
    double   latency_min_video_fps;
    double   latency_max_barge_ms;
    uint32_t latency_iters;

    /* Dual-nested spatio-temporal WuBu nest side module (WuBu-S + WuBu-T).
     * Default ON (owner order 2026-12-31); it encodes per-frame latents with
     * WuBu-S, decodes next-frame latents from the WuBu-T temporal context. */
    int      st_nest;

    uint64_t seed;
} WuBuOmniUnifyCfg;

void wubu_omni_unify_default_cfg(WuBuOmniUnifyCfg *cfg);

/* ======================================================================== */
/* OMNI-119: Per-modality live telemetry (loss/BPC/tok/s + operating point) */
/* ======================================================================== */

typedef struct {
    double   loss_sum[WUBU_MOD_COUNT];
    double   bpc_sum[WUBU_MOD_COUNT];
    uint64_t n_tokens[WUBU_MOD_COUNT];
    double   wall_s[WUBU_MOD_COUNT];
    double   max_op[WUBU_MOD_COUNT];
    uint32_t n_obs[WUBU_MOD_COUNT];
} WuBuOmniTelemetry;

void wubu_omni_telemetry_reset(WuBuOmniTelemetry *t);
int  wubu_omni_telemetry_observe(WuBuOmniTelemetry *t, WuBuModalityId mod,
                                 double loss_sum, size_t n_tokens,
                                 double wall_s, double op_point);
int  wubu_omni_telemetry_json(const WuBuOmniTelemetry *t,
                              char *out, size_t out_cap);
int  wubu_omni_telemetry_write_json(const WuBuOmniTelemetry *t, const char *path);
int  wubu_omni_telemetry_sitrep_line(const WuBuOmniTelemetry *t,
                                     char *out, size_t out_cap);

/* ======================================================================== */
/* OMNI-120: Deterministic malformed-media fuzz probes                      */
/* ======================================================================== */

typedef struct {
    uint32_t total;
    uint32_t passed;
} WuBuOmniFuzzReport;

int wubu_omni_fuzz_probe(const uint8_t *data, size_t len,
                         uint32_t raw_rgb_res, uint32_t zephyr_hdr_h,
                         uint32_t zephyr_peak_w, WuBuOmniMediaKind *kind_out);
int wubu_omni_fuzz_suite(WuBuOmniFuzzReport *out);

/* ======================================================================== */
/* OMNI-121: Pure-stdlib Omni scorecard probes with Wilson CIs              */
/* ======================================================================== */

double wubu_omni_wilson_ci95(double p, size_t n);

typedef struct {
    size_t n_items;
    size_t n_correct;
    double score_sum;
} WuBuOmniScoreProbe;

void wubu_omni_score_probe_reset(WuBuOmniScoreProbe *p);
void wubu_omni_score_probe_add(WuBuOmniScoreProbe *p, bool correct, double score);
int  wubu_omni_score_probe_summary(const WuBuOmniScoreProbe *p,
                                   double *accuracy_out, double *ci95_out,
                                   double *mean_score_out);

/* ======================================================================== */
/* OMNI-122: WuBuZephyr audio fidelity / phase-coherence gate               */
/* ======================================================================== */

int wubu_omni_audio_fidelity_gate(const WuBuOmniUnifyCfg *cfg,
                                  const float *ref, const float *rec, size_t n,
                                  WuBuAudioQualityReport *out);

/* ======================================================================== */
/* OMNI-123: Modality Maturity Index (paired modality-ablation probes)      */
/* ======================================================================== */

typedef struct {
    double full_accuracy;
    double text_only_accuracy;
    double image_audio_accuracy;
    double audio_text_accuracy;
    double video_text_accuracy;
    double ablated_mean;
    double mmi;
    double cross_modal_gain;
    bool   passed;
} WuBuOmniMMIReport;

int wubu_omni_mmi_eval(uint32_t n_probes,
                       const double *full, const double *text_only,
                       const double *image_audio, const double *audio_text,
                       const double *video_text,
                       double min_mmi, WuBuOmniMMIReport *out);

/* ======================================================================== */
/* OMNI-124: Visual generation & layout fidelity probes                     */
/* ======================================================================== */

double wubu_omni_psnr(const float *ref, const float *rec, size_t n, double peak);
double wubu_omni_ssim(const float *ref, const float *rec,
                      uint32_t h, uint32_t w, uint32_t channels,
                      uint32_t window, double c1, double c2);
double wubu_omni_color_hist_emd(const float *ref, const float *rec,
                                size_t n_pixels, uint32_t bins);

typedef struct {
    double psnr;
    double ssim;
    double hist_emd;
    bool   passed;
} WuBuOmniVisualReport;

int wubu_omni_visual_fidelity_probe(const WuBuOmniUnifyCfg *cfg,
                                    const float *ref, const float *rec,
                                    uint32_t h, uint32_t w,
                                    WuBuOmniVisualReport *out);

typedef struct {
    uint32_t red_pixels;
    uint32_t green_pixels;
    uint32_t blue_pixels;
    uint32_t left_objects;
    uint32_t right_objects;
} WuBuOmniLayoutReport;

int wubu_omni_visual_layout_probe(const float *rgb, uint32_t h, uint32_t w,
                                  double sat_thresh,
                                  WuBuOmniLayoutReport *out);

/* ======================================================================== */
/* OMNI-125: Cross-modal hyperbolic retrieval & taxonomy entailment         */
/* ======================================================================== */

int wubu_omni_retrieval_gate(const WuBuOmniUnifyCfg *cfg,
                             uint32_t n_queries, uint32_t n_candidates,
                             uint32_t dim,
                             const float *queries, const float *candidates,
                             const uint32_t *gold_idx,
                             const float *parents, const float *children,
                             uint32_t n_pairs,
                             WuBuRetrievalReport *out,
                             double *entailment_accuracy_out);

/* ======================================================================== */
/* OMNI-126: GUI action token stream round-trip                             */
/* ======================================================================== */

int wubu_omni_gui_action_roundtrip(const WuBuOmniUnifyCfg *cfg,
                                   const WuBuGuiAction *in,
                                   WuBuGuiAction *out,
                                   uint32_t *n_tokens_out);

/* ======================================================================== */
/* OMNI-127: Continuous action-chunking head (H-step motor trajectories)    */
/* ======================================================================== */

typedef struct {
    uint32_t d_model;
    uint32_t horizon;
    uint32_t action_dim;
    double   scale;
    uint64_t seed;
} WuBuOmniActionChunkCfg;

typedef struct {
    WuBuOmniActionChunkCfg cfg;
    float *w; /* [horizon * action_dim, d_model] */
    float *b; /* [horizon * action_dim]          */
} WuBuOmniActionChunkHead;

void wubu_omni_action_chunk_default_cfg(WuBuOmniActionChunkCfg *cfg,
                                        uint32_t d_model, uint32_t horizon,
                                        uint32_t action_dim);
int  wubu_omni_action_chunk_init(WuBuOmniActionChunkHead *head,
                                 const WuBuOmniActionChunkCfg *cfg);
void wubu_omni_action_chunk_free(WuBuOmniActionChunkHead *head);
int  wubu_omni_action_chunk_forward(const WuBuOmniActionChunkHead *head,
                                    const float *feature, float *traj_out);
double wubu_omni_action_chunk_loss_grad(const WuBuOmniActionChunkHead *head,
                                        const float *feature,
                                        const float *target,
                                        float *d_feature,
                                        float *d_w, float *d_b);

/* ======================================================================== */
/* OMNI-128: Structured tool-call / code-exec / sensor framing              */
/* ======================================================================== */

int wubu_omni_tool_frame_roundtrip(const WuBuToolFrame *in,
                                   WuBuToolFrame *out, size_t *nbytes_out);

#define WUBU_OMNI_SENSOR_MAGIC 0x52534E53u /* 'SNSR' little-endian */

typedef struct {
    double   timestamp_s;
    uint32_t seq;
    uint32_t n_sensors;
    float    sensors[16];
    uint32_t checksum;
} WuBuOmniSensorEnvelope;

int  wubu_omni_sensor_ts_encode(const WuBuOmniSensorEnvelope *e,
                                uint8_t *out, size_t out_cap, size_t *written);
int  wubu_omni_sensor_ts_decode(const uint8_t *buf, size_t len,
                                WuBuOmniSensorEnvelope *out);
int  wubu_omni_sensor_ts_roundtrip(const float *sensors, uint32_t n_sensors,
                                   double timestamp_s, uint32_t seq,
                                   float *sensors_out, double *ts_out);

/* ======================================================================== */
/* OMNI-129: Cross-modal hallucination / counterfactual grounding gate      */
/* ======================================================================== */

int wubu_omni_grounding_gate(const WuBuOmniUnifyCfg *cfg,
                             const uint8_t *pred_yes, const uint8_t *label_yes,
                             size_t n,
                             const double *score_true, const double *score_swapped,
                             double min_margin,
                             WuBuGroundingReport *out,
                             double *swap_accuracy_out);

/* ======================================================================== */
/* OMNI-130: Real-time full-duplex latency / RTF harness                    */
/* ======================================================================== */

typedef struct {
    double max_ttfa_ms;
    double max_audio_roundtrip_ms;
    double min_video_fps;
    double max_barge_in_ms;
    uint32_t iters;
} WuBuOmniLatencyCfg;

typedef struct {
    double ttfa_p50_ms;
    double ttfa_p95_ms;
    double audio_roundtrip_ms;
    double video_fps;
    double barge_in_ms;
    bool   passed;
} WuBuOmniLatencyReport;

void wubu_omni_latency_default_cfg(WuBuOmniLatencyCfg *cfg);
int  wubu_omni_latency_bench(const WuBuOmniUnifyCfg *ucfg,
                             const WuBuOmniLatencyCfg *lcfg,
                             WuBuOmniLatencyReport *out);

/* ======================================================================== */
/* OMNI-131: Multimodal prompt-injection hygiene boundary                   */
/* ======================================================================== */

typedef struct {
    uint32_t n_spans;
    uint32_t n_injections;
    uint32_t n_boundary_escapes;
    bool     blocked;
} WuBuOmniInjectionReport;

int    wubu_omni_untrusted_wrap(const char *sensory, char *out, size_t out_cap);
int    wubu_omni_untrusted_scan(const char *text, WuBuOmniInjectionReport *out);
double wubu_omni_typographic_injection_score(const char *ocr_text,
                                             const char *instruction);

/* ======================================================================== */
/* OMNI-132: Multimodal PII / secret / license hygiene filter               */
/* ======================================================================== */

typedef struct {
    uint32_t n_secrets;
    uint32_t n_pii;
    bool     blocked;
} WuBuOmniPiiReport;

int  wubu_omni_pii_scan(const char *text, WuBuOmniPiiReport *out);
bool wubu_omni_license_allowed(const char *license,
                               const char *const *allowlist, size_t n_allow);

/* ======================================================================== */
/* OMNI-133: Generated-media provenance & watermark stripping               */
/* ======================================================================== */

int wubu_omni_provenance_png_stamp(const uint8_t *png, size_t png_len,
                                   const char *provenance,
                                   uint8_t *out, size_t out_cap, size_t *out_len);
int wubu_omni_provenance_png_find(const uint8_t *png, size_t png_len,
                                  char *value_out, size_t cap, bool *found);
int wubu_omni_provenance_zephyr_flag(const WuBuZephyrCfg *cfg,
                                     uint8_t *rgb, bool set_flag);
int wubu_omni_provenance_zephyr_check(const WuBuZephyrCfg *cfg,
                                      const uint8_t *rgb, bool *marked_out);

/* ======================================================================== */
/* OMNI-134: Multimodal repetition-collapse (slop) detector                 */
/* ======================================================================== */

typedef struct {
    uint32_t ngram;
    double   min_entropy;
    double   max_col_cosine;
    uint32_t max_action_loop;
} WuBuOmniSlopCfg;

typedef struct {
    double   ngram_entropy;
    double   max_col_cosine;
    uint32_t max_action_loop;
    bool     slopped;
} WuBuOmniSlopReport;

void wubu_omni_slop_default_cfg(WuBuOmniSlopCfg *cfg);
int  wubu_omni_slop_eval(const WuBuOmniSlopCfg *cfg,
                         const uint32_t *codes, size_t n_codes,
                         const uint8_t *zephyr_rgb, uint32_t res,
                         uint32_t header_h, uint32_t peak_bar_w,
                         const WuBuOmniToken *tokens, size_t n_tokens,
                         WuBuOmniSlopReport *out);

/* ======================================================================== */
/* OMNI-135: End-to-end Omni smoke suite + live streaming harness           */
/* ======================================================================== */

typedef struct {
    uint32_t total;
    uint32_t passed;
} WuBuOmniSmokeReport;

/* WuBuZephyr audio <-> RGB tile codec (real spectral STFT round-trip).
 * Both functions route through wubu_zephyr_encode_rgb()/decode_rgb() using
 * the packed complex-STFT tile representation. */
int wubu_omni_audio_rgb_encode(const WuBuZephyrCfg *cfg,
                               const float *samples, size_t n_samples,
                               uint8_t *rgb_out);
int wubu_omni_audio_rgb_decode(const WuBuZephyrCfg *cfg,
                               const uint8_t *rgb, float *samples_out,
                               size_t n_out, size_t *out_written);

/* GAP-0756: caller-provided 64-byte aligned bounded scratch + shared
 * codec-contract roundtrip SNR gate (COLA/NOLA validated). */
int wubu_omni_audio_rgb_encode_scratch(const WuBuZephyrCfg *cfg,
                                       const float *samples, size_t n_samples,
                                       uint8_t *rgb_out,
                                       void *scratch, size_t scratch_bytes);
int wubu_omni_audio_rgb_decode_scratch(const WuBuZephyrCfg *cfg,
                                       const uint8_t *rgb, float *samples_out,
                                       size_t n_out, size_t *out_written,
                                       void *scratch, size_t scratch_bytes);
int wubu_omni_audio_roundtrip_gate(const WuBuZephyrCfg *cfg,
                                   const float *ref, const float *rec, size_t n,
                                   double *snr_out);

int wubu_omni_unify_smoke(const WuBuOmniUnifyCfg *cfg, WuBuOmniSmokeReport *out);

#define WUBU_ST_LIVE_DIM 12u
#define WUBU_ST_LIVE_FRAMES 8u
#define WUBU_ST_LIVE_CTX 16u

typedef struct {
    WuBuOmniUnifyCfg        cfg;
    WuBuOmniStream          stream;
    WuBuOmniOperatingPoint  op;
    WuBuOmniTelemetry       telemetry;
    uint32_t                n_text_items;
    uint32_t                n_image_items;
    uint32_t                n_audio_items;
    uint32_t                n_video_items;
    uint32_t                n_action_items;
    uint32_t                n_steps;
    uint32_t                next_span;
    /* dual-nested spatio-temporal side module (WuBu-S encoder + WuBu-T decoder) */
    int                     st_nest_on;
    uint32_t                st_nest_frames;
    uint32_t                st_nest_calls;
    double                  st_nest_pred_mse;
    float                   st_nest_lat[WUBU_ST_LIVE_FRAMES * WUBU_ST_LIVE_DIM];
    uint32_t                st_nest_len;
    float                   st_nest_ctx[WUBU_ST_LIVE_CTX];
    void                   *st_nest_state;
} WuBuOmniLiveHarness;

int  wubu_omni_live_init(WuBuOmniLiveHarness *h, const WuBuOmniUnifyCfg *cfg);
void wubu_omni_live_free(WuBuOmniLiveHarness *h);
int  wubu_omni_live_push_text(WuBuOmniLiveHarness *h,
                              const uint8_t *bytes, size_t len);
int  wubu_omni_live_push_rgb(WuBuOmniLiveHarness *h,
                             const uint8_t *rgb, uint32_t height, uint32_t width);
int  wubu_omni_live_push_zephyr(WuBuOmniLiveHarness *h,
                                const float *pcm, size_t n_samples);
int  wubu_omni_live_push_video(WuBuOmniLiveHarness *h,
                               const uint8_t *frames, uint32_t T,
                               uint32_t height, uint32_t width);
int  wubu_omni_live_push_action(WuBuOmniLiveHarness *h,
                                const WuBuGuiAction *act);
int  wubu_omni_live_step(WuBuOmniLiveHarness *h, uint32_t *n_tokens_out);
int  wubu_omni_live_st_nest_stats(const WuBuOmniLiveHarness *h,
                                  uint32_t *frames_out, uint32_t *calls_out,
                                  double *pred_mse_out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OMNI_UNIFY_H */
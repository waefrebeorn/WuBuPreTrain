/*
 * wubu_omni_systems.h -- Self-contained Omni multimodal systems, memory,
 * streaming, serving, kernel, safety, and evaluation upgrades.
 *
 * Pure C11 (libc + libm only). All tunables live in caller-owned config
 * structs; the default-config helpers only seed those fields and every test
 * can override them. No manifold constant is compiled into an algorithm.
 *
 * Closed gaps:
 *   OMNI-099 synthetic OCR/chart/diagram/code-screenshot generator
 *   OMNI-100 synthetic harmonic/chord/rhythm audio generator
 *   OMNI-101 deterministic multimodal shard cursor + atomic resume
 *   OMNI-102 golden-subdivision multi-tile poster layout + unpack
 *   OMNI-103 caption / SNR / VAD cross-modal alignment quality gate
 *   OMNI-104 bounded-RAM prefetch queue with backpressure
 *   OMNI-105 cross-modal exact/perceptual/acoustic contamination check
 *   OMNI-106 2D patchify, pixel-unshuffle, and depthwise Conv2D kernels
 *   OMNI-107 radix-2 FFT, Hann window, and complex-domain resize kernels
 *   OMNI-108 frame-diff SAD and 3D tubelet projection
 *   OMNI-113 heterogeneous modality-parallel worker scheduling
 *   OMNI-115 fused tangent lift + 3D TMRoPE + Poincare exp_0
 *   OMNI-116 frozen-module sparse backward skip with gradient stats
 *   OMNI-117 checksummed streaming session state snapshot
 *   OMNI-118 optional Vulkan offload hook with CPU fallback
 *   OMNI-119 per-modality live telemetry and JSON report
 *   OMNI-120 malformed PNG/WAV/Zephyr media probes
 *   OMNI-123 Modality Maturity Index ablation evaluation
 *   OMNI-124 PSNR, SSIM, and color-histogram EMD visual fidelity probes
 *   OMNI-127 continuous motor-action chunk quantizer / decoder
 */
#ifndef WUBU_OMNI_SYSTEMS_H
#define WUBU_OMNI_SYSTEMS_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

/* Share the canonical WuBu media-kind enumerators with wubu_omni.h so that
 * both headers compose cleanly in a single translation unit. */
#include "wubu_omni.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    WUBU_SYS_OK                 = 0,
    WUBU_SYS_ERR_INVALID        = -1,
    WUBU_SYS_ERR_NOMEM          = -2,
    WUBU_SYS_ERR_BOUNDS         = -3,
    WUBU_SYS_ERR_BACKPRESSURE   = -4,
    WUBU_SYS_ERR_CORRUPT        = -5,
    WUBU_SYS_ERR_IO             = -6,
    WUBU_SYS_ERR_UNSUPPORTED    = -7
} WuBuSysStatus;

typedef enum {
    WUBU_SYS_BACKEND_CPU    = 0,
    WUBU_SYS_BACKEND_VULKAN = 1
} WuBuComputeBackend;

uint64_t wubu_sys_hash_bytes(const void *data, size_t len, uint64_t seed);
const char *wubu_sys_backend_name(WuBuComputeBackend backend);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-099: deterministic synthetic OCR / chart / diagram / code renderer
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef enum {
    WUBU_SYNTH_DOC_OCR            = 0,
    WUBU_SYNTH_DOC_BAR_CHART      = 1,
    WUBU_SYNTH_DOC_LINE_CHART     = 2,
    WUBU_SYNTH_DOC_DIAGRAM        = 3,
    WUBU_SYNTH_DOC_CODE_SCREENSHOT = 4
} WuBuSynthDocKind;

typedef struct {
    uint32_t          width;
    uint32_t          height;
    WuBuSynthDocKind  kind;
    uint8_t           bg_rgb[3];
    uint8_t           fg_rgb[3];
    uint8_t           accent_rgb[3];
    uint32_t          glyph_scale;
    uint32_t          n_shapes;
    uint64_t          seed;
} WuBuSynthDocCfg;

void wubu_sys_synth_doc_default_cfg(WuBuSynthDocCfg *cfg,
                                    uint32_t width, uint32_t height,
                                    WuBuSynthDocKind kind);
int wubu_sys_synth_doc_generate(const WuBuSynthDocCfg *cfg, const char *text,
                                uint8_t *rgb_out, size_t rgb_cap,
                                char *ground_truth, size_t ground_truth_cap,
                                uint64_t *out_digest);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-100: procedural harmonic / chord / rhythm audio curriculum
 * ═══════════════════════════════════════════════════════════════════════════ */

#define WUBU_SYS_SYNTH_TONES_MAX 8u

typedef struct {
    uint32_t sample_rate;
    uint32_t n_samples;
    uint32_t n_tones;
    double   freqs[WUBU_SYS_SYNTH_TONES_MAX];
    double   amps[WUBU_SYS_SYNTH_TONES_MAX];
    double   phase_offset;
    double   chirp_rate;
    double   rhythm_period;
    double   rhythm_duty;
    double   chord_shift;
} WuBuSynthAudioCfg;

void wubu_sys_synth_audio_default_cfg(WuBuSynthAudioCfg *cfg,
                                      uint32_t sample_rate, uint32_t n_samples);
int  wubu_sys_synth_audio_generate(const WuBuSynthAudioCfg *cfg,
                                   double *samples, uint32_t n_samples,
                                   double *out_rms, double *out_peak);
double wubu_sys_audio_goertzel_energy(const double *samples, uint32_t n_samples,
                                      uint32_t sample_rate, double freq_hz);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-101: deterministic shard cursor and atomic resume bookmark
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint64_t dataset_hash;
    uint32_t shard_idx;
    uint64_t row_offset;
    uint64_t modality_tokens_emitted;
    uint32_t modality_mask;
} WuBuShardCursor;

void wubu_sys_cursor_init(WuBuShardCursor *cursor, uint64_t dataset_hash,
                          uint32_t shard_idx);
int  wubu_sys_cursor_advance(WuBuShardCursor *cursor, uint64_t rows,
                             uint64_t tokens, uint32_t shard_increment);
int  wubu_sys_cursor_encode(const WuBuShardCursor *cursor,
                            uint8_t *buf, size_t buf_cap, size_t *written);
int  wubu_sys_cursor_decode(const uint8_t *buf, size_t len,
                            WuBuShardCursor *out);
int  wubu_sys_cursor_save_atomic(const char *path,
                                 const WuBuShardCursor *cursor);
int  wubu_sys_cursor_load(const char *path, WuBuShardCursor *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-102: golden-subdivision multi-tile poster layout and unpack
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
    uint64_t byte_offset;
    uint32_t byte_size;
    uint32_t depth;
} WuBuGaadTile;

typedef int (*WuBuGaadVisitFn)(void *user, const WuBuGaadTile *tile,
                               const uint8_t *pixel_bytes);

int wubu_sys_gaad_layout(uint32_t width, uint32_t height, double phi_ratio,
                         uint32_t min_tile, uint32_t max_tiles,
                         uint32_t bytes_per_pixel,
                         WuBuGaadTile *tiles_out, uint32_t *n_tiles_out);
int wubu_sys_gaad_unpack(const WuBuGaadTile *tiles, uint32_t n_tiles,
                         const uint8_t *payload, size_t payload_len,
                         uint32_t bytes_per_pixel,
                         WuBuGaadVisitFn visit, void *user);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-103: cross-modal alignment quality gate
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t min_caption_chars;
    uint32_t min_informative_tokens;
    double   min_unique_char_ratio;
    double   min_snr_db;
    double   min_vad_ratio;
    double   vad_threshold;
    double   clip_threshold;
    double   max_clipped_ratio;
} WuBuAlignQualityCfg;

enum {
    WUBU_ALIGN_REASON_CAPTION_EMPTY       = 1u << 0,
    WUBU_ALIGN_REASON_CAPTION_FILENAME    = 1u << 1,
    WUBU_ALIGN_REASON_CAPTION_URL         = 1u << 2,
    WUBU_ALIGN_REASON_CAPTION_LOW_ENTROPY = 1u << 3,
    WUBU_ALIGN_REASON_AUDIO_SILENT        = 1u << 4,
    WUBU_ALIGN_REASON_AUDIO_LOW_SNR       = 1u << 5,
    WUBU_ALIGN_REASON_AUDIO_LOW_VAD       = 1u << 6,
    WUBU_ALIGN_REASON_AUDIO_CLIPPED       = 1u << 7
};

typedef struct {
    bool     caption_ok;
    bool     audio_ok;
    double   unique_char_ratio;
    double   snr_db;
    double   vad_ratio;
    double   clipped_ratio;
    uint32_t reason_mask;
} WuBuAlignQualityReport;

void wubu_sys_alignment_quality_default_cfg(WuBuAlignQualityCfg *cfg);
int  wubu_sys_alignment_quality_eval(const char *caption,
                                     const double *pcm, uint32_t n_samples,
                                     const WuBuAlignQualityCfg *cfg,
                                     WuBuAlignQualityReport *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-104: bounded-RAM prefetch queue with explicit backpressure
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    size_t capacity;
    size_t byte_budget;
    size_t low_watermark;
} WuBuPrefetchCfg;

typedef struct {
    void    *data;
    size_t   size;
    uint64_t seq;
} WuBuPrefetchChunk;

typedef struct {
    WuBuPrefetchCfg    cfg;
    WuBuPrefetchChunk *slots;
    size_t             head;
    size_t             count;
    size_t             used_bytes;
    uint64_t           next_seq;
    uint64_t           backpressure_events;
} WuBuPrefetchQueue;

int  wubu_sys_prefetch_init(WuBuPrefetchQueue *queue,
                            const WuBuPrefetchCfg *cfg);
void wubu_sys_prefetch_free(WuBuPrefetchQueue *queue);
int  wubu_sys_prefetch_push(WuBuPrefetchQueue *queue,
                            const void *data, size_t size);
int  wubu_sys_prefetch_pop(WuBuPrefetchQueue *queue,
                           void *dst, size_t dst_cap, size_t *out_size);
int  wubu_sys_prefetch_peek(const WuBuPrefetchQueue *queue,
                            void *dst, size_t dst_cap, size_t *out_size);
bool wubu_sys_prefetch_can_resume(const WuBuPrefetchQueue *queue);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-105: cross-modal contamination and media fingerprint overlap
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint64_t exact_hash;
    uint64_t perceptual_hash;
    uint64_t acoustic_hash;
    uint32_t modality;
} WuBuMediaFingerprint;

typedef struct {
    uint32_t max_hamming_distance;
    bool     reject_exact;
} WuBuContaminationCfg;

typedef struct {
    uint32_t exact_matches;
    uint32_t near_matches;
    uint32_t worst_hamming;
    bool     contaminated;
} WuBuContaminationReport;

void wubu_sys_contamination_default_cfg(WuBuContaminationCfg *cfg);
int  wubu_sys_fingerprint_rgb(const uint8_t *rgb, uint32_t width,
                              uint32_t height, uint32_t bytes_per_pixel,
                              WuBuMediaFingerprint *out);
int  wubu_sys_fingerprint_audio(const double *pcm, uint32_t n_samples,
                                uint32_t sample_rate,
                                WuBuMediaFingerprint *out);
int  wubu_sys_contamination_check(const WuBuMediaFingerprint *train,
                                  size_t n_train,
                                  const WuBuMediaFingerprint *val,
                                  size_t n_val,
                                  const WuBuContaminationCfg *cfg,
                                  WuBuContaminationReport *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-106: 2D patchify, pixel-unshuffle, and depthwise Conv2D kernels
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t patch_size;
    float    normalize_scale;
} WuBuPatchKernelCfg;

typedef struct {
    uint32_t kernel_size;
    uint32_t stride;
    uint32_t padding;
} WuBuDepthwiseConvCfg;

int wubu_sys_kernel_patchify_rgb(const uint8_t *rgb, uint32_t height,
                                 uint32_t width,
                                 const WuBuPatchKernelCfg *cfg,
                                 float *patches_out, size_t patch_cap,
                                 uint32_t *n_patches_out);
int wubu_sys_kernel_unpatchify_rgb(const float *patches, uint32_t height,
                                   uint32_t width,
                                   const WuBuPatchKernelCfg *cfg,
                                   uint8_t *rgb_out);
int wubu_sys_kernel_pixel_unshuffle_rgb(const uint8_t *in, uint32_t height,
                                        uint32_t width, uint32_t factor,
                                        uint8_t *out);
int wubu_sys_kernel_depthwise_conv2d(const float *in, uint32_t height,
                                     uint32_t width, uint32_t channels,
                                     const float *weights,
                                     const WuBuDepthwiseConvCfg *cfg,
                                     float *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-107: radix-2 FFT, Hann window, complex-domain bilinear resize
 * ═══════════════════════════════════════════════════════════════════════════ */

int  wubu_sys_fft_radix2(double *re, double *im, size_t n, bool inverse);
void wubu_sys_hann_window(double *window, size_t n);
int  wubu_sys_complex_resize(const double *mag, const double *sin_phase,
                             const double *cos_phase, uint32_t in_width,
                             uint32_t in_height, uint32_t out_width,
                             uint32_t out_height, double *out_mag,
                             double *out_sin, double *out_cos);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-108: inter-frame SAD and 3D spatiotemporal tubelet projection
 * ═══════════════════════════════════════════════════════════════════════════ */

uint64_t wubu_sys_frame_sad_u8(const uint8_t *a, const uint8_t *b,
                               size_t n_bytes);
int wubu_sys_tubelet_project_f32(const float *video, uint32_t n_frames,
                                 uint32_t height, uint32_t width,
                                 uint32_t channels, uint32_t tube_t,
                                 uint32_t tube_h, uint32_t tube_w,
                                 float *out_features,
                                 uint32_t *n_tubelets_out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-113: heterogeneous modality-parallel worker swarm scheduler
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef enum {
    WUBU_SWARM_ROLE_DECODE  = 0,
    WUBU_SWARM_ROLE_COMPUTE = 1,
    WUBU_SWARM_ROLE_STREAM  = 2
} WuBuSwarmRole;

typedef struct {
    uint32_t      task_id;
    WuBuSwarmRole role;
    uint32_t      modality;
    uint64_t      token_cost;
} WuBuSwarmTask;

typedef struct {
    uint32_t      worker_id;
    WuBuSwarmRole role;
    uint64_t      ready_at;
} WuBuSwarmWorker;

typedef struct {
    uint32_t task_id;
    uint32_t worker_id;
    uint64_t start_time;
    uint64_t end_time;
} WuBuTaskAssignment;

typedef struct {
    uint32_t min_decode_workers;
    uint32_t min_compute_workers;
} WuBuSwarmCfg;

int wubu_sys_swarm_schedule(const WuBuSwarmCfg *cfg,
                            const WuBuSwarmTask *tasks, size_t n_tasks,
                            const WuBuSwarmWorker *workers, size_t n_workers,
                            WuBuTaskAssignment *assignments,
                            size_t assignment_cap, uint64_t *makespan_out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-115: fused tangent lift + 3D TMRoPE + Poincare exp_0
 * TMRoPE sections use contiguous rotary frequency slices over the full
 * half-dimension (standard M-RoPE layout, no per-axis reset to index 0).
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double   curvature;
    double   tangent_beta;
    double   theta_base;
    double   scale_t;
    double   scale_y;
    double   scale_x;
    uint32_t pairs_t;
    uint32_t pairs_y;
    uint32_t pairs_x;
} WuBuFusedManifoldCfg;

void wubu_sys_fused_manifold_default_cfg(WuBuFusedManifoldCfg *cfg,
                                         uint32_t head_dim);
int  wubu_sys_tmrope_apply(const WuBuFusedManifoldCfg *cfg,
                           int32_t t, int32_t y, int32_t x,
                           uint32_t head_dim, const double *in,
                           double *out);
int  wubu_sys_poincare_exp_zero(double curvature,
                                const double *tangent, uint32_t dim,
                                double *out);
int  wubu_sys_fused_tmrope_exp_zero(const WuBuFusedManifoldCfg *cfg,
                                    int32_t t, int32_t y, int32_t x,
                                    uint32_t head_dim, const double *in,
                                    double *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-116: sparse / selective backward through frozen modality modules
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t     in_dim;
    uint32_t     out_dim;
    const double *weight;       /* [out_dim, in_dim], row-major */
    const double *input;        /* [in_dim] forward activation  */
    bool          requires_grad;
} WuBuGradModule;

typedef struct {
    size_t modules_total;
    size_t modules_trained;
    size_t modules_frozen_skipped;
    size_t grad_vectors_written;
    bool   early_exit;
    double grad_norm;
} WuBuSparseBackwardStats;

int wubu_sys_sparse_backward(const WuBuGradModule *modules, size_t n_modules,
                             const double *grad_output, double *grad_input,
                             double *const *grad_weights,
                             bool stop_at_frozen,
                             WuBuSparseBackwardStats *stats);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-117: checksummed streaming session state snapshot
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint64_t step;
    uint32_t dim;
    uint32_t keyframe_count;
    uint32_t audio_tail_len;
    double  *state;       /* [dim] */
    double  *keyframes;   /* [keyframe_count, dim] */
    double  *audio_tail;  /* [audio_tail_len] */
} WuBuStreamState;

int  wubu_sys_stream_state_init(WuBuStreamState *st, uint32_t dim,
                                uint32_t keyframe_count,
                                uint32_t audio_tail_len);
void wubu_sys_stream_state_free(WuBuStreamState *st);
int  wubu_sys_stream_state_encode(const WuBuStreamState *st,
                                  uint8_t *buf, size_t buf_cap,
                                  size_t *written);
int  wubu_sys_stream_state_decode(const uint8_t *buf, size_t len,
                                  WuBuStreamState *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-118: optional Vulkan compute offload hook with exact CPU fallback
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef int (*WuBuOffloadDispatchFn)(void *context, uint32_t op,
                                     size_t elements, const double *in,
                                     double *out);

typedef struct {
    WuBuComputeBackend requested;
    size_t             min_elements;
    bool               allow_cpu_fallback;
} WuBuOffloadCfg;

typedef struct {
    WuBuComputeBackend selected;
    bool               offloaded;
    bool               fallback_used;
    const char        *reason;
} WuBuOffloadDecision;

void wubu_sys_offload_default_cfg(WuBuOffloadCfg *cfg);
void wubu_sys_offload_reset_hook(void);
int  wubu_sys_offload_set_hook(WuBuOffloadDispatchFn fn, void *context);
int  wubu_sys_offload_select(const WuBuOffloadCfg *cfg, size_t elements,
                             WuBuOffloadDecision *decision);
int  wubu_sys_offload_run(const WuBuOffloadCfg *cfg, uint32_t op,
                          size_t elements, const double *in, double *out,
                          WuBuOffloadDecision *decision);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-119: per-modality live telemetry and JSON report
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef enum {
    WUBU_TELEM_TEXT   = 0,
    WUBU_TELEM_IMAGE  = 1,
    WUBU_TELEM_AUDIO  = 2,
    WUBU_TELEM_VIDEO  = 3,
    WUBU_TELEM_ACTION = 4,
    WUBU_TELEM_COUNT  = 5
} WuBuTelemetryModality;

typedef struct {
    uint64_t tokens;
    double   loss_sum;
    double   seconds;
    double   snr_sum;
    double   coherence_sum;
    double   chi_sum;
    uint64_t samples;
} WuBuModalityMetrics;

typedef struct {
    WuBuModalityMetrics modality[WUBU_TELEM_COUNT];
} WuBuTelemetry;

void wubu_sys_telemetry_init(WuBuTelemetry *telemetry);
int  wubu_sys_telemetry_add(WuBuTelemetry *telemetry,
                            WuBuTelemetryModality modality,
                            uint64_t tokens, double loss, double seconds,
                            double snr_db, double phase_coherence,
                            double curvature, double radius);
int  wubu_sys_telemetry_json(const WuBuTelemetry *telemetry,
                             char *buf, size_t buf_cap,
                             double *macro_loss_out,
                             double *mean_chi_out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-120: deterministic malformed-media probes
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef WuBuOmniMediaKind WuBuMediaKind;

typedef struct {
    WuBuMediaKind kind;
    bool          container_ok;
    bool          dimensions_ok;
    uint32_t      width;
    uint32_t      height;
    uint32_t      channels;
    uint32_t      sample_rate;
    uint64_t      payload_bytes;
    uint32_t      error_code;
} WuBuMediaProbe;

int wubu_sys_media_probe_png(const uint8_t *buf, size_t len,
                             WuBuMediaProbe *out);
int wubu_sys_media_probe_wav(const uint8_t *buf, size_t len,
                             WuBuMediaProbe *out);
int wubu_sys_media_probe_zephyr_tile(const uint8_t *buf, size_t len,
                                     WuBuMediaProbe *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-123: Modality Maturity Index
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t full_n;
    uint32_t full_correct;
    uint32_t text_n;
    uint32_t text_correct;
    uint32_t av_n;
    uint32_t av_correct;
    uint32_t unimodal_n;
    uint32_t unimodal_correct;
} WuBuMmiProbe;

typedef struct {
    double full_accuracy;
    double best_ablation_accuracy;
    double mmi_gain;
    bool   fuses_simultaneous_modalities;
} WuBuMmiReport;

int wubu_sys_mmi_eval(const WuBuMmiProbe *probe, double min_gain,
                      WuBuMmiReport *out);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-124: PSNR, SSIM, and color-histogram EMD visual fidelity probes
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    double   max_value;
    double   ssim_c1;
    double   ssim_c2;
    uint32_t hist_bins;
} WuBuVisualMetricCfg;

void   wubu_sys_visual_metric_default_cfg(WuBuVisualMetricCfg *cfg);
double wubu_sys_psnr(const uint8_t *a, const uint8_t *b, size_t n_bytes,
                     double max_value);
double wubu_sys_ssim_gray(const uint8_t *a, const uint8_t *b,
                          uint32_t width, uint32_t height,
                          const WuBuVisualMetricCfg *cfg);
double wubu_sys_chroma_hist_emd(const uint8_t *a, const uint8_t *b,
                                size_t n_pixels,
                                const WuBuVisualMetricCfg *cfg);

/* Block-DCT image / video codec used to verify reconstruction fidelity. */
typedef struct {
    uint32_t block_size;
    double   quant_step;
} WuBuVisualCodecCfg;

void   wubu_sys_visual_codec_default_cfg(WuBuVisualCodecCfg *cfg);
size_t wubu_sys_visual_encoded_size(uint32_t width, uint32_t height,
                                    uint32_t n_frames,
                                    const WuBuVisualCodecCfg *cfg);
int    wubu_sys_visual_encode_rgb(const uint8_t *rgb, uint32_t width,
                                  uint32_t height,
                                  const WuBuVisualCodecCfg *cfg,
                                  uint8_t *packed, size_t packed_cap,
                                  size_t *packed_len);
int    wubu_sys_visual_decode_rgb(const uint8_t *packed, size_t packed_len,
                                  uint32_t width, uint32_t height,
                                  const WuBuVisualCodecCfg *cfg,
                                  uint8_t *rgb_out);
int    wubu_sys_video_encode_rgb(const uint8_t *frames, uint32_t n_frames,
                                 uint32_t width, uint32_t height,
                                 const WuBuVisualCodecCfg *cfg,
                                 uint8_t *packed, size_t packed_cap,
                                 size_t *packed_len);
int    wubu_sys_video_decode_rgb(const uint8_t *packed, size_t packed_len,
                                 uint32_t width, uint32_t height,
                                 const WuBuVisualCodecCfg *cfg,
                                 uint8_t *frames_out, size_t frames_cap);

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-127: continuous motor-action chunk quantizer and decoder
 * ═══════════════════════════════════════════════════════════════════════════ */

#define WUBU_SYS_ACTION_DIM_MAX 16u

typedef struct {
    uint32_t horizon;
    uint32_t action_dim;
    uint32_t n_bins;
    double   min_value[WUBU_SYS_ACTION_DIM_MAX];
    double   max_value[WUBU_SYS_ACTION_DIM_MAX];
} WuBuActionChunkCfg;

void wubu_sys_action_chunk_default_cfg(WuBuActionChunkCfg *cfg,
                                       uint32_t horizon,
                                       uint32_t action_dim,
                                       uint32_t n_bins);
int  wubu_sys_action_chunk_quantize(const WuBuActionChunkCfg *cfg,
                                    const double *actions, size_t n_actions,
                                    uint16_t *tokens_out, size_t tokens_cap);
int  wubu_sys_action_chunk_decode(const WuBuActionChunkCfg *cfg,
                                  const uint16_t *tokens, size_t n_tokens,
                                  double *actions_out, size_t actions_cap,
                                  double *max_abs_error_out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OMNI_SYSTEMS_H */

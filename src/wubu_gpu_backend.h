/*
 * wubu_gpu_backend.h -- WuBu pure-C11 GPU acceleration backend ABI.
 *
 * Backend abstraction for the WuBu Poincare-ball and linear/norm kernels.
 * The public API is pure C11 and always builds on CPU-only hosts with no GPU
 * SDK dependency. When compiled with -DWUBU_USE_CUDA or -DWUBU_USE_HIP the
 * matching device translation unit supplies the wubu_cuda_* / wubu_hip_*
 * C-ABI hooks. A runtime dlopen probe of libcudart.so / libamdhip64.so reports
 * available GPU runtimes even on CPU-only builds.
 *
 * Every curvature c, ball radius clamp, epsilon, transpose flag, dimension and
 * tile/block size is a runtime parameter supplied by the caller.
 */
#ifndef WUBU_GPU_BACKEND_H
#define WUBU_GPU_BACKEND_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "wubu_model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum WuBuGpuBackendKind {
    WUBU_GPU_NONE_CPU = 0,
    WUBU_GPU_CUDA = 1,
    WUBU_GPU_HIP = 2
} WuBuGpuBackendKind;

typedef struct WuBuGpuDeviceInfo {
    WuBuGpuBackendKind kind;
    int device_index;
    int device_count;
    char name[128];
    char vendor[64];
    size_t global_mem_bytes;
    int compute_major;
    int compute_minor;
    int multiprocessor_count;
    bool available;
    bool probed_via_runtime;
    bool probed_via_dlopen;
    char probe_library[64];
} WuBuGpuDeviceInfo;

typedef struct WuBuGpuBuffer {
    void *data;
    size_t bytes;
    WuBuGpuBackendKind kind;
    bool device_resident;
    bool host_mapped;
} WuBuGpuBuffer;

/* Runtime kernel parameters. Curvature c > 0, max_norm <= 0 disables the
 * Euclidean radius clamp, domain_eps <= 0 falls back to FLT_EPSILON, and every
 * block/tile size is caller supplied. */
typedef struct WuBuGpuBallConfig {
    float curvature;
    float max_norm;
    float domain_eps;
    unsigned int block_size;
} WuBuGpuBallConfig;

typedef struct WuBuGpuRmsNormConfig {
    float eps;
    unsigned int block_size;
} WuBuGpuRmsNormConfig;

typedef struct WuBuGpuGemmConfig {
    unsigned int tile_m;
    unsigned int tile_n;
    unsigned int tile_k;
} WuBuGpuGemmConfig;

/* G6 HPQ staged geodesic residual-VQ config. codebooks is [L, K, D] and every
 * knob (stages, codewords, dimension, curvature, ball cap) is caller supplied. */
typedef struct WuBuGpuHpqConfig {
    int L;
    int K;
    int D;
    float curvature;
    float cap;
    const float *codebooks;
} WuBuGpuHpqConfig;

typedef struct WuBuGpuBenchConfig {
    size_t batch;
    size_t dim;
    size_t iterations;
    float curvature;
    float max_norm;
    float domain_eps;
    float rmsnorm_eps;
    unsigned int block_size;
} WuBuGpuBenchConfig;

typedef struct WuBuGpuBenchResult {
    WuBuGpuBackendKind kind;
    char backend_name[32];
    double elapsed_ms;
    double gflops;
    double elements_per_sec;
    size_t elements_processed;
    size_t iterations;
    double checksum;
    bool ok;
} WuBuGpuBenchResult;

/* Real forward/backward dispatch step probe. Every numerical knob is supplied
 * by the caller (CLI/model config), never baked into the backend. */
typedef struct WuBuGpuStepConfig {
    size_t batch;
    size_t dim;
    size_t steps;
    float curvature;
    float max_norm;
    float domain_eps;
    float rmsnorm_eps;
    float lr;
    float input_scale;
    unsigned int block_size;
    uint64_t seed;
} WuBuGpuStepConfig;

typedef struct WuBuGpuStepResult {
    size_t steps;
    double initial_loss;
    double final_loss;
    double grad_norm;
    double max_bn2;
    bool finite;
    bool decreased;
    bool ok;
} WuBuGpuStepResult;

/* Real WuBuModel forward/backward training step executed through the active
 * dispatch backend. The synthetic `wubu_gpu_run_step` probe above is kept for
 * the standalone backend parity suite only; the production CLI drives this
 * path instead. Every numeric knob is caller supplied (model config + CLI);
 * adamw_cfg supplies the shared production AdamW hyperparameters and a NULL
 * pointer selects wubu_adamw_config_default(). */
typedef struct {
    size_t   seq_len;
    double   loss_before;
    double   loss_after;
    double   grad_norm;
    double   max_bn2;
    bool     finite;
    bool     decreased;
} WuBuGpuModelStepResult;

int wubu_gpu_model_train_step(WuBuModel *m, const uint8_t *tokens,
                              size_t n_tokens, size_t seq_len,
                              double lr, double grad_clip,
                              const WuBuAdamWConfig *adamw_cfg,
                              WuBuGpuModelStepResult *out);

/* Device-resident trainer: parameters, gradients, AdamW moments and the
 * sequence activations live on the GPU across steps. Only the token window is
 * staged host->device per step; loss/grad scalars return device->host. The
 * checkpoint format is unchanged (wubu_save/wubu_load), so a checkpoint
 * written after wubu_gpu_trainer_sync() is interchangeable with the CPU
 * trainer. Unsupported configurations fail with a reason instead of silently
 * running on the CPU. */
typedef struct WuBuGpuTrainer WuBuGpuTrainer;

typedef struct WuBuGpuTrainStats {
    size_t steps;              /* device training steps completed */
    size_t tokens;             /* tokens consumed on device */
    unsigned long long h2d_bytes; /* cumulative host->device staging */
    unsigned long long d2h_bytes; /* cumulative device->host staging */
    size_t device_bytes;       /* persistent device residency (params+state+acts) */
    bool on_device;            /* true when the last step executed on device */
    uint64_t attn_collapse_rows; /* attention entropy rows below floor (last fwd) */
    double attn_entropy;         /* mean per-head attention entropy (nats) */
    double attn_frob_uniformity; /* mean per-head Frobenius uniformity */
    double attn_entropy_min_head; /* smallest per-head mean entropy (nats) */
    uint32_t attn_entropy_heads;  /* per-head entries filled below */
    double attn_entropy_per_head[WUBU_BALL_ATTN_MAX_HEADS];
} WuBuGpuTrainStats;

/* Returns 1 when the active backend can train this model config on device,
 * 0 otherwise (and sets *reason when non-NULL). */
int wubu_gpu_trainer_supported(const WuBuModel *m, const char **reason);
/* Copies params/opt_m/opt_v to the device once. Returns NULL and sets *out_rc
 * (-2 backend unavailable, -3 config unsupported, -1 allocation failure). */
WuBuGpuTrainer *wubu_gpu_trainer_create(WuBuModel *m, int *out_rc);
int wubu_gpu_trainer_step(WuBuGpuTrainer *tr, const uint8_t *tokens,
                          size_t seq_len, double lr, double grad_clip,
                          const WuBuAdamWConfig *adamw_cfg,
                          WuBuGpuModelStepResult *out);
/* Accumulates gradients over `n_windows` consecutive `seq_len + 1` byte
 * sequences from `tokens` before performing one optimizer update. This is the
 * device equivalent of one batch x grad-accumulation step. */
int wubu_gpu_trainer_step_batch(WuBuGpuTrainer *tr, const uint8_t *tokens,
                                size_t n_windows, size_t seq_len,
                                double lr, double grad_clip,
                                const WuBuAdamWConfig *adamw_cfg,
                                WuBuGpuModelStepResult *out);
/* Post-update loss (`WuBuGpuModelStepResult.loss_after`) is a full extra
 * forward over the batch; the batched path skips it unless enabled here.
 * `wubu_gpu_trainer_step` always computes it. */
int wubu_gpu_trainer_set_recompute_loss(WuBuGpuTrainer *tr, int enabled);
/* Switch the Ball VAE bottleneck between the training reparameterization
 * (z = exp_0(log_0(mu) + sigma*eps)) and the deterministic bottleneck mean
 * z = mu used for eval/decode.  Off by default (sampling). */
int wubu_gpu_trainer_set_ball_vae_eval_mean(WuBuGpuTrainer *tr, int enabled);
/* Configure the WuBuMath conformal optimizer terms on the device trainer:
 * LR damping `(1 - c x^2)^exp` (exp <= 0 disables) and boundary-invariant
 * per-coordinate tangent clipping to `max_tangent_norm` (<= 0 disables). */
int wubu_gpu_trainer_set_conformal(WuBuGpuTrainer *tr, int conformal_lr,
                                   double conformal_lr_exp, int clip_boundary,
                                   double max_tangent_norm, double curvature,
                                   double conformal_lr_floor);
/* Copies device params/opt_m/opt_v back into the model (call before save). */
int wubu_gpu_trainer_sync(WuBuGpuTrainer *tr, WuBuModel *m);
/* Diagnostic hook: copies the device gradient of the last step to host. */
int wubu_gpu_trainer_copy_grad(WuBuGpuTrainer *tr, float *out, size_t n);
int wubu_gpu_trainer_stats(const WuBuGpuTrainer *tr, WuBuGpuTrainStats *out);
void wubu_gpu_trainer_destroy(WuBuGpuTrainer *tr);

#include "wubu_gpu_train_loop.h"

/* Detection and lifecycle. */
WuBuGpuBackendKind wubu_gpu_detect_device(WuBuGpuDeviceInfo *info);
/* Select the live dispatch backend from "auto"|"cpu"|"cuda"|"rocm" (also
 * accepts "hip"). Returns 0 on success, -1 for an unknown backend, -2 when the
 * requested backend is unavailable in this build/host, and -3 for an invalid
 * device index. On success the choice becomes the active dispatch backend. */
int wubu_gpu_select_backend(const char *request, int device_index,
                            WuBuGpuDeviceInfo *out_info);
WuBuGpuBackendKind wubu_gpu_active_kind(void);
const char *wubu_gpu_backend_name(WuBuGpuBackendKind kind);
int wubu_gpu_global_init(void);
void wubu_gpu_global_shutdown(void);

/* Host/device memory buffer abstraction. */
int wubu_gpu_buffer_alloc(WuBuGpuBuffer *buf, size_t bytes, bool device_resident);
int wubu_gpu_buffer_free(WuBuGpuBuffer *buf);
int wubu_gpu_buffer_write(WuBuGpuBuffer *buf, const void *src, size_t bytes);
int wubu_gpu_buffer_read(void *dst, const WuBuGpuBuffer *buf, size_t bytes);
void *wubu_gpu_buffer_host_ptr(WuBuGpuBuffer *buf);

/* Batched Poincare-ball kernels (row layout [batch, dim]). */
int wubu_gpu_mobius_add_f32(const WuBuGpuBallConfig *cfg,
                            const float *u, const float *v, float *out,
                            size_t batch, size_t dim);
int wubu_gpu_expmap0_f32(const WuBuGpuBallConfig *cfg,
                         const float *v, float *out, size_t batch, size_t dim);
int wubu_gpu_logmap0_f32(const WuBuGpuBallConfig *cfg,
                         const float *y, float *out, size_t batch, size_t dim);
int wubu_gpu_expmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                             const float *v, const float *dy, float *dv,
                             float *dc_out, size_t batch, size_t dim);
int wubu_gpu_logmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                             const float *y, const float *dy, float *dy_out,
                             float *dc_out, size_t batch, size_t dim);
int wubu_gpu_poincare_dist_f32(const WuBuGpuBallConfig *cfg,
                               const float *x, const float *y, float *out,
                               size_t batch, size_t dim);

/* G6 HPQ staged geodesic residual-VQ encode/decode (row layout [n, D]). */
int wubu_gpu_hpq_encode_f32(const WuBuGpuHpqConfig *cfg, const float *pts,
                            int n_vecs, int *codes);
int wubu_gpu_hpq_decode_f32(const WuBuGpuHpqConfig *cfg, const int *codes,
                            int n_vecs, float *pts);

/* Single-token hyperbolic KV decode: scores softmax(-d_c(q,k)/tau) over
 * n_slots cached keys and returns the weighted gyromidpoint of the values.
 * Arrays are [n_slots, n_heads, d_head]; out is [n_heads, d_head]. */
int wubu_gpu_hyp_kv_attend_f32(const float *q, const float *k, const float *v,
                               size_t n_slots, size_t n_heads, size_t d_head,
                               float curvature, float tau,
                               float *out, float *out_bn2);
/* Number of dispatched hyperbolic KV decode calls (CPU oracle + CUDA kernel).
 * Used by the live-path wiring gate; the counter only ever increases. */
unsigned long wubu_gpu_hyp_kv_attend_calls(void);

/* RMSNorm forward and backward. dw is accumulated (must be pre-zeroed). */
int wubu_gpu_rmsnorm_f32(const WuBuGpuRmsNormConfig *cfg,
                         const float *x, const float *weight, float *out,
                         float *rrms_out, size_t batch, size_t dim);
int wubu_gpu_rmsnorm_bwd_f32(const WuBuGpuRmsNormConfig *cfg,
                             const float *x, const float *weight,
                             const float *rrms, const float *dy,
                             float *dx, float *dw, size_t batch, size_t dim);

/* Row-major GEMM: C = alpha * op(A) @ op(B) + beta * C. */
int wubu_gpu_gemm_f32(const WuBuGpuGemmConfig *cfg,
                      float alpha, float beta,
                      bool transpose_a, bool transpose_b,
                      const float *A, const float *B, float *C,
                      size_t M, size_t N, size_t K,
                      size_t lda, size_t ldb, size_t ldc);

/* Real throughput micro-benchmark over the batched kernels. */
int wubu_gpu_self_bench(const WuBuGpuBenchConfig *cfg, WuBuGpuBenchResult *out);

/* Execute real forward/backward steps through the dispatch path (Poincare
 * expmap, RMSNorm, GEMM and their backward kernels) and report loss/bn2. */
int wubu_gpu_run_step(const WuBuGpuStepConfig *cfg, WuBuGpuStepResult *out);

#if defined(WUBU_USE_CUDA) && defined(WUBU_USE_HIP)
#error "Compile with at most one of WUBU_USE_CUDA and WUBU_USE_HIP"
#endif

#if defined(WUBU_USE_CUDA)
int wubu_cuda_device_count(int *out_count);
int wubu_cuda_describe_device(int index, WuBuGpuDeviceInfo *info);
int wubu_cuda_buffer_alloc(void **ptr, size_t bytes);
void wubu_cuda_buffer_free(void *ptr);
int wubu_cuda_memcpy_h2d(void *dst, const void *src, size_t bytes);
int wubu_cuda_memcpy_d2h(void *dst, const void *src, size_t bytes);
int wubu_cuda_mobius_add_f32(const WuBuGpuBallConfig *cfg,
                             const float *u, const float *v, float *out,
                             size_t batch, size_t dim);
int wubu_cuda_ball_memory_dist(const float *pts, const float *query,
                              uint32_t n, uint32_t dim, float c,
                              float *out_dist);
int wubu_cuda_expmap0_f32(const WuBuGpuBallConfig *cfg,
                          const float *v, float *out, size_t batch, size_t dim);
int wubu_cuda_logmap0_f32(const WuBuGpuBallConfig *cfg,
                          const float *y, float *out, size_t batch, size_t dim);
int wubu_cuda_expmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                              const float *v, const float *dy, float *dv,
                              float *dc_out, size_t batch, size_t dim);
int wubu_cuda_logmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                              const float *y, const float *dy, float *dy_out,
                              float *dc_out, size_t batch, size_t dim);
int wubu_cuda_poincare_dist_f32(const WuBuGpuBallConfig *cfg,
                                const float *x, const float *y, float *out,
                                size_t batch, size_t dim);
int wubu_cuda_hpq_encode_f32(const WuBuGpuHpqConfig *cfg, const float *pts,
                             int n_vecs, int *codes);
int wubu_cuda_hpq_decode_f32(const WuBuGpuHpqConfig *cfg, const int *codes,
                             int n_vecs, float *pts);
int wubu_cuda_rmsnorm_f32(const WuBuGpuRmsNormConfig *cfg,
                          const float *x, const float *weight, float *out,
                          float *rrms_out, size_t batch, size_t dim);
int wubu_cuda_rmsnorm_bwd_f32(const WuBuGpuRmsNormConfig *cfg,
                              const float *x, const float *weight,
                              const float *rrms, const float *dy,
                              float *dx, float *dw, size_t batch, size_t dim);
int wubu_cuda_gemm_f32(const WuBuGpuGemmConfig *cfg,
                       float alpha, float beta,
                       bool transpose_a, bool transpose_b,
                       const float *A, const float *B, float *C,
                       size_t M, size_t N, size_t K,
                       size_t lda, size_t ldb, size_t ldc);
void wubu_cuda_sync(void);

/* Device-resident trainer hooks (see wubu_gpu_trainer_* above). */
int wubu_cuda_trainer_config_supported(const WuBuConfig *cfg, const char **reason);
WuBuGpuTrainer *wubu_cuda_trainer_create(WuBuModel *m, int *out_rc);
int wubu_cuda_trainer_step(WuBuGpuTrainer *tr, const uint8_t *tokens,
                           size_t seq_len, double lr, double grad_clip,
                           const WuBuAdamWConfig *adamw_cfg,
                           WuBuGpuModelStepResult *out);
int wubu_cuda_trainer_step_batch(WuBuGpuTrainer *tr, const uint8_t *tokens,
                                 size_t n_windows, size_t seq_len,
                                 double lr, double grad_clip,
                                 const WuBuAdamWConfig *adamw_cfg,
                                 WuBuGpuModelStepResult *out);
int wubu_cuda_trainer_set_after_loss(WuBuGpuTrainer *tr, int enabled);
int wubu_cuda_trainer_set_ball_vae_eval_mean(WuBuGpuTrainer *tr, int enabled);
int wubu_cuda_trainer_set_conformal(WuBuGpuTrainer *tr, int conformal_lr,
                                    double conformal_lr_exp, int clip_boundary,
                                    double max_tangent_norm, double curvature,
                                    double conformal_lr_floor);
int wubu_cuda_trainer_sync(WuBuGpuTrainer *tr, WuBuModel *m);
int wubu_cuda_trainer_copy_grad(WuBuGpuTrainer *tr, float *out, size_t n);
int wubu_cuda_trainer_stats(const WuBuGpuTrainer *tr, WuBuGpuTrainStats *out);
void wubu_cuda_trainer_destroy(WuBuGpuTrainer *tr);
#endif

#if defined(WUBU_USE_HIP)
int wubu_hip_device_count(int *out_count);
int wubu_hip_describe_device(int index, WuBuGpuDeviceInfo *info);
int wubu_hip_buffer_alloc(void **ptr, size_t bytes);
void wubu_hip_buffer_free(void *ptr);
int wubu_hip_memcpy_h2d(void *dst, const void *src, size_t bytes);
int wubu_hip_memcpy_d2h(void *dst, const void *src, size_t bytes);
int wubu_hip_mobius_add_f32(const WuBuGpuBallConfig *cfg,
                            const float *u, const float *v, float *out,
                            size_t batch, size_t dim);
int wubu_hip_expmap0_f32(const WuBuGpuBallConfig *cfg,
                         const float *v, float *out, size_t batch, size_t dim);
int wubu_hip_logmap0_f32(const WuBuGpuBallConfig *cfg,
                         const float *y, float *out, size_t batch, size_t dim);
int wubu_hip_expmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                             const float *v, const float *dy, float *dv,
                             float *dc_out, size_t batch, size_t dim);
int wubu_hip_logmap0_bwd_f32(const WuBuGpuBallConfig *cfg,
                             const float *y, const float *dy, float *dy_out,
                             float *dc_out, size_t batch, size_t dim);
int wubu_hip_poincare_dist_f32(const WuBuGpuBallConfig *cfg,
                               const float *x, const float *y, float *out,
                               size_t batch, size_t dim);
int wubu_hip_rmsnorm_f32(const WuBuGpuRmsNormConfig *cfg,
                         const float *x, const float *weight, float *out,
                         float *rrms_out, size_t batch, size_t dim);
int wubu_hip_rmsnorm_bwd_f32(const WuBuGpuRmsNormConfig *cfg,
                             const float *x, const float *weight,
                             const float *rrms, const float *dy,
                             float *dx, float *dw, size_t batch, size_t dim);
int wubu_hip_gemm_f32(const WuBuGpuGemmConfig *cfg,
                      float alpha, float beta,
                      bool transpose_a, bool transpose_b,
                      const float *A, const float *B, float *C,
                      size_t M, size_t N, size_t K,
                      size_t lda, size_t ldb, size_t ldc);
void wubu_hip_sync(void);
#endif

#ifdef __cplusplus
}
#endif

#endif /* WUBU_GPU_BACKEND_H */

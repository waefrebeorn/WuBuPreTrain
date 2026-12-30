/*
 * wubu_opt.h -- WaefreBeorn's WuBuMath Optimizers & Stabilization Primitives.
 *
 * Directly grounded in WuBuMath:
 *   1. Holographic Gradient Decomposition (lean/WubuProofs/HolographicOptimizer.lean):
 *        g = q * 2*pi + r,  q in Z,  r in (-pi, pi]
 *      Lossless integer-winding + bounded-phase accumulator surviving weight death.
 *   2. Conformal-Aware Hyperbolic Gradient Clipping (src/math/wubu_hclip.c):
 *        clips Euclidean grad g_E at x in B_c^d by Riemannian tangent norm
 *        ||g_R||_x = ||g_E||_E / lambda_c(x) <= max_norm.
 *   3. Warmup + Cosine, WSD (Warmup-Stable-Decay), and 1-sqrt Cooldown LR Schedules.
 *   4. Adaptive EMA Gradient-Norm Spike Clipping (ZClip).
 *   5. Newton-Schulz Polar Orthogonalization for Hybrid Muon 2D Matrix Updates.
 */
#ifndef WUBU_OPT_H
#define WUBU_OPT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define WUBU_PI   3.14159265358979323846264338327950288
#define WUBU_2PI  6.28318530717958647692528676655900577

typedef enum {
    WUBU_LR_COSINE         = 0,
    WUBU_LR_WSD            = 1,
    WUBU_LR_ONE_MINUS_SQRT = 2
} WuBuLrSchedule;

typedef enum {
    WUBU_OPT_ADAMW = 0,
    WUBU_OPT_MUON  = 1,
    WUBU_OPT_RIEMANN_MUON = 2,
    WUBU_OPT_MP2S = 3
} WuBuOptType;

/* Holographic gradient cell: exact value = q * 2*pi + r, r in (-pi, pi] */
typedef struct {
    int64_t q;
    double  r;
} WuBuHoloGrad;

/* Adaptive EMA gradient-norm spike clipper (ZClip). */
typedef struct {
    double   ema_mean;
    double   ema_var;
    double   alpha;       /* EMA smoothing factor in (0, 1), e.g. 0.97 */
    double   z_thresh;    /* z-score threshold above mean, e.g. 2.5 (<=0 disables) */
    uint64_t steps;
    uint64_t clipped_steps;
} WuBuZClipState;

void   wubu_holo_decompose(double g, int64_t *out_q, double *out_r);
void   wubu_holo_zero(WuBuHoloGrad *acc, size_t n);
void   wubu_holo_add(WuBuHoloGrad *acc, double g);
double wubu_holo_reconstruct(const WuBuHoloGrad *acc);

/* Conformal-aware hyperbolic tangent-norm gradient clipping (wubu_hclip.c).
 * Returns the pre-clip Riemannian norm ||g_R||_x. */
double wubu_hclip_tangent(double c, const double *x, double *euc_grad, size_t d, double max_riem_norm);

/* Linear warmup + cosine annealing LR schedule (wubu_lr_schedule.c). */
double wubu_lr_warmup_cosine(int step, int warmup_steps, int total_steps, double lr_max, double lr_min);

/* Warmup-Stable-Decay (WSD) endless-pretraining LR schedule.
 * If anneal_only is true, runs a pure cosine decay from lr_max to lr_max*min_lr_ratio over total_steps.
 * If decay_frac <= 0.0 and !anneal_only, stays flat at lr_max after warmup for continuous streaming. */
double wubu_lr_wsd(int step, int total_steps,
                   double warmup_frac, double decay_frac,
                   double lr_max, double min_lr_ratio,
                   bool anneal_only);

/* Warmup + Stable + (1 - sqrt(progress)) cooldown LR schedule (W2500-0599). */
double wubu_lr_one_minus_sqrt(int step, int total_steps,
                              double warmup_frac, double decay_frac,
                              double lr_max, double min_lr_ratio,
                              bool anneal_only);

/* Initialize adaptive ZClip state. */
void wubu_zclip_init(WuBuZClipState *st, double z_thresh, double alpha);

/* Observe current global gradient norm and return multiplicative clip scale in (0, 1].
 * Updates EMA mean/variance using the post-clip norm to stay robust against spikes. */
double wubu_zclip_scale(WuBuZClipState *st, double gnorm);

/* Newton-Schulz polar orthogonalization in-place on row-major G (rows x cols):
 *   X <- G / (||G||_F + eps)
 *   for steps: A = X X^T; X <- a X + (b A + c A^2) X
 * Uses AVX2+FMA / AVX-512F tiled GEMM via wubu_tiled_gemm. Returns 0 on success, -1 on alloc/arg error. */
int wubu_newton_schulz5(float *G, size_t rows, size_t cols,
                        int steps, double a, double b, double c, double eps);


/* Per-step Polar Express optimal quintic Newton-Schulz orthogonalization (W2500-0503). */
int wubu_newton_schulz_polar_express(float *G, size_t rows, size_t cols, int steps, double eps);

/* Higham coupled Newton-Schulz inverse square root for SPD A (n x n):
 * returns P = A^{-1/2} in FP64. Fail-closed on empty/non-finite/non-SPD input.
 * Used by the MP-2S two-sided Kronecker preconditioner refresh. */
int wubu_ns_inv_sqrt(const double *A, size_t n, double *out, int iters, double tol);

/* Cautious Optimizer sign-agreement mask (W2500-0515):
 * Zeroes coordinates where update[i] and grad[i] disagree in sign, rescaling by n / max(1, active).
 * Returns fraction of surviving coordinates in [0, 1]. */
double wubu_cautious_mask_apply(float *update, const double *grad, size_t n);

/* NorMuon per-row variance normalization after orthogonalization (W2500-0514).
 * row_var has length 'rows' (initialized to 0 on first call). */
void wubu_normuon_row_normalize(float *G, float *row_var, size_t rows, size_t cols,
                                double beta2, double eps);

/* Norm-aware MuonIO per-row RMS scaling for embeddings and lm_head (W2500-0519). */
void wubu_muon_io_scale(float *update, size_t rows, size_t cols, double max_row_rms);

/* Wave 4B: Gram Newton-Schulz on small min(r,c)^2 Gram matrix + safe Frobenius guard (W2500-0502, W2500-0505). */
int wubu_newton_schulz_gram(float *G, size_t rows, size_t cols,
                            int steps, double a, double b, double c, double eps);


/* Wave 5B optimizer & Newton-Schulz stability primitives (W2500-0501, 0504, 0506, 0510, 0513, 0517, 0522) */
int    wubu_ns_steps_for_aspect(size_t rows, size_t cols);
int    wubu_ns_gram_f64_accum(const float *A, size_t rows, size_t cols,
                              bool gram_right, float *out_gram);
int    wubu_ns_orient_gram_f64(const float *A, size_t rows, size_t cols,
                               bool *out_gram_right, float *out_gram);
int    wubu_newton_schulz_quintic_auto(float *G, size_t rows, size_t cols, double eps);
void   wubu_muon_pre_ns_decay(float *param, size_t n, double lr, double wd);
double wubu_contra_muon_project(float *grad, const float *mom, size_t n, double beta_contra);
double wubu_spectral_norm_power_iter(const float *W, size_t rows, size_t cols, int iters);

/* Wave 6B Muon / Newton-Schulz diagnostics & small-matrix kernels (W2500-0516, 0518, 0523, 0530) */
double wubu_ns_orthogonality_residual(const float *G, size_t rows, size_t cols);
double wubu_muon_effective_lr_accum(double acc, double lr, size_t rows, size_t cols, const float *u);
int    wubu_newton_schulz_small_sym(float *G, size_t n, int steps, double a, double b, double c);
double wubu_ns_spectral_clamp(float *G, size_t rows, size_t cols, double spec_cap);

/* Built-in optimizer/Newton-Schulz self-test; returns number of failures. */
int    wubu_opt_selftest(void);

#endif /* WUBU_OPT_H */

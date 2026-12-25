#include "wubu_opt.h"
#include "wubu_space.h"
#include "wubu_tiling.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void wubu_holo_decompose(double g, int64_t *out_q, double *out_r)
{
    double qf = floor((g + WUBU_PI) / WUBU_2PI);
    int64_t q = (int64_t)qf;
    double r  = g - (double)q * WUBU_2PI;
    if (out_q) *out_q = q;
    if (out_r) *out_r = r;
}

void wubu_holo_zero(WuBuHoloGrad *acc, size_t n)
{
    if (!acc || n == 0) return;
    memset(acc, 0, n * sizeof(WuBuHoloGrad));
}

void wubu_holo_add(WuBuHoloGrad *acc, double g)
{
    int64_t dq = 0;
    double  dr = 0.0;
    wubu_holo_decompose(g, &dq, &dr);
    acc->q += dq;
    acc->r += dr;
    /* Re-wrap remainder into (-pi, pi] while conserving exact sum q*2*pi + r */
    if (acc->r > WUBU_PI || acc->r <= -WUBU_PI) {
        int64_t carry = 0;
        double  rem   = 0.0;
        wubu_holo_decompose(acc->r, &carry, &rem);
        acc->q += carry;
        acc->r  = rem;
    }
}

double wubu_holo_reconstruct(const WuBuHoloGrad *acc)
{
    return (double)acc->q * WUBU_2PI + acc->r;
}

double wubu_hclip_tangent(double c, const double *x, double *euc_grad, size_t d, double max_riem_norm)
{
    double lam = wubu_conformal_factor(c, x, d);
    double g_euc_norm = sqrt(wubu_vec_norm_sq(euc_grad, d));
    /* Since g_R = g_E / lam^2 and ||v||_x = lam * ||v||_E, we have ||g_R||_x = ||g_E||_E / lam */
    double riem_norm = g_euc_norm / lam;
    if (riem_norm > max_riem_norm && riem_norm > 1e-12) {
        double scale = max_riem_norm / riem_norm;
        for (size_t i = 0; i < d; i++) euc_grad[i] *= scale;
    }
    return riem_norm;
}

double wubu_lr_warmup_cosine(int step, int warmup_steps, int total_steps, double lr_max, double lr_min)
{
    if (warmup_steps > 0 && step < warmup_steps) {
        return lr_max * (double)(step + 1) / (double)warmup_steps;
    }
    int decay_steps = total_steps - warmup_steps;
    if (decay_steps <= 0) return lr_max;
    double progress = (double)(step - warmup_steps) / (double)decay_steps;
    if (progress < 0.0) progress = 0.0;
    if (progress > 1.0) progress = 1.0;
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + cos(WUBU_PI * progress));
}

double wubu_lr_wsd(int step, int total_steps,
                   double warmup_frac, double decay_frac,
                   double lr_max, double min_lr_ratio,
                   bool anneal_only)
{
    if (min_lr_ratio < 0.0) min_lr_ratio = 0.0;
    if (min_lr_ratio > 1.0) min_lr_ratio = 1.0;
    double lr_min = lr_max * min_lr_ratio;

    if (total_steps <= 0) return lr_max;
    if (step < 0) step = 0;

    if (anneal_only) {
        double progress = (total_steps > 1) ? ((double)step / (double)(total_steps - 1)) : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + cos(WUBU_PI * progress));
    }

    if (warmup_frac < 0.0) warmup_frac = 0.0;
    if (warmup_frac > 1.0) warmup_frac = 1.0;
    if (decay_frac  < 0.0) decay_frac  = 0.0;
    if (decay_frac  > 1.0) decay_frac  = 1.0;

    int w_steps = (warmup_frac > 0.0) ? (int)floor(warmup_frac * (double)total_steps + 0.5) : 0;
    if (w_steps > total_steps) w_steps = total_steps;

    int d_steps = (decay_frac > 0.0) ? (int)floor(decay_frac * (double)total_steps + 0.5) : 0;
    if (d_steps > total_steps - w_steps) d_steps = total_steps - w_steps;

    if (w_steps > 0 && step < w_steps) {
        return lr_max * (double)(step + 1) / (double)w_steps;
    }

    int decay_start = total_steps - d_steps;
    if (d_steps > 0 && step >= decay_start) {
        double progress = (d_steps > 1) ? ((double)(step - decay_start) / (double)(d_steps - 1)) : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + cos(WUBU_PI * progress));
    }

    return lr_max;
}

double wubu_lr_one_minus_sqrt(int step, int total_steps,
                              double warmup_frac, double decay_frac,
                              double lr_max, double min_lr_ratio,
                              bool anneal_only)
{
    if (min_lr_ratio < 0.0) min_lr_ratio = 0.0;
    if (min_lr_ratio > 1.0) min_lr_ratio = 1.0;
    double lr_min = lr_max * min_lr_ratio;

    if (total_steps <= 0) return lr_max;
    if (step < 0) step = 0;

    if (anneal_only) {
        double progress = (total_steps > 1) ? ((double)step / (double)(total_steps - 1)) : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;
        double factor = 1.0 - sqrt(progress);
        return lr_min + (lr_max - lr_min) * factor;
    }

    if (warmup_frac < 0.0) warmup_frac = 0.0;
    if (warmup_frac > 1.0) warmup_frac = 1.0;
    if (decay_frac  < 0.0) decay_frac  = 0.0;
    if (decay_frac  > 1.0) decay_frac  = 1.0;

    int w_steps = (warmup_frac > 0.0) ? (int)floor(warmup_frac * (double)total_steps + 0.5) : 0;
    if (w_steps > total_steps) w_steps = total_steps;

    int d_steps = (decay_frac > 0.0) ? (int)floor(decay_frac * (double)total_steps + 0.5) : 0;
    if (d_steps > total_steps - w_steps) d_steps = total_steps - w_steps;

    if (w_steps > 0 && step < w_steps) {
        return lr_max * (double)(step + 1) / (double)w_steps;
    }

    int decay_start = total_steps - d_steps;
    if (d_steps > 0 && step >= decay_start) {
        double progress = (d_steps > 1) ? ((double)(step - decay_start) / (double)(d_steps - 1)) : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;
        double factor = 1.0 - sqrt(progress);
        return lr_min + (lr_max - lr_min) * factor;
    }

    return lr_max;
}

void wubu_zclip_init(WuBuZClipState *st, double z_thresh, double alpha)
{
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->z_thresh = z_thresh;
    st->alpha    = (alpha > 0.0 && alpha < 1.0) ? alpha : 0.97;
}

double wubu_zclip_scale(WuBuZClipState *st, double gnorm)
{
    if (!st || st->z_thresh <= 0.0 || !(gnorm > 0.0) || !isfinite(gnorm)) return 1.0;
    if (st->steps == 0u) {
        st->ema_mean = gnorm;
        st->ema_var  = 0.0;
        st->steps    = 1u;
        return 1.0;
    }
    double scale = 1.0;
    double std   = sqrt(st->ema_var > 1e-12 ? st->ema_var : 1e-12);
    double cap   = st->ema_mean + st->z_thresh * std;
    if (st->steps >= 5u && gnorm > cap && cap > 1e-9) {
        scale = cap / gnorm;
        st->clipped_steps++;
    }
    double eff = gnorm * scale;
    double a   = st->alpha;
    double diff = eff - st->ema_mean;
    st->ema_mean = a * st->ema_mean + (1.0 - a) * eff;
    st->ema_var  = a * st->ema_var  + (1.0 - a) * diff * diff;
    st->steps++;
    return scale;
}

int wubu_newton_schulz5(float *G, size_t rows, size_t cols,
                        int steps, double a, double b, double c, double eps)
{
    if (!G || rows == 0u || cols == 0u || steps < 0) return -1;
    if (steps == 0) return 0;

    const size_t total = rows * cols;
    double norm2 = 0.0;
    for (size_t i = 0; i < total; i++) {
        double v = (double)G[i];
        norm2 += v * v;
    }
    if (!isfinite(norm2) || norm2 <= 1e-30) return 0;

    const double inv_norm = 1.0 / (sqrt(norm2) + (eps > 0.0 ? eps : 1e-7));
    const bool transposed = (rows > cols);
    const size_t m = transposed ? cols : rows; /* m <= n */
    const size_t n = transposed ? rows : cols;

    const size_t mn = m * n;
    const size_t mm = m * m;
    float *buf = (float *)malloc((2u * mn + 3u * mm) * sizeof(float));
    if (!buf) return -1;

    float *X     = buf;
    float *X_new = X + mn;
    float *A     = X_new + mn;
    float *A2    = A + mm;
    float *B     = A2 + mm;

    if (transposed) {
        for (size_t r = 0; r < rows; r++) {
            for (size_t k = 0; k < cols; k++) {
                X[k * rows + r] = (float)((double)G[r * cols + k] * inv_norm);
            }
        }
    } else {
        for (size_t i = 0; i < total; i++) {
            X[i] = (float)((double)G[i] * inv_norm);
        }
    }

    WuBuTileConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.max_scratch_bytes = 64u * 1024u;
    tcfg.order = WUBU_TILE_Z_ORDER;
    for (int it = 0; it < steps; it++) {
        /* A = X X^T (m x m) */
        wubu_tiled_gemm(m, m, n, X, false, X, true, A, false, &tcfg, NULL);
        /* A2 = A A (m x m) */
        wubu_tiled_gemm(m, m, m, A, false, A, false, A2, false, &tcfg, NULL);
        /* B = b * A + c * A2 (m x m) */
        for (size_t i = 0; i < mm; i++) {
            B[i] = (float)(b * (double)A[i] + c * (double)A2[i]);
        }
        /* X_new = B X + a X (m x n) */
        wubu_tiled_gemm(m, n, m, B, false, X, false, X_new, false, &tcfg, NULL);
        for (size_t i = 0; i < mn; i++) {
            X_new[i] = (float)(a * (double)X[i] + (double)X_new[i]);
        }
        float *tmp = X;
        X = X_new;
        X_new = tmp;
    }

    if (transposed) {
        for (size_t r = 0; r < rows; r++) {
            for (size_t k = 0; k < cols; k++) {
                G[r * cols + k] = X[k * rows + r];
            }
        }
    } else {
        memcpy(G, X, total * sizeof(float));
    }

    free(buf);
    return 0;
}

/* Polar Express 5-step per-iteration optimal quintic NS coefficients (W2500-0503). */
static const double k_polar_express_abc[5][3] = {
    { 8.28721201814563,  -23.595886519098837, 17.300387312530933 },
    { 4.107059111542203,  -2.9478499167379106, 0.5448431082926601 },
    { 3.9486908534822946, -2.908902115962949,  0.5518191394370137 },
    { 3.3184196573706015, -2.488488024314874,  0.51004894012372   },
    { 2.300652019954817,  -1.6689039845747493, 0.4188073119525673 }
};

int wubu_newton_schulz_polar_express(float *G, size_t rows, size_t cols, int steps, double eps)
{
    if (!G || rows == 0u || cols == 0u || steps < 0) return -1;
    if (steps == 0) return 0;

    const size_t total = rows * cols;
    double norm2 = 0.0;
    for (size_t i = 0; i < total; i++) {
        double v = (double)G[i];
        norm2 += v * v;
    }
    if (norm2 <= 1e-30) return 0;

    /* Polar Express scales initial X by 1 / (1.02 * ||G||_F + eps) for spectral-radius safety */
    const double inv_norm = 1.0 / (1.02 * sqrt(norm2) + (eps > 0.0 ? eps : 1e-7));
    const bool transposed = (rows > cols);
    const size_t m = transposed ? cols : rows;
    const size_t n = transposed ? rows : cols;
    const size_t mn = m * n;
    const size_t mm = m * m;

    float *buf = (float *)wubu_aligned_alloc(64u, (2u * mn + 3u * mm) * sizeof(float));
    if (!buf) return -1;

    float *X     = buf;
    float *X_new = X + mn;
    float *A     = X_new + mn;
    float *A2    = A + mm;
    float *B     = A2 + mm;

    if (transposed) {
        for (size_t r = 0; r < rows; r++) {
            for (size_t k = 0; k < cols; k++) {
                X[k * rows + r] = (float)((double)G[r * cols + k] * inv_norm);
            }
        }
    } else {
        for (size_t i = 0; i < total; i++) {
            X[i] = (float)((double)G[i] * inv_norm);
        }
    }

    WuBuTileConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.max_scratch_bytes = 64u * 1024u;
    tcfg.order = WUBU_TILE_Z_ORDER;

    for (int it = 0; it < steps; it++) {
        int tbl_idx = (it < 5) ? it : 4;
        const float af = (float)k_polar_express_abc[tbl_idx][0];
        const float bf = (float)k_polar_express_abc[tbl_idx][1];
        const float cf = (float)k_polar_express_abc[tbl_idx][2];

        wubu_tiled_gemm(m, m, n, X, false, X, true, A, false, &tcfg, NULL);
        wubu_tiled_gemm(m, m, m, A, false, A, false, A2, false, &tcfg, NULL);
        for (size_t i = 0; i < mm; i++) {
            B[i] = bf * A[i] + cf * A2[i];
        }
        wubu_tiled_gemm(m, n, m, B, false, X, false, X_new, false, &tcfg, NULL);
        for (size_t i = 0; i < mn; i++) {
            X_new[i] = af * X[i] + X_new[i];
        }
        float *tmp = X;
        X = X_new;
        X_new = tmp;
    }

    if (transposed) {
        for (size_t r = 0; r < rows; r++) {
            for (size_t k = 0; k < cols; k++) {
                G[r * cols + k] = X[k * rows + r];
            }
        }
    } else {
        memcpy(G, X, total * sizeof(float));
    }

    wubu_aligned_free(buf);
    return 0;
}

double wubu_cautious_mask_apply(float *update, const double *grad, size_t n)
{
    if (!update || !grad || n == 0u) return 1.0;
    size_t active = 0u;
    for (size_t i = 0; i < n; i++) {
        if ((double)update[i] * grad[i] > 0.0) {
            active++;
        } else {
            update[i] = 0.0f;
        }
    }
    if (active == 0u) return 0.0;
    float scale = (float)((double)n / (double)active);
    /* Cap scale at 4.0f to prevent amplifying tiny active subsets */
    if (scale > 4.0f) scale = 4.0f;
    for (size_t i = 0; i < n; i++) {
        update[i] *= scale;
    }
    return (double)active / (double)n;
}

void wubu_normuon_row_normalize(float *G, float *row_var, size_t rows, size_t cols,
                                double beta2, double eps)
{
    if (!G || !row_var || rows == 0u || cols == 0u) return;
    if (beta2 < 0.0 || beta2 >= 1.0) beta2 = 0.95;
    if (eps <= 0.0) eps = 1e-8;

    double sum_var = 0.0;
    for (size_t r = 0; r < rows; r++) {
        const float *row = G + r * cols;
        double ms = 0.0;
        for (size_t c = 0; c < cols; c++) {
            double v = (double)row[c];
            ms += v * v;
        }
        ms /= (double)cols;
        double v_new = (row_var[r] > 0.0f)
            ? (beta2 * (double)row_var[r] + (1.0 - beta2) * ms)
            : ms;
        row_var[r] = (float)v_new;
        sum_var += v_new;
    }
    double global_rms = sqrt(sum_var / (double)rows + eps);
    for (size_t r = 0; r < rows; r++) {
        double r_rms = sqrt((double)row_var[r] + eps);
        float scale = (float)(global_rms / r_rms);
        float *row = G + r * cols;
        for (size_t c = 0; c < cols; c++) {
            row[c] *= scale;
        }
    }
}

/* Gram Newton-Schulz on the small square Gram matrix G_small = X X^T (W2500-0502, W2500-0505).
 * Avoids O(max^2) work on rectangular matrices by iterating the polynomial directly on the
 * m x m Gram matrix (m = min(rows, cols)) and applying the resulting inverse-sqrt factor once. */
int wubu_newton_schulz_gram(float *G, size_t rows, size_t cols,
                            int steps, double a, double b, double c, double eps)
{
    if (!G || rows == 0u || cols == 0u || steps < 0) return -1;
    if (steps == 0) return 0;

    const size_t total = rows * cols;
    double norm2 = 0.0;
    for (size_t i = 0; i < total; i++) {
        double v = (double)G[i];
        if (!isfinite(v)) return -1;
        norm2 += v * v;
    }
    if (!isfinite(norm2) || norm2 <= 1e-30) return 0;

    const double inv_norm = 1.0 / (sqrt(norm2) + (eps > 0.0 ? eps : 1e-7));
    const bool transposed = (rows > cols);
    const size_t m = transposed ? cols : rows;
    const size_t n = transposed ? rows : cols;
    const size_t mn = m * n;
    const size_t mm = m * m;

    /* Workspace: X (mn), Gram (mm), P (mm), A2 (mm), T (mm), Out (mn) */
    float *buf = (float *)malloc((2u * mn + 4u * mm) * sizeof(float));
    if (!buf) return -1;
    float *X    = buf;
    float *Out  = X + mn;
    float *Gram = Out + mn;
    float *P    = Gram + mm;
    float *A2   = P + mm;
    float *T    = A2 + mm;

    if (transposed) {
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                X[k * rows + r] = (float)((double)G[r * cols + k] * inv_norm);
    } else {
        for (size_t i = 0; i < total; i++) X[i] = (float)((double)G[i] * inv_norm);
    }

    WuBuTileConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.max_scratch_bytes = 48u * 1024u;
    tcfg.order = WUBU_TILE_Z_ORDER;

    /* Gram = X X^T (m x m), P = I_m */
    wubu_tiled_gemm(m, m, n, X, false, X, true, Gram, false, &tcfg, NULL);
    memset(P, 0, mm * sizeof(float));
    for (size_t i = 0; i < m; i++) P[i * m + i] = 1.0f;

    /* Quintic Gram iteration:
     *   S = a I + b Gram + c Gram^2
     *   P <- S * P
     *   Gram <- S * Gram * S   (stays m x m!) */
    for (int it = 0; it < steps; it++) {
        wubu_tiled_gemm(m, m, m, Gram, false, Gram, false, A2, false, &tcfg, NULL);
        for (size_t i = 0; i < mm; i++) {
            T[i] = (float)(b * (double)Gram[i] + c * (double)A2[i]);
        }
        for (size_t i = 0; i < m; i++) T[i * m + i] += (float)a;
        /* A2 = T * P; P = A2 */
        wubu_tiled_gemm(m, m, m, T, false, P, false, A2, false, &tcfg, NULL);
        memcpy(P, A2, mm * sizeof(float));
        /* A2 = T * Gram; Gram = A2 * T */
        wubu_tiled_gemm(m, m, m, T, false, Gram, false, A2, false, &tcfg, NULL);
        wubu_tiled_gemm(m, m, m, A2, false, T, false, Gram, false, &tcfg, NULL);
    }

    /* Final single rectangular multiply: Out = P * X (m x n) */
    wubu_tiled_gemm(m, n, m, P, false, X, false, Out, false, &tcfg, NULL);
    if (transposed) {
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                G[r * cols + k] = Out[k * rows + r];
    } else {
        memcpy(G, Out, total * sizeof(float));
    }
    free(buf);
    return 0;
}

void wubu_muon_io_scale(float *update, size_t rows, size_t cols, double max_row_rms)
{
    if (!update || rows == 0u || cols == 0u || max_row_rms <= 0.0) return;
    for (size_t r = 0; r < rows; r++) {
        float *row = update + r * cols;
        double ms = 0.0;
        for (size_t c = 0; c < cols; c++) {
            double v = (double)row[c];
            ms += v * v;
        }
        double rms = sqrt(ms / (double)cols + 1e-12);
        if (rms > max_row_rms) {
            float sc = (float)(max_row_rms / rms);
            for (size_t c = 0; c < cols; c++) row[c] *= sc;
        }
    }
}

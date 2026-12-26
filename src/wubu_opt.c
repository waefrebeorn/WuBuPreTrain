#include "wubu_opt.h"
#include "wubu_space.h"
#include "wubu_tiling.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Largest |q| that converts to int64_t without floating-point UB. */
static const double k_holo_max_q = 4611686018427387904.0; /* 2^62 */

void wubu_holo_decompose(double g, int64_t *out_q, double *out_r)
{
    int64_t q = 0;
    double  r = 0.0;
    if (isfinite(g) && fabs(g) < k_holo_max_q * WUBU_2PI) {
        double qf = floor((g + WUBU_PI) / WUBU_2PI);
        if (qf >= -k_holo_max_q && qf <= k_holo_max_q) {
            q = (int64_t)qf;
            r = g - (double)q * WUBU_2PI;
            /* Corridor is (-pi, pi]: floor lands on -pi for odd multiples. */
            if (r <= -WUBU_PI) {
                r += WUBU_2PI;
                q -= 1;
            } else if (r > WUBU_PI) {
                r -= WUBU_2PI;
                q += 1;
            }
            if (!isfinite(r)) {
                q = 0;
                r = 0.0;
            }
        }
    }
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
    if (!acc) return;
    int64_t dq = 0;
    double  dr = 0.0;
    wubu_holo_decompose(g, &dq, &dr);
    acc->q += dq;
    /* Compensated two-sum keeps low-order residual bits from the addition. */
    double sum  = acc->r + dr;
    double comp = (fabs(acc->r) >= fabs(dr))
        ? ((acc->r - sum) + dr)
        : ((dr - sum) + acc->r);
    sum += comp;
    if (!isfinite(sum)) {
        acc->r = 0.0;
        return;
    }
    /* Re-wrap remainder into (-pi, pi] while conserving q*2*pi + r. */
    if (sum > WUBU_PI || sum <= -WUBU_PI) {
        int64_t carry = 0;
        double  rem   = 0.0;
        wubu_holo_decompose(sum, &carry, &rem);
        acc->q += carry;
        acc->r  = rem;
    } else {
        acc->r = sum;
    }
}

double wubu_holo_reconstruct(const WuBuHoloGrad *acc)
{
    if (!acc || !isfinite(acc->r)) return 0.0;
    double value = fma((double)acc->q, WUBU_2PI, acc->r);
    return isfinite(value) ? value : 0.0;
}

/* Finite norm clamp + Euclidean/riemannian scale in one pass.
 * Returns the pre-clip Riemannian norm, or 0.0 after zeroing a malformed gradient. */
double wubu_hclip_tangent(double c, const double *x, double *euc_grad, size_t d, double max_riem_norm)
{
    if (!euc_grad || d == 0u) return 0.0;
    if (!isfinite(c) || !isfinite(max_riem_norm) || max_riem_norm < 0.0) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    if (!x) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    double g_norm2 = 0.0;
    for (size_t i = 0; i < d; i++) {
        if (!isfinite(x[i]) || !isfinite(euc_grad[i])) {
            memset(euc_grad, 0, d * sizeof(double));
            return 0.0;
        }
        g_norm2 += euc_grad[i] * euc_grad[i];
    }
    double lam = wubu_conformal_factor(c, x, d);
    if (!isfinite(lam) || lam <= 0.0) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    if (!isfinite(g_norm2)) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    double g_euc_norm = sqrt(g_norm2);
    /* Since ||g_R||_x = ||g_E||_E / lam. */
    double riem_norm = g_euc_norm / lam;
    if (!isfinite(riem_norm)) {
        memset(euc_grad, 0, d * sizeof(double));
        return 0.0;
    }
    if (riem_norm > max_riem_norm) {
        double scale = (riem_norm > 1e-12) ? (max_riem_norm / riem_norm) : 0.0;
        for (size_t i = 0; i < d; i++) euc_grad[i] *= scale;
    }
    return riem_norm;
}

double wubu_lr_warmup_cosine(int step, int warmup_steps, int total_steps, double lr_max, double lr_min)
{
    if (!isfinite(lr_max) || !isfinite(lr_min)) return 0.0;
    if (total_steps <= 0) return lr_max;
    if (step < 0) step = 0;
    if (warmup_steps < 0) warmup_steps = 0;
    if (warmup_steps > total_steps) warmup_steps = total_steps;
    if (warmup_steps > 0 && step < warmup_steps) {
        return lr_max * ((double)step + 1.0) / (double)warmup_steps;
    }
    int decay_steps = total_steps - warmup_steps;
    if (decay_steps <= 0) return lr_max;
    double progress = (double)(step - warmup_steps) / (double)decay_steps;
    if (progress < 0.0) progress = 0.0;
    if (progress > 1.0) progress = 1.0;
    double value = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + cos(WUBU_PI * progress));
    return isfinite(value) ? value : lr_min;
}

double wubu_lr_wsd(int step, int total_steps,
                   double warmup_frac, double decay_frac,
                   double lr_max, double min_lr_ratio,
                   bool anneal_only)
{
    if (!isfinite(lr_max) || !isfinite(min_lr_ratio)) return 0.0;
    if (!isfinite(warmup_frac)) warmup_frac = 0.0;
    if (!isfinite(decay_frac))  decay_frac  = 0.0;
    if (min_lr_ratio < 0.0) min_lr_ratio = 0.0;
    if (min_lr_ratio > 1.0) min_lr_ratio = 1.0;
    double lr_min = lr_max * min_lr_ratio;

    if (total_steps <= 0) return lr_max;
    if (step < 0) step = 0;

    if (anneal_only) {
        double progress = (total_steps > 1) ? ((double)step / (double)(total_steps - 1)) : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;
        double value = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + cos(WUBU_PI * progress));
        return isfinite(value) ? value : lr_min;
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
        return lr_max * ((double)step + 1.0) / (double)w_steps;
    }

    int decay_start = total_steps - d_steps;
    if (d_steps > 0 && step >= decay_start) {
        double progress = (d_steps > 1) ? ((double)(step - decay_start) / (double)(d_steps - 1)) : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;
        double value = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + cos(WUBU_PI * progress));
        return isfinite(value) ? value : lr_min;
    }

    return lr_max;
}

double wubu_lr_one_minus_sqrt(int step, int total_steps,
                              double warmup_frac, double decay_frac,
                              double lr_max, double min_lr_ratio,
                              bool anneal_only)
{
    if (!isfinite(lr_max) || !isfinite(min_lr_ratio)) return 0.0;
    if (!isfinite(warmup_frac)) warmup_frac = 0.0;
    if (!isfinite(decay_frac))  decay_frac  = 0.0;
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
        double value = lr_min + (lr_max - lr_min) * factor;
        return isfinite(value) ? value : lr_min;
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
        return lr_max * ((double)step + 1.0) / (double)w_steps;
    }

    int decay_start = total_steps - d_steps;
    if (d_steps > 0 && step >= decay_start) {
        double progress = (d_steps > 1) ? ((double)(step - decay_start) / (double)(d_steps - 1)) : 1.0;
        if (progress < 0.0) progress = 0.0;
        if (progress > 1.0) progress = 1.0;
        double factor = 1.0 - sqrt(progress);
        double value = lr_min + (lr_max - lr_min) * factor;
        return isfinite(value) ? value : lr_min;
    }

    return lr_max;
}

void wubu_zclip_init(WuBuZClipState *st, double z_thresh, double alpha)
{
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->z_thresh = isfinite(z_thresh) ? z_thresh : 0.0;
    st->alpha    = (isfinite(alpha) && alpha > 0.0 && alpha < 1.0) ? alpha : 0.97;
}

double wubu_zclip_scale(WuBuZClipState *st, double gnorm)
{
    if (!st || !(st->z_thresh > 0.0) || !(gnorm > 0.0) || !isfinite(gnorm)) return 1.0;
    if (!isfinite(st->alpha) || st->alpha <= 0.0 || st->alpha >= 1.0) st->alpha = 0.97;
    if (!isfinite(st->ema_mean) || !isfinite(st->ema_var) || st->ema_var < 0.0) {
        st->ema_mean = 0.0;
        st->ema_var  = 0.0;
        st->steps    = 0u;
    }
    if (st->steps == 0u) {
        st->ema_mean = gnorm;
        st->ema_var  = 0.0;
        st->steps    = 1u;
        return 1.0;
    }
    double scale = 1.0;
    double var_floor = 1e-12;
    double std   = sqrt(st->ema_var > var_floor ? st->ema_var : var_floor);
    double cap   = st->ema_mean + st->z_thresh * std;
    if (st->steps >= 5u && gnorm > cap && cap > 1e-9) {
        scale = cap / gnorm;
        if (!isfinite(scale) || scale < 0.0) scale = 0.0;
        if (scale > 1.0) scale = 1.0;
        st->clipped_steps++;
    }
    double eff = gnorm * scale;
    double a   = st->alpha;
    double diff = eff - st->ema_mean;
    st->ema_mean = a * st->ema_mean + (1.0 - a) * eff;
    st->ema_var  = a * st->ema_var  + (1.0 - a) * diff * diff;
    if (!isfinite(st->ema_mean) || !isfinite(st->ema_var) || st->ema_var < 0.0) {
        st->ema_mean = eff;
        st->ema_var  = 0.0;
    }
    st->steps++;
    return scale;
}

int wubu_newton_schulz5(float *G, size_t rows, size_t cols,
                        int steps, double a, double b, double c, double eps)
{
    if (!G || rows == 0u || cols == 0u || steps < 0) return -1;
    if (steps == 0) return 0;
    if (rows > SIZE_MAX / cols) return -1;

    /* Fall back to the canonical quintic coefficients on malformed input. */
    const double fallback_a = 3.4445, fallback_b = -4.7750, fallback_c = 2.0315;
    if (!isfinite(a) || !isfinite(b) || !isfinite(c)) {
        a = fallback_a;
        b = fallback_b;
        c = fallback_c;
    }
    if (!isfinite(eps) || eps < 0.0) eps = 0.0;
    const double eps_floor = 1e-7;
    const double tol = (eps > 1e-6) ? eps : 1e-6;

    const size_t total = rows * cols;
    double norm2 = 0.0;
    for (size_t i = 0; i < total; i++) {
        double v = (double)G[i];
        if (!isfinite(v)) return 0;
        norm2 += v * v;
    }
    if (!isfinite(norm2) || norm2 <= 1e-30) return 0;

    const double inv_norm = 1.0 / (sqrt(norm2) + (eps > eps_floor ? eps : eps_floor));
    const bool transposed = (rows > cols);
    const size_t m = transposed ? cols : rows; /* m <= n */
    const size_t n = transposed ? rows : cols;

    const size_t mn = m * n;
    const size_t mm = m * m;
    if (mn > SIZE_MAX / 2u || mm > SIZE_MAX / 3u ||
        (2u * mn + 3u * mm) > SIZE_MAX / sizeof(float)) return -1;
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
        /* Orthogonality residual ||A - I||_F / sqrt(m): early-exit once converged. */
        double res2 = 0.0;
        for (size_t i = 0; i < m; i++) {
            for (size_t j = 0; j < m; j++) {
                double d = (double)A[i * m + j] - ((i == j) ? 1.0 : 0.0);
                res2 += d * d;
            }
        }
        if (!isfinite(res2)) break;
        if (sqrt(res2 / (double)m) <= tol) break;
        /* A2 = A A (m x m) */
        wubu_tiled_gemm(m, m, m, A, false, A, false, A2, false, &tcfg, NULL);
        /* B = b * A + c * A2 (m x m) */
        for (size_t i = 0; i < mm; i++) {
            B[i] = (float)(b * (double)A[i] + c * (double)A2[i]);
        }
        /* X_new = B X + a X (m x n) */
        wubu_tiled_gemm(m, n, m, B, false, X, false, X_new, false, &tcfg, NULL);
        bool finite = true;
        for (size_t i = 0; i < mn; i++) {
            double v = a * (double)X[i] + (double)X_new[i];
            if (!isfinite(v)) { finite = false; break; }
            X_new[i] = (float)v;
        }
        if (!finite) break;
        float *tmp = X;
        X = X_new;
        X_new = tmp;
    }

    if (X != buf) {
        /* X may have been swapped; copy the active buffer back to G. */
        bool finite = true;
        for (size_t i = 0; i < total; i++) {
            if (!isfinite(X[i])) { finite = false; break; }
        }
        if (finite) {
            if (transposed) {
                for (size_t r = 0; r < rows; r++) {
                    for (size_t k = 0; k < cols; k++) {
                        G[r * cols + k] = X[k * rows + r];
                    }
                }
            } else {
                memcpy(G, X, total * sizeof(float));
            }
        }
    } else if (transposed) {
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
    if (!isfinite(norm2) || norm2 <= 1e-30) return 0;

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
        double u = (double)update[i];
        double g = grad[i];
        if (isfinite(u) && isfinite(g) && (u * g) > 0.0) {
            active++;
        } else {
            update[i] = 0.0f;
        }
    }
    if (active == 0u) return 0.0;
    float scale = (float)((double)n / (double)active);
    /* Cap scale at 4.0f to prevent amplifying tiny active subsets */
    if (!isfinite(scale) || scale > 4.0f) scale = 4.0f;
    for (size_t i = 0; i < n; i++) {
        update[i] *= scale;
    }
    return (double)active / (double)n;
}

void wubu_normuon_row_normalize(float *G, float *row_var, size_t rows, size_t cols,
                                double beta2, double eps)
{
    if (!G || !row_var || rows == 0u || cols == 0u) return;
    if (rows > SIZE_MAX / cols) return;
    if (!isfinite(beta2) || beta2 < 0.0 || beta2 >= 1.0) beta2 = 0.95;
    if (!isfinite(eps) || eps <= 0.0) eps = 1e-8;

    double sum_var = 0.0;
    for (size_t r = 0; r < rows; r++) {
        float *row = G + r * cols;
        double ms = 0.0;
        for (size_t c = 0; c < cols; c++) {
            double v = (double)row[c];
            if (!isfinite(v)) {
                row[c] = 0.0f;
                continue;
            }
            ms += v * v;
        }
        ms /= (double)cols;
        double prev = (isfinite((double)row_var[r]) && row_var[r] > 0.0f)
            ? (double)row_var[r] : 0.0;
        double v_new = (prev > 0.0) ? (beta2 * prev + (1.0 - beta2) * ms) : ms;
        if (!isfinite(v_new) || v_new < 0.0) v_new = 0.0;
        row_var[r] = (float)v_new;
        sum_var += v_new;
    }
    if (!isfinite(sum_var)) sum_var = 0.0;
    double global_rms = sqrt(sum_var / (double)rows + eps);
    if (!isfinite(global_rms) || global_rms <= 0.0) global_rms = sqrt(eps);
    for (size_t r = 0; r < rows; r++) {
        double r_rms = sqrt((double)row_var[r] + eps);
        float scale = (r_rms > 0.0) ? (float)(global_rms / r_rms) : 1.0f;
        float *row = G + r * cols;
        for (size_t c = 0; c < cols; c++) {
            row[c] *= scale;
        }
    }
}

/* Gram Newton-Schulz on the small square Gram matrix G_small = X X^T (W2500-0502, W2500-0505).
 * Avoids O(max^2) work on rectangular matrices by iterating the polynomial directly on the
 * m x m Gram matrix (m = min(rows, cols)) and applying the resulting inverse-sqrt factor once. */
static int wubu_ns_gram_core(float *G, size_t rows, size_t cols,
                             int min_steps, int max_steps, double tol,
                             double a, double b, double c, double eps)
{
    if (!G || rows == 0u || cols == 0u || min_steps < 0 || max_steps < min_steps) return -1;
    if (max_steps == 0) return 0;
    if (rows > SIZE_MAX / cols) return -1;

    /* Fall back to the canonical quintic coefficients on malformed input. */
    if (!isfinite(a) || !isfinite(b) || !isfinite(c)) {
        a = 3.4445;
        b = -4.7750;
        c = 2.0315;
    }
    if (!isfinite(eps) || eps < 0.0) eps = 0.0;
    if (!isfinite(tol) || tol <= 0.0) tol = 1e-6;
    const double eps_floor = 1e-7;

    const size_t total = rows * cols;
    double norm2 = 0.0;
    for (size_t i = 0; i < total; i++) {
        double v = (double)G[i];
        if (!isfinite(v)) return -1;
        norm2 += v * v;
    }
    if (!isfinite(norm2) || norm2 <= 1e-30) return 0;

    const double inv_norm = 1.0 / (sqrt(norm2) + (eps > eps_floor ? eps : eps_floor));
    const bool transposed = (rows > cols);
    const size_t m = transposed ? cols : rows;
    const size_t n = transposed ? rows : cols;
    const size_t mn = m * n;
    const size_t mm = m * m;
    if (mn > SIZE_MAX / 2u || mm > SIZE_MAX / 4u ||
        (2u * mn + 4u * mm) > SIZE_MAX / sizeof(float)) return -1;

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
    for (int it = 0; it < max_steps; it++) {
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
        /* Measure orthogonality residual ||Gram - I||_F / sqrt(m). */
        double res2 = 0.0;
        for (size_t i = 0; i < m; i++) {
            for (size_t j = 0; j < m; j++) {
                double d = (double)Gram[i * m + j] - ((i == j) ? 1.0 : 0.0);
                res2 += d * d;
            }
        }
        if (!isfinite(res2)) break;
        if (it + 1 >= min_steps && sqrt(res2 / (double)m) <= tol) break;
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

int wubu_newton_schulz_gram(float *G, size_t rows, size_t cols,
                            int steps, double a, double b, double c, double eps)
{
    if (!G || rows == 0u || cols == 0u || steps < 0) return -1;
    const double tol = (isfinite(eps) && eps > 1e-6) ? eps : 1e-6;
    return wubu_ns_gram_core(G, rows, cols, steps, steps, tol, a, b, c, eps);
}

void wubu_muon_io_scale(float *update, size_t rows, size_t cols, double max_row_rms)
{
    if (!update || rows == 0u || cols == 0u || !(max_row_rms > 0.0) || !isfinite(max_row_rms)) return;
    if (rows > SIZE_MAX / cols) return;
    for (size_t r = 0; r < rows; r++) {
        float *row = update + r * cols;
        double ms = 0.0;
        for (size_t c = 0; c < cols; c++) {
            double v = (double)row[c];
            if (!isfinite(v)) {
                row[c] = 0.0f;
                continue;
            }
            ms += v * v;
        }
        double rms = sqrt(ms / (double)cols + 1e-12);
        if (!isfinite(rms)) {
            memset(row, 0, cols * sizeof(float));
            continue;
        }
        if (rms > max_row_rms) {
            float sc = (float)(max_row_rms / rms);
            if (!isfinite(sc)) sc = 0.0f;
            for (size_t c = 0; c < cols; c++) row[c] *= sc;
        }
    }
}

/* ============================================================================
 * Wave 5B: Optimizer & Newton-Schulz Stability (W2500-0501..0522)
 * ========================================================================== */

/* W2500-0506: Choose Newton-Schulz step count from matrix aspect ratio */
int wubu_ns_steps_for_aspect(size_t rows, size_t cols)
{
    if (rows == 0u || cols == 0u) return 5;
    size_t hi = (rows > cols) ? rows : cols;
    size_t lo = (rows < cols) ? rows : cols;
    double ratio = (double)hi / (double)lo;
    if (ratio <= 1.25) return 4;
    if (ratio <= 3.0)  return 5;
    return 6;
}

/* W2500-0522: Accumulate Newton-Schulz Gram product in float64 then cast to float */
int wubu_ns_gram_f64_accum(const float *A, size_t rows, size_t cols,
                           bool gram_right, float *out_gram)
{
    if (!A || !out_gram || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    const size_t total = rows * cols;
    for (size_t i = 0; i < total; i++) {
        if (!isfinite((double)A[i])) {
            size_t dim = gram_right ? cols : rows;
            memset(out_gram, 0, dim * dim * sizeof(float));
            return -1;
        }
    }
    if (gram_right) {
        /* G = A^T A  [cols x cols] */
        for (size_t i = 0; i < cols; i++) {
            for (size_t j = i; j < cols; j++) {
                double acc = 0.0;
                for (size_t r = 0; r < rows; r++) {
                    acc += (double)A[r * cols + i] * (double)A[r * cols + j];
                }
                if (!isfinite(acc)) {
                    memset(out_gram, 0, cols * cols * sizeof(float));
                    return -1;
                }
                float val = (float)acc;
                out_gram[i * cols + j] = val;
                out_gram[j * cols + i] = val;
            }
        }
    } else {
        /* G = A A^T  [rows x rows] */
        for (size_t i = 0; i < rows; i++) {
            const float *ri = A + i * cols;
            for (size_t j = i; j < rows; j++) {
                const float *rj = A + j * cols;
                double acc = 0.0;
                for (size_t k = 0; k < cols; k++) {
                    acc += (double)ri[k] * (double)rj[k];
                }
                if (!isfinite(acc)) {
                    memset(out_gram, 0, rows * rows * sizeof(float));
                    return -1;
                }
                float val = (float)acc;
                out_gram[i * rows + j] = val;
                out_gram[j * rows + i] = val;
            }
        }
    }
    return 0;
}

/* W2500-0504: Transpose-aware orientation picking smaller min(rows, cols)^2 Gram */
int wubu_ns_orient_gram_f64(const float *A, size_t rows, size_t cols,
                            bool *out_gram_right, float *out_gram)
{
    if (!A || !out_gram || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    bool right = (cols < rows);
    if (out_gram_right) *out_gram_right = right;
    return wubu_ns_gram_f64_accum(A, rows, cols, right, out_gram);
}

/* W2500-0501: Quintic 5-step (aspect-aware) Newton-Schulz polar iteration helper */
int wubu_newton_schulz_quintic_auto(float *G, size_t rows, size_t cols, double eps)
{
    if (!G || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    const size_t total = rows * cols;
    for (size_t i = 0; i < total; i++) {
        if (!isfinite((double)G[i])) return -1;
    }
    if (!isfinite(eps) || eps < 0.0) eps = 0.0;
    /* Aspect-aware budget with residual-driven early exit. */
    int steps = wubu_ns_steps_for_aspect(rows, cols);
    return wubu_ns_gram_core(G, rows, cols, steps, steps, 1e-3,
                             3.4445, -4.7750, 2.0315, eps);
}

/* W2500-0510: Decoupled weight decay applied to Muon parameters before NS step */
void wubu_muon_pre_ns_decay(float *param, size_t n, double lr, double wd)
{
    if (!param || n == 0u || lr <= 0.0 || wd <= 0.0) return;
    double factor = 1.0 - lr * wd;
    if (factor < 0.0) factor = 0.0;
    for (size_t i = 0; i < n; i++) {
        param[i] = (float)((double)param[i] * factor);
    }
}

/* W2500-0513: Contra-Muon subtraction of component parallel to momentum (leaves orthogonal) */
double wubu_contra_muon_project(float *grad, const float *mom, size_t n, double beta_contra)
{
    if (!grad || !mom || n == 0u) return 0.0;
    double b = (beta_contra < 0.0) ? 0.0 : (beta_contra > 1.0 ? 1.0 : beta_contra);
    double dot = 0.0, m2 = 0.0, g2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double g = (double)grad[i], m = (double)mom[i];
        dot += g * m;
        m2  += m * m;
        g2  += g * g;
    }
    if (m2 < 1e-18 || g2 < 1e-18) return 0.0;
    double coef = b * (dot / m2);
    for (size_t i = 0; i < n; i++) {
        grad[i] = (float)((double)grad[i] - coef * (double)mom[i]);
    }
    return dot / sqrt(m2 * g2);
}

/* W2500-0517: Power-iteration estimate of per-matrix spectral norm for Muon LR scaling */
double wubu_spectral_norm_power_iter(const float *W, size_t rows, size_t cols, int iters)
{
    if (!W || rows == 0u || cols == 0u) return 0.0;
    int n_it = (iters > 0) ? iters : 6;
    double *u = (double *)malloc(rows * sizeof(double));
    double *v = (double *)malloc(cols * sizeof(double));
    if (!u || !v) { free(u); free(v); return 0.0; }

    /* Deterministic non-degenerate init */
    double vn = 0.0;
    for (size_t j = 0; j < cols; j++) {
        v[j] = 1.0 / (double)(j + 1u);
        vn += v[j] * v[j];
    }
    vn = sqrt(vn);
    if (vn > 0.0) for (size_t j = 0; j < cols; j++) v[j] /= vn;

    double sigma = 0.0;
    for (int it = 0; it < n_it; it++) {
        double un = 0.0;
        for (size_t r = 0; r < rows; r++) {
            double acc = 0.0;
            const float *wr = W + r * cols;
            for (size_t c = 0; c < cols; c++) acc += (double)wr[c] * v[c];
            u[r] = acc;
            un += acc * acc;
        }
        sigma = sqrt(un);
        if (sigma < 1e-18) break;
        for (size_t r = 0; r < rows; r++) u[r] /= sigma;

        double vnorm = 0.0;
        for (size_t c = 0; c < cols; c++) {
            double acc = 0.0;
            for (size_t r = 0; r < rows; r++) acc += (double)W[r * cols + c] * u[r];
            v[c] = acc;
            vnorm += acc * acc;
        }
        vnorm = sqrt(vnorm);
        if (vnorm < 1e-18) break;
        for (size_t c = 0; c < cols; c++) v[c] /= vnorm;
        sigma = vnorm;
    }
    free(u);
    free(v);
    return sigma;
}

/* ============================================================================
 * Wave 6B Muon / Newton-Schulz diagnostics & small-matrix kernels
 * ========================================================================== */

/* W2500-0516: orthogonality residual ||G^T G - I||_F / sqrt(min) (or G G^T) */
double wubu_ns_orthogonality_residual(const float *G, size_t rows, size_t cols)
{
    if (!G || rows == 0u || cols == 0u) return 0.0;
    size_t m = (rows < cols) ? rows : cols;
    double *A = (double *)calloc(m * m, sizeof(double));
    if (!A) return 0.0;
    if (rows >= cols) {
        for (size_t i = 0; i < cols; i++) {
            for (size_t j = 0; j < cols; j++) {
                double acc = 0.0;
                for (size_t r = 0; r < rows; r++)
                    acc += (double)G[r * cols + i] * (double)G[r * cols + j];
                A[i * cols + j] = acc;
            }
        }
    } else {
        for (size_t i = 0; i < rows; i++) {
            for (size_t j = 0; j < rows; j++) {
                double acc = 0.0;
                for (size_t c = 0; c < cols; c++)
                    acc += (double)G[i * cols + c] * (double)G[j * cols + c];
                A[i * rows + j] = acc;
            }
        }
    }
    double res = 0.0;
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < m; j++) {
            double d = A[i * m + j] - ((i == j) ? 1.0 : 0.0);
            res += d * d;
        }
    }
    free(A);
    return sqrt(res / (double)m);
}

/* W2500-0518: Muon effective learning rate accumulator C_T */
double wubu_muon_effective_lr_accum(double acc, double lr, size_t rows, size_t cols, const float *u)
{
    if (!u || rows == 0u || cols == 0u) return acc;
    double n2 = 0.0;
    const size_t n = rows * cols;
    for (size_t i = 0; i < n; i++) n2 += (double)u[i] * (double)u[i];
    double norm = sqrt(n2);
    if (norm < 1e-12) return acc;
    return acc + lr * sqrt((double)rows * (double)cols) / norm;
}

/* W2500-0523: explicit stack-path Newton-Schulz for small square matrices (n <= 8) */
int wubu_newton_schulz_small_sym(float *G, size_t n, int steps, double a, double b, double c)
{
    if (!G || n == 0u || n > 8u || steps < 0) return -1;
    if (steps == 0) return 0;
    double n2 = 0.0;
    for (size_t i = 0; i < n * n; i++) {
        double v = (double)G[i];
        n2 += v * v;
    }
    if (!isfinite(n2) || n2 <= 1e-30) return 0;
    float Xb[64], Xnb[64], A[64], A2[64], Bb[64];
    float *X = Xb, *Xn = Xnb;
    double inv = 1.0 / sqrt(n2);
    for (size_t i = 0; i < n * n; i++) X[i] = (float)((double)G[i] * inv);
    for (int it = 0; it < steps; it++) {
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double acc = 0.0;
                for (size_t k = 0; k < n; k++) acc += (double)X[i * n + k] * (double)X[j * n + k];
                A[i * n + j] = (float)acc;
            }
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double acc = 0.0;
                for (size_t k = 0; k < n; k++) acc += (double)A[i * n + k] * (double)A[k * n + j];
                A2[i * n + j] = (float)acc;
            }
        for (size_t i = 0; i < n * n; i++) Bb[i] = (float)(b * (double)A[i] + c * (double)A2[i]);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                double acc = 0.0;
                for (size_t k = 0; k < n; k++) acc += (double)Bb[i * n + k] * (double)X[k * n + j];
                Xn[i * n + j] = (float)(a * (double)X[i * n + j] + acc);
            }
        float *tmp = X; X = Xn; Xn = tmp;
    }
    memcpy(G, X, n * n * sizeof(float));
    return 0;
}

/* W2500-0530: post-NS spectral-norm clamp with configurable ceiling */
double wubu_ns_spectral_clamp(float *G, size_t rows, size_t cols, double spec_cap)
{
    if (!G || rows == 0u || cols == 0u) return 0.0;
    double sv = wubu_spectral_norm_power_iter(G, rows, cols, 8);
    if (spec_cap > 0.0 && sv > spec_cap) {
        float scale = (float)(spec_cap / sv);
        for (size_t i = 0; i < rows * cols; i++) G[i] *= scale;
    }
    return sv;
}

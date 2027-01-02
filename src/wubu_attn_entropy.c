#include "wubu_model.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

/* Attention entropy collapse telemetry for the live CPU trainer. The counter
 * is reset by the trainer and drained into WuBuTrainStats / the summary line. */
static _Atomic uint64_t g_wubu_attn_collapse_rows = 0ULL;

void wubu_model_attn_collapse_reset(void)
{
    atomic_store(&g_wubu_attn_collapse_rows, 0ULL);
}
uint64_t wubu_model_attn_collapse_rows(void)
{
    return atomic_load(&g_wubu_attn_collapse_rows);
}
void wubu_model_attn_collapse_add(uint64_t n)
{
    atomic_fetch_add(&g_wubu_attn_collapse_rows, n);
}

/* Resolve the attention entropy floor: >0 absolute nats, <0 auto = 0.1*log(W)
 * (fraction of the maximum possible causal-window entropy), 0 disables. */
double wubu_attn_entropy_floor_eff(const WuBuConfig *cfg)
{
    if (!cfg) return 0.0;
    double f = (double)cfg->attn_entropy_floor;
    if (f < 0.0) {
        double w = (cfg->attn_window > 1u) ? (double)cfg->attn_window : 2.0;
        f = 0.10 * log(w);
    }
    return (f > 0.0) ? f : 0.0;
}

/* ---- Per-head mean attention entropy accumulator (JSONL telemetry) ------ */
static pthread_mutex_t g_wubu_attn_ent_lock = PTHREAD_MUTEX_INITIALIZER;
static double g_wubu_attn_ent_sum = 0.0;
static double g_wubu_attn_ent_head_sum[WUBU_BALL_ATTN_MAX_HEADS];
static size_t g_wubu_attn_ent_head_rows[WUBU_BALL_ATTN_MAX_HEADS];
static size_t g_wubu_attn_ent_rows = 0;
static double g_wubu_attn_ent_min_head = 0.0;
static bool   g_wubu_attn_ent_min_valid = false;

void wubu_attn_entropy_telemetry_reset(void)
{
    pthread_mutex_lock(&g_wubu_attn_ent_lock);
    g_wubu_attn_ent_sum = 0.0;
    memset(g_wubu_attn_ent_head_sum, 0, sizeof(g_wubu_attn_ent_head_sum));
    memset(g_wubu_attn_ent_head_rows, 0, sizeof(g_wubu_attn_ent_head_rows));
    g_wubu_attn_ent_rows = 0;
    g_wubu_attn_ent_min_head = 0.0;
    g_wubu_attn_ent_min_valid = false;
    pthread_mutex_unlock(&g_wubu_attn_ent_lock);
}

void wubu_attn_entropy_telemetry_add(double mean, const double *per_head,
                                     uint32_t n_heads, size_t rows)
{
    if (rows == 0u || !per_head || n_heads == 0u) return;
    if (n_heads > WUBU_BALL_ATTN_MAX_HEADS) n_heads = WUBU_BALL_ATTN_MAX_HEADS;
    pthread_mutex_lock(&g_wubu_attn_ent_lock);
    g_wubu_attn_ent_sum += mean * (double)rows;
    g_wubu_attn_ent_rows += rows;
    for (uint32_t h = 0; h < n_heads; h++) {
        double hv = per_head[h];
        if (!isfinite(hv)) continue;
        g_wubu_attn_ent_head_sum[h] += hv * (double)rows;
        /* Row-weighted like the global mean so ragged/partial windows
         * weight per-head and overall telemetry identically. */
        g_wubu_attn_ent_head_rows[h] += rows;
        if (!g_wubu_attn_ent_min_valid || hv < g_wubu_attn_ent_min_head) {
            g_wubu_attn_ent_min_head = hv;
            g_wubu_attn_ent_min_valid = true;
        }
    }
    pthread_mutex_unlock(&g_wubu_attn_ent_lock);
}

double wubu_attn_entropy_telemetry_mean(void)
{
    pthread_mutex_lock(&g_wubu_attn_ent_lock);
    double out = (g_wubu_attn_ent_rows > 0u)
               ? (g_wubu_attn_ent_sum / (double)g_wubu_attn_ent_rows) : 0.0;
    pthread_mutex_unlock(&g_wubu_attn_ent_lock);
    return out;
}

double wubu_attn_entropy_telemetry_min_head(void)
{
    pthread_mutex_lock(&g_wubu_attn_ent_lock);
    double out = g_wubu_attn_ent_min_valid ? g_wubu_attn_ent_min_head : 0.0;
    pthread_mutex_unlock(&g_wubu_attn_ent_lock);
    return out;
}

double wubu_attn_entropy_telemetry_head_mean(uint32_t h)
{
    if (h >= WUBU_BALL_ATTN_MAX_HEADS) return 0.0;
    pthread_mutex_lock(&g_wubu_attn_ent_lock);
    double out = (g_wubu_attn_ent_head_rows[h] > 0u)
               ? (g_wubu_attn_ent_head_sum[h] /
                  (double)g_wubu_attn_ent_head_rows[h]) : 0.0;
    pthread_mutex_unlock(&g_wubu_attn_ent_lock);
    return out;
}

size_t wubu_attn_entropy_telemetry_rows(void)
{
    pthread_mutex_lock(&g_wubu_attn_ent_lock);
    size_t out = g_wubu_attn_ent_rows;
    pthread_mutex_unlock(&g_wubu_attn_ent_lock);
    return out;
}

/* ---- sigmaReparam spectral cap on live W_q/W_k -------------------------- */
/* Uses the WuBuMath specnorm power iteration (wubu_spectral_norm_power_iter,
 * the C11 port of WuBuMath/src/math/wubu_specnorm.c:22-78). Applied as a
 * per-step projected cap after the optimizer update, so the forward/backward
 * paths consume ordinary weights with exact gradients and zero extra cost. */
double wubu_attn_specnorm_scale(const float *W, size_t rows, size_t cols,
                                uint32_t iters, double sigma_cap)
{
    if (!W || rows == 0u || cols == 0u) return 0.0;
    if (!(sigma_cap > 0.0)) return 1.0;
    int n_it = (iters > 0u) ? (int)iters : 8;
    double sigma = wubu_spectral_norm_power_iter(W, rows, cols, n_it);
    if (!isfinite(sigma) || sigma <= sigma_cap || sigma <= 1e-10) return 1.0;
    return sigma_cap / sigma;
}

double wubu_attn_specnorm_project(float *W, size_t rows, size_t cols,
                                  uint32_t iters, double sigma_cap)
{
    if (!W || rows == 0u || cols == 0u) return 0.0;
    double scale = wubu_attn_specnorm_scale(W, rows, cols, iters, sigma_cap);
    if (scale < 1.0) {
        size_t n = rows * cols;
        for (size_t i = 0; i < n; i++) W[i] = (float)((double)W[i] * scale);
    }
    return scale;
}

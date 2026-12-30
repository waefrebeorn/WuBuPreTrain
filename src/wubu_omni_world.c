/*
 * wubu_omni_world.c -- Self-contained Omni world modeling implementation.
 * Pure C11, libc + libm only. See include/wubu_omni_world.h for the gap map.
 */
#include "wubu_omni_world.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define WORLD_X86_SIMD 1
#include <immintrin.h>
#define WORLD_TARGET_AVX2   __attribute__((target("avx2,fma")))
#define WORLD_TARGET_AVX512 __attribute__((target("avx512f,fma")))
#else
#define WORLD_X86_SIMD 0
#define WORLD_TARGET_AVX2
#define WORLD_TARGET_AVX512
#endif

/* Numerical guards only; every behavioral knob is a WuBuWorldCfg field. */
#define WORLD_NUMERIC_FLOOR 1e-12
#define WORLD_BALL_EPS      1e-6
#define WORLD_ALIGN_BYTES   64u

/* Tick-bounded stack scratch size; larger dims fall back to aligned heap. */
#define WORLD_STACK_DIM     256u

/* ═══════════════════════════════════════════════════════════════════════════
 * Small internal helpers
 * ═══════════════════════════════════════════════════════════════════════════ */

static double world_vec_norm(const double *x, size_t dim)
{
    return sqrt(wubu_world_norm_sq(x, dim));
}

static double world_softplus(double value)
{
    if (value > 0.0) return value + log1p(exp(-value));
    return log1p(exp(value));
}

static double world_clamp(double value, double lo, double hi)
{
    if (value < lo) return lo;
    if (value > hi) return hi;
    return value;
}

/* Finite-value, curvature, and alignment guards shared by the lift path. */
static int world_vec_finite(const double *x, size_t dim)
{
    if (!x) return 0;
    for (size_t i = 0; i < dim; i++) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

static double world_finite_or(double value, double fallback)
{
    return isfinite(value) ? value : fallback;
}

static double world_curvature_clamped(double c, double floor_c)
{
    floor_c = world_finite_or(floor_c, 0.0);
    if (floor_c < 0.0) floor_c = 0.0;
    c = world_finite_or(c, floor_c);
    if (c < floor_c) c = floor_c;
    return c;
}

/* Modified Gram-Schmidt row projection: keeps learned alignments orthonormal. */
static int world_orthonormalize_rows(double *matrix, size_t dim)
{
    if (!matrix || dim == 0) return -1;
    for (size_t i = 0; i < dim; i++) {
        double *row = matrix + i * dim;
        for (size_t j = 0; j < i; j++) {
            const double *prev = matrix + j * dim;
            double dot = 0.0;
            for (size_t k = 0; k < dim; k++) dot += row[k] * prev[k];
            if (!isfinite(dot)) return -1;
            for (size_t k = 0; k < dim; k++) row[k] -= dot * prev[k];
        }
        double nsq = 0.0;
        for (size_t k = 0; k < dim; k++) {
            if (!isfinite(row[k])) return -1;
            nsq += row[k] * row[k];
        }
        if (!(nsq > WORLD_NUMERIC_FLOOR)) return -1;
        double inv = 1.0 / sqrt(nsq);
        if (!isfinite(inv)) return -1;
        for (size_t k = 0; k < dim; k++) row[k] *= inv;
    }
    return 0;
}

static void world_matvec_scalar(const double *matrix, const double *vec,
                                double *out, size_t dim)
{
    for (size_t i = 0; i < dim; i++) {
        const double *row = matrix + i * dim;
        double acc = 0.0;
        for (size_t j = 0; j < dim; j++) acc += row[j] * vec[j];
        out[i] = acc;
    }
}

#if WORLD_X86_SIMD
static int world_simd_level(void)
{
    static int level = -1;
    if (level < 0) {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2"))
            level = 2;
        else if (__builtin_cpu_supports("avx2"))
            level = 1;
        else
            level = 0;
    }
    return level;
}

WORLD_TARGET_AVX2
static void world_matvec_avx2(const double *matrix, const double *vec,
                              double *out, size_t dim)
{
    for (size_t i = 0; i < dim; i++) {
        const double *row = matrix + i * dim;
        __m256d acc = _mm256_setzero_pd();
        size_t j = 0;
        for (; j + 4 <= dim; j += 4) {
            acc = _mm256_fmadd_pd(_mm256_loadu_pd(row + j),
                                  _mm256_loadu_pd(vec + j), acc);
        }
        double lanes[4];
        _mm256_storeu_pd(lanes, acc);
        double sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        for (; j < dim; j++) sum += row[j] * vec[j];
        out[i] = sum;
    }
}

WORLD_TARGET_AVX512
static void world_matvec_avx512(const double *matrix, const double *vec,
                                double *out, size_t dim)
{
    for (size_t i = 0; i < dim; i++) {
        const double *row = matrix + i * dim;
        __m512d acc = _mm512_setzero_pd();
        size_t j = 0;
        for (; j + 8 <= dim; j += 8) {
            acc = _mm512_fmadd_pd(_mm512_loadu_pd(row + j),
                                  _mm512_loadu_pd(vec + j), acc);
        }
        double sum = _mm512_reduce_add_pd(acc);
        for (; j < dim; j++) sum += row[j] * vec[j];
        out[i] = sum;
    }
}
#endif

static void world_matvec(const double *matrix, const double *vec,
                         double *out, size_t dim)
{
#if WORLD_X86_SIMD
    int level = world_simd_level();
    if (level >= 2) {
        world_matvec_avx512(matrix, vec, out, dim);
        return;
    }
    if (level == 1) {
        world_matvec_avx2(matrix, vec, out, dim);
        return;
    }
#endif
    world_matvec_scalar(matrix, vec, out, dim);
}

static double *world_scratch_alloc(size_t count)
{
    size_t bytes = count * sizeof(double);
    if (bytes == 0) return NULL;
    size_t aligned = ((bytes + WORLD_ALIGN_BYTES - 1u) / WORLD_ALIGN_BYTES) *
                     WORLD_ALIGN_BYTES;
    return (double *)aligned_alloc(WORLD_ALIGN_BYTES, aligned);
}

static int world_softmax(const double *logits, size_t n, double *probs)
{
    if (!logits || !probs || n == 0) return -1;
    double max_logit = logits[0];
    for (size_t i = 1; i < n; i++) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    double total = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = exp(logits[i] - max_logit);
        probs[i] = e;
        total += e;
    }
    if (total <= WORLD_NUMERIC_FLOOR) {
        double uniform = 1.0 / (double)n;
        for (size_t i = 0; i < n; i++) probs[i] = uniform;
        return 0;
    }
    for (size_t i = 0; i < n; i++) probs[i] /= total;
    return 0;
}

static double world_radial_depth(double c, const double *x, size_t dim)
{
    double norm = world_vec_norm(x, dim);
    if (c <= 0.0) return norm;
    double sc = sqrt(c);
    double q = sc * norm;
    if (q >= 1.0) q = 1.0 - 1e-12;
    if (q <= 0.0) return 0.0;
    return (2.0 / sc) * atanh(q);
}

static const WuBuWorldModalityBall *world_find_ball(const WuBuWorldTree *tree,
                                                    WuBuWorldModality mod)
{
    if (!tree) return NULL;
    for (size_t i = 0; i < tree->n_balls; i++) {
        if (tree->balls[i].modality == mod) return &tree->balls[i];
    }
    return NULL;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Configuration
 * ═══════════════════════════════════════════════════════════════════════════ */

const char *wubu_world_modality_name(WuBuWorldModality mod)
{
    switch (mod) {
    case WUBU_WORLD_MOD_TEXT:   return "text";
    case WUBU_WORLD_MOD_IMAGE:  return "image";
    case WUBU_WORLD_MOD_ZEPHYR: return "zephyr";
    case WUBU_WORLD_MOD_AUDIO:  return "audio";
    case WUBU_WORLD_MOD_VIDEO:  return "video";
    case WUBU_WORLD_MOD_ACTION: return "action";
    default:                    return "unknown";
    }
}

void wubu_world_default_cfg(WuBuWorldCfg *cfg, size_t dim)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = dim ? dim : 1u;

    cfg->parent_curvature     = 1.0;
    cfg->parent_radius_scale  = 1.0;

    cfg->target_chi           = 0.6;
    cfg->chi_max              = 0.92;
    cfg->chi_weight           = 1.0;
    cfg->chi_penalty_scale    = 4.0;

    cfg->angular_weight       = 1.0;
    cfg->radial_weight        = 1.0;
    cfg->radial_base_margin   = 0.15;
    cfg->radial_slope         = 1.0;

    cfg->hierarchy_margin     = 0.2;
    cfg->hierarchy_weight     = 1.0;

    cfg->flicker_weight       = 1.0;
    cfg->temporal_context_frames = 2u;
    cfg->temporal_context_decay  = 0.5;
    cfg->transport_velocity_gate = 0.6;

    cfg->siglip_temperature   = 0.5;
    cfg->siglip_bias          = 0.0;
    cfg->contrastive_weight   = 1.0;

    cfg->prototype_temperature = 0.25;
    cfg->prototype_ema         = 0.2;
    cfg->dropout_rate          = 0.2;
    cfg->reconstruction_weight = 1.0;
    cfg->dropout_seed          = 0x9E3779B97F4A7C15ULL;

    cfg->gyro_gate_visual      = 1.0;
    cfg->gyro_gate_audio       = 1.0;
    cfg->gyro_gate_action      = 1.0;

    cfg->attn_same_scale       = 1.0;
    cfg->attn_cross_scale      = 1.5;

    cfg->uncertainty_temperature = 0.25;

    cfg->loop_step             = 0.15;
    cfg->loop_inject_weight    = 1.0;

    cfg->gradnorm_alpha        = 1.0;
    cfg->gradnorm_target       = 1.0;
    cfg->gradnorm_ema          = 0.9;

    cfg->adaln_eps             = 1e-6;
    cfg->conflict_threshold    = 0.0;
    cfg->conflict_gate         = 0.5;

    /* Golden ratio from first principles (no baked manifold constant). */
    const double phi = (1.0 + sqrt(5.0)) * 0.5;
    const double inv_phi = 1.0 / phi;

    double curvatures[WUBU_WORLD_MAX_MODALITIES] = {
        0.80, 1.00, 1.20, 1.10, 0.90, 1.30
    };
    double radii[WUBU_WORLD_MAX_MODALITIES] = {
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0
    };
    double floors[WUBU_WORLD_MAX_MODALITIES] = {
        0.05, 0.05, 0.08, 0.06, 0.05, 0.10
    };

    for (size_t m = 0; m < WUBU_WORLD_MAX_MODALITIES; m++) {
        WuBuWorldModalityCfg *mc = &cfg->modality[m];
        mc->curvature          = curvatures[m];
        mc->curvature_min      = floors[m];
        mc->curvature_lr_scale = 1.0;
        mc->shell_ratio        = inv_phi;
        mc->tangent_beta_raw   = 0.0;
        mc->tangent_beta_min   = 0.25;
        mc->tangent_beta_max   = 1.75;
        mc->radius_scale       = radii[m];
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Core Poincare ball geometry
 * ═══════════════════════════════════════════════════════════════════════════ */

double wubu_world_norm_sq(const double *x, size_t dim)
{
    double sum = 0.0;
    if (!x) return 0.0;
    for (size_t i = 0; i < dim; i++) sum += x[i] * x[i];
    return sum;
}

double wubu_world_dot(const double *x, const double *y, size_t dim)
{
    double sum = 0.0;
    if (!x || !y) return 0.0;
    for (size_t i = 0; i < dim; i++) sum += x[i] * y[i];
    return sum;
}

double wubu_world_conformal(double c, const double *x, size_t dim)
{
    double denom = 1.0 - c * wubu_world_norm_sq(x, dim);
    if (denom < WORLD_NUMERIC_FLOOR) denom = WORLD_NUMERIC_FLOOR;
    return 2.0 / denom;
}

void wubu_world_project(double c, double eps, double *x, size_t dim)
{
    if (!x || dim == 0 || c <= 0.0) return;
    if (eps <= 0.0) eps = WORLD_BALL_EPS;
    double nsq = wubu_world_norm_sq(x, dim);
    double max_norm = sqrt((1.0 - eps) / c);
    double max_nsq = max_norm * max_norm;
    if (nsq > max_nsq && nsq > 0.0) {
        double scale = max_norm / sqrt(nsq);
        for (size_t i = 0; i < dim; i++) x[i] *= scale;
    }
}

void wubu_world_exp_zero(double c, const double *v, double *out, size_t dim)
{
    if (!v || !out || dim == 0) return;
    if (c <= 0.0) {
        memcpy(out, v, dim * sizeof(double));
        return;
    }
    double norm = world_vec_norm(v, dim);
    double sc = sqrt(c);
    double q = sc * norm;
    double factor;
    if (q < 1e-8) {
        factor = 1.0 - (c * norm * norm) / 3.0;
    } else {
        factor = tanh(q) / q;
    }
    for (size_t i = 0; i < dim; i++) out[i] = factor * v[i];
}

void wubu_world_log_zero(double c, const double *y, double *out, size_t dim)
{
    if (!y || !out || dim == 0) return;
    if (c <= 0.0) {
        memcpy(out, y, dim * sizeof(double));
        return;
    }
    double norm = world_vec_norm(y, dim);
    if (norm <= 0.0) {
        memset(out, 0, dim * sizeof(double));
        return;
    }
    double sc = sqrt(c);
    double q = sc * norm;
    if (q >= 1.0) q = 1.0 - 1e-12;
    double factor;
    if (q < 1e-8) {
        factor = 1.0 + (q * q) / 3.0;
    } else {
        factor = atanh(q) / q;
    }
    for (size_t i = 0; i < dim; i++) out[i] = factor * y[i];
}

void wubu_world_mobius_add(double c, const double *u, const double *v,
                           double *out, size_t dim)
{
    if (!u || !v || !out || dim == 0) return;
    double uu = wubu_world_norm_sq(u, dim);
    double vv = wubu_world_norm_sq(v, dim);
    double uv = wubu_world_dot(u, v, dim);

    double a = 1.0 + 2.0 * c * uv + c * vv;
    double b = 1.0 - c * uu;
    double denom = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (fabs(denom) < WORLD_NUMERIC_FLOOR) denom = WORLD_NUMERIC_FLOOR;
    double inv = 1.0 / denom;
    double alpha = a * inv;
    double beta = b * inv;
    for (size_t i = 0; i < dim; i++) out[i] = alpha * u[i] + beta * v[i];
}

void wubu_world_gyration(double c, const double *u, const double *v,
                         const double *w, double *out, size_t dim)
{
    if (!u || !v || !w || !out || dim == 0) return;
    double *sum_uv = (double *)calloc(dim, sizeof(double));
    double *v_plus_w = (double *)calloc(dim, sizeof(double));
    double *inner = (double *)calloc(dim, sizeof(double));
    if (!sum_uv || !v_plus_w || !inner) {
        free(sum_uv);
        free(v_plus_w);
        free(inner);
        memset(out, 0, dim * sizeof(double));
        return;
    }
    wubu_world_mobius_add(c, u, v, sum_uv, dim);
    wubu_world_mobius_add(c, v, w, v_plus_w, dim);
    wubu_world_mobius_add(c, u, v_plus_w, inner, dim);
    for (size_t i = 0; i < dim; i++) sum_uv[i] = -sum_uv[i];
    wubu_world_mobius_add(c, sum_uv, inner, out, dim);
    free(sum_uv);
    free(v_plus_w);
    free(inner);
}

void wubu_world_exp_at(double c, const double *x, const double *v,
                       double *out, size_t dim)
{
    if (!x || !v || !out || dim == 0) return;
    if (c <= 0.0) {
        for (size_t i = 0; i < dim; i++) out[i] = x[i] + v[i];
        return;
    }
    double lambda = wubu_world_conformal(c, x, dim);
    double *scaled = (double *)malloc(dim * sizeof(double));
    double *lifted = (double *)malloc(dim * sizeof(double));
    if (!scaled || !lifted) {
        free(scaled);
        free(lifted);
        memcpy(out, x, dim * sizeof(double));
        return;
    }
    for (size_t i = 0; i < dim; i++) scaled[i] = 0.5 * lambda * v[i];
    wubu_world_exp_zero(c, scaled, lifted, dim);
    wubu_world_mobius_add(c, x, lifted, out, dim);
    free(scaled);
    free(lifted);
}

void wubu_world_log_at(double c, const double *x, const double *y,
                       double *out, size_t dim)
{
    if (!x || !y || !out || dim == 0) return;
    if (c <= 0.0) {
        for (size_t i = 0; i < dim; i++) out[i] = y[i] - x[i];
        return;
    }
    double lambda = wubu_world_conformal(c, x, dim);
    double *neg_x = (double *)malloc(dim * sizeof(double));
    double *diff = (double *)malloc(dim * sizeof(double));
    double *tangent = (double *)malloc(dim * sizeof(double));
    if (!neg_x || !diff || !tangent) {
        free(neg_x);
        free(diff);
        free(tangent);
        memset(out, 0, dim * sizeof(double));
        return;
    }
    for (size_t i = 0; i < dim; i++) neg_x[i] = -x[i];
    wubu_world_mobius_add(c, neg_x, y, diff, dim);
    wubu_world_log_zero(c, diff, tangent, dim);
    double scale = 2.0 / lambda;
    for (size_t i = 0; i < dim; i++) out[i] = scale * tangent[i];
    free(neg_x);
    free(diff);
    free(tangent);
}

void wubu_world_parallel_transport(double c, const double *x, const double *y,
                                   const double *v, double *out, size_t dim)
{
    if (!x || !y || !v || !out || dim == 0) return;
    double lambda_x = wubu_world_conformal(c, x, dim);
    double lambda_y = wubu_world_conformal(c, y, dim);
    double *neg_x = (double *)malloc(dim * sizeof(double));
    double *gyr = (double *)malloc(dim * sizeof(double));
    if (!neg_x || !gyr) {
        free(neg_x);
        free(gyr);
        memcpy(out, v, dim * sizeof(double));
        return;
    }
    for (size_t i = 0; i < dim; i++) neg_x[i] = -x[i];
    wubu_world_gyration(c, y, neg_x, v, gyr, dim);
    double scale = lambda_x / lambda_y;
    for (size_t i = 0; i < dim; i++) out[i] = scale * gyr[i];
    free(neg_x);
    free(gyr);
}

double wubu_world_distance(double c, const double *u, const double *v, size_t dim)
{
    if (!u || !v || dim == 0) return 0.0;
    if (c <= 0.0) {
        double sum = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double d = u[i] - v[i];
            sum += d * d;
        }
        return sqrt(sum);
    }
    double *neg_u = (double *)malloc(dim * sizeof(double));
    double *diff = (double *)malloc(dim * sizeof(double));
    if (!neg_u || !diff) {
        free(neg_u);
        free(diff);
        return 0.0;
    }
    for (size_t i = 0; i < dim; i++) neg_u[i] = -u[i];
    wubu_world_mobius_add(c, neg_u, v, diff, dim);
    double sc = sqrt(c);
    double q = sc * world_vec_norm(diff, dim);
    if (q >= 1.0) q = 1.0 - 1e-12;
    double dist = (2.0 / sc) * atanh(q);
    free(neg_u);
    free(diff);
    return dist;
}

int wubu_world_einstein_midpoint(double c, const double *const *points,
                                 const double *weights, size_t n_points,
                                 size_t dim, double *out)
{
    if (!points || !out || n_points == 0 || dim == 0) return -1;
    if (c <= 0.0) {
        memset(out, 0, dim * sizeof(double));
        double total = 0.0;
        for (size_t i = 0; i < n_points; i++) {
            if (!points[i]) continue;
            double w = weights ? weights[i] : 1.0;
            if (w <= 0.0) continue;
            for (size_t j = 0; j < dim; j++) out[j] += w * points[i][j];
            total += w;
        }
        if (total > WORLD_NUMERIC_FLOOR) {
            for (size_t j = 0; j < dim; j++) out[j] /= total;
        }
        return 0;
    }
    double *klein_mean = (double *)calloc(dim, sizeof(double));
    double *klein = (double *)malloc(dim * sizeof(double));
    if (!klein_mean || !klein) {
        free(klein_mean);
        free(klein);
        return -1;
    }
    double total = 0.0;
    for (size_t i = 0; i < n_points; i++) {
        if (!points[i]) continue;
        double w = weights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        double nsq = wubu_world_norm_sq(points[i], dim);
        double denom = 1.0 + c * nsq;
        if (denom < WORLD_NUMERIC_FLOOR) denom = WORLD_NUMERIC_FLOOR;
        double klein_nsq = 0.0;
        for (size_t j = 0; j < dim; j++) {
            klein[j] = (2.0 * points[i][j]) / denom;
            klein_nsq += klein[j] * klein[j];
        }
        double q = c * klein_nsq;
        if (q >= 1.0) q = 1.0 - 1e-12;
        double gamma = 1.0 / sqrt(1.0 - q);
        double wg = w * gamma;
        total += wg;
        for (size_t j = 0; j < dim; j++) klein_mean[j] += wg * klein[j];
    }
    if (total <= WORLD_NUMERIC_FLOOR) {
        memset(out, 0, dim * sizeof(double));
        free(klein_mean);
        free(klein);
        return 0;
    }
    for (size_t j = 0; j < dim; j++) klein_mean[j] /= total;
    if (c > 0.0) {
        double q = c * wubu_world_norm_sq(klein_mean, dim);
        if (q >= 1.0) {
            double limit = sqrt((1.0 - 1e-9) / c);
            double norm = world_vec_norm(klein_mean, dim);
            if (norm > WORLD_NUMERIC_FLOOR) {
                double scale = limit / norm;
                for (size_t j = 0; j < dim; j++) klein_mean[j] *= scale;
            }
        }
    }
    if (c <= 0.0) {
        memcpy(out, klein_mean, dim * sizeof(double));
    } else {
        double q = c * wubu_world_norm_sq(klein_mean, dim);
        if (q >= 1.0) q = 1.0 - 1e-12;
        double denom = 1.0 + sqrt(1.0 - q);
        for (size_t j = 0; j < dim; j++) out[j] = klein_mean[j] / denom;
    }
    free(klein_mean);
    free(klein);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-061 / 062 / 063 / 071: tree, curvature schedule, cross transport, lift
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_world_transport_cross(double c_child, double radius_scale,
                                const double *rotation, double c_parent,
                                const double *x, double *out, size_t dim)
{
    if (!out || dim == 0) return;
    if (!x || !isfinite(c_child) || !isfinite(c_parent) ||
        c_child < 0.0 || c_parent < 0.0 || !world_vec_finite(x, dim)) {
        memset(out, 0, dim * sizeof(double));
        return;
    }
    if (!isfinite(radius_scale)) radius_scale = 0.0;

    double stack_buf[3 * WORLD_STACK_DIM];
    double *buf = stack_buf;
    if (dim > WORLD_STACK_DIM) {
        buf = world_scratch_alloc(3u * dim);
        if (!buf) {
            memset(out, 0, dim * sizeof(double));
            return;
        }
    }
    double *tangent = buf;
    double *rotated = buf + dim;
    double *lifted  = buf + 2 * dim;
    memset(buf, 0, 3u * dim * sizeof(double));

    wubu_world_log_zero(c_child, x, tangent, dim);
    if (rotation) {
        int rot_ok = world_vec_finite(rotation, dim * dim);
        if (rot_ok) {
            world_matvec(rotation, tangent, rotated, dim);
            rot_ok = world_vec_finite(rotated, dim);
        }
        if (!rot_ok) memcpy(rotated, tangent, dim * sizeof(double));
    } else {
        memcpy(rotated, tangent, dim * sizeof(double));
    }
    for (size_t i = 0; i < dim; i++) lifted[i] = radius_scale * rotated[i];
    wubu_world_exp_zero(c_parent, lifted, out, dim);
    if (buf != stack_buf) free(buf);

    if (!world_vec_finite(out, dim)) {
        memset(out, 0, dim * sizeof(double));
        return;
    }
    wubu_world_project(c_parent, WORLD_BALL_EPS, out, dim);
}

int wubu_world_tree_init(WuBuWorldTree *tree, size_t parent_dim,
                         double parent_curvature, double parent_radius_scale,
                         const WuBuWorldCfg *cfg)
{
    if (!tree || !cfg || parent_dim == 0) return -1;
    memset(tree, 0, sizeof(*tree));
    tree->parent_dim = parent_dim;

    double cfg_parent_c = world_curvature_clamped(cfg->parent_curvature, 0.0);
    if (parent_curvature < 0.0) parent_curvature = 0.0;
    tree->parent_curvature =
        isfinite(parent_curvature) ? parent_curvature : cfg_parent_c;

    double cfg_radius = world_finite_or(cfg->parent_radius_scale, 1.0);
    if (!(cfg_radius > 0.0)) cfg_radius = 1.0;
    tree->parent_radius_scale =
        (isfinite(parent_radius_scale) && parent_radius_scale > 0.0)
            ? parent_radius_scale
            : cfg_radius;

    const double inv_phi = 1.0 / ((1.0 + sqrt(5.0)) * 0.5);
    tree->n_balls = WUBU_WORLD_MAX_MODALITIES;
    for (size_t m = 0; m < tree->n_balls; m++) {
        WuBuWorldModalityBall *ball = &tree->balls[m];
        ball->modality = (WuBuWorldModality)m;
        ball->dim = parent_dim;
        ball->cfg = cfg->modality[m];

        /* Per-modality curvature adaptation: clamp to the learned floor. */
        ball->cfg.curvature_min =
            world_curvature_clamped(ball->cfg.curvature_min, 0.0);
        ball->cfg.curvature =
            world_curvature_clamped(ball->cfg.curvature, ball->cfg.curvature_min);
        ball->cfg.radius_scale =
            world_finite_or(ball->cfg.radius_scale, 1.0);

        double ratio = world_finite_or(ball->cfg.shell_ratio, inv_phi);
        ball->cfg.shell_ratio = ratio > 0.0 ? ratio : inv_phi;

        double bmin = world_finite_or(ball->cfg.tangent_beta_min, 0.0);
        double bmax = world_finite_or(ball->cfg.tangent_beta_max, 1.0);
        if (bmax < bmin) {
            double swap = bmin;
            bmin = bmax;
            bmax = swap;
        }
        ball->cfg.tangent_beta_min = bmin;
        ball->cfg.tangent_beta_max = bmax;
        ball->cfg.tangent_beta_raw =
            world_finite_or(ball->cfg.tangent_beta_raw, 0.0);
        ball->rotation = NULL;
    }
    return 0;
}

void wubu_world_tree_free(WuBuWorldTree *tree)
{
    if (!tree) return;
    for (size_t m = 0; m < tree->n_balls; m++) {
        free(tree->balls[m].rotation);
        tree->balls[m].rotation = NULL;
    }
    tree->n_balls = 0;
}

int wubu_world_tree_set_rotation(WuBuWorldTree *tree, WuBuWorldModality mod,
                                 const double *rotation)
{
    if (!tree) return -1;
    WuBuWorldModalityBall *ball =
        (WuBuWorldModalityBall *)world_find_ball(tree, mod);
    if (!ball || ball->dim == 0) return -1;
    if (ball->dim > SIZE_MAX / ball->dim) return -1;
    double *copy = NULL;
    if (rotation) {
        if (!world_vec_finite(rotation, ball->dim * ball->dim)) return -1;
        copy = world_scratch_alloc(ball->dim * ball->dim);
        if (!copy) return -1;
        memcpy(copy, rotation, ball->dim * ball->dim * sizeof(double));
        if (world_orthonormalize_rows(copy, ball->dim) != 0) {
            free(copy);
            return -1;
        }
    }
    free(ball->rotation);
    ball->rotation = copy;
    return 0;
}

int wubu_world_tree_lift(const WuBuWorldTree *tree, WuBuWorldModality mod,
                         const double *x_child, double *out_parent)
{
    if (!tree || !out_parent) return -1;
    if (tree->parent_dim == 0) return -1;
    memset(out_parent, 0, tree->parent_dim * sizeof(double));
    if (!x_child) return -1;
    if ((unsigned int)mod >= WUBU_WORLD_MAX_MODALITIES) return -2;
    if (tree->n_balls == 0 || tree->n_balls > WUBU_WORLD_MAX_MODALITIES) return -2;
    if (!isfinite(tree->parent_curvature) || tree->parent_curvature < 0.0) return -3;

    const WuBuWorldModalityBall *ball = world_find_ball(tree, mod);
    if (!ball) return -3;
    if (ball->dim == 0 || ball->dim != tree->parent_dim) return -4;
    if (!world_vec_finite(x_child, ball->dim)) return -5;
    if (!isfinite(ball->cfg.curvature) || !isfinite(ball->cfg.curvature_min))
        return -6;
    if (ball->rotation && ball->dim <= SIZE_MAX / ball->dim &&
        !world_vec_finite(ball->rotation, ball->dim * ball->dim)) {
        return -6;
    }

    double c_child = world_curvature_clamped(ball->cfg.curvature,
                                             ball->cfg.curvature_min);
    double radius_scale = world_finite_or(ball->cfg.radius_scale, 1.0);
    wubu_world_transport_cross(c_child, radius_scale, ball->rotation,
                               tree->parent_curvature, x_child, out_parent,
                               tree->parent_dim);
    if (!world_vec_finite(out_parent, tree->parent_dim)) {
        memset(out_parent, 0, tree->parent_dim * sizeof(double));
        return -7;
    }
    return 0;
}

int wubu_world_shell_schedule(const WuBuWorldModalityCfg *mcfg,
                              size_t n_shells, double *curvatures_out)
{
    if (!mcfg || !curvatures_out || n_shells == 0 ||
        n_shells > WUBU_WORLD_MAX_SHELLS) {
        return -1;
    }
    if (!isfinite(mcfg->shell_ratio) || !(mcfg->shell_ratio > 0.0) ||
        !isfinite(mcfg->curvature) || !isfinite(mcfg->curvature_min) ||
        mcfg->curvature < 0.0 || mcfg->curvature_min < 0.0) {
        return -1;
    }
    double floor_c = mcfg->curvature_min;
    double c = mcfg->curvature;
    if (c < floor_c) c = floor_c;
    curvatures_out[0] = c;
    for (size_t k = 1; k < n_shells; k++) {
        double next = c > 0.0 ? c * mcfg->shell_ratio : 0.0;
        if (!isfinite(next)) next = c;
        if (next < floor_c) next = floor_c;
        c = next;
        curvatures_out[k] = c;
    }
    return 0;
}

double wubu_world_curvature_from_raw(double raw_alpha, double curvature_min)
{
    curvature_min = world_finite_or(curvature_min, 0.0);
    if (curvature_min < 0.0) curvature_min = 0.0;
    if (!isfinite(raw_alpha)) return curvature_min;
    return curvature_min + world_softplus(raw_alpha);
}

double wubu_world_curvature_lr(double base_lr, const WuBuWorldModalityCfg *mcfg)
{
    if (!mcfg) return base_lr;
    double scale = world_finite_or(mcfg->curvature_lr_scale, 1.0);
    return base_lr * scale;
}

double wubu_world_adaptive_beta(double raw, double beta_min, double beta_max)
{
    beta_min = world_finite_or(beta_min, 0.0);
    beta_max = world_finite_or(beta_max, 1.0);
    if (beta_max < beta_min) {
        double swap = beta_min;
        beta_min = beta_max;
        beta_max = swap;
    }
    if (isnan(raw)) return 0.5 * (beta_min + beta_max);
    double sig = 1.0 / (1.0 + exp(-raw));
    double beta = beta_min + (beta_max - beta_min) * sig;
    if (!isfinite(beta)) return world_clamp(0.5 * (beta_min + beta_max),
                                            beta_min, beta_max);
    return world_clamp(beta, beta_min, beta_max);
}

void wubu_world_tangent_lift(double c, const double *vec, size_t dim,
                             double beta, double *out)
{
    if (!out || dim == 0) return;
    if (!vec || !isfinite(c) || c < 0.0 || !isfinite(beta) ||
        !world_vec_finite(vec, dim)) {
        memset(out, 0, dim * sizeof(double));
        return;
    }
    double stack_buf[WORLD_STACK_DIM];
    double *scaled = stack_buf;
    if (dim > WORLD_STACK_DIM) {
        scaled = world_scratch_alloc(dim);
        if (!scaled) {
            memset(out, 0, dim * sizeof(double));
            return;
        }
    }
    for (size_t i = 0; i < dim; i++) scaled[i] = beta * vec[i];
    wubu_world_exp_zero(c, scaled, out, dim);
    if (scaled != stack_buf) free(scaled);
    if (!world_vec_finite(out, dim)) {
        memset(out, 0, dim * sizeof(double));
        return;
    }
    wubu_world_project(c, WORLD_BALL_EPS, out, dim);
}

void wubu_world_modality_lift(const WuBuWorldTree *tree, WuBuWorldModality mod,
                              const double *vec, double *out)
{
    if (!out || !tree || tree->parent_dim == 0) return;
    if ((unsigned int)mod >= WUBU_WORLD_MAX_MODALITIES) {
        memset(out, 0, tree->parent_dim * sizeof(double));
        return;
    }
    const WuBuWorldModalityBall *ball = world_find_ball(tree, mod);
    if (!ball || ball->dim == 0) {
        memset(out, 0, tree->parent_dim * sizeof(double));
        return;
    }
    if (!vec || !world_vec_finite(vec, ball->dim)) {
        memset(out, 0, ball->dim * sizeof(double));
        return;
    }
    double c = world_curvature_clamped(ball->cfg.curvature,
                                       ball->cfg.curvature_min);
    double beta = wubu_world_adaptive_beta(ball->cfg.tangent_beta_raw,
                                           ball->cfg.tangent_beta_min,
                                           ball->cfg.tangent_beta_max);
    wubu_world_tangent_lift(c, vec, ball->dim, beta, out);
}

int wubu_world_tree_set_beta_raw(WuBuWorldTree *tree, WuBuWorldModality mod,
                                 double raw)
{
    if (!tree || !isfinite(raw)) return -1;
    WuBuWorldModalityBall *ball =
        (WuBuWorldModalityBall *)world_find_ball(tree, mod);
    if (!ball) return -1;
    ball->cfg.tangent_beta_raw = raw;
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-064 / 065 / 066: operating point, angular/radial, hierarchy, pooling
 * ═══════════════════════════════════════════════════════════════════════════ */

double wubu_world_operating_point(double c, const double *x, size_t dim)
{
    if (!x || dim == 0 || c <= 0.0) return 0.0;
    return sqrt(c) * world_vec_norm(x, dim);
}

double wubu_world_operating_loss(double c, const double *x, size_t dim,
                                 const WuBuWorldCfg *cfg)
{
    if (!x || !cfg || dim == 0) return 0.0;
    double chi = wubu_world_operating_point(c, x, dim);
    double diff = chi - cfg->target_chi;
    double loss = cfg->chi_weight * diff * diff;
    if (chi > cfg->chi_max) {
        double over = chi - cfg->chi_max;
        loss += cfg->chi_penalty_scale * over * over;
    }
    return loss;
}

double wubu_world_angular_loss(double c, const double *u, const double *v,
                               size_t dim)
{
    if (!u || !v || dim == 0) return 0.0;
    double *tu = (double *)malloc(dim * sizeof(double));
    double *tv = (double *)malloc(dim * sizeof(double));
    if (!tu || !tv) {
        free(tu);
        free(tv);
        return 0.0;
    }
    wubu_world_log_zero(c, u, tu, dim);
    wubu_world_log_zero(c, v, tv, dim);
    double nu = world_vec_norm(tu, dim);
    double nv = world_vec_norm(tv, dim);
    double loss = 0.0;
    if (nu > WORLD_NUMERIC_FLOOR && nv > WORLD_NUMERIC_FLOOR) {
        double cos = wubu_world_dot(tu, tv, dim) / (nu * nv);
        cos = world_clamp(cos, -1.0, 1.0);
        loss = 1.0 - cos;
    }
    free(tu);
    free(tv);
    return loss;
}

double wubu_world_radial_order_loss(double c, const double *abstract_pt,
                                    const double *sensory_pt, size_t dim,
                                    double margin)
{
    if (!abstract_pt || !sensory_pt || dim == 0) return 0.0;
    double r_abstract = world_radial_depth(c, abstract_pt, dim);
    double r_sensory = world_radial_depth(c, sensory_pt, dim);
    double violation = margin - (r_sensory - r_abstract);
    if (violation <= 0.0) return 0.0;
    return violation * violation;
}

double wubu_world_angular_radial_loss(double c, const double *u, const double *v,
                                      size_t dim, const WuBuWorldCfg *cfg,
                                      double *angular_out, double *radial_out)
{
    if (!cfg) return 0.0;
    double angular = wubu_world_angular_loss(c, u, v, dim);
    /* u is treated as the more abstract anchor, v as the sensory anchor. */
    double radial = wubu_world_radial_order_loss(c, u, v, dim,
                                                 cfg->radial_base_margin);
    if (angular_out) *angular_out = angular;
    if (radial_out) *radial_out = radial;
    return cfg->angular_weight * angular +
           cfg->radial_weight * cfg->radial_slope * radial;
}

double wubu_world_hierarchy_loss(double c, const double *points,
                                 const uint32_t *counts, uint32_t n_levels,
                                 size_t dim, const WuBuWorldCfg *cfg)
{
    if (!points || !counts || !cfg || n_levels < 2 || dim == 0) return 0.0;
    double *radius = (double *)calloc(n_levels, sizeof(double));
    if (!radius) return 0.0;
    size_t offset = 0;
    for (uint32_t level = 0; level < n_levels; level++) {
        uint32_t count = counts[level];
        double sum = 0.0;
        for (uint32_t i = 0; i < count; i++) {
            sum += world_radial_depth(c, points + (offset + i) * dim, dim);
        }
        radius[level] = count > 0 ? sum / (double)count : 0.0;
        offset += count;
    }
    double total = 0.0;
    for (uint32_t level = 0; level + 1 < n_levels; level++) {
        if (counts[level] == 0 || counts[level + 1] == 0) continue;
        double violation = cfg->hierarchy_margin -
                           (radius[level] - radius[level + 1]);
        if (violation > 0.0) total += violation * violation;
    }
    free(radius);
    return cfg->hierarchy_weight * total;
}

int wubu_world_multiscale_pool(double c, const double *tokens,
                               const uint32_t *level_ids, uint32_t n_tokens,
                               uint32_t n_levels, size_t dim, double *levels_out)
{
    if (!tokens || !level_ids || !levels_out || n_levels == 0 || dim == 0) {
        return -1;
    }
    memset(levels_out, 0, (size_t)n_levels * dim * sizeof(double));
    const double **members = (const double **)malloc((size_t)n_tokens * sizeof(double *));
    if (!members) return -1;
    for (uint32_t level = 0; level < n_levels; level++) {
        size_t count = 0;
        for (uint32_t i = 0; i < n_tokens; i++) {
            if (level_ids[i] == level) members[count++] = tokens + (size_t)i * dim;
        }
        if (count == 0) continue;
        if (wubu_world_einstein_midpoint(c, members, NULL, count, dim,
                                         levels_out + (size_t)level * dim) != 0) {
            free(members);
            return -1;
        }
    }
    free(members);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-059 / 060: temporal consistency, context, causal transport, episodic
 * ═══════════════════════════════════════════════════════════════════════════ */

double wubu_world_flicker_loss(const double *frames, uint32_t n_frames,
                               size_t dim)
{
    if (!frames || n_frames < 2 || dim == 0) return 0.0;
    double sum = 0.0;
    for (uint32_t t = 0; t + 1 < n_frames; t++) {
        const double *cur = frames + (size_t)t * dim;
        const double *next = frames + (size_t)(t + 1) * dim;
        for (size_t i = 0; i < dim; i++) sum += fabs(next[i] - cur[i]);
    }
    return sum / ((double)(n_frames - 1) * (double)dim);
}

int wubu_world_temporal_context(const double *frames, uint32_t n_frames,
                                size_t dim, double c, uint32_t context_k,
                                double decay, double *out)
{
    if (!frames || !out || n_frames == 0 || dim == 0) return -1;
    if (context_k == 0) {
        memcpy(out, frames, (size_t)n_frames * dim * sizeof(double));
        return 0;
    }
    double *tangents = (double *)malloc((size_t)n_frames * dim * sizeof(double));
    double *acc = (double *)malloc(dim * sizeof(double));
    if (!tangents || !acc) {
        free(tangents);
        free(acc);
        return -1;
    }
    for (uint32_t t = 0; t < n_frames; t++) {
        wubu_world_log_zero(c, frames + (size_t)t * dim,
                            tangents + (size_t)t * dim, dim);
    }
    for (uint32_t t = 0; t < n_frames; t++) {
        memset(acc, 0, dim * sizeof(double));
        double wsum = 0.0;
        double weight = 1.0;
        uint32_t max_back = t < context_k ? t : context_k;
        for (uint32_t j = 0; j <= max_back; j++) {
            const double *src = tangents + (size_t)(t - j) * dim;
            for (size_t i = 0; i < dim; i++) acc[i] += weight * src[i];
            wsum += weight;
            weight *= decay;
        }
        if (wsum > WORLD_NUMERIC_FLOOR) {
            for (size_t i = 0; i < dim; i++) acc[i] /= wsum;
        }
        wubu_world_exp_zero(c, acc, out + (size_t)t * dim, dim);
    }
    free(tangents);
    free(acc);
    return 0;
}

int wubu_world_causal_transport(const double *frames, uint32_t n_frames,
                                size_t dim, double c, double velocity_gate,
                                double *out)
{
    if (!frames || !out || n_frames == 0 || dim == 0) return -1;
    double *result = (double *)malloc((size_t)n_frames * dim * sizeof(double));
    double *tangent = (double *)malloc(dim * sizeof(double));
    if (!result || !tangent) {
        free(result);
        free(tangent);
        return -1;
    }
    memcpy(result, frames, dim * sizeof(double));
    for (uint32_t t = 1; t < n_frames; t++) {
        const double *prev = result + (size_t)(t - 1) * dim;
        wubu_world_log_at(c, prev, frames + (size_t)t * dim, tangent, dim);
        for (size_t i = 0; i < dim; i++) tangent[i] *= velocity_gate;
        wubu_world_exp_at(c, prev, tangent, result + (size_t)t * dim, dim);
    }
    memcpy(out, result, (size_t)n_frames * dim * sizeof(double));
    free(result);
    free(tangent);
    return 0;
}

int wubu_world_episodic_init(WuBuWorldEpisodicBank *bank, size_t dim,
                             size_t capacity, double curvature)
{
    if (!bank || dim == 0 || capacity == 0 || curvature <= 0.0) return -1;
    if (capacity > SIZE_MAX / dim ||
        capacity * dim > SIZE_MAX / sizeof(double)) return -1;
    memset(bank, 0, sizeof(*bank));
    bank->dim = dim;
    bank->capacity = capacity;
    bank->curvature = curvature;
    bank->keys = (double *)calloc(capacity * dim, sizeof(double));
    bank->times = (double *)calloc(capacity, sizeof(double));
    if (!bank->keys || !bank->times) {
        wubu_world_episodic_free(bank);
        return -1;
    }
    return 0;
}

void wubu_world_episodic_free(WuBuWorldEpisodicBank *bank)
{
    if (!bank) return;
    free(bank->keys);
    free(bank->times);
    memset(bank, 0, sizeof(*bank));
}

int wubu_world_episodic_push(WuBuWorldEpisodicBank *bank,
                             const double *centroid, double timestamp)
{
    if (!bank || !centroid || !bank->keys || bank->capacity == 0) return -1;
    memcpy(bank->keys + bank->next * bank->dim, centroid,
           bank->dim * sizeof(double));
    bank->times[bank->next] = timestamp;
    bank->next = (bank->next + 1) % bank->capacity;
    if (bank->count < bank->capacity) bank->count++;
    return 0;
}

size_t wubu_world_episodic_retrieve(const WuBuWorldEpisodicBank *bank,
                                    const double *query, size_t top_k,
                                    size_t *indices_out)
{
    if (!bank || !query || !indices_out || bank->count == 0 || top_k == 0) {
        return 0;
    }
    size_t k = top_k < bank->count ? top_k : bank->count;
    double *dist = (double *)malloc(bank->count * sizeof(double));
    uint8_t *used = (uint8_t *)calloc(bank->count, sizeof(uint8_t));
    if (!dist || !used) {
        free(dist);
        free(used);
        return 0;
    }
    for (size_t i = 0; i < bank->count; i++) {
        dist[i] = wubu_world_distance(bank->curvature, query,
                                      bank->keys + i * bank->dim, bank->dim);
    }
    size_t found = 0;
    for (size_t pick = 0; pick < k; pick++) {
        size_t best = bank->count;
        double best_dist = INFINITY;
        for (size_t i = 0; i < bank->count; i++) {
            if (used[i]) continue;
            if (dist[i] < best_dist) {
                best_dist = dist[i];
                best = i;
            }
        }
        if (best == bank->count) break;
        used[best] = 1;
        indices_out[found++] = best;
    }
    free(dist);
    free(used);
    return found;
}

int wubu_world_episodic_recall_fuse(const WuBuWorldEpisodicBank *bank,
                                    const double *query, size_t top_k,
                                    double *fused_out, size_t *indices_out)
{
    if (!bank || !query || !fused_out || top_k == 0) return -1;
    size_t *indices = (size_t *)malloc(top_k * sizeof(size_t));
    const double **pts = (const double **)malloc(top_k * sizeof(double *));
    if (!indices || !pts) {
        free(indices);
        free(pts);
        return -1;
    }
    size_t n = wubu_world_episodic_retrieve(bank, query, top_k, indices);
    if (n == 0) {
        memset(fused_out, 0, bank->dim * sizeof(double));
        free(indices);
        free(pts);
        return 0;
    }
    for (size_t i = 0; i < n; i++) {
        pts[i] = bank->keys + indices[i] * bank->dim;
    }
    int rc = wubu_world_einstein_midpoint(bank->curvature, pts, NULL, n,
                                          bank->dim, fused_out);
    if (indices_out) {
        for (size_t i = 0; i < n; i++) indices_out[i] = indices[i];
    }
    free(indices);
    free(pts);
    return rc;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-067 / 068 / 069 / 074: uncertainty, fusion, SigLIP, prototypes, dropout
 * ═══════════════════════════════════════════════════════════════════════════ */

double wubu_world_uncertainty(double c, const double *x, size_t dim)
{
    double chi = wubu_world_operating_point(c, x, dim);
    return world_clamp(chi, 0.0, 1.0 - 1e-12);
}

double wubu_world_reliability(double c, const double *x, size_t dim,
                              double temperature)
{
    if (temperature <= 0.0) temperature = 1.0;
    double chi = wubu_world_uncertainty(c, x, dim);
    return exp(-chi / temperature);
}

int wubu_world_fusion_with_reliability(double c, const double *points,
                                       const double *confidence,
                                       size_t n_points, size_t dim,
                                       double temperature, double *out)
{
    if (!points || !out || n_points == 0 || dim == 0) return -1;
    const double **ptrs = (const double **)malloc(n_points * sizeof(double *));
    double *weights = (double *)malloc(n_points * sizeof(double));
    if (!ptrs || !weights) {
        free(ptrs);
        free(weights);
        return -1;
    }
    for (size_t i = 0; i < n_points; i++) {
        ptrs[i] = points + i * dim;
        double conf = confidence ? confidence[i] : 1.0;
        weights[i] = conf * wubu_world_reliability(c, ptrs[i], dim, temperature);
    }
    int rc = wubu_world_einstein_midpoint(c, ptrs, weights, n_points, dim, out);
    free(ptrs);
    free(weights);
    return rc;
}

static double world_siglip_pair_loss_impl(double c, const double *u,
                                          const double *v, size_t dim,
                                          bool positive, double temperature,
                                          double bias)
{
    if (temperature < WORLD_NUMERIC_FLOOR) temperature = WORLD_NUMERIC_FLOOR;
    double dist = wubu_world_distance(c, u, v, dim);
    double logit = -dist / temperature + bias;
    if (positive) return world_softplus(-logit);
    return world_softplus(logit);
}

double wubu_world_siglip_pair_loss(double c, const double *u, const double *v,
                                   size_t dim, bool positive,
                                   double temperature, double bias)
{
    if (!u || !v || dim == 0) return 0.0;
    return world_siglip_pair_loss_impl(c, u, v, dim, positive, temperature, bias);
}

int wubu_world_siglip_loss(double c, const double *pos_u, const double *pos_v,
                           const double *neg_u, const double *neg_v,
                           size_t n_pairs, size_t dim, double temperature,
                           double bias, double *loss_out)
{
    if (!pos_u || !pos_v || !neg_u || !neg_v || !loss_out ||
        n_pairs == 0 || dim == 0) {
        return -1;
    }
    double sum = 0.0;
    for (size_t i = 0; i < n_pairs; i++) {
        const double *pu = pos_u + i * dim;
        const double *pv = pos_v + i * dim;
        const double *nu = neg_u + i * dim;
        const double *nv = neg_v + i * dim;
        sum += world_siglip_pair_loss_impl(c, pu, pv, dim, true,
                                           temperature, bias);
        sum += world_siglip_pair_loss_impl(c, nu, nv, dim, false,
                                           temperature, bias);
    }
    *loss_out = sum / (2.0 * (double)n_pairs);
    return 0;
}

int wubu_world_prototype_init(WuBuWorldPrototypes *proto, size_t n_prototypes,
                              size_t dim, double curvature,
                              const double *initial_anchors)
{
    if (!proto || n_prototypes == 0 || n_prototypes > WUBU_WORLD_MAX_PROTOTYPES ||
        dim == 0 || curvature <= 0.0 || n_prototypes > SIZE_MAX / dim ||
        n_prototypes * dim > SIZE_MAX / sizeof(double)) {
        return -1;
    }
    memset(proto, 0, sizeof(*proto));
    proto->n_prototypes = n_prototypes;
    proto->dim = dim;
    proto->curvature = curvature;
    proto->anchors = (double *)calloc(n_prototypes * dim, sizeof(double));
    if (!proto->anchors) return -1;
    if (initial_anchors) {
        memcpy(proto->anchors, initial_anchors,
               n_prototypes * dim * sizeof(double));
    }
    return 0;
}

void wubu_world_prototype_free(WuBuWorldPrototypes *proto)
{
    if (!proto) return;
    free(proto->anchors);
    memset(proto, 0, sizeof(*proto));
}

int wubu_world_prototype_assign(const WuBuWorldPrototypes *proto,
                                const double *x, double temperature,
                                double *logits_out, uint32_t *best_out)
{
    if (!proto || !x || !proto->anchors || proto->n_prototypes == 0) return -1;
    if (temperature < WORLD_NUMERIC_FLOOR) temperature = WORLD_NUMERIC_FLOOR;
    double *logits = (double *)malloc(proto->n_prototypes * sizeof(double));
    if (!logits) return -1;
    uint32_t best = 0;
    double best_logit = -INFINITY;
    for (size_t k = 0; k < proto->n_prototypes; k++) {
        double dist = wubu_world_distance(proto->curvature, x,
                                          proto->anchors + k * proto->dim,
                                          proto->dim);
        logits[k] = -dist / temperature;
        if (logits[k] > best_logit) {
            best_logit = logits[k];
            best = (uint32_t)k;
        }
    }
    if (logits_out && world_softmax(logits, proto->n_prototypes, logits_out) != 0) {
        free(logits);
        return -1;
    }
    if (best_out) *best_out = best;
    free(logits);
    return 0;
}

int wubu_world_prototype_ema_update(WuBuWorldPrototypes *proto,
                                    uint32_t prototype_id, const double *x,
                                    double ema)
{
    if (!proto || !x || !proto->anchors ||
        prototype_id >= proto->n_prototypes) {
        return -1;
    }
    double *anchor = proto->anchors + (size_t)prototype_id * proto->dim;
    double *direction = (double *)malloc(proto->dim * sizeof(double));
    double *step = (double *)malloc(proto->dim * sizeof(double));
    double *updated = (double *)malloc(proto->dim * sizeof(double));
    if (!direction || !step || !updated) {
        free(direction);
        free(step);
        free(updated);
        return -1;
    }
    wubu_world_log_at(proto->curvature, anchor, x, direction, proto->dim);
    for (size_t i = 0; i < proto->dim; i++) step[i] = ema * direction[i];
    wubu_world_exp_at(proto->curvature, anchor, step, updated, proto->dim);
    memcpy(anchor, updated, proto->dim * sizeof(double));
    free(direction);
    free(step);
    free(updated);
    return 0;
}

double wubu_world_prototype_align_loss(const WuBuWorldPrototypes *proto,
                                       const double *tokens,
                                       const uint32_t *labels,
                                       uint32_t n_tokens, double temperature)
{
    if (!proto || !tokens || !labels || n_tokens == 0) return 0.0;
    double *probs = (double *)malloc(proto->n_prototypes * sizeof(double));
    if (!probs) return 0.0;
    double total = 0.0;
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (labels[i] >= proto->n_prototypes) continue;
        if (wubu_world_prototype_assign(proto, tokens + (size_t)i * proto->dim,
                                        temperature, probs, NULL) != 0) {
            continue;
        }
        double p = probs[labels[i]];
        if (p < WORLD_NUMERIC_FLOOR) p = WORLD_NUMERIC_FLOOR;
        total -= log(p);
    }
    free(probs);
    return total / (double)n_tokens;
}

uint64_t wubu_world_rng_next(uint64_t *state)
{
    if (!state) return 0;
    uint64_t x = *state;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

int wubu_world_modality_dropout(size_t n_tokens, double rate,
                                uint64_t *rng, uint8_t *keep_mask)
{
    if (!rng || !keep_mask) return -1;
    for (size_t i = 0; i < n_tokens; i++) {
        uint64_t r = wubu_world_rng_next(rng);
        double u = (double)(r >> 11) * (1.0 / 9007199254740992.0);
        keep_mask[i] = (u >= rate) ? 1u : 0u;
    }
    return 0;
}

double wubu_world_reconstruction_loss(const double *original,
                                      const double *reconstructed,
                                      size_t n_tokens, size_t dim,
                                      const uint8_t *keep_mask)
{
    if (!original || !reconstructed || !keep_mask || dim == 0) return 0.0;
    double sum = 0.0;
    size_t dropped = 0;
    for (size_t t = 0; t < n_tokens; t++) {
        if (keep_mask[t]) continue;
        const double *orig = original + t * dim;
        const double *recon = reconstructed + t * dim;
        for (size_t i = 0; i < dim; i++) {
            double diff = orig[i] - recon[i];
            sum += diff * diff;
        }
        dropped++;
    }
    if (dropped == 0) return 0.0;
    return sum / ((double)dropped * (double)dim);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-070 / 072: gyro composition + product-of-manifolds heads
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_world_gyro_compose(double c, const double *visual, const double *audio,
                            const double *action, double gate_visual,
                            double gate_audio, double gate_action, size_t dim,
                            double *out)
{
    if (!visual || !audio || !action || !out || dim == 0) return -1;
    double *a_ball = (double *)malloc(dim * sizeof(double));
    double *b_ball = (double *)malloc(dim * sizeof(double));
    double *t_ball = (double *)malloc(dim * sizeof(double));
    double *gyr = (double *)malloc(dim * sizeof(double));
    double *ab = (double *)malloc(dim * sizeof(double));
    double *tangent = (double *)malloc(dim * sizeof(double));
    if (!a_ball || !b_ball || !t_ball || !gyr || !ab || !tangent) {
        free(a_ball); free(b_ball); free(t_ball); free(gyr); free(ab);
        free(tangent);
        return -1;
    }
    wubu_world_log_zero(c, visual, tangent, dim);
    for (size_t i = 0; i < dim; i++) tangent[i] *= gate_visual;
    wubu_world_exp_zero(c, tangent, a_ball, dim);
    wubu_world_log_zero(c, audio, tangent, dim);
    for (size_t i = 0; i < dim; i++) tangent[i] *= gate_audio;
    wubu_world_exp_zero(c, tangent, b_ball, dim);
    wubu_world_log_zero(c, action, tangent, dim);
    for (size_t i = 0; i < dim; i++) tangent[i] *= gate_action;
    wubu_world_exp_zero(c, tangent, t_ball, dim);
    /* Left gyroassociative law: a (+) (b (+) c) = (a (+) b) (+) gyr[a,b]c. */
    wubu_world_mobius_add(c, a_ball, b_ball, ab, dim);
    wubu_world_gyration(c, a_ball, b_ball, t_ball, gyr, dim);
    wubu_world_mobius_add(c, ab, gyr, out, dim);
    free(a_ball); free(b_ball); free(t_ball); free(gyr); free(ab);
    free(tangent);
    return 0;
}

int wubu_world_head_project(WuBuWorldHeadGeometry geom, double c,
                            const double *in, size_t dim, double scale,
                            double *out)
{
    if (!in || !out || dim == 0) return -1;
    if (geom == WUBU_WORLD_HEAD_HYPERBOLIC) {
        double *tangent = (double *)malloc(dim * sizeof(double));
        if (!tangent) return -1;
        for (size_t i = 0; i < dim; i++) tangent[i] = scale * in[i];
        wubu_world_exp_zero(c, tangent, out, dim);
        free(tangent);
        return 0;
    }
    if (geom == WUBU_WORLD_HEAD_EUCLIDEAN) {
        for (size_t i = 0; i < dim; i++) out[i] = scale * in[i];
        return 0;
    }
    if (geom == WUBU_WORLD_HEAD_SPHERICAL) {
        double norm = world_vec_norm(in, dim);
        if (norm <= WORLD_NUMERIC_FLOOR) {
            memset(out, 0, dim * sizeof(double));
            out[0] = scale;
            return 0;
        }
        double inv = scale / norm;
        for (size_t i = 0; i < dim; i++) out[i] = inv * in[i];
        return 0;
    }
    return -1;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-073: cross-modal attention with modality-pair bias
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_world_attn_bias_default(WuBuWorldAttnBias *bias,
                                  uint32_t n_modalities,
                                  double same_scale, double cross_scale)
{
    if (!bias) return;
    memset(bias, 0, sizeof(*bias));
    if (n_modalities > WUBU_WORLD_MAX_MODALITIES) {
        n_modalities = WUBU_WORLD_MAX_MODALITIES;
    }
    bias->n_modalities = n_modalities;
    for (uint32_t i = 0; i < n_modalities; i++) {
        for (uint32_t j = 0; j < n_modalities; j++) {
            bias->inv_temp[i][j] = (i == j) ? same_scale : cross_scale;
            bias->offset[i][j] = 0.0;
        }
    }
}

int wubu_world_cross_modal_attention(const WuBuWorldAttnBias *bias, double c,
                                     const double *query, uint32_t query_mod,
                                     const double *keys, const uint32_t *key_mods,
                                     uint32_t n_keys, size_t dim,
                                     double *weights_out, double *out)
{
    if (!bias || !query || !keys || !key_mods || !out || n_keys == 0 ||
        dim == 0 || query_mod >= bias->n_modalities) {
        return -1;
    }
    double *logits = (double *)malloc((size_t)n_keys * sizeof(double));
    double *weights = (double *)malloc((size_t)n_keys * sizeof(double));
    double *acc = (double *)calloc(dim, sizeof(double));
    double *tangent = (double *)malloc(dim * sizeof(double));
    if (!logits || !weights || !acc || !tangent) {
        free(logits); free(weights); free(acc); free(tangent);
        return -1;
    }
    for (uint32_t k = 0; k < n_keys; k++) {
        if (key_mods[k] >= bias->n_modalities) {
            free(logits); free(weights); free(acc); free(tangent);
            return -1;
        }
        double dist = wubu_world_distance(c, query,
                                          keys + (size_t)k * dim, dim);
        logits[k] = -bias->inv_temp[query_mod][key_mods[k]] * dist +
                    bias->offset[query_mod][key_mods[k]];
    }
    if (world_softmax(logits, n_keys, weights) != 0) {
        free(logits); free(weights); free(acc); free(tangent);
        return -1;
    }
    for (uint32_t k = 0; k < n_keys; k++) {
        wubu_world_log_zero(c, keys + (size_t)k * dim, tangent, dim);
        for (size_t i = 0; i < dim; i++) acc[i] += weights[k] * tangent[i];
    }
    wubu_world_exp_zero(c, acc, out, dim);
    if (weights_out) {
        memcpy(weights_out, weights, (size_t)n_keys * sizeof(double));
    }
    free(logits); free(weights); free(acc); free(tangent);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-075: recursive loop refinement with orthogonal sensory x_0 injection
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_world_loop_refine(double c, double *state, size_t dim,
                           const double *sensory_x0, uint32_t n_loops,
                           double step, double inject_weight, double *delta_out)
{
    if (!state || !sensory_x0 || dim == 0) return -1;
    double *s = (double *)malloc(dim * sizeof(double));
    double *e = (double *)malloc(dim * sizeof(double));
    if (!s || !e) {
        free(s); free(e);
        return -1;
    }
    wubu_world_log_zero(c, state, s, dim);
    wubu_world_log_zero(c, sensory_x0, e, dim);

    for (uint32_t loop = 0; loop < n_loops; loop++) {
        double s_norm2 = wubu_world_dot(s, s, dim);
        double projection_coeff = 0.0;
        if (s_norm2 > WORLD_NUMERIC_FLOOR) {
            projection_coeff = wubu_world_dot(e, s, dim) / s_norm2;
        }
        for (size_t i = 0; i < dim; i++) {
            double orth = e[i] - projection_coeff * s[i];
            s[i] += step * inject_weight * orth;
        }
    }
    double *updated = (double *)malloc(dim * sizeof(double));
    if (!updated) {
        free(s); free(e);
        return -1;
    }
    wubu_world_exp_zero(c, s, updated, dim);
    if (delta_out) {
        double sum = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double diff = updated[i] - state[i];
            sum += diff * diff;
        }
        *delta_out = sqrt(sum);
    }
    memcpy(state, updated, dim * sizeof(double));
    free(updated);
    free(s);
    free(e);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-076 / 077: modality loss weighting and gradient-norm balancing
 * ═══════════════════════════════════════════════════════════════════════════ */

double wubu_world_balanced_modality_loss(const double *loss_sums,
                                         const uint32_t *token_counts,
                                         const double *entropies,
                                         uint32_t n_modalities,
                                         const double *balance_weights)
{
    if (!loss_sums || !token_counts || n_modalities == 0) return 0.0;
    double total = 0.0;
    for (uint32_t m = 0; m < n_modalities; m++) {
        if (token_counts[m] == 0) continue;
        double ent = entropies ? entropies[m] : 1.0;
        if (ent < WORLD_NUMERIC_FLOOR) ent = WORLD_NUMERIC_FLOOR;
        double weight = balance_weights ? balance_weights[m] : 1.0;
        total += weight * loss_sums[m] /
                 ((double)token_counts[m] * ent);
    }
    return total;
}

void wubu_world_gradnorm_init(WuBuWorldGradNorm *st, uint32_t n_modalities,
                              double alpha, double target_norm, double ema_beta)
{
    if (!st) return;
    memset(st, 0, sizeof(*st));
    if (n_modalities > WUBU_WORLD_MAX_MODALITIES) {
        n_modalities = WUBU_WORLD_MAX_MODALITIES;
    }
    st->n_modalities = n_modalities;
    st->alpha = alpha;
    st->target_norm = target_norm > 0.0 ? target_norm : 1.0;
    st->ema_beta = world_clamp(ema_beta, 0.0, 1.0);
    for (uint32_t m = 0; m < n_modalities; m++) st->weight[m] = 1.0;
}

int wubu_world_gradnorm_update(WuBuWorldGradNorm *st,
                               const double *grad_norms, double *weights_out)
{
    if (!st || !grad_norms || st->n_modalities == 0 ||
        st->n_modalities > WUBU_WORLD_MAX_MODALITIES) return -1;
    for (uint32_t m = 0; m < st->n_modalities; m++) {
        double g = grad_norms[m] > 0.0 ? grad_norms[m] : WORLD_NUMERIC_FLOOR;
        if (!st->initialized) {
            st->ema[m] = g;
        } else {
            st->ema[m] = st->ema_beta * st->ema[m] +
                         (1.0 - st->ema_beta) * g;
        }
        if (st->ema[m] < WORLD_NUMERIC_FLOOR) st->ema[m] = WORLD_NUMERIC_FLOOR;
    }
    st->initialized = true;

    double raw[WUBU_WORLD_MAX_MODALITIES];
    double sum = 0.0;
    for (uint32_t m = 0; m < st->n_modalities; m++) {
        raw[m] = pow(st->target_norm / st->ema[m], st->alpha);
        sum += raw[m];
    }
    if (sum <= WORLD_NUMERIC_FLOOR) {
        for (uint32_t m = 0; m < st->n_modalities; m++) {
            st->weight[m] = 1.0;
        }
    } else {
        double scale = (double)st->n_modalities / sum;
        for (uint32_t m = 0; m < st->n_modalities; m++) {
            st->weight[m] = raw[m] * scale;
        }
    }
    if (weights_out) {
        for (uint32_t m = 0; m < st->n_modalities; m++) {
            weights_out[m] = st->weight[m];
        }
    }
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-078: Modality-AdaLN and position-resolved gradient conflict telemetry
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_world_adaln(const double *x, size_t dim, const double *gain,
                     const double *shift, double eps, double *out)
{
    if (!x || !out || dim == 0) return -1;
    if (!isfinite(eps) || eps < 0.0) eps = 0.0;
    double mean_sq = wubu_world_norm_sq(x, dim) / (double)dim;
    double rms = sqrt(mean_sq + eps);
    if (rms < WORLD_NUMERIC_FLOOR) rms = WORLD_NUMERIC_FLOOR;
    for (size_t i = 0; i < dim; i++) {
        double normalized = x[i] / rms;
        double g = gain ? gain[i] : 1.0;
        double s = shift ? shift[i] : 0.0;
        out[i] = normalized * g + s;
    }
    return 0;
}

int wubu_world_adaln_backward(const double *x, const double *grad_out,
                              size_t dim, const double *gain, double eps,
                              double *grad_x, double *grad_gain,
                              double *grad_shift)
{
    if (!x || !grad_out || !grad_x || dim == 0) return -1;
    if (!isfinite(eps) || eps < 0.0) eps = 0.0;
    double mean_sq = wubu_world_norm_sq(x, dim) / (double)dim;
    double rms = sqrt(mean_sq + eps);
    if (rms < WORLD_NUMERIC_FLOOR) rms = WORLD_NUMERIC_FLOOR;
    double ccoef = 0.0;
    for (size_t i = 0; i < dim; i++) {
        double g = gain ? gain[i] : 1.0;
        ccoef += grad_out[i] * g * x[i];
    }
    double denom = (double)dim * rms * rms * rms;
    for (size_t i = 0; i < dim; i++) {
        double g = gain ? gain[i] : 1.0;
        double dx = (grad_out[i] * g) / rms - (x[i] * ccoef) / denom;
        grad_x[i] = dx;
        if (grad_gain) grad_gain[i] = grad_out[i] * (x[i] / rms);
        if (grad_shift) grad_shift[i] = grad_out[i];
    }
    return 0;
}

int wubu_world_position_conflict(const double *grad_understanding,
                                 const double *grad_generation,
                                 uint32_t n_positions, size_t dim,
                                 double threshold, double *cos_out,
                                 double *conflict_out,
                                 uint8_t *conflict_mask)
{
    if (!grad_understanding || !grad_generation || n_positions == 0 ||
        dim == 0) {
        return -1;
    }
    for (uint32_t p = 0; p < n_positions; p++) {
        const double *gu = grad_understanding + (size_t)p * dim;
        const double *gg = grad_generation + (size_t)p * dim;
        double nu = world_vec_norm(gu, dim);
        double ng = world_vec_norm(gg, dim);
        double cos = 0.0;
        if (nu > WORLD_NUMERIC_FLOOR && ng > WORLD_NUMERIC_FLOOR) {
            cos = wubu_world_dot(gu, gg, dim) / (nu * ng);
            cos = world_clamp(cos, -1.0, 1.0);
        }
        double conflict = 0.5 * (1.0 - cos);
        if (cos_out) cos_out[p] = cos;
        if (conflict_out) conflict_out[p] = conflict;
        if (conflict_mask) conflict_mask[p] = (cos < threshold) ? 1u : 0u;
    }
    return 0;
}

int wubu_world_adaln_modulate(const double *grad, size_t dim, double conflict,
                              double gate, double *out)
{
    if (!grad || !out || dim == 0) return -1;
    double scale = 1.0 - gate * conflict;
    for (size_t i = 0; i < dim; i++) out[i] = scale * grad[i];
    return 0;
}
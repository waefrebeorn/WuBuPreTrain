/*
 * wubu_nest_merge.c -- Universal shell nesting merge for WuBu checkpoints.
 *
 * A WuBu model is a nesting of shells (one shell == one transformer layer),
 * each carrying its own Poincare ball curvature c_l and scale s_l with
 * c_l * s_l^2 = 1.  Merging nests one model's shells inside another's shells.
 *
 * Grounding:
 *   - wubu-nesting-gift/README.md and c11/test_wubu_nesting_isometry.c
 *     (R o T transition: pad, rescale by sqrt(c_i/c_j), rotate).
 *   - WuBuMath nested encoder / manifold algebra (wubu_absorb_* helpers).
 *   - WuBuHIVE Einstein midpoint consensus.
 *   - wubu-register-stacking packed registers.
 *   - WuBuCore structural bus.
 */
#include "wubu_nest_merge.h"
#include "wubu_plato_absorb.h"
#include "wubu_riemann_opt.h"
#include "wubu_quat_interp.h"
#include "wubu_nest_rot.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Small numeric helpers                                                     */
/* ------------------------------------------------------------------------- */

static uint64_t nest_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double nest_uniform01(uint64_t *state)
{
    return (double)(nest_splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static double nest_dot(const double *a, const double *b, uint32_t d)
{
    double s = 0.0;
    for (uint32_t j = 0u; j < d; j++) s += a[j] * b[j];
    return s;
}

static double nest_norm2(const double *a, uint32_t d)
{
    return nest_dot(a, a, d);
}

static uint32_t nest_min_u32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

static size_t nest_min_sz(size_t a, size_t b)
{
    return (a < b) ? a : b;
}

static int nest_cmp_double_asc(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

/* ------------------------------------------------------------------------- */
/* Config + orthogonal rotation                                              */
/* ------------------------------------------------------------------------- */

void wubu_nest_default_cfg(WuBuNestCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->match_cka      = 0.60;
    cfg->max_new_shells = 0u;
    cfg->max_anchors    = 96u;
    cfg->anchor_chunk   = 64u;
    cfg->n_chunks       = 8u;
    cfg->max_norm_ratio = 0.90;
    cfg->eps            = 1e-9;
    cfg->seed           = 0x5eedULL;
    cfg->dry_run        = false;
    cfg->wake_scale     = 0.0;
    cfg->allow_partial_attn = false;
    cfg->merge_order = WUBU_SHELL_MERGE_GREEDY;
    cfg->quat_shell_interp = true;
}

int wubu_nest_rotation(uint64_t seed, uint32_t dim, double *rot_out)
{
    if (!rot_out || dim == 0u) return -1;
    for (uint32_t i = 0u; i < dim; i++) {
        for (uint32_t j = 0u; j < dim; j++)
            rot_out[(size_t)i * dim + j] = (i == j) ? 1.0 : 0.0;
    }
    uint64_t st = seed ? seed : 0x9e3779b97f4a7c15ULL;
    size_t n_rot = (size_t)dim * 6u;
    for (size_t k = 0u; k < n_rot; k++) {
        uint32_t i = (uint32_t)(nest_splitmix64(&st) % dim);
        uint32_t j = (uint32_t)(nest_splitmix64(&st) % dim);
        if (i == j) continue;
        double theta = nest_uniform01(&st) * 6.283185307179586476925286766559;
        double cs = cos(theta), sn = sin(theta);
        for (uint32_t c = 0u; c < dim; c++) {
            double a = rot_out[(size_t)i * dim + c];
            double b = rot_out[(size_t)j * dim + c];
            rot_out[(size_t)i * dim + c] = cs * a - sn * b;
            rot_out[(size_t)j * dim + c] = sn * a + cs * b;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* WuBu nesting transition R o T                                             */
/* ------------------------------------------------------------------------- */

int wubu_nest_transition(const double *x, uint32_t d_from, double c_from,
                         uint32_t d_to, double c_to,
                         const double *rot, uint32_t rot_dim,
                         double *out)
{
    if (!x || !out || d_from == 0u || d_to == 0u) return -1;
    if (!(c_from > 0.0) || !(c_to > 0.0)) return -1;
    if (rot && rot_dim != d_to) return -1;

    double scale = sqrt(c_from / c_to);
    double *tmp = (double *)malloc((size_t)d_to * sizeof(double));
    if (!tmp) return -1;
    for (uint32_t k = 0u; k < d_to; k++)
        tmp[k] = (k < d_from) ? scale * x[k] : 0.0;

    int rc = 0;
    if (rot) {
        for (uint32_t i = 0u; i < d_to; i++) {
            double acc = 0.0;
            for (uint32_t j = 0u; j < d_to; j++)
                acc += rot[(size_t)i * d_to + j] * tmp[j];
            out[i] = acc;
        }
    } else {
        memcpy(out, tmp, (size_t)d_to * sizeof(double));
    }
    free(tmp);
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Gyrovector Einstein midpoint                                              */
/* ------------------------------------------------------------------------- */

int wubu_nest_einstein_midpoint(const double *pts, const double *weights,
                                size_t n, uint32_t dim, double c, double eps,
                                double *out)
{
    if (!pts || !weights || !out || n == 0u || dim == 0u) return -1;
    if (!(c > 0.0) || !(eps > 0.0)) return -1;

    double y0_sum = 0.0;
    double *yt_sum = (double *)calloc((size_t)dim, sizeof(double));
    if (!yt_sum) return -1;
    double wsum = 0.0;
    for (size_t k = 0u; k < n; k++) {
        double w = weights[k];
        if (!(w > 0.0)) continue;
        const double *p = pts + k * dim;
        double n2 = nest_norm2(p, dim);
        double denom = 1.0 - c * n2;
        if (denom < eps) denom = eps;
        double y0 = (1.0 + c * n2) / denom;
        double sc = 2.0 * sqrt(c) / denom;
        y0_sum += w * y0;
        for (uint32_t j = 0u; j < dim; j++) yt_sum[j] += w * sc * p[j];
        wsum += w;
    }
    if (!(wsum > 0.0)) { free(yt_sum); return -1; }
    y0_sum /= wsum;
    double yt2 = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        yt_sum[j] /= wsum;
        yt2 += yt_sum[j] * yt_sum[j];
    }
    double ln2 = y0_sum * y0_sum - yt2;
    if (ln2 < eps) ln2 = eps;
    double ln = sqrt(ln2);
    double y0n = y0_sum / ln;
    if (y0n < 0.0) y0n = -y0n;
    double denom = sqrt(c) * (y0n + 1.0);
    if (!(denom > eps)) { free(yt_sum); return -1; }
    for (uint32_t j = 0u; j < dim; j++) {
        double v = yt_sum[j] / (ln * denom);
        out[j] = isfinite(v) ? v : 0.0;
    }
    free(yt_sum);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Geodesic / Einstein checkpoint midpoint blending                          */
/* ------------------------------------------------------------------------- */

static bool riem_vec_finite_nest(const double *v, size_t d)
{
    if (!v) return false;
    for (size_t j = 0u; j < d; j++) {
        if (!isfinite(v[j])) return false;
    }
    return true;
}

int wubu_nest_geodesic_point(double c, const double *a, const double *b,
                             double alpha, size_t d, double *out)
{
    if (!a || !b || !out || d == 0u) return -1;
    if (!isfinite(c) || !(c > 0.0) || !isfinite(alpha)) return -1;
    if (!riem_vec_finite_nest(a, d) || !riem_vec_finite_nest(b, d)) return -1;
    if (alpha <= 0.0) {
        memcpy(out, a, d * sizeof(double));
        return 0;
    }
    if (alpha >= 1.0) {
        memcpy(out, b, d * sizeof(double));
        return 0;
    }
    double *v = (double *)calloc(d, sizeof(double));
    if (!v) return -1;
    wubu_riem_log_map(c, a, b, v, d);
    for (size_t j = 0u; j < d; j++) v[j] *= alpha;
    wubu_riem_exp_map(c, a, v, out, d);
    free(v);
    wubu_riem_project(c, out, d, 1e-12);
    return riem_vec_finite_nest(out, d) ? 0 : -1;
}

int wubu_nest_midpoint_blend_multi(const float *const *points,
                                   const double *weights, size_t n_points,
                                   size_t n_params, size_t group_dim,
                                   int mode, double c, double max_bn2,
                                   float *out, WuBuNestMidpointReport *report)
{
    if (!points || !out || n_points == 0u || n_params == 0u) return -1;
    if (!isfinite(c) || !(c > 0.0)) return -1;
    if (!(max_bn2 > 0.0) || max_bn2 > 1.0) return -1;
    if (mode != WUBU_NEST_BLEND_ARITHMETIC && mode != WUBU_NEST_BLEND_EINSTEIN &&
        mode != WUBU_NEST_BLEND_GEODESIC) return -1;
    for (size_t p = 0u; p < n_points; p++) {
        if (!points[p]) return -1;
        if (weights && !(weights[p] >= 0.0)) return -1;
    }
    double wsum = 0.0;
    for (size_t p = 0u; p < n_points; p++) {
        wsum += weights ? weights[p] : 1.0;
    }
    if (!(wsum > 0.0)) return -1;

    if (group_dim == 0u || group_dim > n_params) group_dim = n_params;
    double *work = (double *)calloc(n_points * group_dim, sizeof(double));
    double *tmp = (double *)calloc(group_dim, sizeof(double));
    if (!work || !tmp) { free(work); free(tmp); return -1; }

    WuBuNestMidpointReport local;
    memset(&local, 0, sizeof(local));
    local.alpha = n_points > 1u
        ? (wsum - (weights ? weights[0] : 1.0)) / wsum
        : 0.0;

    int rc = 0;
    for (size_t off = 0u; off < n_params && rc == 0; off += group_dim) {
        size_t d = n_params - off < group_dim ? n_params - off : group_dim;
        bool finite = true;
        bool in_ball = (mode != WUBU_NEST_BLEND_ARITHMETIC);
        double peak_bn2 = 0.0;
        for (size_t p = 0u; p < n_points; p++) {
            double n2 = 0.0;
            for (size_t j = 0u; j < d; j++) {
                double v = (double)points[p][off + j];
                work[p * group_dim + j] = v;
                if (!isfinite(v)) finite = false;
                n2 += v * v;
            }
            double bn2 = c * n2;
            if (!isfinite(bn2)) finite = false;
            if (bn2 > peak_bn2) peak_bn2 = bn2;
        }
        if (peak_bn2 > local.max_endpoint_bn2) local.max_endpoint_bn2 = peak_bn2;
        if (!finite) { rc = -1; break; }
        if (peak_bn2 >= max_bn2) in_ball = false;
        const bool geometric_group = in_ball;

        if (!in_ball) {
            for (size_t j = 0u; j < d; j++) {
                double acc = 0.0;
                for (size_t p = 0u; p < n_points; p++) {
                    double wp = weights ? weights[p] : 1.0;
                    acc += wp * work[p * group_dim + j];
                }
                tmp[j] = acc / wsum;
            }
            if (mode != WUBU_NEST_BLEND_ARITHMETIC) local.fallback_groups++;
        } else if (mode == WUBU_NEST_BLEND_EINSTEIN) {
            const double *ptrs[WUBU_NEST_MAX_DONORS + 1u];
            double wts[WUBU_NEST_MAX_DONORS + 1u];
            if (n_points > WUBU_NEST_MAX_DONORS + 1u) {
                rc = -1;
                break;
            }
            for (size_t p = 0u; p < n_points; p++) {
                ptrs[p] = work + p * group_dim;
                wts[p] = weights ? weights[p] : 1.0;
            }
            for (size_t j = 0u; j < d; j++) tmp[j] = NAN;
            if (wubu_riem_einstein_midpoint(c, ptrs, wts, n_points, tmp, d) != 0 ||
                !riem_vec_finite_nest(tmp, d)) {
                rc = -1;
                break;
            }
            wubu_riem_project(c, tmp, d, 1e-12);
            local.geodesic_groups++;
        } else {
            memcpy(tmp, work, d * sizeof(double));
            double running = weights ? weights[0] : 1.0;
            for (size_t p = 1u; p < n_points; p++) {
                double wp = weights ? weights[p] : 1.0;
                double denom = running + wp;
                if (!(denom > 0.0)) continue;
                double frac = wp / denom;
                if (wubu_nest_geodesic_point(c, tmp, work + p * group_dim,
                                             frac, d, tmp) != 0) {
                    rc = -1;
                    break;
                }
                wubu_riem_project(c, tmp, d, 1e-12);
                running = denom;
            }
            if (rc == 0) local.geodesic_groups++;
        }
        if (rc != 0) break;

        double bn2_out = 0.0;
        for (size_t j = 0u; j < d; j++) {
            if (!isfinite(tmp[j])) rc = -1;
            out[off + j] = (float)tmp[j];
            bn2_out += tmp[j] * tmp[j];
        }
        if (rc != 0) break;
        bn2_out *= c;
        if (geometric_group && bn2_out > local.max_bn2) local.max_bn2 = bn2_out;

        if (n_points >= 2u && geometric_group) {
            const double *a = work;
            const double *b = work + (n_points - 1u) * group_dim;
            double dab = wubu_riem_distance(c, a, b, d);
            double dam = wubu_riem_distance(c, a, tmp, d);
            double dmb = wubu_riem_distance(c, tmp, b, d);
            if (isfinite(dab) && isfinite(dam) && isfinite(dmb) && dab > 0.0) {
                double excess = dam + dmb - dab;
                if (excess > local.max_path_excess) local.max_path_excess = excess;
                double ratio = (dam > dmb ? dam : dmb) / dab;
                if (ratio > local.max_step_ratio) local.max_step_ratio = ratio;
            }
        }
        local.groups++;
    }

    free(work);
    free(tmp);
    if (report) *report = local;
    return rc;
}

int wubu_nest_midpoint_blend(const float *parent, const float *peer,
                             size_t n_params, size_t group_dim,
                             int mode, double c, double alpha, double max_bn2,
                             float *out, WuBuNestMidpointReport *report)
{
    if (!parent || !peer || !out) return -1;
    if (!isfinite(alpha) || alpha < 0.0 || alpha > 1.0) return -1;
    const float *pts[2] = { parent, peer };
    double wts[2] = { 1.0 - alpha, alpha };
    return wubu_nest_midpoint_blend_multi(pts, wts, 2u, n_params, group_dim,
                                          mode, c, max_bn2, out, report);
}

double wubu_nest_geodesic_cka(size_t n,
                              const double *x, uint32_t dx, double c_x,
                              const double *y, uint32_t dy, double c_y,
                              double sigma, double eps)
{
    if (n < 2u || !x || !y || dx == 0u || dy == 0u) return -1.0;
    if (!(sigma > 0.0) || !(eps > 0.0)) return -1.0;
    return wubu_absorb_cka(n, x, dx, c_x, y, dy, c_y, true, sigma, eps);
}

static double nest_median_pairwise_dist(const double *x, size_t n, uint32_t d,
                                        double c, double eps)
{
    if (n < 2u || !x) return 1.0;
    size_t npairs = n * (n - 1u) / 2u;
    double *dist = (double *)malloc(npairs * sizeof(double));
    if (!dist) return 1.0;
    size_t k = 0u;
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = i + 1u; j < n; j++) {
            double dv = wubu_absorb_dist(x + i * d, x + j * d, d, c, eps);
            if (dv < 0.0) dv = 0.0;
            dist[k++] = dv;
        }
    }
    qsort(dist, npairs, sizeof(double), nest_cmp_double_asc);
    double med = dist[npairs / 2u];
    free(dist);
    if (!(med > 1e-6)) med = 1e-6;
    return med;
}

/* ------------------------------------------------------------------------- */
/* Isometry invariant + gradient checks                                      */
/* ------------------------------------------------------------------------- */

static double nest_scale_probe(uint32_t dim, double c_from, double c_to,
                               double *out)
{
    double probe[32];
    memset(probe, 0, sizeof(probe));
    probe[0] = 1.0;
    if (wubu_nest_transition(probe, dim, c_from, dim, c_to, NULL, 0u, out) != 0)
        return -1.0;
    double n2 = nest_norm2(out, dim);
    if (!(n2 > 1e-30)) return -1.0;
    return sqrt(n2);
}

int wubu_nest_isometry_check(double *bn2_err, double *conf_err,
                             double *dist_err, double *scale_err)
{
    double eb = 0.0, ec = 0.0, ed = 0.0, es = 0.0;
    const uint32_t dims[4] = { 4u, 8u, 16u, 32u };
    const double curvs[4] = { 0.05, 0.25, 1.0, 2.5 };
    double rot[32u * 32u];
    double x[32u], y[32u], tx[32u], ty[32u], probe_out[32u];
    uint64_t st = 0x123456789abcdefULL;

    for (size_t ci = 0u; ci < 4u; ci++) {
        double c0 = curvs[ci];
        /* Shell scale s(c) = 1/sqrt(c), measured through the real transition
         * into the unit-curvature ball instead of plugging the formula back in. */
        double m0 = nest_scale_probe(4u, c0, 1.0, probe_out);
        if (m0 < 0.0) return -1;
        double s0_meas = 1.0 / m0;
        double es_v = fabs(c0 * s0_meas * s0_meas - 1.0);
        if (es_v > es) es = es_v;

        for (size_t cj = 0u; cj < 4u; cj++) {
            double c1 = curvs[cj];
            double m1 = nest_scale_probe(4u, c1, 1.0, probe_out);
            if (m1 < 0.0) return -1;
            double s1_meas = 1.0 / m1;
            es_v = fabs(c1 * s1_meas * s1_meas - 1.0);
            if (es_v > es) es = es_v;

            double realized = nest_scale_probe(4u, c0, c1, probe_out);
            if (realized < 0.0) return -1;
            double expected = s1_meas / s0_meas;
            es_v = fabs(realized - expected) / (fabs(expected) + 1e-30);
            if (es_v > es) es = es_v;

            for (size_t di = 0u; di < 4u; di++) {
                uint32_t d_from = dims[di];
                for (size_t dj = 0u; dj < 4u; dj++) {
                    uint32_t d_to = dims[dj];
                    if (wubu_nest_rotation(st + (uint64_t)(di * 64u + dj * 16u +
                                                           ci * 4u + cj),
                                           d_to, rot) != 0) return -1;
                    for (uint32_t j = 0u; j < d_from; j++) {
                        x[j] = 2.0 * nest_uniform01(&st) - 1.0;
                        y[j] = 2.0 * nest_uniform01(&st) - 1.0;
                    }
                    double nx = sqrt(nest_norm2(x, d_from));
                    double ny = sqrt(nest_norm2(y, d_from));
                    if (nx < 1e-12 || ny < 1e-12) continue;
                    double rx = 0.40 / sqrt(c0);
                    double ry = 0.55 / sqrt(c0);
                    for (uint32_t j = 0u; j < d_from; j++) {
                        x[j] *= rx / nx;
                        y[j] *= ry / ny;
                    }
                    /* Truncation (d_to < d_from) is lossless for zero tails. */
                    for (uint32_t j = d_to; j < d_from; j++) {
                        x[j] = 0.0;
                        y[j] = 0.0;
                    }
                    /* Transition into (d_to, c1). */
                    if (wubu_nest_transition(x, d_from, c0, d_to, c1, rot, d_to, tx) != 0) return -1;
                    if (wubu_nest_transition(y, d_from, c0, d_to, c1, rot, d_to, ty) != 0) return -1;

                    double b0 = c0 * nest_norm2(x, d_from);
                    double b1 = c1 * nest_norm2(tx, d_to);
                    double eb_v = fabs(b1 - b0);
                    if (eb_v > eb) eb = eb_v;

                    double conf0 = 2.0 / (1.0 - b0);
                    double conf1 = 2.0 / (1.0 - b1);
                    double ec_v = fabs(conf1 - conf0) / (fabs(conf0) + 1e-30);
                    if (ec_v > ec) ec = ec_v;

                    double d0 = wubu_absorb_dist(x, y, d_from, c0, 1e-12);
                    double d1 = wubu_absorb_dist(tx, ty, d_to, c1, 1e-12);
                    double s0 = 1.0 / sqrt(c0);
                    double s1 = 1.0 / sqrt(c1);
                    double ed_v = fabs(d1 / s1 - d0 / s0);
                    if (ed_v > ed) ed = ed_v;
                }
            }
        }
    }
    if (bn2_err) *bn2_err = eb;
    if (conf_err) *conf_err = ec;
    if (dist_err) *dist_err = ed;
    if (scale_err) *scale_err = es;
    return 0;
}

int wubu_nest_anchor_loss_grad(size_t n,
                               const double *x, uint32_t dx, double c_x,
                               const double *y, uint32_t dy, double c_y,
                               double sigma, double eps,
                               double *grad_x, double *loss_out)
{
    if (n < 2u || !x || !y || !grad_x || dx == 0u || dy == 0u) return -1;
    if (!(c_x > 0.0) || !(c_y > 0.0) || !(sigma > 0.0) || !(eps > 0.0)) return -1;

    size_t nn = n * n;
    double *kx = (double *)malloc(nn * sizeof(double));
    double *ky = (double *)malloc(nn * sizeof(double));
    double *rx = (double *)calloc(n, sizeof(double));
    double *ry = (double *)calloc(n, sizeof(double));
    double *hx = (double *)malloc(nn * sizeof(double));
    double *hy = (double *)malloc(nn * sizeof(double));
    double *dLdK = (double *)malloc(nn * sizeof(double));
    double *rowsum = (double *)calloc(n, sizeof(double));
    double *gd = (double *)malloc((size_t)dx * sizeof(double));
    double *gd2 = (double *)malloc((size_t)dx * sizeof(double));
    int rc = 0;
    if (!kx || !ky || !rx || !ry || !hx || !hy || !dLdK || !rowsum || !gd || !gd2) {
        rc = -1;
        goto cleanup;
    }

    double inv2s2 = 1.0 / (2.0 * sigma * sigma);
    double mx = 0.0, my = 0.0;
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            double d_x = wubu_absorb_dist(x + i * dx, x + j * dx, dx, c_x, eps);
            double d_y = wubu_absorb_dist(y + i * dy, y + j * dy, dy, c_y, eps);
            if (d_x < 0.0 || d_y < 0.0) { rc = -1; goto cleanup; }
            double vx = exp(-d_x * d_x * inv2s2);
            double vy = exp(-d_y * d_y * inv2s2);
            kx[i * n + j] = vx;
            ky[i * n + j] = vy;
            rx[i] += vx;
            ry[i] += vy;
            mx += vx;
            my += vy;
        }
    }
    for (size_t i = 0u; i < n; i++) {
        rx[i] /= (double)n;
        ry[i] /= (double)n;
    }
    mx /= (double)nn;
    my /= (double)nn;

    double hxy = 0.0, hxx = 0.0, hyy = 0.0;
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            double cx = kx[i * n + j] - rx[i] - rx[j] + mx;
            double cy = ky[i * n + j] - ry[i] - ry[j] + my;
            hx[i * n + j] = cx;
            hy[i * n + j] = cy;
            hxy += cx * cy;
            hxx += cx * cx;
            hyy += cy * cy;
        }
    }
    double denom = sqrt(hxx * hyy);
    double cka = (denom > eps) ? (hxy / denom) : 0.0;
    if (cka < 0.0) cka = 0.0;
    if (cka > 1.0) cka = 1.0;
    if (loss_out) *loss_out = 1.0 - cka;
    memset(grad_x, 0, (size_t)n * dx * sizeof(double));
    if (!(denom > eps) || !(hxx > eps)) goto cleanup;

    /* G = dL/dHx for L = 1 - hxy / sqrt(hxx*hyy). */
    double tot = 0.0;
    for (size_t i = 0u; i < nn; i++) {
        hx[i] = -(hy[i] / denom - cka * hx[i] / hxx);
        tot += hx[i];
    }
    for (size_t i = 0u; i < n; i++) {
        double rs = 0.0;
        for (size_t j = 0u; j < n; j++) rs += hx[i * n + j];
        rowsum[i] = rs;
    }
    double invn = 1.0 / (double)n;
    double invnn = invn * invn;
    for (size_t p = 0u; p < n; p++) {
        for (size_t q = 0u; q < n; q++)
            dLdK[p * n + q] = hx[p * n + q] -
                              (rowsum[p] + rowsum[q]) * invn + tot * invnn;
    }

    double sig2 = sigma * sigma;
    for (size_t p = 0u; p < n; p++) {
        for (size_t q = p + 1u; q < n; q++) {
            double d = wubu_absorb_dist(x + p * dx, x + q * dx, dx, c_x, eps);
            if (!(d > 0.0)) continue;
            if (!(wubu_absorb_dist_grad(x + p * dx, x + q * dx, dx, c_x, eps, gd) > 0.0)) {
                rc = -1;
                goto cleanup;
            }
            if (!(wubu_absorb_dist_grad(x + q * dx, x + p * dx, dx, c_x, eps, gd2) > 0.0)) {
                rc = -1;
                goto cleanup;
            }
            double k = exp(-d * d * inv2s2);
            double factor = -(d * k / sig2) * (dLdK[p * n + q] + dLdK[q * n + p]);
            for (uint32_t j = 0u; j < dx; j++) {
                grad_x[p * dx + j] += factor * gd[j];
                /* Hyperbolic distance is symmetric but not translation-invariant:
                 * the gradient wrt the second argument is not -gd. */
                grad_x[q * dx + j] += factor * gd2[j];
            }
        }
    }

cleanup:
    free(kx); free(ky); free(rx); free(ry);
    free(hx); free(hy); free(dLdK); free(rowsum); free(gd); free(gd2);
    return rc;
}

int wubu_nest_gradient_check(double *max_abs_err)
{
    enum { N_ANCH = 5, DIM_ANCH = 4 };
    const double c = 0.7;
    const double sigma = 0.35;
    const double eps = 1e-12;
    double x[N_ANCH * DIM_ANCH], y[N_ANCH * DIM_ANCH];
    double g_an[N_ANCH * DIM_ANCH], g_fd[N_ANCH * DIM_ANCH];
    uint64_t st = 0x51ee7ULL;

    for (size_t k = 0u; k < (size_t)(N_ANCH * DIM_ANCH); k++) {
        x[k] = 0.24 * (2.0 * nest_uniform01(&st) - 1.0);
        y[k] = 0.30 * (2.0 * nest_uniform01(&st) - 1.0);
    }
    double loss0 = 0.0;
    if (wubu_nest_anchor_loss_grad(N_ANCH, x, DIM_ANCH, c, y, DIM_ANCH, c,
                                   sigma, eps, g_an, &loss0) != 0)
        return -1;
    if (!(loss0 > 1e-6) || !(loss0 < 1.0 - 1e-6)) return -1;

    double h = 1e-6;
    for (size_t k = 0u; k < (size_t)(N_ANCH * DIM_ANCH); k++) {
        double xp[N_ANCH * DIM_ANCH], xm[N_ANCH * DIM_ANCH];
        memcpy(xp, x, sizeof(xp));
        memcpy(xm, x, sizeof(xm));
        xp[k] += h;
        xm[k] -= h;
        double cka_p = wubu_nest_geodesic_cka(N_ANCH, xp, DIM_ANCH, c,
                                              y, DIM_ANCH, c, sigma, eps);
        double cka_m = wubu_nest_geodesic_cka(N_ANCH, xm, DIM_ANCH, c,
                                              y, DIM_ANCH, c, sigma, eps);
        if (!(cka_p >= 0.0) || !(cka_m >= 0.0)) return -1;
        g_fd[k] = ((1.0 - cka_p) - (1.0 - cka_m)) / (2.0 * h);
    }
    double emax = 0.0;
    for (size_t k = 0u; k < (size_t)(N_ANCH * DIM_ANCH); k++) {
        double e = fabs(g_an[k] - g_fd[k]);
        if (e > emax) emax = e;
    }
    if (max_abs_err) *max_abs_err = emax;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Anchor shell representation capture                                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    double  *reps;      /* [n_layers * row_stride * dim] */
    uint32_t n_layers;
    uint32_t n_rows;
    uint32_t dim;
    size_t   row_stride; /* allocated rows per layer (>= n_rows) */
} WuBuNestAnchors;

static void nest_anchors_free(WuBuNestAnchors *a)
{
    if (!a) return;
    free(a->reps);
    memset(a, 0, sizeof(*a));
}

static int nest_lift_row(const float *xn, uint32_t d, double c,
                         double max_norm_ratio, double *out)
{
    double nr2 = 0.0;
    for (uint32_t j = 0u; j < d; j++) nr2 += (double)xn[j] * (double)xn[j];
    double nr = sqrt(nr2);
    if (!(nr > 1e-12)) {
        for (uint32_t j = 0u; j < d; j++) out[j] = 0.0;
        return 0;
    }
    double rel = nr / sqrt((double)d);
    if (rel > 1.0) rel = 1.0;
    double target_r = 0.20 + 0.55 * rel;
    if (target_r > max_norm_ratio) target_r = max_norm_ratio;
    double scale = target_r / (sqrt(c) * nr);
    for (uint32_t j = 0u; j < d; j++) out[j] = (double)xn[j] * scale;
    return 0;
}

static int nest_capture_shells(const WuBuModel *m,
                               const uint8_t *anchors, size_t anchors_len,
                               const WuBuNestCfg *cfg, WuBuNestAnchors *out)
{
    if (!m || !m->params || !anchors || anchors_len < 3u || !cfg || !out) return -1;
    memset(out, 0, sizeof(*out));
    uint32_t L = m->cfg.n_layers;
    uint32_t D = m->cfg.d_model;
    if (L == 0u || D == 0u || L > WUBU_MODEL_MAX_LAYERS) return -1;

    size_t T = (m->cfg.ctx_len > 0u) ? (size_t)m->cfg.ctx_len : 64u;
    if (T < 2u) T = 2u;
    size_t n_chunks = cfg->n_chunks ? cfg->n_chunks : 8u;
    size_t max_rows = cfg->max_anchors ? cfg->max_anchors : 96u;
    if (max_rows < 2u) max_rows = 2u;
    size_t want_len = T + 2u;
    if (cfg->anchor_chunk > want_len) want_len = cfg->anchor_chunk;
    if (max_rows > n_chunks * T) max_rows = n_chunks * T;
    if (max_rows < 2u) max_rows = 2u;

    float *tmp = (float *)malloc((size_t)L * T * D * sizeof(float));
    double *reps = (double *)calloc((size_t)L * max_rows * D, sizeof(double));
    if (!tmp || !reps) {
        free(tmp); free(reps);
        return -1;
    }

    size_t rows = 0u;
    for (size_t ci = 0u; ci < n_chunks && rows < max_rows; ci++) {
        size_t off = (anchors_len / n_chunks) * ci;
        if (off >= anchors_len) break;
        size_t len = anchors_len - off;
        if (len > want_len) len = want_len;
        if (len < 3u) break;

        memset(tmp, 0, (size_t)L * T * D * sizeof(float));
        wubu_probe_begin_ffn_capture(tmp, T, D, L);
        WuBuEvalStats est;
        int erc = wubu_eval_bytes_ex(m, anchors + off, len, 1, 0u, 0u, &est);
        size_t rl[WUBU_MODEL_MAX_LAYERS];
        for (uint32_t l = 0u; l < L; l++) rl[l] = wubu_probe_ffn_capture_rows(l);
        wubu_probe_end_ffn_capture();
        if (erc != 0) break;

        size_t take = nest_min_sz(rl[0], nest_min_sz(max_rows - rows, T));
        for (uint32_t l = 1u; l < L; l++) {
            if (rl[l] < take) take = rl[l];
        }
        if (take == 0u) continue;

        for (uint32_t l = 0u; l < L; l++) {
            double cl = wubu_layer_curvature(m, l);
            for (size_t r = 0u; r < take; r++) {
                const float *xn = tmp + ((size_t)l * T + r) * D;
                double *dst = reps + ((size_t)l * max_rows + rows + r) * D;
                nest_lift_row(xn, D, cl, cfg->max_norm_ratio, dst);
            }
        }
        rows += take;
    }

    free(tmp);
    if (rows < 2u) { free(reps); return -1; }
    out->reps = reps;
    out->n_layers = L;
    out->n_rows = (uint32_t)rows;
    out->dim = D;
    out->row_stride = max_rows;
    return 0;
}

static double nest_max_bn2(const WuBuModel *m, const WuBuNestAnchors *a)
{
    double mx = 0.0;
    for (uint32_t l = 0u; l < a->n_layers; l++) {
        double cl = wubu_layer_curvature(m, l);
        for (uint32_t r = 0u; r < a->n_rows; r++) {
            const double *row = a->reps + ((size_t)l * a->row_stride + r) * a->dim;
            double v = cl * nest_norm2(row, a->dim);
            if (v > mx) mx = v;
        }
    }
    return mx;
}

int wubu_nest_anchor_stats(const WuBuModel *m, const uint8_t *anchors,
                           size_t anchors_len, const WuBuNestCfg *cfg,
                           double *max_bn2, uint32_t *n_rows, uint32_t *n_layers)
{
    WuBuNestAnchors a;
    if (nest_capture_shells(m, anchors, anchors_len, cfg, &a) != 0) return -1;
    if (max_bn2) *max_bn2 = nest_max_bn2(m, &a);
    if (n_rows) *n_rows = a.n_rows;
    if (n_layers) *n_layers = a.n_layers;
    nest_anchors_free(&a);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Layer tensor transfer through the nesting transition                      */
/* ------------------------------------------------------------------------- */

/* dst[j] = scale * sum_b R[j,b] * src[b]  (b < min(d_from,d_to)) */
static void nest_vec_transfer(float *dst, uint32_t d_to,
                              const float *src, uint32_t d_from,
                              double scale, const double *rot)
{
    uint32_t m = nest_min_u32(d_from, d_to);
    for (uint32_t j = 0u; j < d_to; j++) {
        double acc = 0.0;
        for (uint32_t b = 0u; b < m; b++)
            acc += rot[(size_t)j * d_to + b] * (double)src[b];
        dst[j] = (float)(scale * acc);
    }
}

/* dst = R P src P^T R^T  (square d_from x d_from -> d_to x d_to). */
static void nest_square_transfer(float *dst, uint32_t d_to,
                                 const float *src, uint32_t d_from,
                                 const double *rot, double *scratch)
{
    uint32_t m = nest_min_u32(d_from, d_to);
    double *A = scratch;
    double *B = scratch + (size_t)d_to * d_to;
    for (uint32_t i = 0u; i < d_to; i++) {
        for (uint32_t j = 0u; j < d_to; j++)
            A[(size_t)i * d_to + j] = (i < m && j < m) ? (double)src[(size_t)i * d_from + j] : 0.0;
    }
    for (uint32_t i = 0u; i < d_to; i++) {
        for (uint32_t c = 0u; c < d_to; c++) {
            double acc = 0.0;
            for (uint32_t b = 0u; b < d_to; b++)
                acc += A[(size_t)i * d_to + b] * rot[(size_t)c * d_to + b];
            B[(size_t)i * d_to + c] = acc;
        }
    }
    for (uint32_t i = 0u; i < d_to; i++) {
        for (uint32_t c = 0u; c < d_to; c++) {
            double acc = 0.0;
            for (uint32_t b = 0u; b < d_to; b++)
                acc += rot[(size_t)i * d_to + b] * B[(size_t)b * d_to + c];
            dst[(size_t)i * d_to + c] = (float)acc;
        }
    }
}

/* dst (f_to x d_to) = (1/scale) * src (f_from x d_from) * P^T R^T */
static void nest_rect_in_transfer(float *dst, uint32_t f_to, uint32_t d_to,
                                  const float *src, uint32_t f_from, uint32_t d_from,
                                  double scale, const double *rot)
{
    uint32_t m = nest_min_u32(d_from, d_to);
    uint32_t fm = nest_min_u32(f_from, f_to);
    double inv = 1.0 / scale;
    for (uint32_t r = 0u; r < f_to; r++) {
        for (uint32_t c = 0u; c < d_to; c++) {
            double acc = 0.0;
            if (r < fm) {
                for (uint32_t b = 0u; b < m; b++)
                    acc += (double)src[(size_t)r * d_from + b] * rot[(size_t)c * d_to + b];
            }
            dst[(size_t)r * d_to + c] = (float)(inv * acc);
        }
    }
}

/* dst (d_to x f_to) = scale * R P * src (d_from x f_from) */
static void nest_rect_out_transfer(float *dst, uint32_t d_to, uint32_t f_to,
                                   const float *src, uint32_t d_from, uint32_t f_from,
                                   double scale, const double *rot)
{
    uint32_t m = nest_min_u32(d_from, d_to);
    uint32_t fm = nest_min_u32(f_from, f_to);
    for (uint32_t i = 0u; i < d_to; i++) {
        for (uint32_t f = 0u; f < f_to; f++) {
            double acc = 0.0;
            if (f < fm) {
                for (uint32_t b = 0u; b < m; b++)
                    acc += rot[(size_t)i * d_to + b] * (double)src[(size_t)b * f_from + f];
            }
            dst[(size_t)i * f_to + f] = (float)(scale * acc);
        }
    }
}

static void nest_conv_transfer(float *dst, uint32_t d_to,
                               const float *src, uint32_t d_from,
                               double scale, const double *rot)
{
    uint32_t m = nest_min_u32(d_from, d_to);
    uint32_t K = WUBU_MODEL_CONV_K;
    for (uint32_t j = 0u; j < d_to; j++) {
        for (uint32_t k = 0u; k < K; k++) {
            double acc = 0.0;
            for (uint32_t b = 0u; b < m; b++)
                acc += rot[(size_t)j * d_to + b] * (double)src[(size_t)b * K + k];
            dst[(size_t)j * K + k] = (float)(scale * acc);
        }
    }
}

/* Transfer donor layer `dl` (block at donor->params) into dst (receiver block)
 * through R o T.  Returns 0 on success. */
static int nest_transfer_layer_block(const WuBuModel *donor, uint32_t dlayer,
                                     const WuBuModel *recv,
                                     double c_src, double c_dst,
                                     const double *rot, float *dst)
{
    const WuBuConfig *dc = &donor->cfg;
    const WuBuConfig *rc = &recv->cfg;
    uint32_t d_from = dc->d_model, d_to = rc->d_model;
    uint32_t f_from = dc->d_ff, f_to = rc->d_ff;
    double scale = sqrt(c_src / c_dst);

    const float *src = donor->params + donor->off_layers + (size_t)dlayer * donor->layer_stride;
    size_t stride = recv->layer_stride;
    size_t scratch_n = 2u * (size_t)d_to * d_to;
    double *scratch = (double *)malloc(scratch_n * sizeof(double));
    if (!scratch) return -1;
    memset(dst, 0, stride * sizeof(float));

    if (recv->lo_ln1 != SIZE_MAX && donor->lo_ln1 != SIZE_MAX)
        nest_vec_transfer(dst + recv->lo_ln1, d_to, src + donor->lo_ln1, d_from, scale, rot);
    if (recv->lo_conv_w != SIZE_MAX && donor->lo_conv_w != SIZE_MAX)
        nest_conv_transfer(dst + recv->lo_conv_w, d_to, src + donor->lo_conv_w, d_from, scale, rot);
    if (recv->lo_conv_b != SIZE_MAX && donor->lo_conv_b != SIZE_MAX)
        nest_vec_transfer(dst + recv->lo_conv_b, d_to, src + donor->lo_conv_b, d_from, scale, rot);
    if (recv->lo_w_in != SIZE_MAX && donor->lo_w_in != SIZE_MAX)
        nest_square_transfer(dst + recv->lo_w_in, d_to, src + donor->lo_w_in, d_from, rot, scratch);
    if (recv->lo_w_decay != SIZE_MAX && donor->lo_w_decay != SIZE_MAX)
        nest_square_transfer(dst + recv->lo_w_decay, d_to, src + donor->lo_w_decay, d_from, rot, scratch);
    if (recv->lo_b_decay != SIZE_MAX && donor->lo_b_decay != SIZE_MAX)
        nest_vec_transfer(dst + recv->lo_b_decay, d_to, src + donor->lo_b_decay, d_from, scale, rot);
    if (recv->lo_w_out != SIZE_MAX && donor->lo_w_out != SIZE_MAX)
        nest_square_transfer(dst + recv->lo_w_out, d_to, src + donor->lo_w_out, d_from, rot, scratch);
    if (recv->lo_ln2 != SIZE_MAX && donor->lo_ln2 != SIZE_MAX)
        nest_vec_transfer(dst + recv->lo_ln2, d_to, src + donor->lo_ln2, d_from, scale, rot);
    if (recv->lo_w_gate != SIZE_MAX && donor->lo_w_gate != SIZE_MAX)
        nest_rect_in_transfer(dst + recv->lo_w_gate, f_to, d_to,
                              src + donor->lo_w_gate, f_from, d_from, scale, rot);
    if (recv->lo_w_up != SIZE_MAX && donor->lo_w_up != SIZE_MAX)
        nest_rect_in_transfer(dst + recv->lo_w_up, f_to, d_to,
                              src + donor->lo_w_up, f_from, d_from, scale, rot);
    if (recv->lo_w_down != SIZE_MAX && donor->lo_w_down != SIZE_MAX)
        nest_rect_out_transfer(dst + recv->lo_w_down, d_to, f_to,
                               src + donor->lo_w_down, d_from, f_from, scale, rot);

    /* Optional attention block, only when both sides have it with same heads. */
    if (recv->lo_ln_attn != SIZE_MAX && donor->lo_ln_attn != SIZE_MAX &&
        rc->n_heads == dc->n_heads) {
        nest_vec_transfer(dst + recv->lo_ln_attn, d_to, src + donor->lo_ln_attn, d_from, scale, rot);
        if (recv->lo_w_q != SIZE_MAX && donor->lo_w_q != SIZE_MAX)
            nest_square_transfer(dst + recv->lo_w_q, d_to, src + donor->lo_w_q, d_from, rot, scratch);
        if (recv->lo_w_k != SIZE_MAX && donor->lo_w_k != SIZE_MAX)
            nest_square_transfer(dst + recv->lo_w_k, d_to, src + donor->lo_w_k, d_from, rot, scratch);
        if (recv->lo_w_v != SIZE_MAX && donor->lo_w_v != SIZE_MAX)
            nest_square_transfer(dst + recv->lo_w_v, d_to, src + donor->lo_w_v, d_from, rot, scratch);
        if (recv->lo_w_o != SIZE_MAX && donor->lo_w_o != SIZE_MAX)
            nest_square_transfer(dst + recv->lo_w_o, d_to, src + donor->lo_w_o, d_from, rot, scratch);
        if (recv->lo_alpha_c_attn != SIZE_MAX && donor->lo_alpha_c_attn != SIZE_MAX)
            dst[recv->lo_alpha_c_attn] = src[donor->lo_alpha_c_attn];
        if (recv->lo_log_beta_attn != SIZE_MAX && donor->lo_log_beta_attn != SIZE_MAX)
            dst[recv->lo_log_beta_attn] = src[donor->lo_log_beta_attn];
    }
    if (recv->lo_w_hgate != SIZE_MAX && donor->lo_w_hgate != SIZE_MAX &&
        rc->n_heads == dc->n_heads) {
        /* [H * D] gate weights: transform each head row like a vector. */
        uint32_t H = rc->n_heads;
        for (uint32_t h = 0u; h < H; h++) {
            nest_vec_transfer(dst + recv->lo_w_hgate + (size_t)h * d_to,
                              d_to, src + donor->lo_w_hgate + (size_t)h * d_from,
                              d_from, scale, rot);
        }
        if (recv->lo_b_hgate != SIZE_MAX && donor->lo_b_hgate != SIZE_MAX)
            memcpy(dst + recv->lo_b_hgate, src + donor->lo_b_hgate,
                   (size_t)H * sizeof(float));
    }
    if (recv->lo_vres_alpha != SIZE_MAX && donor->lo_vres_alpha != SIZE_MAX)
        dst[recv->lo_vres_alpha] = src[donor->lo_vres_alpha];
    if (recv->lo_res_ssm != SIZE_MAX && donor->lo_res_ssm != SIZE_MAX)
        nest_vec_transfer(dst + recv->lo_res_ssm, d_to, src + donor->lo_res_ssm, d_from, scale, rot);
    if (recv->lo_res_ffn != SIZE_MAX && donor->lo_res_ffn != SIZE_MAX)
        nest_vec_transfer(dst + recv->lo_res_ffn, d_to, src + donor->lo_res_ffn, d_from, scale, rot);

    /* Rotation-bearing shell slice: copy it verbatim when the parameter count
     * matches (same d, or the d == 4 quaternion pair).  The Euler/Householder
     * slice is not a weight matrix, so the nested transition R P . P^T R^T
     * must not touch it; without this the donor slice stays zero and the
     * quaternion interpolation below has nothing valid to blend. */
    if (recv->lo_nest_rot != SIZE_MAX && donor->lo_nest_rot != SIZE_MAX) {
        const size_t pn_recv = wubu_nest_rot_param_count((int)d_to);
        const size_t pn_don  = wubu_nest_rot_param_count((int)d_from);
        if (pn_recv == pn_don && pn_recv > 0u)
            memcpy(dst + recv->lo_nest_rot, src + donor->lo_nest_rot,
                   pn_recv * sizeof(float));
    }

    free(scratch);
    return 0;
}

static double nest_layer_floor(const WuBuConfig *cfg, uint32_t layer)
{
    double base = (cfg->c_min_base > 0.0f) ? (double)cfg->c_min_base : 0.05;
    double ratio = (cfg->c_min_ratio > 0.0f) ? (double)cfg->c_min_ratio : 1.6180339887498948482;
    return base * pow(ratio, (double)layer);
}

static void nest_set_layer_curvature(WuBuModel *m, uint32_t layer, double c_target)
{
    if (m->cfg.curv_delta_res != 0u) return;
    double floor_c = nest_layer_floor(&m->cfg, layer);
    double y = c_target - floor_c;
    if (y < 1e-6) y = 1e-6;
    double alpha = (y > 25.0) ? y : log(expm1(y));
    float *lp = m->params + m->off_layers + (size_t)layer * m->layer_stride;
    lp[m->lo_alpha_c] = (float)alpha;
}

/* Zero the residual-producing output projections so an inserted shell is
 * dormant at insert: the receiver function is exactly unchanged. */
static void nest_dormant_shell(WuBuModel *m, uint32_t layer)
{
    float *lp = m->params + m->off_layers + (size_t)layer * m->layer_stride;
    uint32_t D = m->cfg.d_model;
    uint32_t F = m->cfg.d_ff;
    if (m->lo_w_out != SIZE_MAX) memset(lp + m->lo_w_out, 0, (size_t)D * D * sizeof(float));
    if (m->lo_w_down != SIZE_MAX) memset(lp + m->lo_w_down, 0, (size_t)D * F * sizeof(float));
    if (m->lo_w_o != SIZE_MAX) memset(lp + m->lo_w_o, 0, (size_t)D * D * sizeof(float));
    if (m->cfg.delta_mem != 0u && m->lo_delta_wo != SIZE_MAX)
        memset(lp + m->lo_delta_wo, 0, (size_t)D * D * sizeof(float));
}

/* Opt-in donor wake: instead of zeroing the transferred/fused shell output
 * projections, scale them by a small gain so the donor route is active at
 * insert.  wake_scale == 0 keeps the default function-preserving dormant
 * insert (Gate FA). */
static void nest_wake_shell(WuBuModel *m, uint32_t layer, double scale)
{
    float *lp = m->params + m->off_layers + (size_t)layer * m->layer_stride;
    uint32_t D = m->cfg.d_model;
    uint32_t F = m->cfg.d_ff;
    float g = (float)scale;
    if (m->lo_w_out != SIZE_MAX) {
        for (size_t i = 0u; i < (size_t)D * D; i++) lp[m->lo_w_out + i] *= g;
    }
    if (m->lo_w_down != SIZE_MAX) {
        for (size_t i = 0u; i < (size_t)D * F; i++) lp[m->lo_w_down + i] *= g;
    }
    if (m->lo_w_o != SIZE_MAX) {
        for (size_t i = 0u; i < (size_t)D * D; i++) lp[m->lo_w_o + i] *= g;
    }
    if (m->cfg.delta_mem != 0u && m->lo_delta_wo != SIZE_MAX) {
        for (size_t i = 0u; i < (size_t)D * D; i++) lp[m->lo_delta_wo + i] *= g;
    }
}

/* ------------------------------------------------------------------------- */
/* Probe logits for the function-preservation check                          */
/* ------------------------------------------------------------------------- */

static int nest_probe_logits(const WuBuModel *m, const uint8_t *bytes, size_t n,
                             float *out)
{
    if (!m || !bytes || n == 0u || !out) return -1;
    WuBuState st;
    if (wubu_state_init(&st, &m->cfg) != 0) return -1;
    float *logits = (float *)malloc((size_t)m->cfg.vocab_size * sizeof(float));
    if (!logits) { wubu_state_free(&st); return -1; }
    for (size_t t = 0u; t < n; t++)
        wubu_step_token(m, &st, bytes[t], logits);
    memcpy(out, logits, (size_t)m->cfg.vocab_size * sizeof(float));
    free(logits);
    wubu_state_free(&st);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Candidate shell bookkeeping                                               */
/* ------------------------------------------------------------------------- */

typedef struct {
    int    donor;      /* donor index                              */
    int    donor_layer;/* donor layer index                        */
    uint32_t recv_layer;/* best matching receiver layer            */
    double cka;        /* best CKA                                 */
    int    novel;      /* 1 => novel, 0 => redundant (fuse)         */
    double curvature;  /* shell curvature to carry                 */
    double sigma;      /* median geodesic scale of the donor shell  */
    int    leaf_index; /* index into the shell similarity tree      */
} NestCandidate;

static int nest_cmp_novel(const void *a, const void *b)
{
    const NestCandidate *ca = (const NestCandidate *)a;
    const NestCandidate *cb = (const NestCandidate *)b;
    /* more novel first (smaller CKA) */
    return (ca->cka > cb->cka) - (ca->cka < cb->cka);
}

static int nest_cmp_fused(const void *a, const void *b)
{
    const NestCandidate *ca = (const NestCandidate *)a;
    const NestCandidate *cb = (const NestCandidate *)b;
    /* stronger match first (larger CKA) */
    return (ca->cka < cb->cka) - (ca->cka > cb->cka);
}

/* Dasgupta/UPGMA tree order: leaves absorbed earliest by the merge tree come
 * first, with a fully deterministic fallback (CKA, donor, donor layer).
 * Fused groups keep the legacy strongest-match-first (descending CKA)
 * tie-break; novel shells sort ascending CKA (most novel first). */
static int nest_item_before(const WuBuShellMergeTree *tree,
                            const WuBuNestOrderItem *a,
                            const WuBuNestOrderItem *b, int fused)
{
    int ra = wubu_shell_merge_leaf_rank(tree, (uint32_t)a->leaf_index);
    int rb = wubu_shell_merge_leaf_rank(tree, (uint32_t)b->leaf_index);
    if (ra != rb) return (ra < rb) ? 1 : 0;
    if (a->cka != b->cka)
        return fused ? (a->cka > b->cka) : (a->cka < b->cka);
    if (a->donor != b->donor) return (a->donor < b->donor) ? 1 : 0;
    return (a->donor_layer < b->donor_layer) ? 1 : 0;
}

void wubu_nest_order_items(WuBuNestOrderItem *items, size_t n,
                           const WuBuShellMergeTree *tree, int fused)
{
    if (!items || !tree) return;
    for (size_t i = 1u; i < n; i++) {
        WuBuNestOrderItem key = items[i];
        size_t j = i;
        while (j > 0u && nest_item_before(tree, &key, &items[j - 1u], fused)) {
            items[j] = items[j - 1u];
            j--;
        }
        items[j] = key;
    }
}

static void nest_sort_by_rank(NestCandidate *list, size_t n,
                              const WuBuShellMergeTree *tree, int fused)
{
    if (!list || !tree || n == 0u) return;
    if (n > WUBU_NEST_MAX_DONORS * WUBU_MODEL_MAX_LAYERS) return;
    WuBuNestOrderItem items[WUBU_NEST_MAX_DONORS * WUBU_MODEL_MAX_LAYERS];
    for (size_t i = 0u; i < n; i++) {
        items[i].donor = list[i].donor;
        items[i].donor_layer = list[i].donor_layer;
        items[i].cka = list[i].cka;
        items[i].leaf_index = list[i].leaf_index;
    }
    wubu_nest_order_items(items, n, tree, fused);
    for (size_t i = 0u; i < n; i++) {
        list[i].donor = items[i].donor;
        list[i].donor_layer = items[i].donor_layer;
        list[i].cka = items[i].cka;
        list[i].leaf_index = items[i].leaf_index;
    }
}

static uint64_t nest_order_hash(const NestCandidate *novel, size_t n_novel,
                                const NestCandidate *fused, size_t n_fused)
{
    uint64_t h = 1469598103934665603ULL;
    for (int pass = 0; pass < 2; pass++) {
        const NestCandidate *list = (pass == 0) ? novel : fused;
        size_t n = (pass == 0) ? n_novel : n_fused;
        for (size_t i = 0u; i < n; i++) {
            uint64_t key = ((uint64_t)(uint32_t)list[i].donor << 32) |
                           (uint64_t)(uint32_t)list[i].donor_layer;
            h ^= key;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

/* Fuse one receiver block plus a list of donor blocks (already transferred to
 * receiver coordinates/floats) by coordinate-wise gyrovector Einstein
 * midpoint, then write into dst. */
static int nest_fuse_blocks(const float *const *blocks, size_t n_blocks,
                            size_t stride, double c, double eps, float *dst)
{
    if (n_blocks == 0u || stride == 0u) return -1;
    double cmax = 0.0;
    for (size_t b = 0u; b < n_blocks; b++) {
        for (size_t k = 0u; k < stride; k++) {
            double v = fabs((double)blocks[b][k]);
            if (v > cmax) cmax = v;
        }
    }
    if (!(cmax > 0.0)) {
        memset(dst, 0, stride * sizeof(float));
        return 0;
    }
    double fit = 0.5 / (sqrt(c) * cmax);
    double w = 1.0 / (double)n_blocks;
    double sc = sqrt(c);
    for (size_t k = 0u; k < stride; k++) {
        double y0_sum = 0.0, yt_sum = 0.0;
        for (size_t b = 0u; b < n_blocks; b++) {
            double u = (double)blocks[b][k] * fit;
            double n2 = u * u;
            double den = 1.0 - c * n2;
            if (den < eps) den = eps;
            double y0 = (1.0 + c * n2) / den;
            double yt = 2.0 * sc * u / den;
            y0_sum += w * y0;
            yt_sum += w * yt;
        }
        double ln2 = y0_sum * y0_sum - yt_sum * yt_sum;
        if (ln2 < eps) ln2 = eps;
        double ln = sqrt(ln2);
        double y0n = y0_sum / ln;
        if (y0n < 0.0) { y0n = -y0n; ln = -ln; }
        double denom = sc * (y0n + 1.0);
        double umid = (fabs(denom) > eps) ? (yt_sum / (ln * denom)) : 0.0;
        dst[k] = (float)(umid / fit);
    }
    return 0;
}

/* Blend a rotation-bearing slice of every block by quaternion SLERP and copy
 * the result into dst + off.  Non-quaternion slices (and malformed input)
 * keep the Euclidean/Einstein midpoint already written into dst. */
static int nest_quat_fuse_slice(const float *const *blocks, size_t n_blocks,
                                size_t off, size_t n, float *dst)
{
    if (!blocks || !dst || n_blocks == 0u || !wubu_quat_interp_size_supported(n))
        return -1;
    const float **slices = (const float **)malloc(n_blocks * sizeof(*slices));
    float *out = (float *)malloc(n * sizeof(float));
    if (!slices || !out) {
        free(slices);
        free(out);
        return -1;
    }
    for (size_t b = 0u; b < n_blocks; b++) slices[b] = blocks[b] + off;
    int rc = wubu_quat_interp_blocks(slices, n_blocks, n, out);
    if (rc == 0) memcpy(dst + off, out, n * sizeof(float));
    free(slices);
    free(out);
    return rc;
}

/* ------------------------------------------------------------------------- */
/* The merge                                                                 */
/* ------------------------------------------------------------------------- */

int wubu_nest_merge(WuBuModel *receiver, WuBuModel *const *donors, size_t n_donors,
                    const uint8_t *anchors, size_t anchors_len,
                    const WuBuNestCfg *cfg_in, WuBuNestReport *report)
{
    if (!receiver || !receiver->params || !donors || n_donors == 0u ||
        n_donors > WUBU_NEST_MAX_DONORS || !anchors || anchors_len == 0u)
        return -1;

    WuBuNestCfg cfg;
    if (cfg_in) cfg = *cfg_in;
    else wubu_nest_default_cfg(&cfg);
    if (!(cfg.match_cka > 0.0)) cfg.match_cka = 0.60;
    if (!(cfg.max_norm_ratio > 0.0 && cfg.max_norm_ratio < 1.0)) cfg.max_norm_ratio = 0.90;
    if (!(cfg.eps > 0.0)) cfg.eps = 1e-9;
    if (cfg.anchor_chunk == 0u) cfg.anchor_chunk = 64u;
    if (cfg.n_chunks == 0u) cfg.n_chunks = 8u;
    if (cfg.max_anchors == 0u) cfg.max_anchors = 96u;

    bool recv_attn = (receiver->lo_ln_attn != SIZE_MAX);
    bool recv_hgate = (receiver->lo_w_hgate != SIZE_MAX);
    for (size_t d = 0u; d < n_donors; d++) {
        if (!donors[d] || !donors[d]->params) return -1;
        bool don_attn = (donors[d]->lo_ln_attn != SIZE_MAX);
        bool don_hgate = (donors[d]->lo_w_hgate != SIZE_MAX);
        /* Fail closed: silently skipping attention tensors would insert a
         * shell with zeroed attention while reporting success.  With
         * allow_partial_attn the skipped shells are counted in the report so
         * a partial (attention-less) donor transfer is never silent. */
        if (recv_attn != don_attn || recv_hgate != don_hgate) {
            if (!cfg.allow_partial_attn) {
                fprintf(stderr, "[wubu_nest_merge] incompatible attention blocks: "
                        "receiver attn=%d hgate=%d donor %zu attn=%d hgate=%d\n",
                        (int)recv_attn, (int)recv_hgate, d,
                        (int)don_attn, (int)don_hgate);
                return -1;
            }
        }
        if ((recv_attn || recv_hgate) &&
            receiver->cfg.n_heads != donors[d]->cfg.n_heads) {
            fprintf(stderr, "[wubu_nest_merge] incompatible head counts: "
                    "receiver=%u donor %zu=%u (fail closed)\n",
                    receiver->cfg.n_heads, d, donors[d]->cfg.n_heads);
            return -1;
        }
    }

    WuBuNestReport local;
    if (!report) report = &local;
    memset(report, 0, sizeof(*report));
    report->receiver_layers = receiver->cfg.n_layers;
    report->n_donors = (uint32_t)n_donors;
    report->params_before = receiver->n_params;
    report->merge_order_kind = (uint32_t)cfg.merge_order;

    /* Pure-math checks first. */
    if (wubu_nest_isometry_check(&report->isometry_bn2_err, &report->isometry_conf_err,
                                 &report->isometry_dist_err, &report->isometry_scale_err) != 0) return -1;
    report->isometry_ok = (report->isometry_bn2_err < 1e-9 &&
                           report->isometry_conf_err < 1e-9 &&
                           report->isometry_dist_err < 1e-9 &&
                           report->isometry_scale_err < 1e-9);
    if (wubu_nest_gradient_check(&report->gradient_max_abs_err) != 0) return -1;
    report->gradient_ok = (report->gradient_max_abs_err < 1e-5);

    /* Capture receiver + donor shell anchors. */
    WuBuNestAnchors rec;
    if (nest_capture_shells(receiver, anchors, anchors_len, &cfg, &rec) != 0) return -1;
    report->max_bn2_before = nest_max_bn2(receiver, &rec);

    WuBuNestAnchors don[WUBU_NEST_MAX_DONORS];
    memset(don, 0, sizeof(don));
    size_t n_common = rec.n_rows;
    for (size_t d = 0u; d < n_donors; d++) {
        if (nest_capture_shells(donors[d], anchors, anchors_len, &cfg, &don[d]) != 0) {
            for (size_t k = 0u; k < d; k++) nest_anchors_free(&don[k]);
            nest_anchors_free(&rec);
            return -1;
        }
        report->donor_layers[d] = don[d].n_layers;
        if (don[d].n_rows < n_common) n_common = don[d].n_rows;
    }
    if (n_common < 2u) {
        for (size_t d = 0u; d < n_donors; d++) nest_anchors_free(&don[d]);
        nest_anchors_free(&rec);
        return -1;
    }

    /* Pre-merge logits for the function-preservation check. */
    size_t probe_len = nest_min_sz(anchors_len, 32u);
    size_t V = receiver->cfg.vocab_size;
    float *logits_before = (float *)malloc(V * sizeof(float));
    float *logits_after = (float *)malloc(V * sizeof(float));
    if (!logits_before || !logits_after) {
        free(logits_before); free(logits_after);
        for (size_t d = 0u; d < n_donors; d++) nest_anchors_free(&don[d]);
        nest_anchors_free(&rec);
        return -1;
    }
    if (nest_probe_logits(receiver, anchors, probe_len, logits_before) != 0) {
        free(logits_before); free(logits_after);
        for (size_t d = 0u; d < n_donors; d++) nest_anchors_free(&don[d]);
        nest_anchors_free(&rec);
        return -1;
    }

    /* Median geodesic scale per receiver shell for the geodesic-RBF kernel. */
    double sigma[WUBU_MODEL_MAX_LAYERS];
    for (uint32_t i = 0u; i < rec.n_layers; i++) {
        double c_i = wubu_layer_curvature(receiver, i);
        const double *ri = rec.reps + ((size_t)i * rec.row_stride) * rec.dim;
        sigma[i] = nest_median_pairwise_dist(ri, n_common, rec.dim, c_i, cfg.eps);
    }

    /* Match every donor shell to its best receiver shell by geodesic CKA. */
    NestCandidate cand[WUBU_NEST_MAX_DONORS * WUBU_MODEL_MAX_LAYERS];
    size_t ncand = 0u;
    for (size_t d = 0u; d < n_donors; d++) {
        for (uint32_t j = 0u; j < don[d].n_layers; j++) {
            double c_j = wubu_layer_curvature(donors[d], j);
            const double *dj = don[d].reps + ((size_t)j * don[d].row_stride) * don[d].dim;
            uint32_t best_i = 0u;
            double best = -2.0;
            for (uint32_t i = 0u; i < rec.n_layers; i++) {
                double c_i = wubu_layer_curvature(receiver, i);
                const double *ri = rec.reps + ((size_t)i * rec.row_stride) * rec.dim;
                double cka = wubu_nest_geodesic_cka(n_common,
                                                    ri, rec.dim, c_i,
                                                    dj, don[d].dim, c_j,
                                                    sigma[i], cfg.eps);
                if (cka > best) { best = cka; best_i = i; }
            }
            if (best < 0.0) best = 0.0;
            report->best_receiver[d][j] = best_i;
            report->best_cka[d][j] = best;
            report->is_novel[d][j] = (best < cfg.match_cka) ? 1u : 0u;
            NestCandidate cc;
            cc.donor = (int)d;
            cc.donor_layer = (int)j;
            cc.recv_layer = best_i;
            cc.cka = best;
            cc.novel = (best < cfg.match_cka) ? 1 : 0;
            cc.curvature = cc.novel ? c_j : wubu_layer_curvature(receiver, best_i);
            cc.sigma = nest_median_pairwise_dist(dj, n_common, don[d].dim,
                                                 c_j, cfg.eps);
            cc.leaf_index = (int)ncand;
            cand[ncand++] = cc;
        }
    }
    {
        bool recv_has_attn = (receiver->lo_ln_attn != SIZE_MAX);
        for (size_t d = 0u; d < n_donors; d++) {
            bool don_has_attn = (donors[d]->lo_ln_attn != SIZE_MAX);
            if (don_has_attn != recv_has_attn)
                report->skipped_attn_shells += don[d].n_layers;
        }
    }

    /* Order: novel shells (most novel first), then redundant shells (strongest
     * match first). Redundant shells matching the same receiver shell collapse
     * into one fused shell. */
    size_t n_novel = 0u, n_fused_groups = 0u;
    for (size_t k = 0u; k < ncand; k++) {
        if (cand[k].novel) n_novel++;
    }
    NestCandidate novel_list[WUBU_NEST_MAX_DONORS * WUBU_MODEL_MAX_LAYERS];
    NestCandidate fused_list[WUBU_NEST_MAX_DONORS * WUBU_MODEL_MAX_LAYERS];
    size_t n_nov_list = 0u, n_fus_list = 0u;
    for (size_t k = 0u; k < ncand; k++) {
        if (cand[k].novel) novel_list[n_nov_list++] = cand[k];
        else fused_list[n_fus_list++] = cand[k];
    }
    qsort(novel_list, n_nov_list, sizeof(NestCandidate), nest_cmp_novel);
    qsort(fused_list, n_fus_list, sizeof(NestCandidate), nest_cmp_fused);

    /* Collapse redundant shells by receiver layer (keep the strongest match). */
    uint8_t used_recv[WUBU_MODEL_MAX_LAYERS];
    memset(used_recv, 0, sizeof(used_recv));
    NestCandidate fused_groups[WUBU_MODEL_MAX_LAYERS];
    for (size_t k = 0u; k < n_fus_list; k++) {
        uint32_t rl = fused_list[k].recv_layer;
        if (used_recv[rl]) continue;
        used_recv[rl] = 1u;
        fused_groups[n_fused_groups++] = fused_list[k];
    }

    /* Dasgupta/UPGMA shell order: build the average-linkage tree over the
     * candidate shells' geodesic-CKA similarity matrix and use its merge
     * ranks to order the novel shells and fused groups.  Greedy keeps the
     * legacy CKA sort untouched. */
    WuBuShellMergeTree merge_tree;
    int have_tree = 0;
    if (cfg.merge_order == WUBU_SHELL_MERGE_DASGUPTA &&
        ncand >= 2u && ncand <= WUBU_SHELL_MERGE_MAX_LEAVES) {
        double *sim = (double *)calloc(ncand * ncand, sizeof(double));
        if (sim) {
            for (size_t k = 0u; k < ncand; k++) sim[k * ncand + k] = 1.0;
            for (size_t a = 0u; a < ncand; a++) {
                const NestCandidate *ca = &cand[a];
                const WuBuNestAnchors *da = &don[ca->donor];
                const double *ra = da->reps +
                    ((size_t)ca->donor_layer * da->row_stride) * da->dim;
                double c_a = wubu_layer_curvature(donors[ca->donor],
                                                  (uint32_t)ca->donor_layer);
                for (size_t b = a + 1u; b < ncand; b++) {
                    const NestCandidate *cb = &cand[b];
                    const WuBuNestAnchors *db = &don[cb->donor];
                    const double *rb = db->reps +
                        ((size_t)cb->donor_layer * db->row_stride) * db->dim;
                    double c_b = wubu_layer_curvature(donors[cb->donor],
                                                      (uint32_t)cb->donor_layer);
                    double s = wubu_nest_geodesic_cka(n_common,
                                                      ra, da->dim, c_a,
                                                      rb, db->dim, c_b,
                                                      0.5 * (ca->sigma + cb->sigma),
                                                      cfg.eps);
                    if (!(s > 0.0)) s = 0.0;
                    if (s > 1.0) s = 1.0;
                    sim[a * ncand + b] = s;
                    sim[b * ncand + a] = s;
                }
            }
            if (wubu_shell_merge_tree_build((uint32_t)ncand, sim, &merge_tree) == 0 &&
                wubu_shell_merge_invariants(&merge_tree, NULL, NULL) == 0) {
                have_tree = 1;
                report->merge_internal_nodes = (uint32_t)ncand - 1u;
                report->dasgupta_cost = merge_tree.dasgupta_cost;
            }
            free(sim);
        }
    }
    if (have_tree) {
        nest_sort_by_rank(novel_list, n_nov_list, &merge_tree, 0);
        nest_sort_by_rank(fused_groups, n_fused_groups, &merge_tree, 1);
    }
    report->merge_order_hash = nest_order_hash(novel_list, n_nov_list,
                                               fused_groups, n_fused_groups);

    uint32_t cap = (uint32_t)(WUBU_MODEL_MAX_LAYERS - rec.n_layers);
    if (cfg.max_new_shells > 0u && cfg.max_new_shells < cap) cap = (uint32_t)cfg.max_new_shells;

    size_t total_candidates = n_nov_list + n_fused_groups;
    size_t want_novel = (n_nov_list < cap) ? n_nov_list : cap;
    size_t remain = cap - want_novel;
    size_t want_fused = (n_fused_groups < remain) ? n_fused_groups : remain;
    report->novel_shells = (uint32_t)want_novel;
    report->fused_shells = (uint32_t)want_fused;
    report->new_shells = (uint32_t)(want_novel + want_fused);
    report->skipped_shells = (uint32_t)(total_candidates - report->new_shells);

    if (!cfg.dry_run && report->new_shells > 0u) {
        uint32_t old_layers = receiver->cfg.n_layers;
        if (wubu_grow_depth(receiver, report->new_shells) != 0) {
            free(logits_before); free(logits_after);
            for (size_t d = 0u; d < n_donors; d++) nest_anchors_free(&don[d]);
            nest_anchors_free(&rec);
            return -1;
        }
        uint32_t D_to = receiver->cfg.d_model;
        double *rot = (double *)malloc((size_t)D_to * D_to * sizeof(double));
        if (!rot) {
            free(logits_before); free(logits_after);
            for (size_t d = 0u; d < n_donors; d++) nest_anchors_free(&don[d]);
            nest_anchors_free(&rec);
            return -1;
        }
        uint32_t slot = 0u;

        for (size_t k = 0u; k < want_novel; k++) {
            NestCandidate cc = novel_list[k];
            uint32_t dslot = old_layers + slot;
            double c_src = wubu_layer_curvature(donors[cc.donor], (uint32_t)cc.donor_layer);
            double c_dst = cc.curvature;
            if (wubu_nest_rotation(cfg.seed + (uint64_t)(slot + 1u) * 7919u,
                                   D_to, rot) != 0 ||
                nest_transfer_layer_block(donors[cc.donor], (uint32_t)cc.donor_layer,
                                          receiver, c_src, c_dst, rot,
                                          receiver->params + receiver->off_layers +
                                          (size_t)dslot * receiver->layer_stride) != 0) {
                free(rot);
                free(logits_before); free(logits_after);
                for (size_t d = 0u; d < n_donors; d++) nest_anchors_free(&don[d]);
                nest_anchors_free(&rec);
                return -1;
            }
            nest_set_layer_curvature(receiver, dslot, c_dst);
            if (cfg.wake_scale > 0.0)
                nest_wake_shell(receiver, dslot, cfg.wake_scale);
            else
                nest_dormant_shell(receiver, dslot);
            slot++;
        }

        for (size_t k = 0u; k < want_fused; k++) {
            NestCandidate cc = fused_groups[k];
            uint32_t dslot = old_layers + slot;
            uint32_t rl = cc.recv_layer;
            double c_shell = wubu_layer_curvature(receiver, rl);
            if (wubu_nest_rotation(cfg.seed + (uint64_t)(slot + 1u) * 7919u,
                                   D_to, rot) != 0) {
                free(rot);
                free(logits_before); free(logits_after);
                for (size_t d = 0u; d < n_donors; d++) nest_anchors_free(&don[d]);
                nest_anchors_free(&rec);
                return -1;
            }
            /* Gather blocks: receiver shell rl + every redundant donor shell
             * matched to rl (transferred into receiver coordinates).  Size the
             * block list from the candidate count so no donor layer is
             * silently dropped. */
            size_t max_blocks = ncand + 1u;
            const float **blocks = (const float **)malloc(max_blocks * sizeof(*blocks));
            float **tmp_blocks = (float **)calloc(ncand, sizeof(*tmp_blocks));
            if (!blocks || !tmp_blocks) {
                free(blocks); free(tmp_blocks);
                free(rot);
                free(logits_before); free(logits_after);
                for (size_t d = 0u; d < n_donors; d++) nest_anchors_free(&don[d]);
                nest_anchors_free(&rec);
                return -1;
            }
            size_t n_blocks = 0u;
            blocks[n_blocks++] = receiver->params + receiver->off_layers +
                                 (size_t)rl * receiver->layer_stride;
            size_t n_tmp = 0u;
            for (size_t q = 0u; q < ncand; q++) {
                if (cand[q].novel || cand[q].recv_layer != rl) continue;
                float *tb = (float *)calloc(receiver->layer_stride, sizeof(float));
                if (!tb) {
                    for (size_t i = 0u; i < n_tmp; i++) free(tmp_blocks[i]);
                    free(blocks); free(tmp_blocks);
                    free(rot);
                    free(logits_before); free(logits_after);
                    for (size_t d = 0u; d < n_donors; d++) nest_anchors_free(&don[d]);
                    nest_anchors_free(&rec);
                    return -1;
                }
                double c_src = wubu_layer_curvature(donors[cand[q].donor],
                                                    (uint32_t)cand[q].donor_layer);
                if (nest_transfer_layer_block(donors[cand[q].donor],
                                              (uint32_t)cand[q].donor_layer,
                                              receiver, c_src, c_shell,
                                              rot, tb) != 0) {
                    free(tb);
                    continue;
                }
                tmp_blocks[n_tmp++] = tb;
                blocks[n_blocks++] = tb;
                report->fused_donor_blocks++;
            }
            float *dst = receiver->params + receiver->off_layers +
                         (size_t)dslot * receiver->layer_stride;
            if (nest_fuse_blocks(blocks, n_blocks, receiver->layer_stride,
                                 c_shell, cfg.eps, dst) != 0) {
                for (size_t q = 0u; q < n_tmp; q++) free(tmp_blocks[q]);
                free(blocks); free(tmp_blocks);
                free(rot);
                free(logits_before); free(logits_after);
                for (size_t d = 0u; d < n_donors; d++) nest_anchors_free(&don[d]);
                nest_anchors_free(&rec);
                return -1;
            }
            if (cfg.quat_shell_interp && receiver->lo_nest_rot != SIZE_MAX &&
                receiver->cfg.d_model == 4u) {
                const size_t qn = wubu_nest_rot_param_count(4);
                if (nest_quat_fuse_slice(blocks, n_blocks,
                                         receiver->lo_nest_rot, qn, dst) == 0)
                    report->quat_slerp_blocks++;
                else
                    report->quat_fallback_blocks++;
            } else {
                report->quat_fallback_blocks++;
            }
            for (size_t q = 0u; q < n_tmp; q++) free(tmp_blocks[q]);
            free(blocks); free(tmp_blocks);
            nest_set_layer_curvature(receiver, dslot, c_shell);
            if (cfg.wake_scale > 0.0)
                nest_wake_shell(receiver, dslot, cfg.wake_scale);
            else
                nest_dormant_shell(receiver, dslot);
            slot++;
        }
        free(rot);
    }

    /* Function preservation: logits must be unchanged at insert. */
    if (!cfg.dry_run) {
        if (nest_probe_logits(receiver, anchors, probe_len, logits_after) == 0) {
            double mx = 0.0;
            for (size_t v = 0u; v < V; v++) {
                double dv = fabs((double)logits_after[v] - (double)logits_before[v]);
                if (dv > mx) mx = dv;
            }
            report->logits_max_abs_delta = mx;
            report->function_preserved = (mx <= 1e-4);
        }
        /* Post-merge max_bn2 over re-captured shells. */
        WuBuNestAnchors post;
        if (nest_capture_shells(receiver, anchors, anchors_len, &cfg, &post) == 0) {
            report->max_bn2_after = nest_max_bn2(receiver, &post);
            nest_anchors_free(&post);
        } else {
            report->max_bn2_after = report->max_bn2_before;
        }
    } else {
        report->logits_max_abs_delta = 0.0;
        report->function_preserved = true;
        report->max_bn2_after = report->max_bn2_before;
    }
    report->params_after = receiver->n_params;

    free(logits_before);
    free(logits_after);
    for (size_t d = 0u; d < n_donors; d++) nest_anchors_free(&don[d]);
    nest_anchors_free(&rec);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* End-to-end selftest                                                       */
/* ------------------------------------------------------------------------- */

int wubu_nest_merge_selftest(void)
{
    int failures = 0;

    double eb = 0.0, ec = 0.0, ed = 0.0, es = 0.0;
    if (wubu_nest_isometry_check(&eb, &ec, &ed, &es) != 0) {
        printf("  [FAIL] isometry check returned error\n");
        return 1;
    }
    printf("  isometry: bn2_err=%.3e conf_err=%.3e dist_err=%.3e scale_err=%.3e\n",
           eb, ec, ed, es);
    if (eb >= 1e-9 || ec >= 1e-9 || ed >= 1e-9 || es >= 1e-9) {
        printf("  [FAIL] isometry invariants exceeded tolerance\n");
        failures++;
    }

    double ge = 0.0;
    if (wubu_nest_gradient_check(&ge) != 0) {
        printf("  [FAIL] gradient check returned error\n");
        return 1;
    }
    printf("  gradient: max_abs_err=%.3e\n", ge);
    if (ge >= 1e-5) {
        printf("  [FAIL] gradient check exceeded tolerance\n");
        failures++;
    }

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel rec, don;
    memset(&rec, 0, sizeof(rec));
    memset(&don, 0, sizeof(don));
    if (wubu_init(&rec, &cfg, 1ULL) != 0 || wubu_init(&don, &cfg, 7ULL) != 0) {
        printf("  [FAIL] tiny model init failed\n");
        wubu_free(&rec); wubu_free(&don);
        return 1;
    }
    uint8_t anchors[512];
    for (size_t i = 0u; i < sizeof(anchors); i++)
        anchors[i] = (uint8_t)("the quick brown fox jumps over the lazy dog "[i % 44u]);

    WuBuNestCfg ncfg;
    wubu_nest_default_cfg(&ncfg);
    ncfg.max_anchors = 32u;
    ncfg.anchor_chunk = 32u;
    ncfg.n_chunks = 4u;

    WuBuNestReport rep;
    WuBuModel *donors[1] = { &don };
    if (wubu_nest_merge(&rec, donors, 1u, anchors, sizeof(anchors), &ncfg, &rep) != 0) {
        printf("  [FAIL] tiny merge returned error\n");
        wubu_free(&rec); wubu_free(&don);
        return 1;
    }
    printf("  tiny merge: layers %u -> %u, new=%u novel=%u fused=%u skipped=%u\n",
           rep.receiver_layers, rec.cfg.n_layers, rep.new_shells,
           rep.novel_shells, rep.fused_shells, rep.skipped_shells);
    printf("  insert: logits_delta=%.3e preserved=%d params %llu -> %llu\n",
           rep.logits_max_abs_delta, (int)rep.function_preserved,
           (unsigned long long)rep.params_before,
           (unsigned long long)rep.params_after);
    if (!rep.function_preserved || rep.new_shells == 0u ||
        rep.params_after <= rep.params_before) {
        printf("  [FAIL] tiny merge function-preservation/insert check failed\n");
        failures++;
    }
    if (!rep.isometry_ok || !rep.gradient_ok) {
        printf("  [FAIL] nested report flags failed\n");
        failures++;
    }
    wubu_free(&rec);
    wubu_free(&don);
    return failures == 0 ? 0 : 1;
}

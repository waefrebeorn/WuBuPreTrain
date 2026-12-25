#include "wubu_plato_key.h"
#include <math.h>
#include <string.h>

double wubu_golden_curvature(int level_idx)
{
    return pow(WUBU_PHI, (double)(level_idx - 2));
}

double wubu_golden_scale(int level_idx)
{
    double c = wubu_golden_curvature(level_idx);
    return 1.0 / sqrt(c);
}

WuBuScaleInvariant wubu_invariant_make(int level_idx,
                                       size_t budget_bytes,
                                       size_t active_bytes,
                                       size_t outer_units,
                                       size_t inner_units)
{
    WuBuScaleInvariant inv;
    inv.curvature_c  = wubu_golden_curvature(level_idx);
    inv.scale_s      = wubu_golden_scale(level_idx);
    inv.budget_bytes = budget_bytes;
    inv.active_bytes = active_bytes;
    inv.outer_units  = outer_units;
    inv.inner_units  = inner_units;
    return inv;
}

bool wubu_invariant_check(const WuBuScaleInvariant *inv, double tol)
{
    if (!inv) return false;
    if (!(inv->curvature_c > 0.0) || !(inv->scale_s > 0.0)) return false;
    double prod = inv->curvature_c * inv->scale_s * inv->scale_s;
    if (fabs(prod - 1.0) > tol) return false;
    if (inv->budget_bytes > 0 && inv->active_bytes > inv->budget_bytes) return false;
    return true;
}

void wubu_budget_init(WuBuBudgetSet *bs)
{
    if (!bs) return;
    memset(bs, 0, sizeof(*bs));
}

WuBuNamedBudget *wubu_budget_declare(WuBuBudgetSet *bs, const char *name, size_t limit)
{
    if (!bs || !name) return NULL;
    for (int i = 0; i < bs->count; i++) {
        if (strcmp(bs->entries[i].name, name) == 0) {
            bs->entries[i].limit = limit;
            return &bs->entries[i];
        }
    }
    if (bs->count >= WUBU_BUDGET_MAX) return NULL;
    WuBuNamedBudget *b = &bs->entries[bs->count++];
    b->name  = name;
    b->limit = limit;
    b->used  = 0;
    b->peak  = 0;
    b->over  = 0;
    return b;
}

void wubu_budget_charge(WuBuNamedBudget *b, size_t bytes)
{
    if (!b) return;
    b->used += bytes;
    if (b->used > b->peak) b->peak = b->used;
    if (b->limit > 0 && b->used > b->limit) b->over = 1;
}

void wubu_budget_release(WuBuNamedBudget *b, size_t bytes)
{
    if (!b) return;
    if (bytes >= b->used) b->used = 0;
    else b->used -= bytes;
}

bool wubu_budget_any_over(const WuBuBudgetSet *bs)
{
    if (!bs) return false;
    for (int i = 0; i < bs->count; i++) {
        if (bs->entries[i].over) return true;
    }
    return false;
}

int wubu_nest_execute(WuBuNestLevel *lvl,
                      const void *outer_in,
                      void *inner_buf,
                      size_t inner_cap,
                      void *outer_out)
{
    if (!lvl || !lvl->pack || !lvl->step || !lvl->unpack) return -1;
    int rc = lvl->pack(lvl->ctx, outer_in, inner_buf, inner_cap);
    if (rc != 0) return rc;
    rc = lvl->step(lvl->ctx, inner_buf);
    if (rc != 0) return rc;
    rc = lvl->unpack(lvl->ctx, inner_buf, outer_out);
    if (rc != 0) return rc;
    lvl->calls++;
    return 0;
}

const char *wubu_scale_name(WuBuScaleKind kind)
{
    switch (kind) {
        case WUBU_SCALE_REGISTER: return "Level 0: WuBuRegister";
        case WUBU_SCALE_TILING:   return "Level 1: WuBuTiling";
        case WUBU_SCALE_MANIFOLD: return "Level 2: WuBuSpace";
        case WUBU_SCALE_HIVE:     return "Level 3: WuBuHive";
        default:                  return "Unknown";
    }
}


#include <stdlib.h>
#include <stdio.h>

/* ═══════════════════════════════════════════════════════════════════════════
 * Plato's Key Manifold Absorption & Multi-Teacher Hyperbolic Distillation
 * ═══════════════════════════════════════════════════════════════════════════ */

static double pk_clampd(double x, double lo, double hi)
{
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static void pk_log0_c(const float *x, uint32_t dim, double c, double eps, double *v_out)
{
    double sc = sqrt(c);
    double n2 = 0.0;
    for (uint32_t j = 0u; j < dim; j++) n2 += (double)x[j] * (double)x[j];
    double nr = sqrt(n2);
    double arg = sc * nr;
    if (arg < 1e-12) {
        for (uint32_t j = 0u; j < dim; j++) v_out[j] = (double)x[j];
        return;
    }
    if (arg > 1.0 - 1e-7) arg = 1.0 - 1e-7;
    double scale = atanh(arg) / (sc * nr + eps);
    for (uint32_t j = 0u; j < dim; j++) v_out[j] = (double)x[j] * scale;
}

static double pk_exp0_c(const double *v, uint32_t dim, double c,
                        double max_norm_ratio, double eps, float *x_out)
{
    double sc = sqrt(c);
    double n2 = 0.0;
    for (uint32_t j = 0u; j < dim; j++) n2 += v[j] * v[j];
    double nr = sqrt(n2);
    double arg = sc * nr;
    double scale = (arg < 1e-12) ? 1.0 : (tanh(arg) / (sc * nr + eps));
    double max_r = pk_clampd(max_norm_ratio, 0.05, 0.995) / sc;
    double out_r = nr * scale;
    if (out_r > max_r && out_r > eps) {
        scale *= (max_r / out_r);
        out_r = max_r;
    }
    for (uint32_t j = 0u; j < dim; j++) x_out[j] = (float)(v[j] * scale);
    return c * out_r * out_r;
}

static double pk_poincare_dist(const float *u, const float *v, uint32_t dim,
                               double c, double eps)
{
    double nu2 = 0.0, nv2 = 0.0, nd2 = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        double uj = (double)u[j], vj = (double)v[j], dj = uj - vj;
        nu2 += uj * uj;
        nv2 += vj * vj;
        nd2 += dj * dj;
    }
    double A = 1.0 - c * nu2;
    double B = 1.0 - c * nv2;
    if (A < 1e-7) A = 1e-7;
    if (B < 1e-7) B = 1e-7;
    double delta = 2.0 * c * nd2 / (A * B + eps);
    if (delta < 0.0) delta = 0.0;
    return acosh(1.0 + delta) / sqrt(c);
}

/* One-sided Jacobi SVD of square M [d, d]: M = U * diag(S) * V^T.
 * Returns orthogonal R = U * V^T in r_out [d, d], and sum of singular values. */
static double pk_jacobi_procrustes(const double *m_in, uint32_t d, double *r_out)
{
    size_t dd = (size_t)d * (size_t)d;
    double *U = (double *)malloc(dd * sizeof(double));
    double *V = (double *)calloc(dd, sizeof(double));
    double *S = (double *)calloc((size_t)d, sizeof(double));
    if (!U || !V || !S) {
        free(U); free(V); free(S);
        return -1.0;
    }
    memcpy(U, m_in, dd * sizeof(double));
    for (uint32_t i = 0u; i < d; i++) V[(size_t)i * d + i] = 1.0;

    for (int sweep = 0; sweep < 48; sweep++) {
        int changed = 0;
        for (uint32_t p = 0u; p < d; p++) {
            for (uint32_t q = p + 1u; q < d; q++) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (uint32_t i = 0u; i < d; i++) {
                    double up = U[(size_t)i * d + p];
                    double uq = U[(size_t)i * d + q];
                    alpha += up * up;
                    beta  += uq * uq;
                    gamma += up * uq;
                }
                if (fabs(gamma) <= 1e-14 * sqrt(alpha * beta + 1e-30)) continue;
                changed = 1;
                double zeta = (beta - alpha) / (2.0 * gamma);
                double t = (zeta >= 0.0 ? 1.0 : -1.0) /
                           (fabs(zeta) + sqrt(1.0 + zeta * zeta));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = c * t;
                for (uint32_t i = 0u; i < d; i++) {
                    double up = U[(size_t)i * d + p];
                    double uq = U[(size_t)i * d + q];
                    U[(size_t)i * d + p] = c * up - s * uq;
                    U[(size_t)i * d + q] = s * up + c * uq;

                    double vp = V[(size_t)i * d + p];
                    double vq = V[(size_t)i * d + q];
                    V[(size_t)i * d + p] = c * vp - s * vq;
                    V[(size_t)i * d + q] = s * vp + c * vq;
                }
            }
        }
        if (!changed) break;
    }

    /* Normalize columns of U; Gram-Schmidt completion for zero singular cols */
    double trace_s = 0.0;
    uint8_t *valid = (uint8_t *)calloc((size_t)d, 1u);
    if (!valid) { free(U); free(V); free(S); return -1.0; }
    for (uint32_t j = 0u; j < d; j++) {
        double n2 = 0.0;
        for (uint32_t i = 0u; i < d; i++) {
            double uij = U[(size_t)i * d + j];
            n2 += uij * uij;
        }
        double nj = sqrt(n2);
        S[j] = nj;
        trace_s += nj;
        if (nj > 1e-12) {
            for (uint32_t i = 0u; i < d; i++) U[(size_t)i * d + j] /= nj;
            valid[j] = 1u;
        }
    }
    for (uint32_t j = 0u; j < d; j++) {
        if (valid[j]) continue;
        /* Pick standard basis vector e_b with largest residual norm */
        double best_nr = -1.0;
        uint32_t best_b = 0u;
        for (uint32_t b = 0u; b < d; b++) {
            double proj2 = 0.0;
            for (uint32_t k = 0u; k < d; k++) {
                if (!valid[k]) continue;
                double u_bk = U[(size_t)b * d + k];
                proj2 += u_bk * u_bk;
            }
            double rem = 1.0 - proj2;
            if (rem > best_nr) { best_nr = rem; best_b = b; }
        }
        for (uint32_t i = 0u; i < d; i++) U[(size_t)i * d + j] = (i == best_b) ? 1.0 : 0.0;
        for (uint32_t k = 0u; k < d; k++) {
            if (!valid[k]) continue;
            double dot = 0.0;
            for (uint32_t i = 0u; i < d; i++) dot += U[(size_t)i * d + j] * U[(size_t)i * d + k];
            for (uint32_t i = 0u; i < d; i++) U[(size_t)i * d + j] -= dot * U[(size_t)i * d + k];
        }
        double n2 = 0.0;
        for (uint32_t i = 0u; i < d; i++) n2 += U[(size_t)i * d + j] * U[(size_t)i * d + j];
        double nj = sqrt(n2);
        if (nj > 1e-12) {
            for (uint32_t i = 0u; i < d; i++) U[(size_t)i * d + j] /= nj;
        }
        valid[j] = 1u;
    }

    /* R = U * V^T */
    for (uint32_t i = 0u; i < d; i++) {
        for (uint32_t j = 0u; j < d; j++) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < d; k++) {
                acc += U[(size_t)i * d + k] * V[(size_t)j * d + k];
            }
            r_out[(size_t)i * d + j] = acc;
        }
    }

    free(valid);
    free(U);
    free(V);
    free(S);
    return trace_s;
}

void wubu_plato_align_default_cfg(WuBuPlatoAlignCfg *cfg)
{
    if (!cfg) return;
    cfg->c_target              = 1.0;
    cfg->max_norm_ratio        = 0.85;
    cfg->eps                   = 1e-12;
    cfg->student_is_hyperbolic = true;
    cfg->fit_scale             = true;
}

int wubu_plato_align_tangent(const WuBuPlatoAlignCfg *cfg,
                             size_t n, uint32_t dim,
                             const float *e_teacher,
                             const float *e_student,
                             float *r_out,
                             float *aligned_ball_out,
                             WuBuPlatoAlignReport *report_out)
{
    if (!cfg || !e_teacher || !e_student || n == 0u || dim == 0u ||
        !(cfg->c_target > 0.0)) return -1;

    double eps = (cfg->eps > 0.0) ? cfg->eps : 1e-12;
    size_t nd = n * (size_t)dim;
    size_t dd = (size_t)dim * (size_t)dim;

    double *Y_s   = (double *)malloc(nd * sizeof(double));
    double *M     = (double *)calloc(dd, sizeof(double));
    double *R     = (double *)calloc(dd, sizeof(double));
    double *v_tmp = (double *)malloc((size_t)dim * sizeof(double));
    float  *ball  = aligned_ball_out ? aligned_ball_out
                                     : (float *)malloc(nd * sizeof(float));
    float  *s_ball = (float *)malloc(nd * sizeof(float));
    if (!Y_s || !M || !R || !v_tmp || !ball || !s_ball) {
        free(Y_s); free(M); free(R); free(v_tmp);
        if (!aligned_ball_out) free(ball);
        free(s_ball);
        return -1;
    }

    /* Map student anchors to tangent space at origin and keep ball copies */
    for (size_t i = 0u; i < n; i++) {
        const float *es = e_student + i * dim;
        double *ys = Y_s + i * dim;
        if (cfg->student_is_hyperbolic) {
            pk_log0_c(es, dim, cfg->c_target, eps, ys);
            memcpy(s_ball + i * dim, es, (size_t)dim * sizeof(float));
        } else {
            for (uint32_t j = 0u; j < dim; j++) ys[j] = (double)es[j];
            (void)pk_exp0_c(ys, dim, cfg->c_target, cfg->max_norm_ratio, eps,
                            s_ball + i * dim);
        }
    }

    /* Cross-covariance M = E_teacher^T * Y_s and ||E_teacher||_F^2 */
    double et_f2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const float *et = e_teacher + i * dim;
        const double *ys = Y_s + i * dim;
        for (uint32_t a = 0u; a < dim; a++) {
            double eta = (double)et[a];
            et_f2 += eta * eta;
            double *m_row = M + (size_t)a * dim;
            for (uint32_t b = 0u; b < dim; b++) {
                m_row[b] += eta * ys[b];
            }
        }
    }

    double trace_s = pk_jacobi_procrustes(M, dim, R);
    if (trace_s < 0.0) {
        free(Y_s); free(M); free(R); free(v_tmp);
        if (!aligned_ball_out) free(ball);
        free(s_ball);
        return -1;
    }

    double scale = 1.0;
    if (cfg->fit_scale && et_f2 > eps) {
        scale = trace_s / et_f2;
        if (!(scale > 0.0) || !isfinite(scale)) scale = 1.0;
    }

    if (r_out) {
        for (size_t k = 0u; k < dd; k++) r_out[k] = (float)R[k];
    }

    /* Apply v_i = scale * (e_teacher[i] * R) and lift onto B_{c_target}^{dim} */
    double sum_terr = 0.0, sum_gerr = 0.0, max_bn2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const float *et = e_teacher + i * dim;
        const double *ys = Y_s + i * dim;
        double terr2 = 0.0;
        for (uint32_t b = 0u; b < dim; b++) {
            double acc = 0.0;
            for (uint32_t a = 0u; a < dim; a++) {
                acc += (double)et[a] * R[(size_t)a * dim + b];
            }
            v_tmp[b] = scale * acc;
            double diff = v_tmp[b] - ys[b];
            terr2 += diff * diff;
        }
        sum_terr += sqrt(terr2);
        double bn2 = pk_exp0_c(v_tmp, dim, cfg->c_target,
                               cfg->max_norm_ratio, eps, ball + i * dim);
        if (bn2 > max_bn2) max_bn2 = bn2;
        sum_gerr += pk_poincare_dist(ball + i * dim, s_ball + i * dim,
                                     dim, cfg->c_target, eps);
    }

    if (report_out) {
        /* Compute ||R^T R - I||_F */
        double oerr2 = 0.0;
        for (uint32_t a = 0u; a < dim; a++) {
            for (uint32_t b = 0u; b < dim; b++) {
                double dot = 0.0;
                for (uint32_t k = 0u; k < dim; k++) {
                    dot += R[(size_t)k * dim + a] * R[(size_t)k * dim + b];
                }
                double d = dot - ((a == b) ? 1.0 : 0.0);
                oerr2 += d * d;
            }
        }
        report_out->scale             = scale;
        report_out->ortho_err         = sqrt(oerr2);
        report_out->mean_tangent_err  = sum_terr / (double)n;
        report_out->mean_geodesic_err = sum_gerr / (double)n;
        report_out->max_bn2           = max_bn2;
        report_out->cka_before        = wubu_plato_cka_score(
            n, e_teacher, dim, 0.0,
            s_ball, dim, cfg->c_target, false, 1.0);
        report_out->cka_after         = wubu_plato_cka_score(
            n, ball, dim, cfg->c_target,
            s_ball, dim, cfg->c_target, false, 1.0);
    }

    free(Y_s);
    free(M);
    free(R);
    free(v_tmp);
    if (!aligned_ball_out) free(ball);
    free(s_ball);
    return 0;
}

int wubu_plato_apply_alignment(const WuBuPlatoAlignCfg *cfg,
                               size_t n, uint32_t dim,
                               const float *e_in,
                               const float *r_mat,
                               double scale,
                               float *aligned_ball_out)
{
    if (!cfg || !e_in || !r_mat || !aligned_ball_out ||
        n == 0u || dim == 0u || !(cfg->c_target > 0.0)) return -1;
    double eps = (cfg->eps > 0.0) ? cfg->eps : 1e-12;
    double *v_tmp = (double *)malloc((size_t)dim * sizeof(double));
    if (!v_tmp) return -1;
    for (size_t i = 0u; i < n; i++) {
        const float *et = e_in + i * dim;
        for (uint32_t b = 0u; b < dim; b++) {
            double acc = 0.0;
            for (uint32_t a = 0u; a < dim; a++) {
                acc += (double)et[a] * (double)r_mat[(size_t)a * dim + b];
            }
            v_tmp[b] = scale * acc;
        }
        (void)pk_exp0_c(v_tmp, dim, cfg->c_target,
                        cfg->max_norm_ratio, eps, aligned_ball_out + i * dim);
    }
    free(v_tmp);
    return 0;
}

double wubu_plato_cka_score(size_t n,
                            const float *x, uint32_t dx, double c_x,
                            const float *y, uint32_t dy, double c_y,
                            bool use_geodesic_gram, double sigma)
{
    if (!x || !y || n < 2u || dx == 0u || dy == 0u) return -1.0;

    if (use_geodesic_gram) {
        if (!(sigma > 0.0)) sigma = 1.0;
        double inv2s2 = 1.0 / (2.0 * sigma * sigma);
        size_t nn = n * n;
        double *Kx = (double *)malloc(nn * sizeof(double));
        double *Ky = (double *)malloc(nn * sizeof(double));
        double *rx = (double *)calloc(n, sizeof(double));
        double *ry = (double *)calloc(n, sizeof(double));
        if (!Kx || !Ky || !rx || !ry) {
            free(Kx); free(Ky); free(rx); free(ry);
            return -1.0;
        }
        double mx = 0.0, my = 0.0;
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = 0u; j < n; j++) {
                double dx_ij, dy_ij;
                if (c_x > 0.0) {
                    dx_ij = pk_poincare_dist(x + i * dx, x + j * dx, dx, c_x, 1e-12);
                } else {
                    double s2 = 0.0;
                    for (uint32_t k = 0u; k < dx; k++) {
                        double d = (double)x[i * dx + k] - (double)x[j * dx + k];
                        s2 += d * d;
                    }
                    dx_ij = sqrt(s2);
                }
                if (c_y > 0.0) {
                    dy_ij = pk_poincare_dist(y + i * dy, y + j * dy, dy, c_y, 1e-12);
                } else {
                    double s2 = 0.0;
                    for (uint32_t k = 0u; k < dy; k++) {
                        double d = (double)y[i * dy + k] - (double)y[j * dy + k];
                        s2 += d * d;
                    }
                    dy_ij = sqrt(s2);
                }
                double kx = exp(-dx_ij * dx_ij * inv2s2);
                double ky = exp(-dy_ij * dy_ij * inv2s2);
                Kx[i * n + j] = kx;
                Ky[i * n + j] = ky;
                rx[i] += kx;
                ry[i] += ky;
                mx += kx;
                my += ky;
            }
        }
        for (size_t i = 0u; i < n; i++) { rx[i] /= (double)n; ry[i] /= (double)n; }
        mx /= (double)nn;
        my /= (double)nn;

        double hsic_xy = 0.0, hsic_xx = 0.0, hsic_yy = 0.0;
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = 0u; j < n; j++) {
                double cx = Kx[i * n + j] - rx[i] - rx[j] + mx;
                double cy = Ky[i * n + j] - ry[i] - ry[j] + my;
                hsic_xy += cx * cy;
                hsic_xx += cx * cx;
                hsic_yy += cy * cy;
            }
        }
        free(Kx); free(Ky); free(rx); free(ry);
        double denom = sqrt(hsic_xx * hsic_yy);
        if (denom < 1e-15) return 0.0;
        return pk_clampd(hsic_xy / denom, 0.0, 1.0);
    }

    /* Tangent-space Linear CKA: HSIC(X, Y) = ||Xc^T Yc||_F^2 */
    double *Xc = (double *)malloc(n * (size_t)dx * sizeof(double));
    double *Yc = (double *)malloc(n * (size_t)dy * sizeof(double));
    if (!Xc || !Yc) { free(Xc); free(Yc); return -1.0; }

    for (size_t i = 0u; i < n; i++) {
        if (c_x > 0.0) {
            pk_log0_c(x + i * dx, dx, c_x, 1e-12, Xc + i * dx);
        } else {
            for (uint32_t j = 0u; j < dx; j++) Xc[i * dx + j] = (double)x[i * dx + j];
        }
        if (c_y > 0.0) {
            pk_log0_c(y + i * dy, dy, c_y, 1e-12, Yc + i * dy);
        } else {
            for (uint32_t j = 0u; j < dy; j++) Yc[i * dy + j] = (double)y[i * dy + j];
        }
    }

    /* Column-center Xc and Yc */
    for (uint32_t j = 0u; j < dx; j++) {
        double mean = 0.0;
        for (size_t i = 0u; i < n; i++) mean += Xc[i * dx + j];
        mean /= (double)n;
        for (size_t i = 0u; i < n; i++) Xc[i * dx + j] -= mean;
    }
    for (uint32_t j = 0u; j < dy; j++) {
        double mean = 0.0;
        for (size_t i = 0u; i < n; i++) mean += Yc[i * dy + j];
        mean /= (double)n;
        for (size_t i = 0u; i < n; i++) Yc[i * dy + j] -= mean;
    }

    double hsic_xy = 0.0, hsic_xx = 0.0, hsic_yy = 0.0;
    for (uint32_t a = 0u; a < dx; a++) {
        for (uint32_t b = 0u; b < dy; b++) {
            double dot = 0.0;
            for (size_t i = 0u; i < n; i++) dot += Xc[i * dx + a] * Yc[i * dy + b];
            hsic_xy += dot * dot;
        }
        for (uint32_t b = 0u; b < dx; b++) {
            double dot = 0.0;
            for (size_t i = 0u; i < n; i++) dot += Xc[i * dx + a] * Xc[i * dx + b];
            hsic_xx += dot * dot;
        }
    }
    for (uint32_t a = 0u; a < dy; a++) {
        for (uint32_t b = 0u; b < dy; b++) {
            double dot = 0.0;
            for (size_t i = 0u; i < n; i++) dot += Yc[i * dy + a] * Yc[i * dy + b];
            hsic_yy += dot * dot;
        }
    }

    free(Xc);
    free(Yc);
    double denom = sqrt(hsic_xx * hsic_yy);
    if (denom < 1e-15) return 0.0;
    return pk_clampd(hsic_xy / denom, 0.0, 1.0);
}

void wubu_plato_distill_default_cfg(WuBuPlatoDistillCfg *cfg)
{
    if (!cfg) return;
    cfg->c           = 1.0;
    cfg->temperature = 2.0;
    cfg->alpha_repr  = 1.0;
    cfg->alpha_kl    = 1.0;
    cfg->eps         = 1e-12;
}

double wubu_plato_distill_loss_grad(const WuBuPlatoDistillCfg *cfg,
                                    size_t n, uint32_t dim, uint32_t vocab,
                                    const float *x_student,
                                    const float *z_student,
                                    const WuBuPlatoTeacherView *teachers,
                                    size_t n_teachers,
                                    float *grad_x_student,
                                    float *grad_z_student,
                                    double *loss_repr_out,
                                    double *loss_kl_out)
{
    if (!cfg || !teachers || n == 0u || n_teachers == 0u ||
        !(cfg->c > 0.0) || !(cfg->temperature > 0.0)) return -1.0;

    double c    = cfg->c;
    double T    = cfg->temperature;
    double invT = 1.0 / T;
    double invN = 1.0 / (double)n;
    double eps  = (cfg->eps > 0.0) ? cfg->eps : 1e-12;

    if (grad_x_student && dim > 0u) {
        memset(grad_x_student, 0, n * (size_t)dim * sizeof(float));
    }
    if (grad_z_student && vocab > 0u) {
        memset(grad_z_student, 0, n * (size_t)vocab * sizeof(float));
    }

    double loss_repr = 0.0;
    double loss_kl   = 0.0;

    /* 1. Hyperbolic squared-geodesic representation distillation:
     *    L_repr = (alpha_repr / N) * sum_{i,k} w_k * 0.5 * d_c(x_s[i], x_t[i])^2
     *    where 0.5 * d_c^2 = (1/c) * 0.5 * acosh(1 + delta)^2 */
    if (cfg->alpha_repr > 0.0 && x_student && dim > 0u) {
        for (size_t k = 0u; k < n_teachers; k++) {
            double wk = teachers[k].weight;
            const float *xt_all = teachers[k].ball_repr;
            if (!(wk > 0.0) || !xt_all) continue;
            double coeff = cfg->alpha_repr * invN * wk;
            for (size_t i = 0u; i < n; i++) {
                const float *u = x_student + i * dim;
                const float *v = xt_all    + i * dim;
                double nu2 = 0.0, nv2 = 0.0, nd2 = 0.0;
                for (uint32_t j = 0u; j < dim; j++) {
                    double uj = (double)u[j], vj = (double)v[j], dj = uj - vj;
                    nu2 += uj * uj;
                    nv2 += vj * vj;
                    nd2 += dj * dj;
                }
                double A = 1.0 - c * nu2;
                double B = 1.0 - c * nv2;
                if (A < 1e-7) A = 1e-7;
                if (B < 1e-7) B = 1e-7;
                double delta = 2.0 * c * nd2 / (A * B);
                if (delta < 0.0) delta = 0.0;
                double ac = acosh(1.0 + delta);
                loss_repr += coeff * (0.5 * ac * ac / c);

                if (grad_x_student) {
                    /* f'(delta) = acosh(1+delta) / sqrt(delta*(delta+2)),
                     * smoothly -> 1.0 as delta -> 0 */
                    double fp = (delta > 1e-10)
                        ? (ac / sqrt(delta * (delta + 2.0)))
                        : (1.0 - delta / 6.0);
                    double c_diff = coeff * fp * (4.0 / (A * B));
                    double c_u    = coeff * fp * (2.0 * delta / A);
                    float *gu = grad_x_student + i * dim;
                    for (uint32_t j = 0u; j < dim; j++) {
                        double uj = (double)u[j], vj = (double)v[j];
                        gu[j] += (float)(c_diff * (uj - vj) + c_u * uj);
                    }
                }
            }
        }
    }

    /* 2. Temperature-scaled KL logit distillation:
     *    L_kl = (alpha_kl / N) * sum_{i,k} w_k * T^2 * KL(softmax(z_t/T) || softmax(z_s/T)) */
    if (cfg->alpha_kl > 0.0 && z_student && vocab > 0u) {
        double *qs = (double *)malloc((size_t)vocab * sizeof(double));
        double *pt = (double *)malloc((size_t)vocab * sizeof(double));
        if (!qs || !pt) { free(qs); free(pt); return -1.0; }

        for (size_t i = 0u; i < n; i++) {
            const float *zs = z_student + i * vocab;
            double max_s = (double)zs[0] * invT;
            for (uint32_t j = 1u; j < vocab; j++) {
                double val = (double)zs[j] * invT;
                if (val > max_s) max_s = val;
            }
            double sum_s = 0.0;
            for (uint32_t j = 0u; j < vocab; j++) {
                qs[j] = exp((double)zs[j] * invT - max_s);
                sum_s += qs[j];
            }
            double log_sum_s = max_s + log(sum_s + eps);
            for (uint32_t j = 0u; j < vocab; j++) qs[j] /= (sum_s + eps);

            for (size_t k = 0u; k < n_teachers; k++) {
                double wk = teachers[k].weight;
                const float *zt_all = teachers[k].logits;
                if (!(wk > 0.0) || !zt_all) continue;
                const float *zt = zt_all + i * vocab;
                double max_t = (double)zt[0] * invT;
                for (uint32_t j = 1u; j < vocab; j++) {
                    double val = (double)zt[j] * invT;
                    if (val > max_t) max_t = val;
                }
                double sum_t = 0.0;
                for (uint32_t j = 0u; j < vocab; j++) {
                    pt[j] = exp((double)zt[j] * invT - max_t);
                    sum_t += pt[j];
                }
                double log_sum_t = max_t + log(sum_t + eps);
                double kl = 0.0;
                for (uint32_t j = 0u; j < vocab; j++) {
                    double pj = pt[j] / (sum_t + eps);
                    pt[j] = pj;
                    if (pj > 1e-30) {
                        double log_p = (double)zt[j] * invT - log_sum_t;
                        double log_q = (double)zs[j] * invT - log_sum_s;
                        kl += pj * (log_p - log_q);
                    }
                }
                double coeff = cfg->alpha_kl * invN * wk;
                loss_kl += coeff * T * T * kl;

                if (grad_z_student) {
                    float *gz = grad_z_student + i * vocab;
                    double gscale = coeff * T;
                    for (uint32_t j = 0u; j < vocab; j++) {
                        gz[j] += (float)(gscale * (qs[j] - pt[j]));
                    }
                }
            }
        }
        free(qs);
        free(pt);
    }

    if (loss_repr_out) *loss_repr_out = loss_repr;
    if (loss_kl_out)   *loss_kl_out   = loss_kl;
    return loss_repr + loss_kl;
}

int wubu_plato_key_selftest(void)
{
    const size_t N = 24u;
    const uint32_t D = 8u;
    const uint32_t V = 6u;
    float e_teacher[24 * 8];
    float e_student[24 * 8];
    float aligned[24 * 8];
    float R_fit[8 * 8];
    float z_stu[24 * 6];
    float z_t1[24 * 6];
    float gx[24 * 8];
    float gz[24 * 6];

    /* Build a known orthogonal rotation (Givens product) + isotropic scale */
    double R_true[8][8];
    for (uint32_t i = 0u; i < D; i++)
        for (uint32_t j = 0u; j < D; j++)
            R_true[i][j] = (i == j) ? 1.0 : 0.0;
    for (uint32_t p = 0u; p + 1u < D; p += 2u) {
        double ang = 0.35 + 0.17 * (double)p;
        double c = cos(ang), s = sin(ang);
        R_true[p][p] = c;       R_true[p][p + 1u] = -s;
        R_true[p + 1u][p] = s;  R_true[p + 1u][p + 1u] = c;
    }

    WuBuPlatoAlignCfg acfg;
    wubu_plato_align_default_cfg(&acfg);
    acfg.c_target = 0.75;
    acfg.max_norm_ratio = 0.85;

    for (size_t i = 0u; i < N; i++) {
        double v_s[8];
        for (uint32_t j = 0u; j < D; j++) {
            double val = 0.25 * sin(0.7 * (double)(i + 1u) + 1.1 * (double)(j + 1u));
            e_teacher[i * D + j] = (float)val;
        }
        for (uint32_t b = 0u; b < D; b++) {
            double acc = 0.0;
            for (uint32_t a = 0u; a < D; a++) acc += (double)e_teacher[i * D + a] * R_true[a][b];
            v_s[b] = 0.65 * acc;
        }
        (void)pk_exp0_c(v_s, D, acfg.c_target, acfg.max_norm_ratio, 1e-12,
                        e_student + i * D);
        for (uint32_t v = 0u; v < V; v++) {
            z_stu[i * V + v] = (float)(0.4 * cos(0.5 * (double)i + 0.9 * (double)v));
            z_t1[i * V + v]  = (float)(0.6 * sin(0.3 * (double)i + 1.2 * (double)v));
        }
    }

    WuBuPlatoAlignReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_plato_align_tangent(&acfg, N, D, e_teacher, e_student,
                                      R_fit, aligned, &rep);
    double cka_geo = wubu_plato_cka_score(N, aligned, D, acfg.c_target,
                                          e_student, D, acfg.c_target, true, 0.5);

    WuBuPlatoDistillCfg dcfg;
    wubu_plato_distill_default_cfg(&dcfg);
    dcfg.c = acfg.c_target;
    WuBuPlatoTeacherView tv = { 1.0, aligned, z_t1 };
    double l_repr = 0.0, l_kl = 0.0;
    double l_tot = wubu_plato_distill_loss_grad(&dcfg, N, D, V,
                                                e_student, z_stu, &tv, 1u,
                                                gx, gz, &l_repr, &l_kl);

    printf("[PlatoKey] ortho_err=%.2e geo_err=%.2e max_bn2=%.4f cka_lin=%.4f cka_geo=%.4f distill=%.4f\n",
           rep.ortho_err, rep.mean_geodesic_err, rep.max_bn2,
           rep.cka_after, cka_geo, l_tot);

    return (rc == 0 && rep.ortho_err < 1e-5 && rep.mean_geodesic_err < 1e-4 &&
            rep.max_bn2 < 1.0 && rep.cka_after > 0.999 && cka_geo > 0.999 &&
            l_tot >= 0.0 && isfinite(l_tot)) ? 0 : 1;
}

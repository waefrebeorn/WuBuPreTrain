#include "wubu_curv_router.h"

#include <math.h>
#include <stdbool.h>
#include <string.h>

extern bool wubu_fd_probe_active;

#define WUBU_CURV_ROUTER_SPHERE_A_MAX 1.5
#define WUBU_CURV_ROUTER_DEFAULT_EPS 1e-12

static double curv_sigmoid(double z)
{
    if (z >= 0.0) {
        double e = exp(-z);
        return 1.0 / (1.0 + e);
    }
    double e = exp(z);
    return e / (1.0 + e);
}

static double curv_logit(double p)
{
    if (p <= 1e-9) p = 1e-9;
    if (p >= 1.0 - 1e-9) p = 1.0 - 1e-9;
    return log(p / (1.0 - p));
}

static uint64_t curv_splitmix(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double curv_normal(uint64_t *state)
{
    double u1 = (double)(curv_splitmix(state) >> 11) * (1.0 / 9007199254740992.0);
    double u2 = (double)(curv_splitmix(state) >> 11) * (1.0 / 9007199254740992.0);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586476925286766559 * u2);
}

size_t wubu_curv_router_param_count(size_t d_model)
{
    return 3u * d_model + 8u;
}

size_t wubu_curv_router_pad_rows(size_t d_model)
{
    if (d_model == 0u) return 0u;
    return (wubu_curv_router_param_count(d_model) + d_model - 1u) / d_model;
}

void wubu_curv_router_init(float *params, size_t d_model, uint64_t seed,
                           double curv_init, double curv_max, double curv_lo)
{
    if (!params || d_model == 0u) return;
    const size_t n = 3u * d_model;
    uint64_t st = seed ? seed : 0x57554255524F5554ULL;
    for (size_t i = 0; i < n; i++)
        params[i] = (float)(0.02 * curv_normal(&st));
    for (size_t k = 0; k < 3u; k++) params[n + k] = 0.0f;

    if (!(curv_max > 0.0)) curv_max = 1.0;
    if (!(curv_lo > 0.0) || curv_lo >= curv_max) curv_lo = 1e-3 * curv_max;
    double ci = curv_init;
    if (!(ci > curv_lo)) ci = 0.25 * curv_max;
    if (ci > curv_max) ci = curv_max;
    double frac = (ci - curv_lo) / (curv_max - curv_lo);
    double raw = curv_logit(frac);
    params[n + 3u] = (float)raw;    /* hyperbolic curvature */
    params[n + 4u] = 0.0f;          /* Euclidean flat scale = 1 */
    params[n + 5u] = (float)raw;    /* spherical curvature magnitude */
    params[n + 6u] = 0.0f;          /* alpha_raw -> alpha = 1 */
    params[n + 7u] = 0.0f;          /* gain_raw -> gain = 0 */
}

/* Per-branch geometry.  For branch k:
 *   f_k(v) = g_k * v
 *   J_k    = g_k * I + jm_k * v v^T      (jm_k = q_k * kappa_k)
 *   dg_raw = derivative of g_k wrt the branch raw parameter
 * `clamped` is set when the spherical angle was clamped (no derivative).
 */
typedef struct {
    double g;
    double jm;
    double dg_raw;
    double bn2;
    int clamped;
} CurvBranchLocal;

static void curv_branch_eval(uint32_t k, double raw, const WuBuCurvRouterCfg *cfg,
                             double r2, CurvBranchLocal *out)
{
    const double cmax = (cfg->curv_max > 0.0) ? cfg->curv_max : 1.0;
    double clo = cfg->curv_lo;
    if (!(clo > 0.0) || clo >= cmax) clo = 1e-3 * cmax;
    memset(out, 0, sizeof(*out));
    if (k == WUBU_CURV_ROUTER_BRANCH_HYPERBOLIC) {
        double s = curv_sigmoid(raw);
        double kappa = clo + (cmax - clo) * s;
        double dkappa = (cmax - clo) * s * (1.0 - s);
        double a = sqrt(kappa) * sqrt(r2);
        double g, q;
        if (a < 1e-6) {
            g = 1.0 - a * a / 3.0;
            q = -2.0 / 3.0;
        } else {
            double t = tanh(a);
            g = t / a;
            q = (a * (1.0 - t * t) - t) / (a * a * a);
        }
        out->g = g;
        out->jm = q * kappa;
        out->dg_raw = 0.5 * q * r2 * dkappa;
        out->bn2 = g * g * kappa * r2;
        out->clamped = 0;
    } else if (k == WUBU_CURV_ROUTER_BRANCH_EUCLIDEAN) {
        double th = tanh(raw);
        out->g = 1.0 + cmax * th;
        out->jm = 0.0;
        out->dg_raw = cmax * (1.0 - th * th);
        out->bn2 = 0.0;
        out->clamped = 0;
    } else {
        double s = curv_sigmoid(raw);
        double kappa = clo + (cmax - clo) * s;
        double dkappa = (cmax - clo) * s * (1.0 - s);
        double a = sqrt(kappa) * sqrt(r2);
        int clamped = 0;
        if (a > WUBU_CURV_ROUTER_SPHERE_A_MAX) {
            a = WUBU_CURV_ROUTER_SPHERE_A_MAX;
            clamped = 1;
        }
        double g, q;
        if (a < 1e-6) {
            g = 1.0 - a * a / 6.0;
            q = -1.0 / 3.0;
        } else {
            double sn = sin(a), co = cos(a);
            g = sn / a;
            q = (a * co - sn) / (a * a * a);
        }
        out->g = g;
        out->jm = clamped ? 0.0 : (q * kappa);
        out->dg_raw = clamped ? 0.0 : (0.5 * q * r2 * dkappa);
        out->bn2 = clamped ? kappa * g * g * r2 : (g * g * kappa * r2);
        out->clamped = clamped;
    }
}

static void curv_topk(const double z[3], uint32_t topk, uint32_t sel[2],
                      double w[3])
{
    if (topk < 1u) topk = 1u;
    if (topk > 2u) topk = 2u;
    uint32_t order[3] = {0u, 1u, 2u};
    for (uint32_t i = 0; i < 3u; i++) {
        for (uint32_t j = i + 1u; j < 3u; j++) {
            if (z[order[j]] > z[order[i]] ||
                (z[order[j]] == z[order[i]] && order[j] < order[i])) {
                uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }
    for (uint32_t k = 0; k < 3u; k++) w[k] = 0.0;
    double sum = 0.0;
    for (uint32_t i = 0; i < topk; i++) sum += exp(z[order[i]]);
    if (!(sum > 0.0) || !isfinite(sum)) {
        for (uint32_t i = 0; i < topk; i++) {
            sel[i < 2u ? i : 1u] = order[i];
            w[order[i]] = 1.0 / (double)topk;
        }
        return;
    }
    for (uint32_t i = 0; i < topk; i++) {
        sel[i < 2u ? i : 1u] = order[i];
        w[order[i]] = exp(z[order[i]]) / sum;
    }
}

static void curv_softmax3(const double z[3], double p[3])
{
    double mx = z[0];
    if (z[1] > mx) mx = z[1];
    if (z[2] > mx) mx = z[2];
    double s = 0.0;
    for (int k = 0; k < 3; k++) { p[k] = exp(z[k] - mx); s += p[k]; }
    if (!(s > 0.0) || !isfinite(s)) {
        for (int k = 0; k < 3; k++) p[k] = 1.0 / 3.0;
        return;
    }
    for (int k = 0; k < 3; k++) p[k] /= s;
}

int wubu_curv_router_forward(const WuBuCurvRouterCfg *cfg,
                             const float *x, const float *r, const float *params,
                             size_t T, size_t D, size_t H,
                             float *out, uint8_t *sel, WuBuCurvRouterStats *stats)
{
    if (!cfg || !x || !r || !params || !out || D == 0u || H == 0u ||
        (D % H) != 0u) return -1;
    const uint32_t topk = (cfg->topk >= 2u) ? 2u : 1u;
    const size_t DH = D / H;
    const double eps = (cfg->eps > 0.0) ? cfg->eps : WUBU_CURV_ROUTER_DEFAULT_EPS;
    const float *rw = params;
    const float *rb = params + 3u * D;
    const float *raw = params + 3u * D + 3u;
    const double alpha = 1.0 + tanh((double)params[3u * D + 6u]);
    const double gain = tanh((double)params[3u * D + 7u]);

    if (stats) memset(stats, 0, sizeof(*stats));

    for (size_t t = 0; t < T; t++) {
        const float *rt = r + t * D;
        double z[3];
        for (int k = 0; k < 3; k++) {
            double acc = (double)rb[k];
            const float *row = rw + (size_t)k * D;
            for (size_t j = 0; j < D; j++) acc += (double)row[j] * (double)rt[j];
            z[k] = acc;
        }
        double p[3];
        curv_softmax3(z, p);
        uint32_t ssel[2] = {0u, 0u};
        double w[3];
        curv_topk(z, topk, ssel, w);
        if (sel) sel[t] = (uint8_t)ssel[0];
        if (stats) {
            stats->load[ssel[0]] += 1.0;
            for (int k = 0; k < 3; k++) stats->mean_prob[k] += p[k];
        }

        const float *xt = x + t * D;
        float *ot = out + t * D;
        for (size_t h = 0; h < H; h++) {
            const size_t base = h * DH;
            double r2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                double v = (double)xt[base + j];
                r2 += v * v;
            }
            if (r2 < eps) r2 = eps;
            CurvBranchLocal bl[3];
            double wdelta = 0.0;
            for (uint32_t i = 0; i < topk; i++) {
                uint32_t k = ssel[i];
                curv_branch_eval(k, (double)raw[k], cfg, r2, &bl[k]);
                wdelta += w[k] * (bl[k].g - 1.0);
                if (stats) {
                    double bn2 = bl[k].bn2;
                    if (bn2 < 0.0) bn2 = 0.0;
                    if (bn2 > 1.0) bn2 = 1.0;
                    if (bn2 > stats->max_bn2) stats->max_bn2 = bn2;
                }
            }
            const double A = alpha + gain * wdelta;
            for (size_t j = 0; j < DH; j++)
                ot[base + j] = (float)(A * (double)xt[base + j]);
        }
    }

    if (stats) {
        if (T > 0u) {
            for (int k = 0; k < 3; k++) {
                stats->load[k] /= (double)T;
                stats->mean_prob[k] /= (double)T;
            }
        }
        double bal = 0.0;
        if (wubu_fd_probe_active) {
            for (int k = 0; k < 3; k++) bal += stats->mean_prob[k] * stats->mean_prob[k];
        } else {
            for (int k = 0; k < 3; k++) bal += stats->load[k] * stats->mean_prob[k];
        }
        stats->balance_loss = 3.0 * bal;
    }
    return 0;
}

int wubu_curv_router_backward(const WuBuCurvRouterCfg *cfg,
                              const float *x, const float *r, const float *params,
                              const float *dout, size_t T, size_t D, size_t H,
                              double bal_coef,
                              float *dx, float *dr, double *dparams)
{
    if (!cfg || !x || !r || !params || !dout || !dx || !dparams ||
        D == 0u || H == 0u || (D % H) != 0u) return -1;
    const uint32_t topk = (cfg->topk >= 2u) ? 2u : 1u;
    const size_t DH = D / H;
    const double eps = (cfg->eps > 0.0) ? cfg->eps : WUBU_CURV_ROUTER_DEFAULT_EPS;
    const float *rw = params;
    const float *rb = params + 3u * D;
    const float *raw = params + 3u * D + 3u;
    const double tanh_alpha = tanh((double)params[3u * D + 6u]);
    const double tanh_gain = tanh((double)params[3u * D + 7u]);
    const double alpha = 1.0 + tanh_alpha;
    const double gain = tanh_gain;

    double load[3] = {0.0, 0.0, 0.0};
    double pmean[3] = {0.0, 0.0, 0.0};
    if (bal_coef > 0.0) {
        for (size_t t = 0; t < T; t++) {
            const float *rt = r + t * D;
            double z[3];
            for (int k = 0; k < 3; k++) {
                double acc = (double)rb[k];
                const float *row = rw + (size_t)k * D;
                for (size_t j = 0; j < D; j++) acc += (double)row[j] * (double)rt[j];
                z[k] = acc;
            }
            if (wubu_fd_probe_active) {
                double p[3];
                curv_softmax3(z, p);
                for (int k = 0; k < 3; k++) pmean[k] += p[k];
            } else {
                uint32_t ssel[2] = {0u, 0u};
                double w[3];
                curv_topk(z, topk, ssel, w);
                load[ssel[0]] += 1.0;
            }
        }
        if (T > 0u) {
            for (int k = 0; k < 3; k++) {
                load[k] /= (double)T;
                pmean[k] /= (double)T;
            }
        }
    }

    double draw[3] = {0.0, 0.0, 0.0};
    double dalpha = 0.0, dgain = 0.0;

    for (size_t t = 0; t < T; t++) {
        const float *rt = r + t * D;
        const float *xt = x + t * D;
        const float *dt = dout + t * D;
        double z[3];
        for (int k = 0; k < 3; k++) {
            double acc = (double)rb[k];
            const float *row = rw + (size_t)k * D;
            for (size_t j = 0; j < D; j++) acc += (double)row[j] * (double)rt[j];
            z[k] = acc;
        }
        double p[3];
        curv_softmax3(z, p);
        uint32_t ssel[2] = {0u, 0u};
        double w[3];
        curv_topk(z, topk, ssel, w);

        double gw_raw[3] = {0.0, 0.0, 0.0};
        double draw_t[3] = {0.0, 0.0, 0.0};

        for (size_t h = 0; h < H; h++) {
            const size_t base = h * DH;
            double r2 = 0.0, vdot = 0.0;
            for (size_t j = 0; j < DH; j++) {
                double v = (double)xt[base + j];
                r2 += v * v;
                vdot += v * (double)dt[base + j];
            }
            if (r2 < eps) r2 = eps;
            CurvBranchLocal bl[3];
            double wdelta = 0.0;
            for (uint32_t i = 0; i < topk; i++) {
                uint32_t k = ssel[i];
                curv_branch_eval(k, (double)raw[k], cfg, r2, &bl[k]);
                wdelta += w[k] * (bl[k].g - 1.0);
            }
            dalpha += vdot;
            dgain += wdelta * vdot;

            double coef = 0.0;
            for (uint32_t i = 0; i < topk; i++) {
                uint32_t k = ssel[i];
                gw_raw[k] += (bl[k].g - 1.0) * vdot;
                draw_t[k] += w[k] * vdot * bl[k].dg_raw;
                coef += w[k] * bl[k].jm;
            }
            const double A = alpha + gain * wdelta;
            for (size_t j = 0; j < DH; j++) {
                double dU = (double)dt[base + j];
                double v = (double)xt[base + j];
                dx[t * D + base + j] = (float)(A * dU + gain * coef * vdot * v);
            }
        }

        double gw[3];
        for (int k = 0; k < 3; k++) gw[k] = gain * gw_raw[k];

        double wsum = 0.0;
        for (uint32_t i = 0; i < topk; i++) wsum += w[ssel[i]] * gw[ssel[i]];
        double dz[3] = {0.0, 0.0, 0.0};
        for (uint32_t i = 0; i < topk; i++) {
            uint32_t k = ssel[i];
            dz[k] = w[k] * (gw[k] - wsum);
        }
        if (bal_coef > 0.0 && T > 0u) {
            double bsum = 0.0;
            if (wubu_fd_probe_active) {
                for (int k = 0; k < 3; k++) bsum += pmean[k] * p[k];
                double c = bal_coef * 6.0 / (double)T;
                for (int k = 0; k < 3; k++)
                    dz[k] += c * p[k] * (pmean[k] - bsum);
            } else {
                for (int k = 0; k < 3; k++) bsum += load[k] * p[k];
                double c = bal_coef * 3.0 / (double)T;
                for (int k = 0; k < 3; k++)
                    dz[k] += c * p[k] * (load[k] - bsum);
            }
        }

        for (int k = 0; k < 3; k++) {
            draw[k] += gain * draw_t[k];
            dparams[3u * D + (size_t)k] += dz[k];
            double *grow = dparams + (size_t)k * D;
            for (size_t j = 0; j < D; j++) {
                grow[j] += dz[k] * (double)rt[j];
                dr[t * D + j] += (float)(dz[k] * (double)rw[(size_t)k * D + j]);
            }
        }
    }

    dparams[3u * D + 6u] += dalpha * (1.0 - tanh_alpha * tanh_alpha);
    dparams[3u * D + 7u] += dgain * (1.0 - tanh_gain * tanh_gain);
    for (int k = 0; k < 3; k++)
        dparams[3u * D + 3u + (size_t)k] += draw[k];
    return 0;
}

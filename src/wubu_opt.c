#include "wubu_opt.h"
#include "wubu_space.h"
#include <math.h>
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

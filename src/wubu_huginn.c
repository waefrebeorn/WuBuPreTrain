#include "wubu_huginn.h"

#include <math.h>
#include <stdint.h>

static uint64_t huginn_splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

int wubu_huginn_plan(uint32_t n_layers, uint32_t r_pre, uint32_t r_bptt,
                     WuBuHuginnSlot *slots, size_t max_slots,
                     size_t *n_slots, size_t *n_active, size_t *prelude_out)
{
    if (!slots || !n_slots || !n_active || !prelude_out) return -1;
    if (n_layers < 3u || r_bptt == 0u) return -1;
    if (r_pre > 1024u || r_bptt > 1024u) return -1;
    const uint32_t core_layers = n_layers - 2u;
    const unsigned long long cycles = (unsigned long long)r_pre + (unsigned long long)r_bptt;
    const unsigned long long total =
        1ULL + cycles * (unsigned long long)core_layers + 1ULL;
    if (total > (unsigned long long)max_slots) return -1;
    if (total > (unsigned long long)SIZE_MAX) return -1;
    const unsigned long long active =
        1ULL + (unsigned long long)r_bptt * (unsigned long long)core_layers + 1ULL;

    size_t s = 0u;
    /* Prelude layer 0. */
    slots[s].layer = 0u;
    slots[s].cycle = 0u;
    slots[s].inject = 0u;
    slots[s].detached = 0u;
    slots[s].is_core = 0u;
    slots[s].is_coda = 0u;
    slots[s].is_prelude = 1u;
    slots[s].is_loop_end = 0u;
    s++;
    /* Stochastic detached pre-loops (forward-only, stop-gradient). */
    for (uint32_t r = 0u; r < r_pre; r++) {
        for (uint32_t l = 1u; l + 1u < n_layers; l++) {
            slots[s].layer = l;
            slots[s].cycle = r;
            slots[s].inject = 1u;
            slots[s].detached = 1u;
            slots[s].is_core = 1u;
            slots[s].is_coda = 0u;
            slots[s].is_prelude = 0u;
            slots[s].is_loop_end = (l + 2u == n_layers) ? 1u : 0u;
            s++;
        }
    }
    /* Fixed-depth BPTT core cycles. */
    for (uint32_t r = 0u; r < r_bptt; r++) {
        for (uint32_t l = 1u; l + 1u < n_layers; l++) {
            slots[s].layer = l;
            slots[s].cycle = r_pre + r;
            slots[s].inject = 1u;
            slots[s].detached = 0u;
            slots[s].is_core = 1u;
            slots[s].is_coda = 0u;
            slots[s].is_prelude = 0u;
            slots[s].is_loop_end = (l + 2u == n_layers) ? 1u : 0u;
            s++;
        }
    }
    /* Untied coda layer n_layers-1. */
    slots[s].layer = n_layers - 1u;
    slots[s].cycle = r_pre + r_bptt;
    slots[s].inject = 0u;
    slots[s].detached = 0u;
    slots[s].is_core = 0u;
    slots[s].is_coda = 1u;
    slots[s].is_prelude = 0u;
    slots[s].is_loop_end = 1u;
    s++;

    *n_slots = s;
    *n_active = (size_t)active;
    *prelude_out = 1u;
    return 0;
}

uint32_t wubu_huginn_sample_pre(uint64_t seed, uint32_t pre_max)
{
    if (pre_max == 0u) return 0u;
    const uint64_t r = huginn_splitmix64(seed ^ 0x485547494E4E2D50ULL);
    return (uint32_t)(r % ((uint64_t)pre_max + 1ULL));
}

double wubu_huginn_bridge_angle_head(double angle, uint32_t head, uint32_t n_heads)
{
    (void)n_heads;
    return angle * (double)(head + 1u);
}

int wubu_huginn_bridge_matrix(uint32_t n_heads, uint32_t d_head, double angle,
                              double *q_out)
{
    if (!q_out || n_heads == 0u || d_head == 0u) return -1;
    if (!isfinite(angle)) return -1;
    for (uint32_t h = 0u; h < n_heads; h++) {
        double *q = q_out + (size_t)h * (size_t)d_head * (size_t)d_head;
        for (uint32_t i = 0u; i < d_head; i++) {
            for (uint32_t j = 0u; j < d_head; j++) {
                q[(size_t)i * (size_t)d_head + j] = (i == j) ? 1.0 : 0.0;
            }
        }
        const double theta = wubu_huginn_bridge_angle_head(angle, h, n_heads);
        const double c = cos(theta);
        const double s = sin(theta);
        for (uint32_t k = 0u; k + 1u < d_head; k += 2u) {
            const uint32_t i0 = k, i1 = k + 1u;
            q[(size_t)i0 * d_head + i0] = c;
            q[(size_t)i0 * d_head + i1] = -s;
            q[(size_t)i1 * d_head + i0] = s;
            q[(size_t)i1 * d_head + i1] = c;
        }
    }
    return 0;
}

int wubu_huginn_inject_fwd(double gamma_m, double lambda_anc, double gamma_a,
                           double bridge_angle,
                           const float *xl, const float *anchor,
                           size_t T, uint32_t n_heads, uint32_t d_head,
                           float *z_out)
{
    if (!xl || !anchor || !z_out) return -1;
    if (n_heads == 0u || d_head == 0u) return -1;
    if (!isfinite(gamma_m) || !isfinite(lambda_anc) || !isfinite(gamma_a) ||
        !isfinite(bridge_angle)) return -1;
    const size_t D = (size_t)n_heads * (size_t)d_head;
    if (T > 0u && D > SIZE_MAX / T) return -1;
    const double anc_scale = lambda_anc * gamma_a;
    for (size_t t = 0u; t < T; t++) {
        const float *xt = xl + t * D;
        const float *at = anchor + t * D;
        float *zt = z_out + t * D;
        for (uint32_t h = 0u; h < n_heads; h++) {
            const size_t base = (size_t)h * (size_t)d_head;
            if (bridge_angle == 0.0 || d_head < 2u) {
                for (uint32_t j = 0u; j < d_head; j++) {
                    zt[base + j] = (float)(gamma_m * (double)xt[base + j] +
                                           anc_scale * (double)at[base + j]);
                }
            } else {
                const double theta = wubu_huginn_bridge_angle_head(bridge_angle, h, n_heads);
                const double c = cos(theta);
                const double s = sin(theta);
                for (uint32_t k = 0u; k + 1u < d_head; k += 2u) {
                    const size_t j0 = base + k;
                    const size_t j1 = j0 + 1u;
                    const double x0 = (double)xt[j0];
                    const double x1 = (double)xt[j1];
                    const double r0 = c * x0 - s * x1;
                    const double r1 = s * x0 + c * x1;
                    zt[j0] = (float)(gamma_m * r0 + anc_scale * (double)at[j0]);
                    zt[j1] = (float)(gamma_m * r1 + anc_scale * (double)at[j1]);
                }
                if ((d_head & 1u) != 0u) {
                    const size_t jl = base + (size_t)d_head - 1u;
                    zt[jl] = (float)(gamma_m * (double)xt[jl] +
                                     anc_scale * (double)at[jl]);
                }
            }
        }
    }
    return 0;
}

int wubu_huginn_inject_bwd(double gamma_m, double lambda_anc, double gamma_a,
                           double bridge_angle,
                           const float *dz,
                           size_t T, uint32_t n_heads, uint32_t d_head,
                           float *dxl_out, float *danchor_acc)
{
    if (!dz || !dxl_out || !danchor_acc) return -1;
    if (n_heads == 0u || d_head == 0u) return -1;
    if (!isfinite(gamma_m) || !isfinite(lambda_anc) || !isfinite(gamma_a) ||
        !isfinite(bridge_angle)) return -1;
    const size_t D = (size_t)n_heads * (size_t)d_head;
    if (T > 0u && D > SIZE_MAX / T) return -1;
    const double anc_scale = lambda_anc * gamma_a;
    for (size_t t = 0u; t < T; t++) {
        const float *dzt = dz + t * D;
        float *dxt = dxl_out + t * D;
        float *dat = danchor_acc + t * D;
        for (uint32_t h = 0u; h < n_heads; h++) {
            const size_t base = (size_t)h * (size_t)d_head;
            if (bridge_angle == 0.0 || d_head < 2u) {
                for (uint32_t j = 0u; j < d_head; j++) {
                    const double g = (double)dzt[base + j];
                    dxt[base + j] = (float)(gamma_m * g);
                    dat[base + j] += (float)(anc_scale * g);
                }
            } else {
                const double theta = wubu_huginn_bridge_angle_head(bridge_angle, h, n_heads);
                const double c = cos(theta);
                const double s = sin(theta);
                for (uint32_t k = 0u; k + 1u < d_head; k += 2u) {
                    const size_t j0 = base + k;
                    const size_t j1 = j0 + 1u;
                    const double g0 = (double)dzt[j0];
                    const double g1 = (double)dzt[j1];
                    /* Q^T applied to gamma_m * dz. */
                    const double r0 = c * g0 + s * g1;
                    const double r1 = -s * g0 + c * g1;
                    dxt[j0] = (float)(gamma_m * r0);
                    dxt[j1] = (float)(gamma_m * r1);
                    dat[j0] += (float)(anc_scale * g0);
                    dat[j1] += (float)(anc_scale * g1);
                }
                if ((d_head & 1u) != 0u) {
                    const size_t jl = base + (size_t)d_head - 1u;
                    const double g = (double)dzt[jl];
                    dxt[jl] = (float)(gamma_m * g);
                    dat[jl] += (float)(anc_scale * g);
                }
            }
        }
    }
    return 0;
}
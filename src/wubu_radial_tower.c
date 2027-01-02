#include "wubu_radial_tower.h"

#include <math.h>

static uint32_t wubu_rt_levels(uint32_t levels)
{
    if (levels == 0u) return 4u;
    if (levels > WUBU_RADIAL_TOWER_MAX_LEVELS) return WUBU_RADIAL_TOWER_MAX_LEVELS;
    return levels;
}

size_t wubu_radial_tower_param_count(uint32_t mode, size_t d_model,
                                     uint32_t levels, size_t ctx_len)
{
    if (mode != WUBU_RADIAL_TOWER_FEATURE && mode != WUBU_RADIAL_TOWER_LEARNED)
        return 0u;
    const size_t K = (size_t)wubu_rt_levels(levels);
    size_t n = d_model * K;
    if (mode == WUBU_RADIAL_TOWER_LEARNED) n += ctx_len * K;
    return n;
}

int wubu_radial_tower_features(uint32_t levels, size_t pos, size_t ctx_len,
                               float *out)
{
    if (!out) return -1;
    const uint32_t K = wubu_rt_levels(levels);
    const double ctx = (ctx_len > 0u) ? (double)ctx_len : 1.0;
    size_t p = pos;
    if (ctx_len > 0u && p >= ctx_len) p = ctx_len - 1u;
    double r = (double)p / ctx;
    for (uint32_t k = 0; k < K; k++) {
        r = log1p(r);
        out[k] = (float)r;
    }
    return 0;
}

static void wubu_rt_signal(uint32_t mode, uint32_t levels, size_t pos,
                           size_t ctx_len, const float *pos_table,
                           double *s)
{
    if (mode == WUBU_RADIAL_TOWER_LEARNED && pos_table) {
        size_t row = pos;
        if (ctx_len > 0u && row >= ctx_len) row = ctx_len - 1u;
        for (uint32_t k = 0; k < levels; k++)
            s[k] = (double)pos_table[row * (size_t)levels + (size_t)k];
    } else {
        const double ctx = (ctx_len > 0u) ? (double)ctx_len : 1.0;
        size_t p = pos;
        if (ctx_len > 0u && p >= ctx_len) p = ctx_len - 1u;
        double r = (double)p / ctx;
        for (uint32_t k = 0; k < levels; k++) {
            r = log1p(r);
            s[k] = r;
        }
    }
}

int wubu_radial_tower_add_fwd(uint32_t mode, size_t d_model, uint32_t levels,
                              size_t ctx_len, const float *proj,
                              const float *pos_table, size_t pos, float *dst)
{
    if (mode != WUBU_RADIAL_TOWER_FEATURE && mode != WUBU_RADIAL_TOWER_LEARNED)
        return 0;
    if (!proj || !dst || d_model == 0u) return -1;
    const uint32_t K = wubu_rt_levels(levels);
    if (mode == WUBU_RADIAL_TOWER_LEARNED && !pos_table) return -1;
    double s[WUBU_RADIAL_TOWER_MAX_LEVELS];
    wubu_rt_signal(mode, K, pos, ctx_len, pos_table, s);
    for (size_t j = 0; j < d_model; j++) {
        const float *prow = proj + j * (size_t)K;
        double acc = 0.0;
        for (uint32_t k = 0; k < K; k++) acc += (double)prow[k] * s[k];
        dst[j] = (float)((double)dst[j] + acc);
    }
    return 0;
}

int wubu_radial_tower_add_bwd(uint32_t mode, size_t d_model, uint32_t levels,
                              size_t ctx_len, const float *proj,
                              const float *pos_table, size_t pos,
                              const float *dy, double *grad_proj,
                              double *grad_pos_table)
{
    if (mode != WUBU_RADIAL_TOWER_FEATURE && mode != WUBU_RADIAL_TOWER_LEARNED)
        return 0;
    if (!proj || !dy || !grad_proj || d_model == 0u) return -1;
    const uint32_t K = wubu_rt_levels(levels);
    if (mode == WUBU_RADIAL_TOWER_LEARNED && (!pos_table || !grad_pos_table))
        return -1;
    double s[WUBU_RADIAL_TOWER_MAX_LEVELS];
    wubu_rt_signal(mode, K, pos, ctx_len, pos_table, s);
    for (size_t j = 0; j < d_model; j++) {
        const double g = (double)dy[j];
        const float *prow = proj + j * (size_t)K;
        double *grow = grad_proj + j * (size_t)K;
        for (uint32_t k = 0; k < K; k++) {
            grow[k] += g * s[k];
            if (mode == WUBU_RADIAL_TOWER_LEARNED) {
                size_t row = pos;
                if (ctx_len > 0u && row >= ctx_len) row = ctx_len - 1u;
                grad_pos_table[row * (size_t)K + (size_t)k] +=
                    g * (double)prow[k];
            }
        }
    }
    return 0;
}

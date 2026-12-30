/*
 * wubu_physics_scale_probe.c -- Internal logit-delta probes for morphisms.
 */
#include "wubu_physics_scale_internal.h"
#include <math.h>
#include <string.h>

/* =====================================================================
 * Exact function-preserving growth morphisms
 * ===================================================================== */

static void scale_probe_tokens(uint8_t *buf, size_t n)
{
    for (size_t i = 0; i < n; i++)
        buf[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
}

int wubu_scale_logits_delta(const WuBuModel *before, const WuBuModel *after,
                            const uint8_t *tokens, size_t seq_len,
                            double *out_max_abs)
{
    if (!before || !after || !tokens || seq_len == 0u) return -1;
    float a[256], b[256];
    uint32_t ka = before->cfg.n_loops ? before->cfg.n_loops : 1u;
    uint32_t kb = after->cfg.n_loops ? after->cfg.n_loops : 1u;
    if (wubu_seq_logits(before, tokens, seq_len, ka, a) != 0) return -2;
    if (wubu_seq_logits(after, tokens, seq_len, kb, b) != 0) return -3;
    double mx = 0.0;
    for (int i = 0; i < 256; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    if (out_max_abs) *out_max_abs = mx;
    return 0;
}

double scale_internal_probe_delta(const WuBuModel *before, const WuBuModel *after)
{
    uint8_t probe[32];
    size_t n = 16u;
    if (before->cfg.ctx_len < n) n = before->cfg.ctx_len;
    if (after->cfg.ctx_len < n) n = after->cfg.ctx_len;
    if (n == 0u) n = 1u;
    scale_probe_tokens(probe, n);
    double mx = 0.0;
    if (wubu_scale_logits_delta(before, after, probe, n, &mx) != 0) return 0.0;
    return mx;
}

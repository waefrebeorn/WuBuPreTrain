/*
 * test_wubu_nest_merge.c -- Gate FA: universal WuBu shell nesting merge.
 *
 * Proves on this host (no training):
 *   1. nesting transition R o T preserves c*||x||^2, the conformal factor,
 *      the scale-normalized geodesic distance and the shell scale across
 *      same-width, padded (d_from < d_to) and truncated (d_from > d_to)
 *      transitions;
 *   2. the geodesic CKA anchor loss gradient matches finite differences, and
 *      geodesic CKA is symmetric, rotation-invariant and transition-invariant;
 *   3. anchor capture uses an explicit per-layer row stride (n_rows may be
 *      smaller than max_anchors);
 *   4. a tiny end-to-end merge is function-preserving at insert (logits
 *      unchanged), inserts at least one shell, and grows the parameter count;
 *   5. cross-width merges actually transfer donor weights through the
 *      pad/truncate transition (donor tensors survive, output projections are
 *      the only dormant zeros);
 *   6. incompatible attention head counts fail closed instead of silently
 *      zeroing attention;
 *   7. N-donor fusion fuses every redundant donor block (no silent cap);
 *   8. the nested checkpoint round-trips through wubu_save/wubu_load.
 */
#include "wubu_nest_merge.h"
#include "wubu_plato_absorb.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "[FAIL] %s\n", msg);                               \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static uint8_t *make_anchors(size_t n)
{
    uint8_t *b = (uint8_t *)malloc(n);
    if (!b) return NULL;
    const char *seedtext = "the quick brown fox jumps over the lazy dog 0123456789 ";
    size_t sl = strlen(seedtext);
    for (size_t i = 0u; i < n; i++) b[i] = (uint8_t)seedtext[i % sl];
    return b;
}

/* Direct width-transition isometry check: pad 4->8->16->32 and lossless
 * truncation 32->16->8->4. Also checks the shell scale against the realized
 * transition factor rather than against its own definition. */
static int test_width_transitions(void)
{
    const uint32_t dims[4] = { 4u, 8u, 16u, 32u };
    const double c0 = 0.25, c1 = 1.0;
    double rot[32u * 32u];
    double x[32u], y[32u], tx[32u], ty[32u];
    double eb = 0.0, ec = 0.0, ed = 0.0;
    uint64_t st = 0xdeadbeef12345678ULL;

    for (size_t k = 0u; k + 1u < 4u; k++) {
        uint32_t d_small = dims[k];
        uint32_t d_large = dims[k + 1u];

        /* Pad direction: 4 -> 8 -> 16 -> 32. */
        for (uint32_t j = 0u; j < d_small; j++) {
            x[j] = 0.07 * (1.0 + (double)(j % 5u)) * ((j & 1u) ? -1.0 : 1.0);
            y[j] = 0.06 * (1.0 + (double)((j + 2u) % 4u)) * ((j & 2u) ? -1.0 : 1.0);
        }
        if (wubu_nest_rotation(st + (uint64_t)k, d_large, rot) != 0) return 1;
        if (wubu_nest_transition(x, d_small, c0, d_large, c1, rot, d_large, tx) != 0) return 1;
        if (wubu_nest_transition(y, d_small, c0, d_large, c1, rot, d_large, ty) != 0) return 1;

        double n0 = 0.0, n1 = 0.0;
        for (uint32_t j = 0u; j < d_small; j++) n0 += x[j] * x[j];
        for (uint32_t j = 0u; j < d_large; j++) n1 += tx[j] * tx[j];
        double e_bn2 = fabs(c1 * n1 - c0 * n0);
        if (e_bn2 > eb) eb = e_bn2;
        double cf0 = 2.0 / (1.0 - c0 * n0);
        double cf1 = 2.0 / (1.0 - c1 * n1);
        double e_cf = fabs(cf1 - cf0) / (fabs(cf0) + 1e-30);
        if (e_cf > ec) ec = e_cf;
        double d0 = wubu_absorb_dist(x, y, d_small, c0, 1e-12);
        double d1 = wubu_absorb_dist(tx, ty, d_large, c1, 1e-12);
        double e_d = fabs(d1 * sqrt(c1) - d0 * sqrt(c0));
        if (e_d > ed) ed = e_d;

        /* Truncate direction: d_large -> d_small with a zero tail. */
        for (uint32_t j = 0u; j < d_small; j++) {
            x[j] = 0.05 * (1.0 + (double)((j + 1u) % 4u)) * ((j & 1u) ? -1.0 : 1.0);
            y[j] = 0.04 * (1.0 + (double)((j + 3u) % 3u)) * ((j & 2u) ? -1.0 : 1.0);
        }
        for (uint32_t j = d_small; j < d_large; j++) { x[j] = 0.0; y[j] = 0.0; }
        double m0 = 0.0, m1 = 0.0;
        for (uint32_t j = 0u; j < d_large; j++) m0 += x[j] * x[j];
        if (wubu_nest_rotation(st + 64ULL + (uint64_t)k, d_small, rot) != 0) return 1;
        if (wubu_nest_transition(x, d_large, c0, d_small, c1, rot, d_small, tx) != 0) return 1;
        if (wubu_nest_transition(y, d_large, c0, d_small, c1, rot, d_small, ty) != 0) return 1;
        for (uint32_t j = 0u; j < d_small; j++) m1 += tx[j] * tx[j];
        e_bn2 = fabs(c1 * m1 - c0 * m0);
        if (e_bn2 > eb) eb = e_bn2;
        double d0t = wubu_absorb_dist(x, y, d_large, c0, 1e-12);
        double d1t = wubu_absorb_dist(tx, ty, d_small, c1, 1e-12);
        e_d = fabs(d1t * sqrt(c1) - d0t * sqrt(c0));
        if (e_d > ed) ed = e_d;
    }

    /* Realized scale: transition from c0 to c1 must scale by s(c1)/s(c0). */
    {
        double probe[32];
        memset(probe, 0, sizeof(probe));
        probe[0] = 1.0;
        double to_unit[32], c1_to_unit[32], to_c1[32];
        if (wubu_nest_transition(probe, 4u, c0, 4u, 1.0, NULL, 0u, to_unit) != 0) return 1;
        if (wubu_nest_transition(probe, 4u, c1, 4u, 1.0, NULL, 0u, c1_to_unit) != 0) return 1;
        if (wubu_nest_transition(probe, 4u, c0, 4u, c1, NULL, 0u, to_c1) != 0) return 1;
        double n_unit = 0.0, n_c1_unit = 0.0, n_c1 = 0.0;
        for (uint32_t j = 0u; j < 4u; j++) {
            n_unit += to_unit[j] * to_unit[j];
            n_c1_unit += c1_to_unit[j] * c1_to_unit[j];
            n_c1 += to_c1[j] * to_c1[j];
        }
        double s0 = 1.0 / sqrt(n_unit);
        double s1 = 1.0 / sqrt(n_c1_unit);
        double scale_err = fabs(c0 * s0 * s0 - 1.0);
        if (scale_err > eb) eb = scale_err;
        scale_err = fabs(c1 * s1 * s1 - 1.0);
        if (scale_err > eb) eb = scale_err;
        double ratio_err = fabs(sqrt(n_c1) - s1 / s0);
        if (ratio_err > eb) eb = ratio_err;
    }

    printf("[Gate FA] width_isometry_bn2_err=%.3e conf_err=%.3e dist_err=%.3e\n",
           eb, ec, ed);
    return (eb >= 1e-9 || ec >= 1e-9 || ed >= 1e-9) ? 1 : 0;
}

/* Geodesic CKA properties: symmetric, rotation invariant, and invariant under
 * a matching (curvature, width, sigma) transition. */
static int test_geodesic_cka_properties(void)
{
    enum { N = 6, D0 = 4, D1 = 8 };
    const double c0 = 0.25, c1 = 1.0, sigma0 = 0.40;
    const double sigma1 = sigma0 * sqrt(c0 / c1);
    double x[N * D0], y[N * D0], tx[N * D1], ty[N * D1];
    double rot[D1 * D1];
    uint64_t st = 0x1234fedcba987654ULL;

    for (size_t k = 0u; k < (size_t)(N * D0); k++) {
        double u = (double)((st = st * 6364136223846793005ULL + 1442695040888963407ULL) >> 11)
                   / 9007199254740992.0;
        double v = (double)((st = st * 6364136223846793005ULL + 1442695040888963407ULL) >> 11)
                   / 9007199254740992.0;
        x[k] = 0.30 * (2.0 * u - 1.0);
        y[k] = 0.30 * (2.0 * v - 1.0);
    }
    if (wubu_nest_rotation(77ULL, D1, rot) != 0) return 1;
    for (size_t i = 0u; i < N; i++) {
        if (wubu_nest_transition(x + i * D0, D0, c0, D1, c1, rot, D1,
                                 tx + i * D1) != 0) return 1;
        if (wubu_nest_transition(y + i * D0, D0, c0, D1, c1, rot, D1,
                                 ty + i * D1) != 0) return 1;
    }

    double cka_xy = wubu_nest_geodesic_cka(N, x, D0, c0, y, D0, c0, sigma0, 1e-12);
    double cka_yx = wubu_nest_geodesic_cka(N, y, D0, c0, x, D0, c0, sigma0, 1e-12);
    double cka_xx = wubu_nest_geodesic_cka(N, x, D0, c0, x, D0, c0, sigma0, 1e-12);
    double cka_t = wubu_nest_geodesic_cka(N, tx, D1, c1, ty, D1, c1, sigma1, 1e-12);

    printf("[Gate FA] geodesic_cka xy=%.6f yx=%.6f xx=%.6f transition=%.6f\n",
           cka_xy, cka_yx, cka_xx, cka_t);
    if (!(cka_xy > 0.0) || !(cka_xy < 1.0)) return 1;
    if (fabs(cka_xy - cka_yx) > 1e-9) return 1;
    if (fabs(cka_xx - 1.0) > 1e-9) return 1;
    if (fabs(cka_xy - cka_t) > 1e-9) return 1;
    return 0;
}

/* Row-stride regression: force captured rows < max_anchors and verify layer
 * reps are actually read (wrong stride yields zero rows for layers >= 1). */
static int test_anchor_row_stride(void)
{
    WuBuConfig tcfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel rec, don;
    memset(&rec, 0, sizeof(rec));
    memset(&don, 0, sizeof(don));
    if (wubu_init(&rec, &tcfg, 11ULL) != 0) return 1;
    if (wubu_init(&don, &tcfg, 12ULL) != 0) { wubu_free(&rec); return 1; }

    uint8_t anchors[8] = { 't','h','e',' ','q','u','i','c' };
    WuBuNestCfg ncfg;
    wubu_nest_default_cfg(&ncfg);
    ncfg.max_anchors = 32u;
    ncfg.anchor_chunk = 8u;
    ncfg.n_chunks = 1u;

    double bn2 = 0.0;
    uint32_t n_rows = 0u, n_layers = 0u;
    if (wubu_nest_anchor_stats(&rec, anchors, sizeof(anchors), &ncfg,
                               &bn2, &n_rows, &n_layers) != 0) {
        wubu_free(&rec); wubu_free(&don);
        return 1;
    }
    printf("[Gate FA] anchor_stats rows=%u layers=%u max_bn2=%.6f max_anchors=%zu\n",
           n_rows, n_layers, bn2, ncfg.max_anchors);
    if (n_rows < 2u || n_rows >= ncfg.max_anchors || n_layers != tcfg.n_layers) {
        fprintf(stderr, "[FAIL] anchor capture did not exercise short-row stride\n");
        wubu_free(&rec); wubu_free(&don);
        return 1;
    }
    if (!(bn2 > 0.0) || bn2 > ncfg.max_norm_ratio * ncfg.max_norm_ratio + 1e-6) {
        fprintf(stderr, "[FAIL] anchor max_bn2 out of range: %.6f\n", bn2);
        wubu_free(&rec); wubu_free(&don);
        return 1;
    }

    WuBuNestReport rep;
    WuBuModel *dons[1] = { &don };
    if (wubu_nest_merge(&rec, dons, 1u, anchors, sizeof(anchors), &ncfg, &rep) != 0) {
        fprintf(stderr, "[FAIL] short-row merge returned error\n");
        wubu_free(&rec); wubu_free(&don);
        return 1;
    }
    for (uint32_t j = 0u; j < rep.donor_layers[0]; j++) {
        printf("[Gate FA] stride best_cka[0][%u]=%.6f receiver=%u\n",
               j, rep.best_cka[0][j], rep.best_receiver[0][j]);
        if (!(rep.best_cka[0][j] > 1e-6)) {
            fprintf(stderr, "[FAIL] stride bug: donor layer %u best_cka=%.3e\n",
                    j, rep.best_cka[0][j]);
            wubu_free(&rec); wubu_free(&don);
            return 1;
        }
    }
    wubu_free(&rec);
    wubu_free(&don);
    return 0;
}

/* N-donor fusion: all donor layers identical, all redundant -> every donor
 * block (8 donors * n_layers) must be fused, with no silent cap. */
static int test_ndonnor_fusion_complete(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel rec;
    memset(&rec, 0, sizeof(rec));
    if (wubu_init(&rec, &cfg, 21ULL) != 0) return 1;

    WuBuModel dons[WUBU_NEST_MAX_DONORS];
    memset(dons, 0, sizeof(dons));
    size_t n_donors = WUBU_NEST_MAX_DONORS;
    int fail = 0;
    for (size_t d = 0u; d < n_donors; d++) {
        if (wubu_init(&dons[d], &cfg, 100ULL + d) != 0) { fail = 1; break; }
        /* Make every layer identical to layer 0 so all donor shells match the
         * same receiver shell and become redundant. */
        float *l0 = dons[d].params + dons[d].off_layers;
        for (uint32_t l = 1u; l < cfg.n_layers; l++) {
            float *ll = dons[d].params + dons[d].off_layers +
                        (size_t)l * dons[d].layer_stride;
            memcpy(ll, l0, dons[d].layer_stride * sizeof(float));
        }
    }
    if (fail) {
        for (size_t d = 0u; d < n_donors; d++) wubu_free(&dons[d]);
        wubu_free(&rec);
        return 1;
    }

    size_t alen = 512u;
    uint8_t *anchors = make_anchors(alen);
    if (!anchors) {
        for (size_t d = 0u; d < n_donors; d++) wubu_free(&dons[d]);
        wubu_free(&rec);
        return 1;
    }
    WuBuNestCfg ncfg;
    wubu_nest_default_cfg(&ncfg);
    ncfg.max_anchors = 32u;
    ncfg.anchor_chunk = 32u;
    ncfg.n_chunks = 4u;
    ncfg.match_cka = 0.01; /* everything redundant */

    WuBuNestReport rep;
    WuBuModel *dp[WUBU_NEST_MAX_DONORS];
    for (size_t d = 0u; d < n_donors; d++) dp[d] = &dons[d];
    int rc = wubu_nest_merge(&rec, dp, n_donors, anchors, alen, &ncfg, &rep);
    size_t expect_blocks = n_donors * (size_t)cfg.n_layers;
    printf("[Gate FA] ndonor n=%zu layers=%u fused_shells=%u fused_blocks=%u "
           "expect_blocks=%zu rc=%d\n",
           n_donors, cfg.n_layers, rep.fused_shells, rep.fused_donor_blocks,
           expect_blocks, rc);
    if (rc != 0 || rep.fused_shells == 0u ||
        rep.fused_donor_blocks < expect_blocks) {
        fprintf(stderr, "[FAIL] redundant donor blocks were silently dropped\n");
        fail = 1;
    }
    free(anchors);
    for (size_t d = 0u; d < n_donors; d++) wubu_free(&dons[d]);
    wubu_free(&rec);
    return fail;
}

/* Attention head mismatch must fail closed (no silent zeroed attention). */
static int test_attention_head_mismatch_fails_closed(void)
{
    WuBuConfig rcfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuConfig dcfg = wubu_preset(WUBU_SCALE_BASE);
    rcfg.attn_window = 16u;
    dcfg.attn_window = 16u;
    WuBuModel rec, don;
    memset(&rec, 0, sizeof(rec));
    memset(&don, 0, sizeof(don));
    if (wubu_init(&rec, &rcfg, 31ULL) != 0 || wubu_init(&don, &dcfg, 32ULL) != 0) {
        wubu_free(&rec); wubu_free(&don);
        return 1;
    }
    if (rec.lo_ln_attn == SIZE_MAX || don.lo_ln_attn == SIZE_MAX) {
        fprintf(stderr, "[FAIL] attention not active in head-mismatch fixture\n");
        wubu_free(&rec); wubu_free(&don);
        return 1;
    }
    size_t alen = 512u;
    uint8_t *anchors = make_anchors(alen);
    WuBuNestCfg ncfg;
    wubu_nest_default_cfg(&ncfg);
    ncfg.max_anchors = 16u;
    ncfg.anchor_chunk = 32u;
    ncfg.n_chunks = 2u;

    WuBuNestReport rep;
    WuBuModel *dons[1] = { &don };
    int rc = wubu_nest_merge(&rec, dons, 1u, anchors, alen, &ncfg, &rep);
    printf("[Gate FA] attention_head_mismatch rc=%d (receiver_heads=%u donor_heads=%u)\n",
           rc, rcfg.n_heads, dcfg.n_heads);
    int fail = 0;
    if (rc == 0 || rec.cfg.n_layers != rcfg.n_layers) {
        fprintf(stderr, "[FAIL] mismatched attention heads were silently skipped\n");
        fail = 1;
    }
    free(anchors);
    wubu_free(&rec);
    wubu_free(&don);
    return fail;
}

/* Verify an inserted novel shell actually carries the transferred donor
 * weights (through R o T), not zeros. */
static int verify_novel_transfer(const WuBuModel *recv, const WuBuModel *donor,
                                 const WuBuNestReport *rep, uint32_t old_layers,
                                 const WuBuNestCfg *ncfg, const char *label)
{
    const uint32_t d_from = donor->cfg.d_model, d_to = recv->cfg.d_model;
    const uint32_t f_from = donor->cfg.d_ff, f_to = recv->cfg.d_ff;
    int best_j = -1;
    double best_cka = 2.0;
    for (uint32_t j = 0u; j < rep->donor_layers[0]; j++) {
        if (!rep->is_novel[0][j]) continue;
        if (rep->best_cka[0][j] < best_cka) {
            best_cka = rep->best_cka[0][j];
            best_j = (int)j;
        }
    }
    if (best_j < 0 || rep->novel_shells == 0u) {
        fprintf(stderr, "[FAIL] %s: no novel shell to verify transfer\n", label);
        return 1;
    }
    uint32_t dslot = old_layers; /* novel shells are inserted first */
    const float *dst = recv->params + recv->off_layers +
                       (size_t)dslot * recv->layer_stride;
    const float *src = donor->params + donor->off_layers +
                       (size_t)best_j * donor->layer_stride;
    double *rot = (double *)malloc((size_t)d_to * d_to * sizeof(double));
    if (!rot) return 1;
    if (wubu_nest_rotation(ncfg->seed + 7919ULL, d_to, rot) != 0) {
        free(rot);
        return 1;
    }
    double c_src = wubu_layer_curvature(donor, (uint32_t)best_j);
    /* Novel shells carry the donor curvature, so the transition runs with
     * c_dst == c_src (scale 1); the stored curvature is clamped by the layer
     * floor afterwards. */
    double c_dst = c_src;
    double scale = sqrt(c_src / c_dst);
    double inv = 1.0 / scale;
    uint32_t m = (d_from < d_to) ? d_from : d_to;
    uint32_t fm = (f_from < f_to) ? f_from : f_to;
    double max_diff = 0.0, max_abs = 0.0;
    if (recv->lo_w_gate != SIZE_MAX && donor->lo_w_gate != SIZE_MAX) {
        for (uint32_t r = 0u; r < f_to; r++) {
            for (uint32_t c = 0u; c < d_to; c++) {
                double acc = 0.0;
                if (r < fm) {
                    for (uint32_t b = 0u; b < m; b++)
                        acc += (double)src[donor->lo_w_gate + (size_t)r * d_from + b] *
                               rot[(size_t)c * d_to + b];
                }
                double expected = inv * acc;
                double got = (double)dst[recv->lo_w_gate + (size_t)r * d_to + c];
                double diff = fabs(got - expected);
                if (diff > max_diff) max_diff = diff;
                if (fabs(got) > max_abs) max_abs = fabs(got);
            }
        }
    }
    /* Dormant output projections must stay zero; other tensors survive. */
    int dormant_zero = 1;
    if (recv->lo_w_down != SIZE_MAX) {
        for (size_t k = 0u; k < (size_t)d_to * f_to; k++) {
            if (dst[recv->lo_w_down + k] != 0.0f) { dormant_zero = 0; break; }
        }
    }
    double ln1_abs = 0.0;
    if (recv->lo_ln1 != SIZE_MAX) {
        for (uint32_t k = 0u; k < d_to; k++)
            ln1_abs += fabs((double)dst[recv->lo_ln1 + k]);
    }
    printf("[Gate FA] %s transfer donor_layer=%d dims=%u->%u gate_max_abs=%.4f "
           "transfer_diff=%.3e ln1_abs=%.4f dormant=%d\n",
           label, best_j, d_from, d_to, max_abs, max_diff, ln1_abs, dormant_zero);
    int fail = 0;
    if (!(max_abs > 0.0) || max_diff > 1e-4 || !(ln1_abs > 0.0) || !dormant_zero) {
        fprintf(stderr, "[FAIL] %s: donor weights did not survive the transition\n", label);
        fail = 1;
    }
    free(rot);
    return fail;
}

int main(void)
{
    int failures = 0;
    double eb = 0.0, ec = 0.0, ed = 0.0, es = 0.0;
    if (wubu_nest_isometry_check(&eb, &ec, &ed, &es) != 0) {
        fprintf(stderr, "[FAIL] isometry check error\n");
        return 1;
    }
    printf("[Gate FA] isometry_bn2_err=%.3e isometry_conf_err=%.3e "
           "isometry_dist_err=%.3e isometry_scale_err=%.3e\n", eb, ec, ed, es);
    CHECK(eb < 1e-9 && ec < 1e-9 && ed < 1e-9 && es < 1e-9,
          "isometry invariants exceeded tolerance");

    double ge = 0.0;
    if (wubu_nest_gradient_check(&ge) != 0) {
        fprintf(stderr, "[FAIL] gradient check error\n");
        return 1;
    }
    printf("[Gate FA] gradient_max_abs_err=%.3e\n", ge);
    CHECK(ge < 1e-5, "gradient check exceeded tolerance");

    CHECK(test_width_transitions() == 0, "width transition isometry failed");
    CHECK(test_geodesic_cka_properties() == 0, "geodesic CKA properties failed");
    CHECK(test_anchor_row_stride() == 0, "anchor row stride regression failed");
    CHECK(test_ndonnor_fusion_complete() == 0, "N-donor fusion completeness failed");
    CHECK(test_attention_head_mismatch_fails_closed() == 0,
          "attention head-mismatch fail-closed failed");

    /* Tiny end-to-end merge: tiny receiver, tiny donor. */
    WuBuConfig tcfg = wubu_preset(WUBU_SCALE_TINY);
    /* Exact insert identity needs a fixed loop schedule: with n_loops=2 the
     * all-on preset re-partitions the loop schedule when depth crosses 3
     * (L<=2 loops all layers; L>=3 uses prelude/core/coda), so the inserted
     * shell changes how often existing layers run.  Test the identity at K=1.
     * The all-on layer transport / nest rotation change the representation
     * across the new shell boundary by design, so keep them off in this
     * identity fixture as well. */
    tcfg.n_loops = 1u;
    tcfg.layer_transport = 0u;
    tcfg.nest_transition = 0u;
    tcfg.nest_descriptor = 0u;
    tcfg.tangent_flow = 0u;
    WuBuModel rec, don;
    memset(&rec, 0, sizeof(rec));
    memset(&don, 0, sizeof(don));
    if (wubu_init(&rec, &tcfg, 1ULL) != 0 || wubu_init(&don, &tcfg, 7ULL) != 0) {
        fprintf(stderr, "[FAIL] tiny init failed\n");
        return 1;
    }

    size_t alen = 512u;
    uint8_t *anchors = make_anchors(alen);
    if (!anchors) return 1;

    WuBuNestCfg ncfg;
    wubu_nest_default_cfg(&ncfg);
    ncfg.max_anchors = 32u;
    ncfg.anchor_chunk = 32u;
    ncfg.n_chunks = 4u;

    WuBuNestReport rep;
    WuBuModel *donors[1] = { &don };
    if (wubu_nest_merge(&rec, donors, 1u, anchors, alen, &ncfg, &rep) != 0) {
        fprintf(stderr, "[FAIL] tiny merge returned error\n");
        wubu_free(&rec); wubu_free(&don); free(anchors);
        return 1;
    }
    printf("[Gate FA] function_preserved=%d logits_delta=%.3e new_shells=%u "
           "novel=%u fused=%u skipped=%u layers=%u params=%llu->%llu\n",
           rep.function_preserved ? 1 : 0, rep.logits_max_abs_delta,
           rep.new_shells, rep.novel_shells, rep.fused_shells,
           rep.skipped_shells, rec.cfg.n_layers,
           (unsigned long long)rep.params_before,
           (unsigned long long)rep.params_after);
    if (!rep.function_preserved || rep.logits_max_abs_delta > 1e-4) {
        fprintf(stderr, "[FAIL] insert is not function-preserving\n");
        failures++;
    }
    if (rep.new_shells == 0u || rep.params_after <= rep.params_before) {
        fprintf(stderr, "[FAIL] merge inserted no shells\n");
        failures++;
    }
    if (!rep.isometry_ok || !rep.gradient_ok) {
        fprintf(stderr, "[FAIL] report invariant flags failed\n");
        failures++;
    }

    /* Checkpoint round-trip of the nested model. */
    char tmp_path[256];
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/test_wubu_nest_merge_%ld.wubu",
             (long)getpid());
    if (wubu_save(&rec, tmp_path, false) != 0) {
        fprintf(stderr, "[FAIL] save failed\n");
        failures++;
    } else {
        WuBuModel reload;
        memset(&reload, 0, sizeof(reload));
        if (wubu_load(&reload, tmp_path) != 0) {
            fprintf(stderr, "[FAIL] reload failed\n");
            failures++;
        } else if (reload.n_params != rec.n_params ||
                   reload.cfg.n_layers != rec.cfg.n_layers ||
                   memcmp(reload.params, rec.params,
                          rec.n_params * sizeof(float)) != 0) {
            fprintf(stderr, "[FAIL] reloaded params differ\n");
            failures++;
        } else {
            printf("[Gate FA] checkpoint_roundtrip=ok params=%zu layers=%u\n",
                   reload.n_params, reload.cfg.n_layers);
        }
        wubu_free(&reload);
        remove(tmp_path);
    }
    wubu_free(&rec);
    wubu_free(&don);

    /* Both directions: tiny donor into larger receiver (pad) and larger donor
     * into tiny receiver (truncation). Force novel shells so donor transfer is
     * observable, and verify the transformed donor weights survive. */
    WuBuModel r2, d2;
    memset(&r2, 0, sizeof(r2));
    memset(&d2, 0, sizeof(d2));
    WuBuConfig bcfg = wubu_preset(WUBU_SCALE_BASE);
    /* All-on defaults enable attention on every layer, and the merge fails
     * closed when attention head counts differ across widths; make the
     * cross-width fixtures share a head count and a fixed loop schedule.  The
     * all-on layer transport / nest rotation run across the new shell
     * boundary and deliberately change the representation, so disable them in
     * this fixture to assert the exact identity of the dormant insert. */
    bcfg.n_loops = 1u;
    bcfg.n_heads = tcfg.n_heads;
    bcfg.layer_transport = 0u;
    bcfg.nest_transition = 0u;
    bcfg.nest_descriptor = 0u;
    bcfg.tangent_flow = 0u;
    WuBuNestCfg wcfg = ncfg;
    wcfg.match_cka = 0.999999; /* force every donor shell to be novel */
    if (wubu_init(&r2, &bcfg, 3ULL) != 0) {
        fprintf(stderr, "[FAIL] base init failed\n");
        failures++;
    } else {
        WuBuModel dsmall;
        memset(&dsmall, 0, sizeof(dsmall));
        if (wubu_init(&dsmall, &tcfg, 5ULL) != 0) {
            fprintf(stderr, "[FAIL] tiny donor init failed\n");
            failures++;
        } else {
            WuBuModel *ds[1] = { &dsmall };
            WuBuNestReport rr;
            uint32_t old_layers = r2.cfg.n_layers;
            if (wubu_nest_merge(&r2, ds, 1u, anchors, alen, &wcfg, &rr) != 0 ||
                !rr.function_preserved || rr.new_shells == 0u ||
                rr.novel_shells == 0u || !rr.isometry_ok || !rr.gradient_ok) {
                fprintf(stderr, "[FAIL] small-into-large merge failed\n");
                failures++;
            } else {
                printf("[Gate FA] small_into_large=ok layers=%u new=%u novel=%u "
                       "d_model=%u->%u\n",
                       r2.cfg.n_layers, rr.new_shells, rr.novel_shells,
                       dsmall.cfg.d_model, r2.cfg.d_model);
                if (dsmall.cfg.d_model == r2.cfg.d_model) {
                    fprintf(stderr, "[FAIL] cross-width test used equal widths\n");
                    failures++;
                }
                failures += verify_novel_transfer(&r2, &dsmall, &rr, old_layers,
                                                  &wcfg, "small_into_large");
            }
            wubu_free(&dsmall);
        }
    }

    memset(&d2, 0, sizeof(d2));
    {
        WuBuConfig xw = tcfg; /* cross-width receiver: same transport-free fixture */
        xw.layer_transport = 0u;
        xw.nest_transition = 0u;
        xw.nest_descriptor = 0u;
        xw.tangent_flow = 0u;
        if (wubu_init(&d2, &xw, 9ULL) != 0) {
            fprintf(stderr, "[FAIL] tiny receiver init failed\n");
            failures++;
        } else if (r2.cfg.n_layers > 0u) {
        WuBuModel *ds[1] = { &r2 };
        WuBuNestReport rr;
        uint32_t old_layers = d2.cfg.n_layers;
        if (wubu_nest_merge(&d2, ds, 1u, anchors, alen, &wcfg, &rr) != 0 ||
            !rr.function_preserved || rr.new_shells == 0u ||
            rr.novel_shells == 0u || !rr.isometry_ok || !rr.gradient_ok) {
            fprintf(stderr, "[FAIL] large-into-small merge failed\n");
            failures++;
        } else {
            printf("[Gate FA] large_into_small=ok layers=%u new=%u novel=%u "
                   "d_model=%u->%u\n",
                   d2.cfg.n_layers, rr.new_shells, rr.novel_shells,
                   r2.cfg.d_model, d2.cfg.d_model);
            if (r2.cfg.d_model == d2.cfg.d_model) {
                fprintf(stderr, "[FAIL] cross-width test used equal widths\n");
                failures++;
            }
            failures += verify_novel_transfer(&d2, &r2, &rr, old_layers,
                                              &wcfg, "large_into_small");
        }
    }
    }
    wubu_free(&r2);
    wubu_free(&d2);

    /* Opt-in donor wake: a woken merge is not function-preserving and leaves
     * the inserted shell's output projections non-zero. */
    {
        WuBuModel wr, wd;
        memset(&wr, 0, sizeof(wr));
        memset(&wd, 0, sizeof(wd));
        if (wubu_init(&wr, &tcfg, 11ULL) != 0 || wubu_init(&wd, &tcfg, 13ULL) != 0) {
            fprintf(stderr, "[FAIL] wake init failed\n");
            failures++;
        } else {
            WuBuNestCfg kcfg = ncfg;
            kcfg.wake_scale = 0.25;
            WuBuModel *ds[1] = { &wd };
            WuBuNestReport kr;
            if (wubu_nest_merge(&wr, ds, 1u, anchors, alen, &kcfg, &kr) != 0 ||
                kr.new_shells == 0u) {
                fprintf(stderr, "[FAIL] wake merge failed\n");
                failures++;
            } else {
                uint32_t nl = wr.cfg.n_layers;
                const float *lp = wr.params + wr.off_layers +
                                  (size_t)(nl - 1u) * wr.layer_stride;
                double out_abs = 0.0;
                if (wr.lo_w_down != SIZE_MAX) {
                    for (size_t k = 0u; k < (size_t)wr.cfg.d_model * wr.cfg.d_ff; k++)
                        out_abs += fabs((double)lp[wr.lo_w_down + k]);
                }
                printf("[Gate FA] wake_scale=%.2f logits_delta=%.3e preserved=%d "
                       "shell_out_abs=%.3e\n", kcfg.wake_scale,
                       kr.logits_max_abs_delta, (int)kr.function_preserved, out_abs);
                if (kr.function_preserved || !(kr.logits_max_abs_delta > 1e-5) ||
                    !(out_abs > 0.0)) {
                    fprintf(stderr, "[FAIL] wake did not activate the donor shell\n");
                    failures++;
                }
            }
            wubu_free(&wr);
            wubu_free(&wd);
        }
    }
    free(anchors);

    if (failures == 0) {
        printf("[Gate FA] PASS\n");
        return 0;
    }
    printf("[Gate FA] FAIL (%d)\n", failures);
    return 1;
}

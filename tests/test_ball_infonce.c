/* test_ball_infonce.c -- Poincare-ball InfoNCE/SupCon invariants.
 *
 * Ported from the WuBuMath suite (test_wubu_manifold_clip.c G1/G4/G5 and
 * test_wubu_hsupcon.c G1-G3) onto the live wubu_space API:
 *   G1 geodesic identity: d(x,x)=0, symmetry, d(x,y)>0
 *   G2 clustered pairs have lower InfoNCE loss than scrambled pairs
 *   G3 recall@1 on the synthetic paired set beats 1/B chance
 *   G4 analytic gradient matches central finite differences
 *   G5 document ids isolate pairs (cross-document anchors are skipped)
 *   G6 ball points stay strictly inside the Poincare ball
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "wubu_model.h"
#include "wubu_space.h"

static int passed = 0, failed = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL: %s (line %d)\n", #c, __LINE__); failed++; goto done; } } while (0)

static double cluster_ball_point(double c, const double *dir, double radius,
                                 double jitter, size_t d, double *out)
{
    double *v = (double *)malloc(d * sizeof(double));
    for (size_t j = 0; j < d; j++) v[j] = dir[j] * radius + jitter;
    wubu_exp_map_zero(c, v, out, d);
    double n2 = 0.0;
    for (size_t j = 0; j < d; j++) n2 += out[j] * out[j];
    free(v);
    return n2;
}


static void test_default_and_live_wiring(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    printf("g7_default_on...");
    CHECK(cfg.ball_infonce_weight > 0.0f);
    CHECK(cfg.ball_infonce_temp > 0.0f);
    CHECK(cfg.ball_infonce_stride > 0u);
    {
        WuBuConfig forced = cfg;
        forced.ball_infonce_weight = 0.0f;
        CHECK(wubu_config_enable_all_designs(&forced));
        CHECK(forced.ball_infonce_weight > 0.0f);
    }
    printf("PASS\n"); passed++;

    printf("g8_live_wiring_and_dx_byte...");
    {
        size_t T = (size_t)cfg.ctx_len < 48u ? (size_t)cfg.ctx_len : 48u;
        CHECK(T >= 3u);
        uint8_t tok[64];
        for (size_t i = 0; i < T; i++) tok[i] = (uint8_t)(65u + (i * 7u) % 20u);
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 42u) == 0);
        double *g_off = (double *)calloc(m.n_params, sizeof(double));
        double *g_on  = (double *)calloc(m.n_params, sizeof(double));
        CHECK(g_off && g_on);
        m.cfg.ball_infonce_weight = 0.0f;
        double l_off = wubu_seq_forward_backward(&m, tok, T, g_off, NULL);
        m.cfg.ball_infonce_weight = cfg.ball_infonce_weight;
        double l_on = wubu_seq_forward_backward(&m, tok, T, g_on, NULL);
        CHECK(isfinite(l_off) && isfinite(l_on));
        CHECK(l_on > l_off);
        double max_diff = 0.0;
        for (size_t i = 0; i < m.n_params; i++) {
            CHECK(isfinite(g_on[i]));
            double d = fabs(g_on[i] - g_off[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff > 0.0);
        free(g_off); free(g_on);
        wubu_free(&m);
    }
    printf("PASS\n"); passed++;

    printf("g9_euclidean_gate...");
    {
        size_t T = (size_t)cfg.ctx_len < 48u ? (size_t)cfg.ctx_len : 48u;
        uint8_t tok[64];
        for (size_t i = 0; i < T; i++) tok[i] = (uint8_t)(65u + (i * 5u) % 17u);
        WuBuConfig euc = cfg;
        euc.euclidean_mode = 1u;
        WuBuModel m;
        CHECK(wubu_init(&m, &euc, 42u) == 0);
        double *g0 = (double *)calloc(m.n_params, sizeof(double));
        double *g1 = (double *)calloc(m.n_params, sizeof(double));
        CHECK(g0 && g1);
        m.cfg.ball_infonce_weight = 0.0f;
        double l0 = wubu_seq_forward_backward(&m, tok, T, g0, NULL);
        m.cfg.ball_infonce_weight = cfg.ball_infonce_weight;
        double l1 = wubu_seq_forward_backward(&m, tok, T, g1, NULL);
        CHECK(isfinite(l0) && isfinite(l1));
        CHECK(fabs(l1 - l0) < 1e-9);
        free(g0); free(g1);
        wubu_free(&m);
    }
    printf("PASS\n"); passed++;
    done: ;
}

static void test_doc_id_translation(void)
{
    printf("g10_document_id_translation...");
    {
        const size_t T = 64u;
        const uint32_t stride = 8u;
        const size_t K = 7u;
        uint32_t ids[16];
        uint8_t mask[64];
        memset(mask, 0, sizeof(mask));
        size_t n = wubu_ball_infonce_anchor_doc_ids(NULL, T, stride, ids, K);
        CHECK(n == K);
        for (size_t k = 0; k < K; k++) CHECK(ids[k] == 0u);
        memset(mask, 0, sizeof(mask));
        mask[25] = 1u;
        (void)wubu_ball_infonce_anchor_doc_ids(mask, T, stride, ids, K);
        for (size_t k = 0; k < 4u; k++) CHECK(ids[k] == 0u);
        for (size_t k = 4u; k < K; k++) CHECK(ids[k] == 1u);
        memset(mask, 0, sizeof(mask));
        mask[16] = 1u;
        (void)wubu_ball_infonce_anchor_doc_ids(mask, T, stride, ids, K);
        CHECK(ids[1] == 0u);
        CHECK(ids[2] == 1u);
        memset(mask, 0, sizeof(mask));
        mask[0] = 1u;
        (void)wubu_ball_infonce_anchor_doc_ids(mask, T, stride, ids, K);
        for (size_t k = 0; k < K; k++) CHECK(ids[k] == 1u);
    }
    printf("PASS\n"); passed++;
    done: ;
}

static void test_cuda_cpu_normalization_parity(void)
{
    printf("g11_cuda_cpu_normalization_parity...");
    {
        const double c = 0.5, tau = 0.1;
        const size_t n = 6, d = 4;
        double ball[6 * 4];
        for (size_t i = 0; i < n; i++) {
            double dir[4] = {0.3 + 0.1 * (double)i, -0.2 + 0.05 * (double)i,
                             0.1 * (double)(i % 3), 0.05 * (double)(i % 2)};
            cluster_ball_point(c, dir, 0.35, 0.01 * (double)i, d, ball + i * d);
        }
        double l_cpu = wubu_ball_infonce_loss_grad(c, ball, n, (uint32_t)d, NULL,
                                                   tau, NULL);
        double acc = 0.0;
        for (size_t i = 0; i + 1u < n; i++) {
            double mx = -1e300;
            double logits[6];
            for (size_t j = 0; j < n; j++) {
                logits[j] = (j == i) ? -1e300
                    : -wubu_poincare_dist(c, ball + i * d, ball + j * d, d) / tau;
                if (j != i && logits[j] > mx) mx = logits[j];
            }
            double z = 0.0;
            for (size_t j = 0; j < n; j++)
                if (j != i) z += exp(logits[j] - mx);
            acc += (mx + log(z)) - logits[i + 1u];
        }
        double l_cuda_semantics = acc / (double)(n - 1u);
        CHECK(fabs(l_cpu - l_cuda_semantics) < 1e-9);
    }
    printf("PASS\n"); passed++;
    done: ;
}

static void test_cuda_smem_guard(void)
{
    printf("g12_cuda_smem_guard...");
    CHECK(wubu_ball_infonce_cuda_smem_bytes(1024u, 1u, 1024u) >
              WUBU_BALL_INFONCE_CUDA_CTX_LIMIT);
    CHECK(!wubu_ball_infonce_cuda_smem_fits(1024u, 1u, 1024u));
    CHECK(wubu_ball_infonce_cuda_smem_fits(64u, 8u, 64u));
    printf("PASS\n"); passed++;
    done: ;
}

int main(void)
{
    const double c = 0.5, tau = 0.1;
    const size_t d = 8, n = 16;
    const size_t n_clusters = 8;

    /* G1: geodesic identity on the Poincare ball. */
    printf("g1_geodesic_identity...");
    {
        double a[4] = {0.3, -0.2, 0.1, 0.4};
        double b[4] = {-0.5, 0.25, 0.05, -0.15};
        CHECK(fabs(wubu_poincare_dist(c, a, a, 4)) < 1e-9);
        double dab = wubu_poincare_dist(c, a, b, 4);
        double dba = wubu_poincare_dist(c, b, a, 4);
        CHECK(fabs(dab - dba) < 1e-6);
        CHECK(dab > 0.0);
    }
    printf("PASS\n"); passed++;

    /* Build 8 ball clusters, 2 anchors per cluster (anchor 2k, 2k+1). */
    double *good = (double *)calloc(n * d, sizeof(double));
    double *bad = (double *)calloc(n * d, sizeof(double));
    uint32_t *doc = (uint32_t *)malloc(n * sizeof(uint32_t));
    for (size_t k = 0; k < n; k++) doc[k] = (k < n / 2u) ? 0u : 1u;
    double max_norm2 = 0.0;
    for (size_t k = 0; k < n_clusters; k++) {
        double dir[8];
        for (size_t j = 0; j < d; j++)
            dir[j] = sin((double)(k + 1u) * 1.7 + (double)j * 0.9);
        double p0[8], p1[8];
        max_norm2 = fmax(max_norm2, cluster_ball_point(c, dir, 0.55, 0.0, d, p0));
        max_norm2 = fmax(max_norm2, cluster_ball_point(c, dir, 0.55, 0.02, d, p1));
        memcpy(good + (2 * k) * d, p0, d * sizeof(double));
        memcpy(good + (2 * k + 1) * d, p1, d * sizeof(double));
        /* scrambled: pair anchor 2k with an unrelated cluster centre */
        double dir2[8];
        for (size_t j = 0; j < d; j++)
            dir2[j] = sin((double)(k + 1u) * 2.3 + (double)j * 0.9 + 1.0);
        double q[8];
        cluster_ball_point(c, dir2, 0.55, 0.0, d, q);
        memcpy(bad + (2 * k) * d, p0, d * sizeof(double));
        memcpy(bad + (2 * k + 1) * d, q, d * sizeof(double));
    }

    /* G6: lifted points strictly inside the ball. */
    printf("g6_inside_ball...");
    CHECK(max_norm2 < 1.0);
    printf("PASS [max_norm2=%.4f]\n", max_norm2); passed++;

    /* G2: clustered InfoNCE loss < scrambled InfoNCE loss. */
    printf("g2_good_loss_below_scrambled...");
    {
        double l_good = wubu_ball_infonce_loss_grad(c, good, n, (uint32_t)d, doc, tau, NULL);
        double l_bad  = wubu_ball_infonce_loss_grad(c, bad,  n, (uint32_t)d, doc, tau, NULL);
        CHECK(l_good >= 0.0 && l_bad >= 0.0);
        CHECK(l_good < l_bad);
        printf("PASS [good=%.4f scrambled=%.4f]\n", l_good, l_bad);
    }
    passed++;

    /* G3: recall@1 beats 1/B chance (paired anchors vs scrambled anchors). */
    printf("g3_recall_beats_chance...");
    {
        double rec = wubu_ball_infonce_recall_at1(c, good, n, (uint32_t)d, doc);
        double rec_bad = wubu_ball_infonce_recall_at1(c, bad, n, (uint32_t)d, doc);
        double chance = 1.0 / (double)(n / 2u - 1u);
        CHECK(rec > chance);
        CHECK(rec > rec_bad);
        printf("PASS [recall@1=%.4f scrambled=%.4f chance=%.4f]\n",
               rec, rec_bad, chance);
    }
    passed++;

    /* G4: analytic gradient vs central finite differences. */
    printf("g4_gradient_finite_difference...");
    {
        const size_t gn = 4, gd = 3;
        double gx[4 * 3];
        double dir_v[3] = {0.7, -0.2, 0.5};
        for (size_t k = 0; k < gn; k++)
            cluster_ball_point(c, dir_v, 0.4, 0.01 * (double)k, gd, gx + k * gd);
        double *grad = (double *)calloc(gn * gd, sizeof(double));
        double base = wubu_ball_infonce_loss_grad(c, gx, gn, (uint32_t)gd, NULL, tau, grad);
        double max_err = 0.0;
        const double eps = 1e-6;
        for (size_t i = 0; i < gn * gd; i++) {
            double orig = gx[i];
            gx[i] = orig + eps;
            double lp = wubu_ball_infonce_loss_grad(c, gx, gn, (uint32_t)gd, NULL, tau, NULL);
            gx[i] = orig - eps;
            double lm = wubu_ball_infonce_loss_grad(c, gx, gn, (uint32_t)gd, NULL, tau, NULL);
            gx[i] = orig;
            double fd = (lp - lm) / (2.0 * eps);
            double err = fabs(fd - grad[i]);
            if (err > max_err) max_err = err;
        }
        CHECK(base >= 0.0);
        printf("[max_abs=%.2e] ", max_err);
        CHECK(max_err < 1e-4);
        printf("PASS\n");
        free(grad);
    }
    passed++;

    /* G5: document ids isolate pairs: the cross-document loss is the mean of
     * the two independent per-document losses, and the gradient on one
     * document is scaled but otherwise identical. */
    printf("g5_document_isolation...");
    {
        double *both_grad = (double *)calloc(n * d, sizeof(double));
        double *a_grad = (double *)calloc(8 * d, sizeof(double));
        double l_ab = wubu_ball_infonce_loss_grad(c, good, n, (uint32_t)d, doc, tau, both_grad);
        /* doc 0 = indices 0..7, doc 1 = indices 8..15 for n=16 */
        double l_a = wubu_ball_infonce_loss_grad(c, good, 8, (uint32_t)d, NULL, tau, a_grad);
        double l_b = wubu_ball_infonce_loss_grad(c, good + 8 * d, 8, (uint32_t)d, NULL, tau, NULL);
        CHECK(l_ab >= 0.0 && l_a >= 0.0 && l_b >= 0.0);
        CHECK(fabs(l_ab - 0.5 * (l_a + l_b)) < 1e-9);
        double max_diff = 0.0;
        for (size_t j = 0; j < 8 * d; j++) {
            double diff = fabs(both_grad[j] - 0.5 * a_grad[j]);
            if (diff > max_diff) max_diff = diff;
        }
        CHECK(max_diff < 1e-9);
        free(both_grad); free(a_grad);
    }
    printf("PASS\n"); passed++;

    free(good); free(bad); free(doc);

    test_default_and_live_wiring();
    test_doc_id_translation();
    test_cuda_cpu_normalization_parity();
    test_cuda_smem_guard();
done:
    printf("=== Results: %d passed, %d failed ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}

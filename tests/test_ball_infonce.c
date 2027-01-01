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
done:
    printf("=== Results: %d passed, %d failed ===\n", passed, failed);
    return failed > 0 ? 1 : 0;
}

/*
 * test_ball_linsep.c -- synthetic nested-shell linear-separability measurement
 * for the Poincare-ball linear-separability recognizer.
 *
 * Four concentric shells in B_1^32 (r^2 = 0.12, 0.30, 0.50, 0.68; all
 * <= 0.80) are not linearly separable in raw Euclidean coordinates. The
 * fixed curvature-aware second-derivative map + DCT projection + packed
 * linear hyperplanes is measured per class.
 */
#include "wubu_ball_linsep.h"
#include "wubu_space.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(condition, fmt, ...) do { \
    if (condition) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

#define DIM 32u
#define N_CLASSES 4u
#define PER_CLASS 120u
#define TRAIN_PER_CLASS 80u

static uint64_t g_rng = 0x243F6A8885A308D3ULL;

static uint64_t next_u64(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return g_rng;
}

static double next_uniform_signed(void)
{
    double u = (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return 2.0 * u - 1.0;
}

static void normalize_vector(double *x, size_t d)
{
    double nsq = 0.0;
    for (size_t i = 0u; i < d; ++i) nsq += x[i] * x[i];
    if (nsq > 1e-18) {
        double inv = 1.0 / sqrt(nsq);
        for (size_t i = 0u; i < d; ++i) x[i] *= inv;
    }
}

static int raw_nearest_centroid_predict(const double *train_x, const int *train_y,
                                        size_t n_train, const double *x)
{
    double centroid[N_CLASSES][DIM];
    memset(centroid, 0, sizeof(centroid));
    size_t count[N_CLASSES] = { 0u };
    for (size_t s = 0u; s < n_train; ++s) {
        size_t c = (size_t)train_y[s];
        for (size_t i = 0u; i < DIM; ++i) {
            centroid[c][i] += train_x[s * DIM + i];
        }
        count[c]++;
    }
    for (size_t c = 0u; c < N_CLASSES; ++c) {
        if (count[c] > 0u) {
            for (size_t i = 0u; i < DIM; ++i) centroid[c][i] /= (double)count[c];
        }
    }
    int best = 0;
    double best_dist = INFINITY;
    for (size_t c = 0u; c < N_CLASSES; ++c) {
        double dist = 0.0;
        for (size_t i = 0u; i < DIM; ++i) {
            double diff = x[i] - centroid[c][i];
            dist += diff * diff;
        }
        if (dist < best_dist) {
            best_dist = dist;
            best = (int)c;
        }
    }
    return best;
}

static void test_recognizer(void)
{
    printf("[Test 1] Poincare-ball linear-separability on synthetic nested shells\n");
    size_t n_train = N_CLASSES * TRAIN_PER_CLASS;
    size_t n_test = N_CLASSES * (PER_CLASS - TRAIN_PER_CLASS);
    double *train_x = (double *)calloc(n_train * DIM, sizeof(double));
    double *test_x = (double *)calloc(n_test * DIM, sizeof(double));
    int *train_y = (int *)calloc(n_train, sizeof(int));
    int *test_y = (int *)calloc(n_test, sizeof(int));
    if (!train_x || !test_x || !train_y || !test_y) {
        CHECK(0, "allocation");
        free(train_x); free(test_x); free(train_y); free(test_y);
        return;
    }

    g_rng = 0x243F6A8885A308D3ULL;
    static const double shell_r2[N_CLASSES] = { 0.12, 0.30, 0.50, 0.68 };
    size_t tr = 0u, te = 0u;
    double max_shell_bn2 = 0.0;
    for (size_t cls = 0u; cls < N_CLASSES; ++cls) {
        double radius = sqrt(shell_r2[cls]);
        for (size_t s = 0u; s < PER_CLASS; ++s) {
            double x[DIM];
            do {
                for (size_t i = 0u; i < DIM; ++i) x[i] = next_uniform_signed();
                normalize_vector(x, DIM);
            } while (wubu_vec_norm_sq(x, DIM) < 1e-12);
            for (size_t i = 0u; i < DIM; ++i) x[i] *= radius;
            double bn2 = wubu_vec_norm_sq(x, DIM);
            if (bn2 > max_shell_bn2) max_shell_bn2 = bn2;
            if (s < TRAIN_PER_CLASS) {
                memcpy(train_x + tr * DIM, x, sizeof(x));
                train_y[tr++] = (int)cls;
            } else {
                memcpy(test_x + te * DIM, x, sizeof(x));
                test_y[te++] = (int)cls;
            }
        }
    }
    CHECK(max_shell_bn2 < 0.80, "all synthetic shell points inside max_bn2<0.80 (%.6f)",
          max_shell_bn2);

    int raw_correct[N_CLASSES] = { 0 };
    int raw_total[N_CLASSES] = { 0 };
    for (size_t s = 0u; s < n_test; ++s) {
        int pred = raw_nearest_centroid_predict(train_x, train_y, n_train,
                                                test_x + s * DIM);
        int truth = test_y[s];
        raw_total[truth]++;
        if (pred == truth) raw_correct[truth]++;
    }
    int raw_total_correct = 0;
    for (size_t c = 0u; c < N_CLASSES; ++c) raw_total_correct += raw_correct[c];
    double raw_overall = (double)raw_total_correct / (double)n_test;

    WuBuBallLinsep bl;
    CHECK(wubu_ball_linsep_init(&bl, DIM, 1.0, 64u, N_CLASSES, NULL) == 0,
          "ball linsep init (dim=%u, K=%u, C=%u)", DIM, 64u, N_CLASSES);
    CHECK(bl.n_lin == 32u && bl.n_quad == 32u,
          "low-rank DCT blocks n_lin=%zu n_quad=%zu", bl.n_lin, bl.n_quad);
    CHECK(wubu_ball_linsep_fit(&bl, train_x, train_y, n_train, 1e-4) == 0,
          "ridge fit of packed class hyperplanes");

    char seed[WUBU_BALL_LINSEP_MAX_SEED];
    int seed_len = wubu_ball_linsep_pack_seed(&bl, seed, sizeof(seed));
    CHECK(seed_len > 0 && (size_t)seed_len < sizeof(seed),
          "packed seed string produced (bytes=%d)", seed_len);

    WuBuBallLinsep bl_seed;
    CHECK(wubu_ball_linsep_init(&bl_seed, DIM, 1.0, 64u, N_CLASSES, seed) == 0,
          "recognizer re-initialized from packed seed");

    int correct[N_CLASSES] = { 0 };
    int total[N_CLASSES] = { 0 };
    double min_margin[N_CLASSES];
    double sum_margin[N_CLASSES] = { 0.0 };
    for (size_t c = 0u; c < N_CLASSES; ++c) min_margin[c] = INFINITY;

    int seed_match = 1;
    int argmin_match = 1;
    for (size_t s = 0u; s < n_test; ++s) {
        const double *x = test_x + s * DIM;
        int truth = test_y[s];
        double feat[WUBU_BALL_LINSEP_MAX_FEATURES];
        double scores[N_CLASSES];
        int pred = wubu_ball_linsep_classify(&bl, x, feat, scores);
        int pred_seed = wubu_ball_linsep_classify(&bl_seed, x, NULL, NULL);
        if (pred != pred_seed) seed_match = 0;

        int best_i = 0;
        for (size_t c = 1u; c < N_CLASSES; ++c) {
            if (scores[c] < scores[best_i]) best_i = (int)c;
        }
        if (pred != best_i) argmin_match = 0;

        if (pred >= 0 && (size_t)pred < N_CLASSES) {
            double other_min = INFINITY;
            for (size_t c = 0u; c < N_CLASSES; ++c) {
                if ((int)c != truth && scores[c] < other_min) other_min = scores[c];
            }
            double margin = other_min - scores[truth];
            if (margin < min_margin[truth]) min_margin[truth] = margin;
            sum_margin[truth] += margin;
        }

        total[truth]++;
        if (pred == truth) correct[truth]++;
    }
    CHECK(seed_match == 1, "packed seed reproduces all predictions");
    CHECK(argmin_match == 1, "argmin scores match returned class");

    printf("  raw Euclidean nearest-centroid overall accuracy: %.4f\n", raw_overall);
    int total_correct = 0;
    for (size_t c = 0u; c < N_CLASSES; ++c) {
        double acc = (double)correct[c] / (double)total[c];
        double mean_margin = sum_margin[c] / (double)total[c];
        total_correct += correct[c];
        printf("  class %zu (r^2=%.2f): test_acc=%.4f (%d/%d) min_margin=%.4f "
               "mean_margin=%.4f\n",
               c, shell_r2[c], acc, correct[c], total[c], min_margin[c],
               mean_margin);
        printf("METRIC ball_linsep_class_%zu_test_acc=%.6f\n", c, acc);
        CHECK(acc >= 0.95, "class %zu linear separability >= 95%% (%.4f)",
              c, acc);
    }
    double overall = (double)total_correct / (double)n_test;
    printf("  ball-linsep overall test accuracy: %.4f | seed=%d bytes | "
           "tables=%zu bytes | max_bn2=%.6f\n",
           overall, seed_len,
           (size_t)(N_CLASSES * (64u + 1u)) * sizeof(double), max_shell_bn2);
    printf("METRIC ball_linsep_overall_test_acc=%.6f\n", overall);
    printf("METRIC ball_linsep_raw_overall_acc=%.6f\n", raw_overall);
    printf("METRIC ball_linsep_seed_bytes=%d\n", seed_len);
    printf("METRIC ball_linsep_max_bn2=%.6f\n", max_shell_bn2);

    CHECK(overall >= 0.95, "overall linear separability >= 95%% (%.4f)", overall);
    CHECK(overall >= raw_overall + 0.50,
          "nonlinear feature map beats raw linear baseline (%.4f vs %.4f)",
          overall, raw_overall);

    wubu_ball_linsep_free(&bl);
    wubu_ball_linsep_free(&bl_seed);
    free(train_x);
    free(test_x);
    free(train_y);
    free(test_y);
}

static void test_edge_cases(void)
{
    printf("[Test 2] validator and boundary-shape checks\n");
    WuBuBallLinsep bl;
    CHECK(wubu_ball_linsep_init(&bl, 0u, 1.0, 32u, 4u, NULL) != 0,
          "zero dimension rejected");
    CHECK(wubu_ball_linsep_init(&bl, DIM, 1.0, 32u, 0u, NULL) != 0,
          "zero classes rejected");
    CHECK(wubu_ball_linsep_init(&bl, DIM, 1.0, 32u, N_CLASSES, NULL) == 0,
          "valid init for edge checks");
    double x[DIM];
    memset(x, 0, sizeof(x));
    x[0] = 0.25;
    CHECK(wubu_ball_linsep_classify(NULL, x, NULL, NULL) < 0,
          "NULL recognizer rejected");
    CHECK(wubu_ball_linsep_classify(&bl, NULL, NULL, NULL) < 0,
          "NULL point rejected");
    double feat[WUBU_BALL_LINSEP_MAX_FEATURES];
    CHECK(wubu_ball_linsep_features(&bl, x, feat) == 0,
          "feature emission on interior point");
    double bn2 = wubu_vec_norm_sq(x, DIM);
    CHECK(bn2 < 0.80, "interior point bn2<0.80 (%.6f)", bn2);

    char bad_seed[] = "!!!!";
    wubu_ball_linsep_free(&bl);
    CHECK(wubu_ball_linsep_init(&bl, DIM, 1.0, 32u, N_CLASSES, bad_seed) != 0,
          "malformed seed rejected");
    wubu_ball_linsep_free(&bl);
}

int main(void)
{
    test_recognizer();
    test_edge_cases();
    printf("\nball_linsep: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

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
#include "wubu_model.h"
#include "wubu_space.h"
#include "wubu_sphere_layers.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static double sphere_layers_local_loss(const WuBuSphereStack *s, uint32_t l)
{
    double d = s->est_r2[l] - s->cfg.shell_r2[l];
    return 0.5 * d * d;
}

static void test_sphere_layers(void)
{
    printf("[Test 3] WuBu sphere-layers: shells as stack layers + equivariant Poincare swarm\n");
    double additional_max_bn2 = 0.0;
    static const double shell_r2[N_CLASSES] = { 0.12, 0.30, 0.50, 0.68 };
    size_t n_train = N_CLASSES * TRAIN_PER_CLASS;
    size_t n_test = N_CLASSES * (PER_CLASS - TRAIN_PER_CLASS);

    double *train_x = (double *)calloc(n_train * DIM, sizeof(double));
    double *test_x = (double *)calloc(n_test * DIM, sizeof(double));
    int *train_y = (int *)calloc(n_train, sizeof(int));
    int *test_y = (int *)calloc(n_test, sizeof(int));
    double *enc_train = (double *)calloc(n_train * DIM, sizeof(double));
    double *enc_test = (double *)calloc(n_test * DIM, sizeof(double));
    if (!train_x || !test_x || !train_y || !test_y || !enc_train || !enc_test) {
        CHECK(0, "allocation");
        goto cleanup;
    }

    g_rng = 0x243F6A8885A308D3ULL;
    size_t tr = 0u, te = 0u;
    for (size_t cls = 0u; cls < N_CLASSES; ++cls) {
        double radius = sqrt(shell_r2[cls]);
        for (size_t s = 0u; s < PER_CLASS; ++s) {
            double x[DIM];
            do {
                for (size_t i = 0u; i < DIM; ++i) x[i] = next_uniform_signed();
                normalize_vector(x, DIM);
            } while (wubu_vec_norm_sq(x, DIM) < 1e-12);
            for (size_t i = 0u; i < DIM; ++i) x[i] *= radius;
            if (s < TRAIN_PER_CLASS) {
                memcpy(train_x + tr * DIM, x, sizeof(x));
                train_y[tr++] = (int)cls;
            } else {
                memcpy(test_x + te * DIM, x, sizeof(x));
                test_y[te++] = (int)cls;
            }
        }
    }

    WuBuSphereStackCfg scfg;
    wubu_sphere_stack_default_cfg(&scfg, DIM, N_CLASSES, shell_r2);
    scfg.c = 1.0;
    scfg.max_bn2 = 0.80;
    WuBuSphereStack stack;
    CHECK(wubu_sphere_stack_init(&stack, &scfg, 0x51A7E5ULL) == 0,
          "sphere stack init (layers=%u dim=%u)", N_CLASSES, DIM);

    double anim_max_bn2 = 0.0;
    for (size_t step = 0u; step < 16u; ++step) {
        for (uint32_t layer = 0u; layer < N_CLASSES; ++layer) {
            CHECK(wubu_sphere_stack_animate_layer(&stack, layer) == 0,
                  "animate layer %u", layer);
            double r2 = wubu_vec_norm_sq(stack.pos[layer], DIM);
            if (r2 > anim_max_bn2) anim_max_bn2 = r2;
        }
    }
    CHECK(anim_max_bn2 < 0.80,
          "animated shell layers inside closure (%.6f)", anim_max_bn2);

    double encode_max_bn2 = 0.0;
    for (size_t s = 0u; s < n_train; ++s) {
        double act[N_CLASSES];
        CHECK(wubu_sphere_stack_encode(&stack, train_x + s * DIM,
                                       enc_train + s * DIM, act) == 0,
              "encode train sample %zu", s);
        double r2 = wubu_vec_norm_sq(enc_train + s * DIM, DIM);
        if (r2 > encode_max_bn2) encode_max_bn2 = r2;
    }
    for (size_t s = 0u; s < n_test; ++s) {
        double act[N_CLASSES];
        CHECK(wubu_sphere_stack_encode(&stack, test_x + s * DIM,
                                       enc_test + s * DIM, act) == 0,
              "encode test sample %zu", s);
        double r2 = wubu_vec_norm_sq(enc_test + s * DIM, DIM);
        if (r2 > encode_max_bn2) encode_max_bn2 = r2;
    }
    CHECK(encode_max_bn2 < 0.80,
          "encoded points inside closure (%.6f)", encode_max_bn2);

    WuBuBallLinsep bl;
    CHECK(wubu_ball_linsep_init(&bl, DIM, 1.0, 64u, N_CLASSES, NULL) == 0,
          "sphere-layer encoded recognizer init");
    CHECK(wubu_ball_linsep_fit(&bl, enc_train, train_y, n_train, 1e-4) == 0,
          "sphere-layer encoded ridge fit");
    char seed[WUBU_BALL_LINSEP_MAX_SEED];
    int seed_len = wubu_ball_linsep_pack_seed(&bl, seed, sizeof(seed));
    CHECK(seed_len > 0, "sphere-layer packed seed produced (bytes=%d)", seed_len);

    int correct[N_CLASSES] = { 0 };
    int total[N_CLASSES] = { 0 };
    double sum_margin[N_CLASSES] = { 0.0 };
    double min_margin[N_CLASSES];
    for (size_t c = 0u; c < N_CLASSES; ++c) min_margin[c] = INFINITY;
    for (size_t s = 0u; s < n_test; ++s) {
        const double *x = enc_test + s * DIM;
        int truth = test_y[s];
        double feat[WUBU_BALL_LINSEP_MAX_FEATURES];
        double scores[N_CLASSES];
        int pred = wubu_ball_linsep_classify(&bl, x, feat, scores);
        double other_min = INFINITY;
        for (size_t c = 0u; c < N_CLASSES; ++c) {
            if ((int)c != truth && scores[c] < other_min) other_min = scores[c];
        }
        double margin = other_min - scores[truth];
        if (margin < min_margin[truth]) min_margin[truth] = margin;
        sum_margin[truth] += margin;
        total[truth]++;
        if (pred == truth) correct[truth]++;
    }

    int total_correct = 0;
    for (size_t c = 0u; c < N_CLASSES; ++c) {
        double acc = (double)correct[c] / (double)total[c];
        double mean_margin = sum_margin[c] / (double)total[c];
        total_correct += correct[c];
        printf("  shell-layer class %zu (r^2=%.2f): acc=%.4f (%d/%d) "
               "min_margin=%.4f mean_margin=%.4f\n",
               c, shell_r2[c], acc, correct[c], total[c], min_margin[c],
               mean_margin);
        printf("METRIC sphere_layers_class_%zu_test_acc=%.6f\n", c, acc);
        printf("METRIC sphere_layers_class_%zu_min_margin=%.6f\n", c,
               min_margin[c]);
        printf("METRIC sphere_layers_class_%zu_mean_margin=%.6f\n", c,
               mean_margin);
        CHECK(acc >= 0.95, "sphere-layer class %zu accuracy >= 95%% (%.4f)",
              c, acc);
    }
    double overall = (double)total_correct / (double)n_test;
    double global_max_bn2 = anim_max_bn2 > encode_max_bn2 ? anim_max_bn2
                                                          : encode_max_bn2;
    printf("  sphere-layer overall=%.4f | seed=%d bytes | max_bn2=%.6f\n",
           overall, seed_len, global_max_bn2);
    printf("METRIC sphere_layers_overall_test_acc=%.6f\n", overall);
    printf("METRIC sphere_layers_seed_bytes=%d\n", seed_len);
    printf("METRIC sphere_layers_max_bn2=%.6f\n", global_max_bn2);
    CHECK(overall >= 0.95, "sphere-layer overall accuracy >= 95%% (%.4f)",
          overall);

    /* --- Equivariant interacting-particle swarm on the Poincare ball --- */
    enum { SWARM_N = 8 };
    double swarm_pos[SWARM_N * DIM];
    memset(swarm_pos, 0, sizeof(swarm_pos));
    g_rng = 0xA5A5F00DULL;
    for (size_t i = 0u; i < SWARM_N; ++i) {
        double x[DIM];
        for (size_t d = 0u; d < DIM; ++d) x[d] = next_uniform_signed();
        normalize_vector(x, DIM);
        double radius = 0.10;
        for (size_t d = 0u; d < DIM; ++d) swarm_pos[i * DIM + d] = radius * x[d];
    }
    WuBuSphereSwarmCfg wcfg;
    wubu_sphere_swarm_default_cfg(&wcfg, DIM, 1.0);
    wcfg.step = 0.02;
    wcfg.attraction = 0.5;
    wcfg.repulsion = 0.1;
    wcfg.origin_prior = 0.0;
    wcfg.max_bn2 = 0.80;

    WuBuSphereSwarm sw_a, sw_b;
    CHECK(wubu_sphere_swarm_init(&sw_a, &wcfg, SWARM_N, swarm_pos) == 0,
          "swarm A init");
    double a[DIM];
    memset(a, 0, sizeof(a));
    a[0] = 0.06;
    a[1] = -0.03;
    double rot[DIM * DIM];
    memset(rot, 0, sizeof(rot));
    for (size_t i = 0u; i < DIM; ++i) rot[i * DIM + i] = 1.0;
    double ang = 0.37;
    rot[0 * DIM + 0] = cos(ang);
    rot[0 * DIM + 1] = -sin(ang);
    rot[1 * DIM + 0] = sin(ang);
    rot[1 * DIM + 1] = cos(ang);
    double swarm_pos_mapped[SWARM_N * DIM];
    for (size_t i = 0u; i < SWARM_N; ++i) {
        double tmp[DIM];
        wubu_sphere_mobius_isometry(1.0, a, rot, swarm_pos + i * DIM, DIM, tmp);
        memcpy(swarm_pos_mapped + i * DIM, tmp, sizeof(tmp));
    }
    CHECK(wubu_sphere_swarm_init(&sw_b, &wcfg, SWARM_N, swarm_pos_mapped) == 0,
          "swarm B init (Mobius-mapped)");
    CHECK(wubu_sphere_swarm_step(&sw_a) == 0, "swarm A step");
    CHECK(wubu_sphere_swarm_step(&sw_b) == 0, "swarm B step");
    double equiv_diff = 0.0;
    for (size_t i = 0u; i < SWARM_N; ++i) {
        double mapped[DIM];
        wubu_sphere_mobius_isometry(1.0, a, rot, sw_a.pos + i * DIM, DIM,
                                    mapped);
        for (size_t d = 0u; d < DIM; ++d) {
            double diff = fabs(mapped[d] - sw_b.pos[i * DIM + d]);
            if (diff > equiv_diff) equiv_diff = diff;
        }
    }
    printf("  swarm Mobius equivariance max_diff=%.3e | max_bn2=%.6f\n",
           equiv_diff, sw_a.max_bn2 > sw_b.max_bn2 ? sw_a.max_bn2 : sw_b.max_bn2);
    printf("METRIC sphere_layers_swarm_equivariance_max_diff=%.6e\n", equiv_diff);
    CHECK(equiv_diff < 1e-8, "swarm step commutes with Mobius isometry");
    for (size_t step = 0u; step < 16u; ++step) {
        CHECK(wubu_sphere_swarm_step(&sw_a) == 0, "swarm A step %zu", step);
        CHECK(wubu_sphere_swarm_step(&sw_b) == 0, "swarm B step %zu", step);
    }
    CHECK(sw_a.max_bn2 < 0.80 && sw_b.max_bn2 < 0.80,
          "swarm stays inside ball closure (%.6f, %.6f)",
          sw_a.max_bn2, sw_b.max_bn2);
    additional_max_bn2 = sw_a.max_bn2 > sw_b.max_bn2 ? sw_a.max_bn2 : sw_b.max_bn2;

    /* --- Exact Poincare <-> hyperboloid <-> proper-velocity isometries --- */
    double p1[DIM], p2[DIM], h1[DIM + 1], h2[DIM + 1];
    double u1[DIM], back[DIM];
    memset(p1, 0, sizeof(p1));
    memset(p2, 0, sizeof(p2));
    p1[0] = 0.21; p1[1] = -0.14;
    p2[0] = -0.12; p2[1] = 0.27;
    CHECK(wubu_sphere_poincare_to_hyperboloid(1.0, p1, DIM, h1) == 0,
          "Poincare->hyperboloid p1");
    CHECK(wubu_sphere_poincare_to_hyperboloid(1.0, p2, DIM, h2) == 0,
          "Poincare->hyperboloid p2");
    double dh = wubu_sphere_hyperboloid_distance(1.0, h1, h2, DIM);
    double dp = wubu_poincare_dist(1.0, p1, p2, DIM);
    CHECK(fabs(dh - dp) < 1e-9,
          "hyperboloid isometry distance match (%.12f vs %.12f)", dh, dp);
    CHECK(wubu_sphere_hyperboloid_to_poincare(1.0, h1, DIM, back) == 0,
          "hyperboloid->Poincare roundtrip");
    double rt_err = 0.0;
    for (size_t d = 0u; d < DIM; ++d) {
        double err = fabs(back[d] - p1[d]);
        if (err > rt_err) rt_err = err;
    }
    CHECK(rt_err < 1e-9, "Poincare<->hyperboloid roundtrip error %.3e", rt_err);
    CHECK(wubu_sphere_poincare_to_proper_velocity(1.0, p1, DIM, u1) == 0,
          "Poincare->proper velocity");
    CHECK(wubu_sphere_proper_velocity_to_poincare(1.0, u1, DIM, back) == 0,
          "proper velocity->Poincare");
    for (size_t d = 0u; d < DIM; ++d) {
        double err = fabs(back[d] - p1[d]);
        if (err > rt_err) rt_err = err;
    }
    CHECK(rt_err < 1e-9, "Poincare<->proper velocity roundtrip error %.3e",
          rt_err);

    /* Euclidean particle-ball physics transferred without retraining. */
    enum { EUCLID_N = 6 };
    WuBuSphereEuclid euclid;
    memset(&euclid, 0, sizeof(euclid));
    euclid.n_particles = EUCLID_N;
    euclid.dim = DIM;
    euclid.step = 0.01;
    euclid.spring = 0.02;
    euclid.damping = 0.90;
    euclid.pos = (double *)calloc(EUCLID_N * DIM, sizeof(double));
    euclid.vel = (double *)calloc(EUCLID_N * DIM, sizeof(double));
    if (!euclid.pos || !euclid.vel) {
        CHECK(0, "euclid allocation");
    } else {
        g_rng = 0xC0FFEEULL;
        for (size_t i = 0u; i < EUCLID_N; ++i) {
            for (size_t d = 0u; d < DIM; ++d) {
                euclid.pos[i * DIM + d] = 0.05 * next_uniform_signed();
            }
        }
        for (size_t step = 0u; step < 24u; ++step) {
            CHECK(wubu_sphere_euclid_step(&euclid) == 0,
                  "euclid particle-ball step %zu", step);
        }
        double weight[DIM];
        for (size_t d = 0u; d < DIM; ++d) {
            weight[d] = (d & 1u) ? 0.3 : -0.2;
        }
        double transfer_err = 0.0;
        double transfer_bn2 = 0.0;
        for (size_t i = 0u; i < EUCLID_N; ++i) {
            double ball[DIM], tangent[DIM], hyper[DIM + 1];
            CHECK(wubu_sphere_euclid_to_poincare(1.0, euclid.pos + i * DIM,
                                                DIM, ball) == 0,
                  "euclid->Poincare transfer");
            wubu_ball_project(1.0, ball, DIM, 1e-6);
            double r2 = wubu_vec_norm_sq(ball, DIM);
            if (r2 > transfer_bn2) transfer_bn2 = r2;
            double score_before = 0.0, score_after = 0.0;
            for (size_t d = 0u; d < DIM; ++d) {
                score_before += weight[d] * euclid.pos[i * DIM + d];
            }
            wubu_log_map_zero(1.0, ball, tangent, DIM);
            for (size_t d = 0u; d < DIM; ++d) {
                score_after += weight[d] * tangent[d];
                double err = fabs(tangent[d] - euclid.pos[i * DIM + d]);
                if (err > transfer_err) transfer_err = err;
            }
            CHECK(fabs(score_before - score_after) < 1e-9,
                  "readout transfers without retraining");
            CHECK(wubu_sphere_poincare_to_hyperboloid(1.0, ball, DIM,
                                                      hyper) == 0,
                  "transferred point lifts to hyperboloid");
        }
        printf("  euclid->ball transfer max_err=%.3e max_bn2=%.6f\n",
               transfer_err, transfer_bn2);
        printf("METRIC sphere_layers_transfer_max_err=%.6e\n", transfer_err);
        CHECK(transfer_bn2 < 0.80,
              "transferred representation inside closure (%.6f)", transfer_bn2);
        if (transfer_bn2 > additional_max_bn2) additional_max_bn2 = transfer_bn2;
    }
    free(euclid.pos);
    free(euclid.vel);
    wubu_sphere_swarm_free(&sw_a);
    wubu_sphere_swarm_free(&sw_b);

    /* --- One-step delayed per-layer learning (PipeDream-2BW delay=1) --- */
    WuBuSphereStack async_stack, sync_stack;
    CHECK(wubu_sphere_stack_init(&async_stack, &scfg, 0xDE1A7ULL) == 0,
          "async stack init");
    CHECK(wubu_sphere_stack_init(&sync_stack, &scfg, 0xDE1A7ULL) == 0,
          "sync stack init");
    double est_before[N_CLASSES];
    for (uint32_t l = 0u; l < N_CLASSES; ++l) est_before[l] = async_stack.est_r2[l];
    double first_loss = 0.0;
    CHECK(wubu_sphere_stack_async_step(&async_stack, &first_loss) == 0,
          "async step 0");
    int delay_ok = 1;
    for (uint32_t l = 0u; l < N_CLASSES; ++l) {
        if (fabs(async_stack.est_r2[l] - est_before[l]) > 1e-12) delay_ok = 0;
    }
    CHECK(delay_ok == 1, "step 0 applies no gradient (one-step delay)");
    double async_loss = 0.0, sync_loss = 0.0;
    for (size_t step = 1u; step < 24u; ++step) {
        CHECK(wubu_sphere_stack_async_step(&async_stack, &async_loss) == 0,
              "async step %zu", step);
        CHECK(wubu_sphere_stack_sync_step(&sync_stack, &sync_loss) == 0,
              "sync step %zu", step);
    }
    sync_loss = 0.0;
    for (uint32_t l = 0u; l < N_CLASSES; ++l) {
        sync_loss += sphere_layers_local_loss(&sync_stack, l);
        CHECK(async_stack.layer_steps[l] == 24u,
              "layer %u progressed independently (%llu)",
              l, (unsigned long long)async_stack.layer_steps[l]);
    }
    printf("  async one-step delay: first_loss=%.6f async_loss=%.6f "
           "sync_loss=%.6f max_bn2=%.6f\n",
           first_loss, async_loss, sync_loss, async_stack.max_bn2);
    printf("METRIC sphere_layers_async_final_loss=%.6f\n", async_loss);
    printf("METRIC sphere_layers_sync_final_loss=%.6f\n", sync_loss);
    printf("METRIC sphere_layers_async_max_bn2=%.6f\n", async_stack.max_bn2);
    CHECK(async_loss < 0.01, "async delayed per-layer loss converged (%.6f)",
          async_loss);
    CHECK(async_stack.max_bn2 < 0.80,
          "async layers inside closure (%.6f)", async_stack.max_bn2);
    if (async_stack.max_bn2 > additional_max_bn2) {
        additional_max_bn2 = async_stack.max_bn2;
    }
    printf("METRIC sphere_layers_global_max_bn2=%.6f\n", additional_max_bn2);
    CHECK(additional_max_bn2 < 0.80,
          "all sphere-layer intermediates inside closure (%.6f)",
          additional_max_bn2);
    wubu_ball_linsep_free(&bl);

cleanup:
    free(train_x); free(test_x); free(train_y); free(test_y);
    free(enc_train); free(enc_test);
}

static void test_sphere_layers_chain(void)
{
    printf("[Test 4] WuBu sphere-layers nesting chain at WUBU_MAX_SHELLS=%u layers\n",
           (unsigned)WUBU_MAX_SHELLS);
    enum { N_SHELLS = WUBU_MAX_SHELLS, N_PER = 48u, MERGE_STEPS = 6 };

    size_t dims[N_SHELLS];
    for (size_t i = 0u; i < (size_t)N_SHELLS; ++i) dims[i] = DIM;
    WuBuNestingChain chain;
    memset(&chain, 0, sizeof(chain));
    CHECK(wubu_chain_init_golden(&chain, dims, (size_t)N_SHELLS) == 0,
          "WUBU_MAX_SHELLS nesting chain init");
    CHECK(chain.num_shells == (size_t)N_SHELLS,
          "nesting chain shell count == WUBU_MAX_SHELLS (%zu)", chain.num_shells);

    WuBuSphereStack async_stack, sync_stack, delay_stack;
    CHECK(wubu_sphere_stack_init_from_chain(&async_stack, &chain, DIM, 0.80,
                                           0x5EEDCAFEULL) == 0,
          "sphere stack init from WUBU_MAX_SHELLS chain");
    CHECK(wubu_sphere_stack_init_from_chain(&sync_stack, &chain, DIM, 0.80,
                                           0x5EEDCAFEULL) == 0,
          "sphere stack sync init from WUBU_MAX_SHELLS chain");
    CHECK(wubu_sphere_stack_init_from_chain(&delay_stack, &chain, DIM, 0.80,
                                           0x5EEDCAFEULL) == 0,
          "sphere stack plain-delay baseline init from chain");
    CHECK(async_stack.cfg.n_layers == (uint32_t)N_SHELLS,
          "stack layer count == WUBU_MAX_SHELLS (%u)",
          async_stack.cfg.n_layers);

    size_t n_total = (size_t)N_SHELLS * (size_t)N_PER;
    double *sx = (double *)calloc(n_total * DIM, sizeof(double));
    int *sy = (int *)calloc(n_total, sizeof(int));
    double *enc = (double *)calloc(n_total * DIM, sizeof(double));
    if (!sx || !sy || !enc) {
        CHECK(0, "chain shell allocation");
        free(sx); free(sy); free(enc);
        return;
    }

    g_rng = 0x8E117E5ULL;
    size_t row = 0u;
    for (size_t shell = 0u; shell < (size_t)N_SHELLS; ++shell) {
        double radius = sqrt(async_stack.cfg.shell_r2[shell]);
        for (size_t s = 0u; s < (size_t)N_PER; ++s) {
            double x[DIM];
            do {
                for (size_t i = 0u; i < DIM; ++i) x[i] = next_uniform_signed();
                normalize_vector(x, DIM);
            } while (wubu_vec_norm_sq(x, DIM) < 1e-12);
            for (size_t i = 0u; i < DIM; ++i) x[i] *= radius;
            memcpy(sx + row * DIM, x, sizeof(x));
            sy[row] = (int)shell;
            row++;
        }
    }

    double enc_max_bn2 = 0.0;
    double enc_sum[N_SHELLS];
    memset(enc_sum, 0, sizeof(enc_sum));
    for (size_t s = 0u; s < n_total; ++s) {
        double act[N_SHELLS];
        CHECK(wubu_sphere_stack_encode(&async_stack, sx + s * DIM,
                                       enc + s * DIM, act) == 0,
              "encode nested shell sample %zu", s);
        double r2 = wubu_vec_norm_sq(enc + s * DIM, DIM);
        if (r2 > enc_max_bn2) enc_max_bn2 = r2;
        enc_sum[sy[s]] += r2;
    }
    CHECK(enc_max_bn2 < 0.80,
          "WUBU_MAX_SHELLS encoded intermediates inside closure (%.6f)",
          enc_max_bn2);

    double obs_r2[N_SHELLS];
    for (size_t l = 0u; l < (size_t)N_SHELLS; ++l) {
        obs_r2[l] = enc_sum[l] / (double)N_PER;
        /* Shared under-estimated start so both stacks must learn the shells. */
        async_stack.learn_r2[l] = 0.25 * async_stack.cfg.shell_r2[l];
        sync_stack.learn_r2[l] = 0.25 * sync_stack.cfg.shell_r2[l];
        delay_stack.learn_r2[l] = 0.25 * delay_stack.cfg.shell_r2[l];
    }
    async_stack.cfg.async_lr = 0.05;
    sync_stack.cfg.async_lr = 0.05;
    delay_stack.cfg.async_lr = 0.05;
    delay_stack.cfg.async_ef = 0.0; /* plain one-step delay, no Error Feedback */
    CHECK(wubu_sphere_stack_observe(&async_stack, obs_r2) == 0,
          "async stack observe nested shell radii");
    CHECK(wubu_sphere_stack_observe(&sync_stack, obs_r2) == 0,
          "sync stack observe nested shell radii");
    CHECK(wubu_sphere_stack_observe(&delay_stack, obs_r2) == 0,
          "plain-delay stack observe nested shell radii");

    double initial_total = 0.0;
    for (size_t l = 0u; l < (size_t)N_SHELLS; ++l) {
        double g = obs_r2[l] - async_stack.learn_r2[l];
        initial_total += 0.5 * g * g;
    }

    WuBuSphereStepReport arep, srep, drep;
    double async_max_bn2 = enc_max_bn2, sync_max_bn2 = enc_max_bn2;
    double delay_max_bn2 = enc_max_bn2;
    double start_learn[N_SHELLS];
    for (size_t l = 0u; l < (size_t)N_SHELLS; ++l) start_learn[l] = async_stack.learn_r2[l];
    for (size_t step = 0u; step < (size_t)MERGE_STEPS; ++step) {
        CHECK(wubu_sphere_stack_async_merge(&async_stack, &arep) == 0,
              "async EF merge step %zu", step);
        CHECK(wubu_sphere_stack_sync_merge(&sync_stack, &srep) == 0,
              "sync merge step %zu", step);
        CHECK(wubu_sphere_stack_async_merge(&delay_stack, &drep) == 0,
              "plain-delay merge step %zu", step);
        if (arep.max_bn2 > async_max_bn2) async_max_bn2 = arep.max_bn2;
        if (srep.max_bn2 > sync_max_bn2) sync_max_bn2 = srep.max_bn2;
        if (drep.max_bn2 > delay_max_bn2) delay_max_bn2 = drep.max_bn2;
        if (step == 0u) {
            int deferred = 1;
            for (size_t l = 0u; l < (size_t)N_SHELLS; ++l) {
                if (fabs(async_stack.learn_r2[l] - start_learn[l]) > 1e-12) deferred = 0;
            }
            CHECK(deferred == 1, "async merge step 0 defers all layer updates");
        }
    }

    double async_total = arep.total_loss;
    double sync_total = srep.total_loss;
    double delay_total = drep.total_loss;
    printf("  chain merge: init_loss=%.8f steps=%u async_ef_loss=%.8f "
           "delay_loss=%.8f sync_loss=%.8f ef_delta_vs_sync=%.8f "
           "delay_delta_vs_sync=%.8f async_max_bn2=%.6f sync_max_bn2=%.6f\n",
           initial_total, (unsigned)MERGE_STEPS, async_total, delay_total,
           sync_total, async_total - sync_total, delay_total - sync_total,
           async_max_bn2, sync_max_bn2);
    for (size_t l = 0u; l < (size_t)N_SHELLS; ++l) {
        printf("  layer %zu: async_ef_loss=%.8f sync_loss=%.8f delta=%.8f\n",
               l, arep.layer_loss[l], srep.layer_loss[l],
               arep.layer_loss[l] - srep.layer_loss[l]);
        printf("METRIC sphere_chain_async_layer_%zu_loss=%.8f\n", l,
               arep.layer_loss[l]);
        printf("METRIC sphere_chain_sync_layer_%zu_loss=%.8f\n", l,
               srep.layer_loss[l]);
    }
    printf("METRIC sphere_chain_async_loss=%.8f\n", async_total);
    printf("METRIC sphere_chain_delay_loss=%.8f\n", delay_total);
    printf("METRIC sphere_chain_sync_loss=%.8f\n", sync_total);
    printf("METRIC sphere_chain_loss_delta=%.8f\n", async_total - sync_total);
    printf("METRIC sphere_chain_delay_loss_delta=%.8f\n", delay_total - sync_total);
    printf("METRIC sphere_chain_async_max_bn2=%.6f\n", async_max_bn2);
    printf("METRIC sphere_chain_delay_max_bn2=%.6f\n", delay_max_bn2);
    printf("METRIC sphere_chain_sync_max_bn2=%.6f\n", sync_max_bn2);

    CHECK(async_total <= sync_total + 0.02,
          "Error Feedback async loss within 0.02 of sync (%.8f vs %.8f)",
          async_total, sync_total);
    CHECK(async_total < delay_total,
          "Error Feedback improves over plain one-step delay (%.8f < %.8f)",
          async_total, delay_total);
    CHECK(async_total < initial_total,
          "async EF merge reduces layer loss (%.8f -> %.8f)",
          initial_total, async_total);
    CHECK(async_max_bn2 < 0.80 && sync_max_bn2 < 0.80 && delay_max_bn2 < 0.80,
          "all chain merge intermediates inside closure (%.6f, %.6f, %.6f)",
          async_max_bn2, sync_max_bn2, delay_max_bn2);

    free(sx); free(sy); free(enc);
}

static void test_sphere_recognizer(void)
{
    printf("[Test 5] nested-ball recognizer: registered shell prototypes + routing\n");
    enum { N_PER = 32u, TRAIN_PER = 20u, TEST_PER = 12u };
    double shell_r2[N_CLASSES] = { 0.12, 0.30, 0.50, 0.68 };
    WuBuSphereStackCfg scfg;
    wubu_sphere_stack_default_cfg(&scfg, DIM, N_CLASSES, shell_r2);
    scfg.c = 1.0;
    scfg.max_bn2 = 0.80;
    WuBuSphereStack stack;
    CHECK(wubu_sphere_stack_init(&stack, &scfg, 0x5150C1A5ULL) == 0,
          "recognizer sphere stack init");

    size_t n_train = (size_t)N_CLASSES * TRAIN_PER;
    size_t n_test = (size_t)N_CLASSES * TEST_PER;
    double *train_x = (double *)calloc(n_train * DIM, sizeof(double));
    double *test_x = (double *)calloc(n_test * DIM, sizeof(double));
    int *train_y = (int *)calloc(n_train, sizeof(int));
    int *test_y = (int *)calloc(n_test, sizeof(int));
    if (!train_x || !test_x || !train_y || !test_y) {
        CHECK(0, "recognizer data allocation");
        free(train_x); free(test_x); free(train_y); free(test_y);
        return;
    }
    g_rng = 0x9E3779B97F4A7C15ULL;
    size_t tr = 0u, te = 0u;
    for (size_t cls = 0u; cls < N_CLASSES; ++cls) {
        double radius = sqrt(shell_r2[cls]);
        for (size_t s = 0u; s < N_PER; ++s) {
            double x[DIM];
            do {
                for (size_t i = 0u; i < DIM; ++i) x[i] = next_uniform_signed();
                normalize_vector(x, DIM);
            } while (wubu_vec_norm_sq(x, DIM) < 1e-12);
            for (size_t i = 0u; i < DIM; ++i) x[i] *= radius;
            if (s < TRAIN_PER) {
                memcpy(train_x + tr * DIM, x, sizeof(x));
                train_y[tr++] = (int)cls;
            } else {
                memcpy(test_x + te * DIM, x, sizeof(x));
                test_y[te++] = (int)cls;
            }
        }
    }

    WuBuSphereRecognizer rec;
    CHECK(wubu_sphere_recognizer_init(&rec, &stack, N_CLASSES,
                                      WUBU_BALL_LINSEP_MAX_FEATURES,
                                      NULL) == 0,
          "recognizer init");
    CHECK(wubu_sphere_recognizer_classify(&rec, test_x, NULL, NULL) < 0,
          "unregistered recognizer rejects classify");
    CHECK(wubu_sphere_recognizer_register(&rec, train_x, train_y,
                                          (uint32_t)n_train, 1e-4) == 0,
          "registered nested-shell prototypes");
    CHECK(rec.registered == (uint32_t)n_train,
          "registered prototype count (got %u, want %zu)",
          rec.registered, n_train);

    int correct = 0;
    double feat[WUBU_BALL_LINSEP_MAX_FEATURES];
    double scores[N_CLASSES];
    for (size_t s = 0u; s < n_test; ++s) {
        int pred = wubu_sphere_recognizer_classify(&rec, test_x + s * DIM,
                                                   feat, scores);
        if (pred == test_y[s]) correct++;
    }
    CHECK(rec.classifications == (uint64_t)n_test,
          "classification count (got %llu, want %zu)",
          (unsigned long long)rec.classifications, n_test);
    CHECK(rec.max_bn2 < 0.80,
          "recognizer embeddings inside closure (%.6f)", rec.max_bn2);
    CHECK(correct == (int)n_test,
          "recognizer test accuracy (%d/%zu)", correct, n_test);
    printf("METRIC sphere_recognizer_registered=%u\n", rec.registered);
    printf("METRIC sphere_recognizer_classifications=%llu\n",
           (unsigned long long)rec.classifications);
    printf("METRIC sphere_recognizer_max_bn2=%.6f\n", rec.max_bn2);
    printf("METRIC sphere_recognizer_test_acc=%.6f\n",
           (double)correct / (double)n_test);

    char seed[WUBU_BALL_LINSEP_MAX_SEED];
    int seed_len = wubu_ball_linsep_pack_seed(&rec.bl, seed, sizeof(seed));
    CHECK(seed_len > 0, "recognizer packed seed (%d bytes)", seed_len);
    WuBuSphereRecognizer rec_seed;
    CHECK(wubu_sphere_recognizer_init(&rec_seed, &stack, N_CLASSES,
                                      WUBU_BALL_LINSEP_MAX_FEATURES,
                                      seed) == 0,
          "seed-expanded recognizer init");
    rec_seed.registered = rec.registered;
    int seed_correct = 0;
    for (size_t s = 0u; s < n_test; ++s) {
        int pred = wubu_sphere_recognizer_classify(&rec_seed,
                                                   test_x + s * DIM,
                                                   feat, scores);
        if (pred == test_y[s]) seed_correct++;
    }
    CHECK(seed_correct == (int)n_test,
          "seed-expanded recognizer accuracy (%d/%zu)", seed_correct, n_test);
    CHECK(rec_seed.classifications == (uint64_t)n_test,
          "seed-expanded classification count (%llu)",
          (unsigned long long)rec_seed.classifications);

    uint64_t pretest = rec.classifications;
    int route_ok = 1;
    for (size_t s = 0u; s < n_test; ++s) {
        int route = wubu_sphere_recognizer_route(&rec, test_x + s * DIM,
                                                 feat, scores);
        if (route != test_y[s] || route < 0 || route >= (int)N_CLASSES) {
            route_ok = 0;
        }
    }
    CHECK(route_ok == 1, "hierarchical shell routing matches prototype");
    CHECK(rec.routes == (uint64_t)n_test,
          "routing count (got %llu, want %zu)",
          (unsigned long long)rec.routes, n_test);
    CHECK(rec.classifications == pretest + (uint64_t)n_test,
          "routed queries counted as classifications");
    CHECK(rec.max_bn2 < 0.80,
          "routed embeddings inside closure (%.6f)", rec.max_bn2);

    wubu_sphere_recognizer_free(&rec);
    wubu_sphere_recognizer_free(&rec_seed);
    free(train_x); free(test_x); free(train_y); free(test_y);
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

static uint8_t real_byte_class(uint8_t b)
{
    if ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')) return 0u;
    if (b >= '0' && b <= '9') return 1u;
    if (b == ' ' || b == '\t' || b == '\n' || b == '\r') return 3u;
    if (b >= 33u && b <= 126u) return 2u;
    return 3u;
}

static uint8_t *real_read_file(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    if (got == 0u) { free(buf); return NULL; }
    *out_len = got;
    return buf;
}

static double real_clock_sec(clockid_t clk)
{
    struct timespec ts;
    if (clock_gettime(clk, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static size_t real_nearest_centroid_acc(const double *pts, const int *labels,
                                        size_t n_train, size_t n_test,
                                        size_t dim, size_t n_classes,
                                        double *centroids)
{
    memset(centroids, 0, n_classes * dim * sizeof(double));
    size_t *counts = (size_t *)calloc(n_classes, sizeof(size_t));
    if (!counts) return 0u;
    for (size_t s = 0u; s < n_train; ++s) {
        size_t c = (size_t)labels[s];
        for (size_t i = 0u; i < dim; ++i) centroids[c * dim + i] += pts[s * dim + i];
        counts[c]++;
    }
    for (size_t c = 0u; c < n_classes; ++c) {
        if (counts[c] > 0u) {
            double inv = 1.0 / (double)counts[c];
            for (size_t i = 0u; i < dim; ++i) centroids[c * dim + i] *= inv;
        }
    }
    size_t correct = 0u;
    for (size_t s = n_train; s < n_train + n_test; ++s) {
        int best = 0;
        double best_d = INFINITY;
        for (size_t c = 0u; c < n_classes; ++c) {
            double dist = 0.0;
            for (size_t i = 0u; i < dim; ++i) {
                double diff = pts[s * dim + i] - centroids[c * dim + i];
                dist += diff * diff;
            }
            if (dist < best_d) { best_d = dist; best = (int)c; }
        }
        if (best == labels[s]) correct++;
    }
    free(counts);
    return correct;
}

static void test_real_checkpoint(void)
{
    printf("[Test 6] real embeddings: ball-linsep shell router vs live LM head\n");
    const char *ckpt = getenv("WUBU_LINSEP_CKPT");
    if (!ckpt || !ckpt[0]) ckpt = "/workspace/wubu-live/checkpoints/wubu.best.wubu";
    const char *text_path = getenv("WUBU_LINSEP_TEXT");
    if (!text_path || !text_path[0]) text_path = "docs/TRAINING_DIVERSIFICATION_DESIGN.md";

    FILE *probe = fopen(ckpt, "rb");
    if (!probe) {
        printf("  SKIP real embeddings: checkpoint %s not readable\n", ckpt);
        return;
    }
    fclose(probe);

    size_t text_len = 0u;
    uint8_t *text = real_read_file(text_path, &text_len);
    if (!text || text_len < 4096u) {
        free(text);
        printf("  SKIP real embeddings: text %s too small\n", text_path);
        return;
    }

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_load(&m, ckpt) != 0) {
        CHECK(0, "real checkpoint load %s", ckpt);
        free(text);
        return;
    }
    const uint32_t D = m.cfg.d_model;
    size_t n_total = 8192u;
    if (n_total + 1u > text_len) n_total = text_len - 1u;
    size_t n_train = (n_total * 2u) / 3u;
    size_t n_test = n_total - n_train;

    double *pts = (double *)calloc(n_total * (size_t)D, sizeof(double));
    int *labels = (int *)calloc(n_total, sizeof(int));
    uint8_t *tgt_byte = (uint8_t *)calloc(n_total, 1u);
    uint8_t *model_byte = (uint8_t *)calloc(n_total, 1u);
    if (!pts || !labels || !tgt_byte || !model_byte) {
        CHECK(0, "real embedding allocation");
        wubu_free(&m);
        free(text); free(pts); free(labels); free(tgt_byte); free(model_byte);
        return;
    }

    WuBuState st;
    if (wubu_state_init(&st, &m.cfg) != 0) {
        CHECK(0, "real embedding state init");
        wubu_free(&m);
        free(text); free(pts); free(labels); free(tgt_byte); free(model_byte);
        return;
    }
    float logits[WUBU_MODEL_MAX_VOCAB];
    double model_sec = 0.0, model_cpu = 0.0;
    for (size_t i = 0u; i < n_total; ++i) {
        double t0 = real_clock_sec(CLOCK_MONOTONIC);
        double c0 = real_clock_sec(CLOCK_PROCESS_CPUTIME_ID);
        wubu_step_token(&m, &st, text[i], logits);
        model_sec += real_clock_sec(CLOCK_MONOTONIC) - t0;
        model_cpu += real_clock_sec(CLOCK_PROCESS_CPUTIME_ID) - c0;
        tgt_byte[i] = text[i + 1u];
        labels[i] = (int)real_byte_class(tgt_byte[i]);
        uint32_t arg = 0u;
        for (uint32_t v = 1u; v < 256u; ++v) {
            if (logits[v] > logits[arg]) arg = v;
        }
        model_byte[i] = (uint8_t)arg;
        for (uint32_t j = 0u; j < D; ++j) pts[i * (size_t)D + j] = (double)st.last_hidden[j];
    }
    wubu_state_free(&st);

    double c_curv = (double)wubu_layer_curvature(&m, 0u);
    if (!(c_curv > 0.0) || !isfinite(c_curv)) c_curv = 1.0;
    double *ball_pts = (double *)calloc(n_total * (size_t)D, sizeof(double));
    if (!ball_pts) {
        CHECK(0, "real ball allocation");
        wubu_free(&m);
        free(text); free(pts); free(labels); free(tgt_byte); free(model_byte);
        return;
    }
    double max_bn2 = 0.0;
    for (size_t i = 0u; i < n_total; ++i) {
        wubu_exp_map_zero_bounded(c_curv, pts + i * (size_t)D,
                                  ball_pts + i * (size_t)D, (size_t)D);
        double bn2 = wubu_vec_norm_sq(ball_pts + i * (size_t)D, (size_t)D);
        if (bn2 > max_bn2) max_bn2 = bn2;
    }

    size_t correct_byte = 0u, correct_cls = 0u;
    for (size_t i = n_train; i < n_total; ++i) {
        if (model_byte[i] == tgt_byte[i]) correct_byte++;
        if (real_byte_class(model_byte[i]) == (uint8_t)labels[i]) correct_cls++;
    }

    double *centroids = (double *)calloc(4u * (size_t)D, sizeof(double));
    size_t raw_acc_n = centroids
        ? real_nearest_centroid_acc(pts, labels, n_train, n_test, (size_t)D, 4u, centroids)
        : 0u;
    size_t ball_acc_n = centroids
        ? real_nearest_centroid_acc(ball_pts, labels, n_train, n_test, (size_t)D, 4u, centroids)
        : 0u;

    WuBuBallLinsep bl;
    const size_t k_feat = (size_t)WUBU_BALL_LINSEP_MAX_FEATURES;
    int bl_ok = wubu_ball_linsep_init(&bl, (size_t)D, c_curv, k_feat, 4u, NULL) == 0;
    CHECK(bl_ok, "real embedding ball-linsep init");
    if (bl_ok) {
        CHECK(wubu_ball_linsep_fit(&bl, ball_pts, labels, n_train, 1e-4) == 0,
              "real embedding ball-linsep fit (4 byte classes)");

        double feat[WUBU_BALL_LINSEP_MAX_FEATURES];
        double scores[4];
        size_t bl_correct = 0u;
        for (size_t i = n_train; i < n_total; ++i) {
            int pred = wubu_ball_linsep_classify(&bl, ball_pts + i * (size_t)D,
                                                 feat, scores);
            if (pred == labels[i]) bl_correct++;
        }
        printf("METRIC ball_linsep_real_model_byte_acc=%.6f\n",
               (double)correct_byte / (double)n_test);
        printf("METRIC ball_linsep_real_model_class_acc=%.6f\n",
               (double)correct_cls / (double)n_test);
        printf("METRIC ball_linsep_real_raw_centroid_acc=%.6f\n",
               (double)raw_acc_n / (double)n_test);
        printf("METRIC ball_linsep_real_ball_centroid_acc=%.6f\n",
               (double)ball_acc_n / (double)n_test);
        printf("METRIC ball_linsep_real_classifier_acc=%.6f\n",
               (double)bl_correct / (double)n_test);
        CHECK(bl_correct <= correct_cls,
              "real scorer does not beat the live LM head at matched tokens "
              "(%zu <= %zu) -> stays off by default",
              bl_correct, correct_cls);
        printf("METRIC ball_linsep_real_tokens=%zu train=%zu test=%zu\n",
               n_total, n_train, n_test);
        printf("METRIC ball_linsep_real_ckpt_step=%llu ckpt_tokens=%llu\n",
               (unsigned long long)m.step, (unsigned long long)m.tokens_seen);
        printf("METRIC ball_linsep_real_max_bn2=%.6f\n", max_bn2);
        printf("METRIC ball_linsep_real_c=%.6f\n", c_curv);
        size_t table_bytes = 4u * (k_feat + 1u) * sizeof(double);
        printf("METRIC ball_linsep_real_static_table_bytes=%zu\n", table_bytes);
        printf("METRIC ball_linsep_real_resident_bytes=%zu\n",
               table_bytes + sizeof(WuBuBallLinsep) +
               bl.n_landmarks * (size_t)D * sizeof(double) +
               bl.n_features * (size_t)D * sizeof(double));

        char seed[WUBU_BALL_LINSEP_MAX_SEED];
        int seed_len = wubu_ball_linsep_pack_seed(&bl, seed, sizeof(seed));
        CHECK(seed_len > 0, "real 4-class seed packs (%d bytes)", seed_len);
        printf("METRIC ball_linsep_real_seed_bytes=%d\n", seed_len);

        size_t seed_fit_classes = 0u;
        size_t needed_256 = ((4u + 2u * 256u * (k_feat + 1u) + 2u) / 3u) * 4u;
        printf("METRIC ball_linsep_real_seed_256_needed_chars=%zu\n", needed_256);
        for (size_t cls = 1u; cls <= 256u; ++cls) {
            size_t b64 = ((4u + 2u * cls * (k_feat + 1u) + 2u) / 3u) * 4u;
            if (b64 <= (size_t)WUBU_BALL_LINSEP_MAX_SEED) seed_fit_classes = cls;
        }
        printf("METRIC ball_linsep_real_seed_max_classes=%zu\n", seed_fit_classes);
        CHECK(seed_fit_classes >= 4u,
              "4-class seed fits cap (%zu classes reachable)", seed_fit_classes);
        CHECK(needed_256 > (size_t)WUBU_BALL_LINSEP_MAX_SEED,
              "256-class seed overflows cap (needs %zu chars, cap %u)",
              needed_256, (unsigned)WUBU_BALL_LINSEP_MAX_SEED);

        if (seed_len > 0) {
            WuBuBallLinsep bl_seed;
            CHECK(wubu_ball_linsep_init(&bl_seed, (size_t)D, c_curv, k_feat, 4u,
                                        seed) == 0,
                  "real embedding seed unpack");
            size_t seed_correct = 0u;
            for (size_t i = n_train; i < n_total; ++i) {
                int pred = wubu_ball_linsep_classify(&bl_seed,
                                                     ball_pts + i * (size_t)D,
                                                     NULL, NULL);
                if (pred == labels[i]) seed_correct++;
            }
            printf("METRIC ball_linsep_real_seed_classifier_acc=%.6f\n",
                   (double)seed_correct / (double)n_test);
            double seed_acc_delta = fabs((double)seed_correct - (double)bl_correct) /
                                    (double)n_test;
            printf("METRIC ball_linsep_real_seed_acc_delta=%.6f\n", seed_acc_delta);
            CHECK(seed_acc_delta <= 0.01,
                  "packed seed matches full table within 1pp (delta=%.6f)",
                  seed_acc_delta);
            wubu_ball_linsep_free(&bl_seed);
        }

        double l_t0 = real_clock_sec(CLOCK_MONOTONIC);
        double l_c0 = real_clock_sec(CLOCK_PROCESS_CPUTIME_ID);
        int reps = 8;
        size_t sink = 0u;
        for (int r = 0; r < reps; ++r) {
            for (size_t i = n_train; i < n_total; ++i) {
                sink += (size_t)wubu_ball_linsep_classify(&bl,
                                                          ball_pts + i * (size_t)D,
                                                          feat, scores);
            }
        }
        double l_wall = real_clock_sec(CLOCK_MONOTONIC) - l_t0;
        double l_cpu = real_clock_sec(CLOCK_PROCESS_CPUTIME_ID) - l_c0;
        double calls = (double)reps * (double)n_test;
        double watts = 10.0;
        const char *watts_env = getenv("WUBU_ENERGY_WATTS");
        if (watts_env && watts_env[0]) {
            double w = atof(watts_env);
            if (w > 0.0) watts = w;
        }
        printf("METRIC ball_linsep_real_latency_ns_per_token=%.1f\n",
               l_wall * 1e9 / calls);
        printf("METRIC ball_linsep_real_cpu_ns_per_token=%.1f\n",
               l_cpu * 1e9 / calls);
        printf("METRIC ball_linsep_real_energy_uj_per_token=%.4f\n",
               l_cpu * 1e6 * watts / calls);
        printf("METRIC model_latency_ns_per_token=%.1f\n",
               model_sec * 1e9 / (double)n_total);
        printf("METRIC model_cpu_ns_per_token=%.1f\n",
               model_cpu * 1e9 / (double)n_total);
        printf("METRIC model_energy_uj_per_token=%.4f\n",
               model_cpu * 1e6 * watts / (double)n_total);
        printf("METRIC ball_linsep_real_params=%zu\n",
               4u * (k_feat + 1u) + bl.n_landmarks * (size_t)D +
               bl.n_features * (size_t)D);
        printf("METRIC ball_linsep_real_sink=%zu\n", sink);
        wubu_ball_linsep_free(&bl);
    }

    printf("METRIC ball_linsep_real_params_total=%zu\n", m.n_params);
    free(centroids);
    free(ball_pts);
    free(pts);
    free(labels);
    free(tgt_byte);
    free(model_byte);
    free(text);
    wubu_free(&m);
}

int main(void)
{
    test_recognizer();
    test_edge_cases();
    test_sphere_layers();
    test_sphere_layers_chain();
    test_sphere_recognizer();
    test_real_checkpoint();
    printf("\nball_linsep: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

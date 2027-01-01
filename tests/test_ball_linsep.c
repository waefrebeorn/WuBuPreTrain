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
    return wubu_ball_linsep_byte_class(b);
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

typedef struct {
    size_t n_total, n_train, n_test;
    size_t correct_byte, correct_cls;
    size_t raw_acc, ball_acc, bl_correct;
    size_t distinct_pred;
    size_t majority_n;
    int    seed_len;
    double seed_acc_delta;
    double max_bn2;
    double c_curv;
    double model_ns, model_cpu_ns;
    double full_ns, full_cpu_ns, classify_cpu_ns;
    size_t router_params, router_resident;
    bool   ok;
} RealEmbeddingSummary;

static RealEmbeddingSummary real_measure_embeddings(const WuBuModel *m,
                                                     const uint8_t *text,
                                                     size_t text_len,
                                                     size_t n_total)
{
    RealEmbeddingSummary r;
    memset(&r, 0, sizeof(r));
    if (!m || !text) return r;
    const size_t D = (size_t)m->cfg.d_model;
    if (D == 0u) return r;
    if (n_total + 1u > text_len) n_total = text_len - 1u;
    if (n_total < 32u) return r;
    r.n_total = n_total;
    r.n_train = (n_total * 2u) / 3u;
    r.n_test = n_total - r.n_train;

    double *pts = (double *)calloc(n_total * D, sizeof(double));
    double *ball_pts = (double *)calloc(n_total * D, sizeof(double));
    int *labels = (int *)calloc(n_total, sizeof(int));
    uint8_t *tgt_byte = (uint8_t *)calloc(n_total, 1u);
    uint8_t *model_byte = (uint8_t *)calloc(n_total, 1u);
    WuBuState st;
    if (!pts || !ball_pts || !labels || !tgt_byte || !model_byte ||
        wubu_state_init(&st, &m->cfg) != 0) {
        free(pts); free(ball_pts); free(labels); free(tgt_byte); free(model_byte);
        return r;
    }
    float logits[WUBU_MODEL_MAX_VOCAB];
    double model_wall = 0.0, model_cpu = 0.0;
    for (size_t i = 0u; i < n_total; ++i) {
        double t0 = real_clock_sec(CLOCK_MONOTONIC);
        double c0 = real_clock_sec(CLOCK_PROCESS_CPUTIME_ID);
        wubu_step_token(m, &st, text[i], logits);
        model_wall += real_clock_sec(CLOCK_MONOTONIC) - t0;
        model_cpu += real_clock_sec(CLOCK_PROCESS_CPUTIME_ID) - c0;
        tgt_byte[i] = text[i + 1u];
        labels[i] = (int)real_byte_class(tgt_byte[i]);
        uint32_t arg = 0u;
        for (uint32_t v = 1u; v < 256u; ++v) {
            if (logits[v] > logits[arg]) arg = v;
        }
        model_byte[i] = (uint8_t)arg;
        for (size_t j = 0u; j < D; ++j) pts[i * D + j] = (double)st.last_hidden[j];
    }
    wubu_state_free(&st);
    r.model_ns = model_wall * 1e9 / (double)n_total;
    r.model_cpu_ns = model_cpu * 1e9 / (double)n_total;

    double c_curv = (double)wubu_layer_curvature(m, 0u);
    if (!(c_curv > 0.0) || !isfinite(c_curv)) c_curv = 1.0;
    r.c_curv = c_curv;
    for (size_t i = 0u; i < n_total; ++i) {
        wubu_exp_map_zero_bounded(c_curv, pts + i * D, ball_pts + i * D, D);
        double bn2 = wubu_vec_norm_sq(ball_pts + i * D, D);
        if (bn2 > r.max_bn2) r.max_bn2 = bn2;
    }

    size_t test_class_count[4] = { 0u, 0u, 0u, 0u };
    for (size_t i = r.n_train; i < n_total; ++i) {
        if (model_byte[i] == tgt_byte[i]) r.correct_byte++;
        if (real_byte_class(model_byte[i]) == (uint8_t)labels[i]) r.correct_cls++;
        test_class_count[labels[i] & 3] += 1u;
    }
    for (size_t c = 0u; c < 4u; ++c) {
        if (test_class_count[c] > r.majority_n) r.majority_n = test_class_count[c];
    }

    double *centroids = (double *)calloc(4u * D, sizeof(double));
    if (centroids) {
        r.raw_acc = real_nearest_centroid_acc(pts, labels, r.n_train, r.n_test,
                                              D, 4u, centroids);
        r.ball_acc = real_nearest_centroid_acc(ball_pts, labels, r.n_train, r.n_test,
                                               D, 4u, centroids);
    }

    WuBuBallLinsep bl;
    const size_t k_feat = (size_t)WUBU_BALL_LINSEP_MAX_FEATURES;
    int bl_ok = wubu_ball_linsep_init(&bl, D, c_curv, k_feat, 4u, NULL) == 0;
    if (bl_ok) {
        if (wubu_ball_linsep_fit(&bl, ball_pts, labels, r.n_train, 1e-4) != 0) {
            bl_ok = 0;
        }
    }
    if (bl_ok) {
        double feat[WUBU_BALL_LINSEP_MAX_FEATURES];
        double scores[4];
        size_t pred_class_count[4] = { 0u, 0u, 0u, 0u };
        for (size_t i = r.n_train; i < n_total; ++i) {
            int pred = wubu_ball_linsep_classify(&bl, ball_pts + i * D, feat, scores);
            if (pred == labels[i]) r.bl_correct++;
            if (pred >= 0 && pred < 4) pred_class_count[pred] += 1u;
        }
        for (size_t c = 0u; c < 4u; ++c) {
            if (pred_class_count[c] > 0u) r.distinct_pred++;
        }

        int reps = 4;
        double t0 = real_clock_sec(CLOCK_MONOTONIC);
        double c0 = real_clock_sec(CLOCK_PROCESS_CPUTIME_ID);
        size_t sink = 0u;
        for (int rep = 0; rep < reps; ++rep) {
            for (size_t i = r.n_train; i < n_total; ++i) {
                sink += (size_t)wubu_ball_linsep_route(&bl, c_curv, pts + i * D,
                                                       feat, scores);
            }
        }
        double calls = (double)reps * (double)r.n_test;
        r.full_ns = (real_clock_sec(CLOCK_MONOTONIC) - t0) * 1e9 / calls;
        r.full_cpu_ns = (real_clock_sec(CLOCK_PROCESS_CPUTIME_ID) - c0) * 1e9 / calls;
        c0 = real_clock_sec(CLOCK_PROCESS_CPUTIME_ID);
        for (int rep = 0; rep < reps; ++rep) {
            for (size_t i = r.n_train; i < n_total; ++i) {
                sink += (size_t)wubu_ball_linsep_classify(&bl, ball_pts + i * D,
                                                          feat, scores);
            }
        }
        r.classify_cpu_ns = (real_clock_sec(CLOCK_PROCESS_CPUTIME_ID) - c0) * 1e9 / calls;
        (void)sink;

        char seed[WUBU_BALL_LINSEP_MAX_SEED];
        r.seed_len = wubu_ball_linsep_pack_seed(&bl, seed, sizeof(seed));
        if (r.seed_len > 0) {
            WuBuBallLinsep bl_seed;
            if (wubu_ball_linsep_init(&bl_seed, D, c_curv, k_feat, 4u, seed) == 0) {
                size_t seed_correct = 0u;
                for (size_t i = r.n_train; i < n_total; ++i) {
                    int pred = wubu_ball_linsep_classify(&bl_seed,
                                                         ball_pts + i * D,
                                                         NULL, NULL);
                    if (pred == labels[i]) seed_correct++;
                }
                r.seed_acc_delta = fabs((double)seed_correct - (double)r.bl_correct) /
                                   (double)r.n_test;
                wubu_ball_linsep_free(&bl_seed);
            }
        }
        r.router_params = 4u * (k_feat + 1u) + bl.n_landmarks * D + bl.n_features * D;
        r.router_resident = 4u * (k_feat + 1u) * sizeof(double) +
                            sizeof(WuBuBallLinsep) +
                            bl.n_landmarks * D * sizeof(double) +
                            bl.n_features * D * sizeof(double);
        wubu_ball_linsep_free(&bl);
    }
    free(centroids);
    free(pts);
    free(ball_pts);
    free(labels);
    free(tgt_byte);
    free(model_byte);
    r.ok = true;
    return r;
}

static size_t hermetic_corpus_fill(uint8_t *buf, size_t cap)
{
    static const char *chunks[] = {
        "WuBu nested Poincare ball hyperbolic geometry lifts tokens into a curved shell. ",
        "The shell router scores 0123456789 digits, 3.14159 punctuation, and words! ",
        "UPPER lower MiXeD letters exercise the 4 byte classes; whitespace sits after: ",
        "line breaks and\ttabs\tand   runs of spaces separate 9876543210 tokens.\n"
    };
    size_t n = 0u;
    size_t ci = 0u;
    while (n + 1u < cap) {
        const char *chunk = chunks[ci % 4u];
        size_t clen = strlen(chunk);
        if (n + clen >= cap) clen = cap - 1u - n;
        memcpy(buf + n, chunk, clen);
        n += clen;
        ci++;
    }
    buf[n] = '\0';
    return n;
}

static void test_hermetic_real_embeddings(void)
{
    printf("[Test 6] hermetic real-embedding pipeline (no external files)\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int init_rc = wubu_init(&m, &cfg, 0x517E5EEDULL);
    CHECK(init_rc == 0, "hermetic tiny model init");
    if (init_rc != 0) return;
    {
        /* The default flag is on, but the live path applies a router only
         * when a fitted table is installed: without one every step must be
         * counted as a skip instead of silently claiming the router active. */
        WuBuState probe;
        CHECK(wubu_state_init(&probe, &m.cfg) == 0, "shell router probe state init");
        float probe_logits[WUBU_MODEL_MAX_VOCAB];
        wubu_model_shell_router_reset_counters();
        wubu_step_token(&m, &probe, 'a', probe_logits);
        CHECK(m.cfg.shell_router == 1u, "shell router flag on by default in preset");
        CHECK(wubu_model_shell_router_hits() == 0u &&
              wubu_model_shell_router_skips() > 0u,
              "flag-only router counted inactive until a table is installed "
              "(hits=%llu skips=%llu)",
              (unsigned long long)wubu_model_shell_router_hits(),
              (unsigned long long)wubu_model_shell_router_skips());
        wubu_state_free(&probe);
    }

    size_t cap = 4096u;
    uint8_t *text = (uint8_t *)malloc(cap + 1u);
    CHECK(text != NULL, "hermetic corpus allocation");
    if (!text) { wubu_free(&m); return; }
    size_t len = hermetic_corpus_fill(text, cap);
    CHECK(len > 1024u, "hermetic corpus length %zu", len);

    RealEmbeddingSummary r = real_measure_embeddings(&m, text, len, 1536u);
    CHECK(r.ok, "hermetic embedding measurement completed");
    if (r.ok) {
        double model_acc = (double)r.correct_cls / (double)r.n_test;
        double router_acc = (double)r.bl_correct / (double)r.n_test;
        double majority_acc = (double)r.majority_n / (double)r.n_test;
        printf("METRIC linsep_hermetic_model_class_acc=%.6f\n", model_acc);
        printf("METRIC linsep_hermetic_router_class_acc=%.6f\n", router_acc);
        printf("METRIC linsep_hermetic_majority_acc=%.6f\n", majority_acc);
        printf("METRIC linsep_hermetic_distinct_pred_classes=%zu\n", r.distinct_pred);
        printf("METRIC linsep_hermetic_tokens=%zu train=%zu test=%zu\n",
               r.n_total, r.n_train, r.n_test);
        printf("METRIC linsep_hermetic_router_full_ns_per_tok=%.1f\n", r.full_ns);
        printf("METRIC linsep_hermetic_router_classify_ns_per_tok=%.1f\n",
               r.classify_cpu_ns);
        printf("METRIC linsep_hermetic_model_ns_per_tok=%.1f\n", r.model_ns);
        printf("METRIC linsep_hermetic_seed_bytes=%d\n", r.seed_len);
        printf("METRIC linsep_hermetic_seed_acc_delta=%.6f\n", r.seed_acc_delta);
        printf("METRIC linsep_hermetic_max_bn2=%.6f c=%.6f\n", r.max_bn2, r.c_curv);

        CHECK(r.distinct_pred >= 2u,
              "scorer does not collapse to a constant class (%zu distinct)",
              r.distinct_pred);
        CHECK(r.bl_correct > 0u, "scorer emits predictions (%zu/%zu)",
              r.bl_correct, r.n_test);
        CHECK((double)r.bl_correct / (double)r.n_test >= 0.20,
              "hermetic scorer stays above collapse floor (acc=%.4f)",
              (double)r.bl_correct / (double)r.n_test);
        CHECK(r.seed_len > 0, "hermetic 4-class seed packs (%d bytes)", r.seed_len);
        CHECK(r.seed_acc_delta <= 0.02,
              "packed seed matches full table within 2pp (delta=%.6f)",
              r.seed_acc_delta);
        CHECK(r.full_ns + 1e-6 >= r.classify_cpu_ns,
              "full router latency includes exp-map (%.1f ns >= %.1f ns)",
              r.full_ns, r.classify_cpu_ns);
        CHECK(r.c_curv * r.max_bn2 <= 1.0 + 1e-5,
              "ball closure c*max_bn2<=1 (%.6f)", r.c_curv * r.max_bn2);
        CHECK(majority_acc <= 1.0, "majority baseline bounded");
    }
    free(text);
    wubu_free(&m);
}

static void test_seed_capacity(void)
{
    printf("[Test 7] seed capacity probes the real encoder boundary\n");
    char seed[WUBU_BALL_LINSEP_MAX_SEED];
    size_t max_ok = 0u;
    for (size_t cls = 1u; cls <= 8u; ++cls) {
        WuBuBallLinsep bl;
        CHECK(wubu_ball_linsep_init(&bl, DIM, 1.0, 64u, cls, NULL) == 0,
              "seed capacity init classes=%zu", cls);
        int n = wubu_ball_linsep_pack_seed(&bl, seed, sizeof(seed));
        if (n > 0) {
            max_ok = cls;
            CHECK((size_t)n < sizeof(seed),
                  "packed %zu-class seed fits cap (%d < %u)",
                  cls, n, (unsigned)sizeof(seed));
            CHECK(wubu_ball_linsep_unpack_seed(&bl, seed) == 0,
                  "packed %zu-class seed unpacks", cls);
        } else {
            CHECK(cls > 5u, "packer rejects only past the cap (classes=%zu)", cls);
        }
        wubu_ball_linsep_free(&bl);
    }
    CHECK(max_ok == 5u, "encoder cap at K=64 is 5 classes (got %zu)", max_ok);

    WuBuBallLinsep bl;
    CHECK(wubu_ball_linsep_init(&bl, DIM, 1.0, 64u, 4u, NULL) == 0,
          "4-class cap boundary init");
    char exact[701];
    char short_buf[700];
    CHECK(wubu_ball_linsep_pack_seed(&bl, exact, sizeof(exact)) == 700,
          "4-class seed needs exactly 700 chars (+NUL)");
    CHECK(wubu_ball_linsep_pack_seed(&bl, short_buf, sizeof(short_buf)) < 0,
          "1-byte-short seed buffer rejected by packer");
    wubu_ball_linsep_free(&bl);
}

static void test_pareto_helper(void)
{
    printf("[Test 8] Pareto verdict requires accuracy + cost dominance\n");
    CHECK(wubu_ball_linsep_pareto_win(0.90, 0.80, 5.0, 10.0, 50u, 100u),
          "accuracy + latency + bytes win is a Pareto win");
    CHECK(!wubu_ball_linsep_pareto_win(0.90, 0.80, 20.0, 10.0, 50u, 100u),
          "accuracy-only improvement with slower latency is not a win");
    CHECK(!wubu_ball_linsep_pareto_win(0.90, 0.80, 5.0, 10.0, 200u, 100u),
          "accuracy-only improvement with larger table is not a win");
    CHECK(!wubu_ball_linsep_pareto_win(0.80, 0.80, 5.0, 10.0, 50u, 100u),
          "equal accuracy is not an improvement");
    CHECK(!wubu_ball_linsep_pareto_win(NAN, 0.80, 5.0, 10.0, 50u, 100u),
          "non-finite accuracy rejected");
}

static void test_shell_router_live_wiring(void)
{
    printf("[Test 9] live shell-router wiring in wubu_step_token\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int init_rc = wubu_init(&m, &cfg, 0x1234ABCDULL);
    CHECK(init_rc == 0, "wiring model init");
    if (init_rc != 0) return;

    uint8_t corpus[2048];
    size_t len = hermetic_corpus_fill(corpus, sizeof(corpus));
    WuBuBallLinsep bl;
    int fit_rc = wubu_shell_router_fit(&m, corpus, len, 1024u, &bl);
    CHECK(fit_rc == 0, "fit shell router from text");
    if (fit_rc == 0) {
        WuBuConfig on_cfg = cfg;
        on_cfg.shell_router = 1u;
        on_cfg.shell_router_bias = 1.0f;
        WuBuModel m_on = m;
        m_on.cfg = on_cfg;

        WuBuState off_st, on_st;
        CHECK(wubu_state_init(&off_st, &cfg) == 0, "off state init");
        CHECK(wubu_state_init(&on_st, &on_cfg) == 0, "on state init");
        CHECK(wubu_state_install_shell_router(&on_st, &bl) == 0,
              "install fitted router into live state");

        float loff[WUBU_MODEL_MAX_VOCAB];
        float lon[WUBU_MODEL_MAX_VOCAB];
        double max_diff = 0.0;
        wubu_model_shell_router_reset_counters();
        for (size_t i = 0u; i < 16u; ++i) {
            uint8_t tok = corpus[i];
            wubu_step_token(&m, &off_st, tok, loff);
            wubu_step_token(&m_on, &on_st, tok, lon);
            for (size_t v = 0u; v < 256u; ++v) {
                double d = fabs((double)lon[v] - (double)loff[v]);
                if (d > max_diff) max_diff = d;
            }
        }
        CHECK(max_diff > 1e-6,
              "enabled shell router changes live logits (max_diff=%.6f)", max_diff);
        CHECK(wubu_model_shell_router_hits() > 0u,
              "fitted table is counted as applied by the live path (hits=%llu)",
              (unsigned long long)wubu_model_shell_router_hits());
        wubu_state_free(&off_st);
        wubu_state_free(&on_st);
        wubu_ball_linsep_free(&bl);
    }
    wubu_free(&m);
}

/* Opt-in pinned real-checkpoint benchmark.  Never part of the hermetic gate:
 * set WUBU_LINSEP_CKPT (and optionally WUBU_LINSEP_TEXT) to run it. */
static void test_real_checkpoint_optin(void)
{
    const char *ckpt = getenv("WUBU_LINSEP_CKPT");
    if (!ckpt || !ckpt[0]) {
        printf("[Test 10] pinned real-checkpoint benchmark not configured "
               "(set WUBU_LINSEP_CKPT); hermetic coverage ran in Test 6\n");
        return;
    }
    printf("[Test 10] pinned real-checkpoint benchmark: %s\n", ckpt);
    const char *text_path = getenv("WUBU_LINSEP_TEXT");
    if (!text_path || !text_path[0]) text_path = "docs/TRAINING_DIVERSIFICATION_DESIGN.md";

    size_t text_len = 0u;
    uint8_t *text = real_read_file(text_path, &text_len);
    if (!text || text_len < 4096u) {
        CHECK(0, "pinned benchmark text %s readable and >=4096 bytes", text_path);
        free(text);
        return;
    }

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_load(&m, ckpt) != 0) {
        CHECK(0, "pinned checkpoint load %s", ckpt);
        free(text);
        return;
    }

    RealEmbeddingSummary r = real_measure_embeddings(&m, text, text_len, 8192u);
    CHECK(r.ok, "pinned real-embedding measurement completed");
    if (r.ok) {
        size_t roster = (size_t)r.correct_cls;
        printf("METRIC ball_linsep_real_model_byte_acc=%.6f\n",
               (double)r.correct_byte / (double)r.n_test);
        printf("METRIC ball_linsep_real_model_class_acc=%.6f\n",
               (double)r.correct_cls / (double)r.n_test);
        printf("METRIC ball_linsep_real_raw_centroid_acc=%.6f\n",
               (double)r.raw_acc / (double)r.n_test);
        printf("METRIC ball_linsep_real_ball_centroid_acc=%.6f\n",
               (double)r.ball_acc / (double)r.n_test);
        printf("METRIC ball_linsep_real_classifier_acc=%.6f\n",
               (double)r.bl_correct / (double)r.n_test);
        printf("METRIC ball_linsep_real_majority_acc=%.6f\n",
               (double)r.majority_n / (double)r.n_test);
        printf("METRIC ball_linsep_real_distinct_pred_classes=%zu\n", r.distinct_pred);
        printf("METRIC ball_linsep_real_tokens=%zu train=%zu test=%zu\n",
               r.n_total, r.n_train, r.n_test);
        printf("METRIC ball_linsep_real_max_bn2=%.6f c=%.6f\n", r.max_bn2, r.c_curv);
        printf("METRIC ball_linsep_real_router_full_ns_per_tok=%.1f\n", r.full_ns);
        printf("METRIC ball_linsep_real_router_classify_cpu_ns_per_tok=%.1f\n",
               r.classify_cpu_ns);
        printf("METRIC ball_linsep_real_model_ns_per_tok=%.1f\n", r.model_ns);
        printf("METRIC ball_linsep_real_router_resident_bytes=%zu params=%zu\n",
               r.router_resident, r.router_params);
        printf("METRIC ball_linsep_real_seed_bytes=%d\n", r.seed_len);
        printf("METRIC ball_linsep_real_seed_acc_delta=%.6f\n", r.seed_acc_delta);
        printf("METRIC ball_linsep_real_params_total=%zu\n", m.n_params);
        printf("METRIC ball_linsep_real_ckpt_step=%llu ckpt_tokens=%llu\n",
               (unsigned long long)m.step, (unsigned long long)m.tokens_seen);

        /* Collapse guard instead of baking in one snapshot's negative result. */
        CHECK(r.distinct_pred >= 2u,
              "real scorer does not collapse to a constant class (%zu distinct)",
              r.distinct_pred);
        CHECK((double)r.bl_correct / (double)r.n_test >= 0.20,
              "real scorer stays above collapse floor (acc=%.4f)",
              (double)r.bl_correct / (double)r.n_test);
        CHECK(r.seed_len > 0, "real 4-class seed packs (%d bytes)", r.seed_len);
        CHECK(r.seed_acc_delta <= 0.02,
              "real packed seed matches full table within 2pp (delta=%.6f)",
              r.seed_acc_delta);
        CHECK(r.full_ns + 1e-6 >= r.classify_cpu_ns,
              "real full router latency includes exp-map (%.1f >= %.1f)",
              r.full_ns, r.classify_cpu_ns);
        printf("METRIC ball_linsep_real_pareto_win=%d\n",
               wubu_ball_linsep_pareto_win(
                   (double)r.bl_correct / (double)r.n_test,
                   (double)r.correct_cls / (double)r.n_test,
                   r.full_ns, r.model_ns,
                   r.router_resident, m.n_params * sizeof(float)) ? 1 : 0);
        (void)roster;
    }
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
    test_hermetic_real_embeddings();
    test_seed_capacity();
    test_pareto_helper();
    test_shell_router_live_wiring();
    test_real_checkpoint_optin();
    printf("\nball_linsep: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

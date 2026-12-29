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
#include "wubu_sphere_layers.h"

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
    test_sphere_layers();
    printf("\nball_linsep: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

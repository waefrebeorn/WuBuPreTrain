#include "wubu_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static double softplus_ref(double x)
{
    if (x > 25.0) return x;
    if (x < -25.0) return exp(x);
    return log1p(exp(x));
}

static double floor_ref(const WuBuConfig *cfg, uint32_t l)
{
    double base = cfg->c_min_base > 0.0f ? (double)cfg->c_min_base : 0.05;
    double ratio = cfg->c_min_ratio > 0.0f ? (double)cfg->c_min_ratio : 1.6180339887498949;
    return base * pow(ratio, (double)l);
}

static double obj_from_c(const WuBuConfig *cfg, const double *c, uint32_t L, uint64_t step)
{
    return wubu_shell_curvature_objective(cfg, c, NULL, L, step);
}

static double obj_from_alpha(const WuBuConfig *cfg, const double *alpha, uint32_t L, uint64_t step)
{
    double c[WUBU_MODEL_MAX_LAYERS];
    for (uint32_t l = 0; l < L; l++) c[l] = softplus_ref(alpha[l]) + floor_ref(cfg, l);
    return wubu_shell_curvature_objective(cfg, c, NULL, L, step);
}

static void test_shell_init_and_floor(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    const double phi = 1.6180339887498949;
    cfg.c_min_base = 0.05f;
    cfg.c_min_ratio = (float)phi;
    cfg.shell_scale = (float)phi;

    double max_err = 0.0;
    int floor_ok = 1;
    for (uint32_t l = 0; l < 4u; l++) {
        double ci = wubu_shell_curvature_init(&cfg, l);
        double expect = 2.0 * (double)cfg.c_min_base * pow(phi, (double)l);
        double fl = floor_ref(&cfg, l);
        if (ci < fl - 1e-12) floor_ok = 0;
        double e = fabs(ci - expect);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-6, "shell init ladder err %.3e", max_err);
    CHECK(floor_ok, "shell init fell below the layer curvature floor");

    /* Off (shell_scale == 1.0) reproduces the legacy 2*floor ladder. */
    WuBuConfig off = cfg;
    off.shell_scale = 1.0f;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &off, 42u) == 0, "wubu_init default failed");
    double off_err = 0.0;
    for (uint32_t l = 0; l < m.cfg.n_layers; l++) {
        double e = fabs(wubu_layer_curvature(&m, l) - 2.0 * floor_ref(&off, l));
        if (e > off_err) off_err = e;
    }
    CHECK(off_err < 1e-5, "off ladder drifted from 2*floor: %.3e", off_err);
    wubu_free(&m);
}

static void test_objective_fd(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    const double phi = 1.6180339887498949;
    cfg.c_min_base = 0.05f;
    cfg.c_min_ratio = (float)phi;
    cfg.shell_scale = (float)phi;
    cfg.shell_spread_lambda = 0.25f;
    cfg.shell_schedule_warmup = 10u;
    cfg.shell_schedule_decay = 0.002f;
    const uint32_t L = 4u;
    const uint64_t step = 100u;

    double alphas[4] = { -0.7, -0.2, 0.3, 0.9 };
    double curv[4], grad_c[4];
    for (uint32_t l = 0; l < L; l++)
        curv[l] = softplus_ref(alphas[l]) + floor_ref(&cfg, l);
    double val = wubu_shell_curvature_objective(&cfg, curv, grad_c, L, step);
    CHECK(isfinite(val) && val > 0.0, "shell objective not finite: %f", val);

    const double h = 1e-6;
    double max_c_err = 0.0, max_a_err = 0.0;
    for (uint32_t l = 0; l < L; l++) {
        double cp[4], cm[4];
        memcpy(cp, curv, sizeof(cp)); memcpy(cm, curv, sizeof(cm));
        cp[l] += h; cm[l] -= h;
        double g = (obj_from_c(&cfg, cp, L, step) - obj_from_c(&cfg, cm, L, step)) / (2.0 * h);
        double e = fabs(g - grad_c[l]);
        if (e > max_c_err) max_c_err = e;

        double ap[4], am[4];
        memcpy(ap, alphas, sizeof(ap)); memcpy(am, alphas, sizeof(am));
        ap[l] += h; am[l] -= h;
        double ga = (obj_from_alpha(&cfg, ap, L, step) - obj_from_alpha(&cfg, am, L, step)) / (2.0 * h);
        double analytic = grad_c[l] / (1.0 + exp(-alphas[l]));
        double ea = fabs(ga - analytic);
        if (ea > max_a_err) max_a_err = ea;
    }
    CHECK(max_c_err < 1e-5, "shell objective grad_c fd err %.3e", max_c_err);
    CHECK(max_a_err < 1e-5, "shell objective alpha chain err %.3e", max_a_err);
}

static void test_model_wiring_grad_and_ckpt(void)
{
    WuBuConfig base = wubu_preset(WUBU_SCALE_TINY);
    base.ctx_len = 16u;
    base.c_min_base = 0.05f;
    base.c_min_ratio = 1.6180339887498949f;
    base.shell_scale = 1.6180339887498949f;
    base.shell_spread_lambda = 0.0f;
    base.shell_schedule_warmup = 0u;
    base.shell_schedule_decay = 0.0f;
    WuBuConfig arm_obj = base;
    arm_obj.shell_spread_lambda = 10.0f;

    WuBuModel m0, m1;
    memset(&m0, 0, sizeof(m0));
    memset(&m1, 0, sizeof(m1));
    CHECK(wubu_init(&m0, &base, 42u) == 0, "wubu_init control failed");
    CHECK(wubu_init(&m1, &arm_obj, 42u) == 0, "wubu_init shell arm failed");

    const char *txt = "the quick brown fox jumps over the lazy dog.";
    const size_t L = m1.cfg.n_layers;
    size_t same = 1;
    for (size_t i = 0; i < m0.n_params; i++)
        if (m0.params[i] != m1.params[i]) same = 0;
    CHECK(same, "seeded init differs between control and arm (objective is not params)");

    /* Move the per-shell alpha_c away from the schedule target so that the
     * objective gradient is non-zero. */
    for (size_t l = 0; l < L; l++) {
        const size_t idx = m1.off_layers + l * m1.layer_stride + m1.lo_alpha_c;
        const float delta = (l % 2u == 0u) ? 3.0f : -1.0f;
        m0.params[idx] += delta;
        m1.params[idx] += delta;
    }

    /* Live path: the objective gradient is injected inside apply_optimizer_update,
     * which is exercised through wubu_adapt_online.  Starting from identical
     * parameters, the only difference between the control and the arm is the
     * objective; after a short adaptation the arm's shell curvatures must sit
     * much closer to the schedule target than the control's. */
    double curv_init[WUBU_MODEL_MAX_LAYERS];
    for (size_t l = 0; l < L; l++) curv_init[l] = wubu_layer_curvature(&m1, (uint32_t)l);
    const double obj_init = wubu_shell_curvature_objective(&arm_obj, curv_init, NULL,
                                                           (uint32_t)L, 0u);
    CHECK(obj_init > 1.0, "objective at the perturbed init is too small (%.3e)", obj_init);

    double b0a = 0.0, b0b = 0.0, b1a = 0.0, b1b = 0.0, bn0 = 0.0, bn1 = 0.0;
    const double lr = 1e-2;
    const int steps = 20;
    for (int s = 0; s < steps; s++) {
        CHECK(wubu_adapt_online(&m0, (const uint8_t *)txt, strlen(txt), 1, lr,
                                &b0a, &b0b, &bn0) == 0, "control adapt_online failed");
        CHECK(wubu_adapt_online(&m1, (const uint8_t *)txt, strlen(txt), 1, lr,
                                &b1a, &b1b, &bn1) == 0, "shell adapt_online failed");
    }
    CHECK(bn0 < 0.95 && bn1 < 0.95, "max_bn2 exceeded 0.95 (%.4f, %.4f)", bn0, bn1);

    double curv_ctl[WUBU_MODEL_MAX_LAYERS], curv_arm[WUBU_MODEL_MAX_LAYERS];
    for (size_t l = 0; l < L; l++) {
        curv_ctl[l] = wubu_layer_curvature(&m0, (uint32_t)l);
        curv_arm[l] = wubu_layer_curvature(&m1, (uint32_t)l);
    }
    const double obj_ctl = wubu_shell_curvature_objective(&arm_obj, curv_ctl, NULL,
                                                          (uint32_t)L, (uint64_t)steps);
    const double obj_arm = wubu_shell_curvature_objective(&arm_obj, curv_arm, NULL,
                                                          (uint32_t)L, (uint64_t)steps);
    CHECK(obj_arm < 0.95 * obj_ctl,
          "live path did not apply the shell objective gradient (arm=%.4f ctl=%.4f init=%.4f)",
          obj_arm, obj_ctl, obj_init);
    CHECK(obj_arm < obj_init,
          "shell objective did not decrease (arm=%.4f init=%.4f)", obj_arm, obj_init);

    CHECK(m1.cfg.shell_scale == arm_obj.shell_scale &&
          m1.cfg.shell_spread_lambda == arm_obj.shell_spread_lambda,
          "shell config not preserved on model");

    const char *path = "/tmp/wubu_shell_curv_test.wubu";
    remove(path);
    CHECK(wubu_save(&m1, path, false) == 0, "wubu_save failed");
    WuBuModel loaded;
    memset(&loaded, 0, sizeof(loaded));
    CHECK(wubu_load(&loaded, path) == 0, "wubu_load failed");
    CHECK(loaded.cfg.shell_scale == arm_obj.shell_scale &&
          loaded.cfg.shell_spread_lambda == arm_obj.shell_spread_lambda &&
          loaded.cfg.shell_schedule_warmup == arm_obj.shell_schedule_warmup &&
          loaded.cfg.shell_schedule_decay == arm_obj.shell_schedule_decay,
          "checkpoint did not preserve shell metadata");
    remove(path);

    wubu_free(&loaded);
    wubu_free(&m0);
    wubu_free(&m1);
}

static void test_fingerprint_hashes_objective(void)
{
    WuBuConfig base = wubu_preset(WUBU_SCALE_TINY);
    CHECK(base.shell_scale != 1.0f,
          "all-on preset must enable the golden shell scale");
    CHECK(base.shell_spread_lambda > 0.0f,
          "all-on preset must enable the shell spread/floor objective");
    const uint64_t h_base = wubu_config_fingerprint(&base);

    WuBuConfig spread = base;
    spread.shell_spread_lambda = base.shell_spread_lambda + 1.0f;
    CHECK(wubu_config_fingerprint(&spread) != h_base,
          "fingerprint omits shell_spread_lambda when shell_scale is default");

    WuBuConfig warm = base;
    warm.shell_schedule_warmup = 10u;
    CHECK(wubu_config_fingerprint(&warm) != h_base,
          "fingerprint omits shell_schedule_warmup when shell_scale is default");

    WuBuConfig decay = base;
    decay.shell_schedule_decay = 0.002f;
    CHECK(wubu_config_fingerprint(&decay) != h_base,
          "fingerprint omits shell_schedule_decay when shell_scale is default");

    WuBuConfig both = spread;
    both.shell_schedule_warmup = 10u;
    CHECK(wubu_config_fingerprint(&both) != wubu_config_fingerprint(&spread),
          "fingerprint ignores schedule warmup when spread lambda is set");
}

int main(void)
{
    test_shell_init_and_floor();
    test_objective_fd();
    test_model_wiring_grad_and_ckpt();
    test_fingerprint_hashes_objective();
    printf("shell_curvature tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

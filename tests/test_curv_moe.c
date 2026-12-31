/*
 * tests/test_curv_moe.c -- numeric checks for the mixture-of-curvature experts.
 *
 * 1. Central finite-difference gradient check (MiCE + Euclidean-MoE control)
 *    over expert weights, router prototypes, expert curvatures and both inputs.
 * 2. Dropless routing invariant: every token receives exactly top_k distinct
 *    experts, dropped_tokens == 0.
 * 3. Auxiliary-loss-free load balancing drives a skewed router back inside
 *    the [0.5/E, 2.0/E] uniform-load band.
 */
#include "wubu_curv_moe.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s (%s:%d)\n", msg, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t rng_next(void)
{
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double rng_u(void) { return ((double)(rng_next() >> 11) + 0.5) / 9007199254740992.0; }
static double rng_n(void)
{
    double u1 = rng_u(), u2 = rng_u();
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

#define TEST_D 5u
#define TEST_F 4u
#define TEST_E 3u
#define TEST_K 2u
#define TEST_T 6u

typedef struct {
    float w_gate[TEST_E * TEST_F * TEST_D];
    float w_up[TEST_E * TEST_F * TEST_D];
    float w_down[TEST_E * TEST_D * TEST_F];
    float proto[TEST_E * TEST_D];
    float curv_raw[TEST_E];
    double g_w_gate[TEST_E * TEST_F * TEST_D];
    double g_w_up[TEST_E * TEST_F * TEST_D];
    double g_w_down[TEST_E * TEST_D * TEST_F];
    double g_proto[TEST_E * TEST_D];
    double g_curv_raw[TEST_E];
} Params;

static Params g_p;
static float g_h[TEST_T * TEST_D];
static float g_x[TEST_T * TEST_D];
static float g_obj[TEST_T * TEST_D];
static float g_out[TEST_T * TEST_D];

static void fill_params(void)
{
    for (size_t i = 0; i < TEST_E * TEST_F * TEST_D; i++) {
        g_p.w_gate[i] = (float)(rng_n() * 0.3);
        g_p.w_up[i]   = (float)(rng_n() * 0.3);
    }
    for (size_t i = 0; i < TEST_E * TEST_D * TEST_F; i++)
        g_p.w_down[i] = (float)(rng_n() * 0.3);
    for (size_t i = 0; i < TEST_E * TEST_D; i++)
        g_p.proto[i] = (float)(rng_n() * 0.25);
    for (uint32_t e = 0; e < TEST_E; e++)
        g_p.curv_raw[e] = (float)(-1.5 + 0.6 * (double)e + 0.15 * rng_n());
    for (size_t t = 0; t < TEST_T; t++) {
        double scale = (t + 1 < TEST_T / 2) ? 0.20 : 0.40; /* inside the c_l=0.5 ball */
        for (uint32_t d = 0; d < TEST_D; d++) {
            g_h[t * TEST_D + d] = (float)(rng_n() * scale);
            g_x[t * TEST_D + d] = (float)(rng_n());
            g_obj[t * TEST_D + d] = (float)(rng_n());
        }
    }
    memset(g_p.g_w_gate, 0, sizeof(g_p.g_w_gate));
    memset(g_p.g_w_up, 0, sizeof(g_p.g_w_up));
    memset(g_p.g_w_down, 0, sizeof(g_p.g_w_down));
    memset(g_p.g_proto, 0, sizeof(g_p.g_proto));
    memset(g_p.g_curv_raw, 0, sizeof(g_p.g_curv_raw));
}

static void cfg_fill(WuBuCurvMoECfg *cfg, uint32_t euclid)
{
    wubu_curv_moe_cfg_default(cfg);
    cfg->n_experts = TEST_E;
    cfg->top_k = TEST_K;
    cfg->dim = TEST_D;
    cfg->hidden = TEST_F;
    cfg->euclid = euclid;
    cfg->layer_curv = 0.5;
    cfg->curv_floor = 0.05;
    cfg->ball_limit = 0.90;
    cfg->temperature = 1.0;
    cfg->balance = 0.0;
    cfg->eps = 1e-6;
}

static void params_view(WuBuCurvMoEParams *p)
{
    p->w_gate = g_p.w_gate;
    p->w_up = g_p.w_up;
    p->w_down = g_p.w_down;
    p->proto = g_p.proto;
    p->curv_raw = g_p.curv_raw;
    p->g_w_gate = g_p.g_w_gate;
    p->g_w_up = g_p.g_w_up;
    p->g_w_down = g_p.g_w_down;
    p->g_proto = g_p.g_proto;
    p->g_curv_raw = g_p.g_curv_raw;
}

static double objective(const WuBuCurvMoECfg *cfg)
{
    WuBuCurvMoEParams p;
    params_view(&p);
    WuBuCurvMoECache *cache = NULL;
    if (wubu_curv_moe_forward(cfg, &p, g_h, g_x, TEST_T, g_out, &cache) != 0) return NAN;
    double s = 0.0;
    for (size_t i = 0; i < TEST_T * TEST_D; i++) s += (double)g_out[i] * (double)g_obj[i];
    s += wubu_curv_moe_aux_loss(cache);   /* objective includes the load-balance loss */
    wubu_curv_moe_cache_free(cache);
    return s;
}

static int selection_equal(const uint32_t *a, const uint32_t *b, size_t n)
{
    for (size_t i = 0; i < n; i++) if (a[i] != b[i]) return 0;
    return 1;
}

static size_t selection_of(const WuBuCurvMoECfg *cfg, uint32_t *sel)
{
    WuBuCurvMoEParams p;
    params_view(&p);
    WuBuCurvMoECache *cache = NULL;
    if (wubu_curv_moe_forward(cfg, &p, g_h, g_x, TEST_T, g_out, &cache) != 0) return 0;
    size_t n = wubu_curv_moe_selection(cache, sel, TEST_T * TEST_K);
    wubu_curv_moe_cache_free(cache);
    return n;
}

static double max_rel = 0.0;
static size_t skipped_flips = 0;

static void check_entry(const char *name, float *arr, double *grad, size_t idx,
                        const WuBuCurvMoECfg *cfg, double eps)
{
    uint32_t s0[TEST_T * TEST_K], s1[TEST_T * TEST_K];
    selection_of(cfg, s0);
    float orig = arr[idx];
    arr[idx] = (float)((double)orig - eps);
    double lm = objective(cfg);
    selection_of(cfg, s1);
    int flipped = !selection_equal(s0, s1, TEST_T * TEST_K);
    arr[idx] = (float)((double)orig + eps);
    double lp = objective(cfg);
    selection_of(cfg, s1);
    if (!selection_equal(s0, s1, TEST_T * TEST_K)) flipped = 1;
    arr[idx] = orig;
    if (flipped) { skipped_flips++; return; }
    double num = (lp - lm) / (2.0 * eps);
    double ana = grad[idx];
    double denom = fabs(num) + fabs(ana) + 1e-8;
    double rel = fabs(num - ana) / denom;
    if (rel > max_rel) max_rel = rel;
    if (rel > 2e-2 && (fabs(num) > 1e-6 || fabs(ana) > 1e-6)) {
        /* convergence probe: rerun the finite difference at other step sizes */
        for (double e2 = eps * 0.1; e2 <= eps * 100.0; e2 *= 10.0) {
            arr[idx] = (float)((double)orig + e2);
            double a = objective(cfg);
            arr[idx] = (float)((double)orig - e2);
            double b = objective(cfg);
            printf("  probe eps=%.1e num=%.8g\n", e2, (a - b) / (2.0 * e2));
        }
        arr[idx] = orig;
        printf("FAIL %s[%zu] num=%.8g ana=%.8g rel=%.3g flipped=%d\n",
               name, idx, num, ana, rel, flipped);
        CHECK(0, "finite-difference gradient mismatch");
    }
}

static void check_grads(uint32_t euclid)
{
    WuBuCurvMoECfg cfg;
    cfg_fill(&cfg, euclid);
    fill_params();
    WuBuCurvMoEParams p;
    params_view(&p);
    WuBuCurvMoECache *cache = NULL;
    CHECK(wubu_curv_moe_forward(&cfg, &p, g_h, g_x, TEST_T, g_out, &cache) == 0,
          "forward");
    float dh[TEST_T * TEST_D], dx[TEST_T * TEST_D];
    memset(dh, 0, sizeof(dh));
    memset(dx, 0, sizeof(dx));
    CHECK(wubu_curv_moe_backward(&cfg, &p, cache, g_obj, dh, dx) == 0, "backward");
    CHECK(wubu_curv_moe_dropped(cache) == 0 &&
          wubu_curv_moe_assignments(cache) == (uint64_t)TEST_T * TEST_K,
          "dropless invariant");
    uint64_t loads[TEST_E];
    wubu_curv_moe_loads(cache, loads, TEST_E);
    uint64_t total = 0;
    for (uint32_t e = 0; e < TEST_E; e++) total += loads[e];
    CHECK(total == (uint64_t)TEST_T * TEST_K, "load accounting");
    wubu_curv_moe_cache_free(cache);

    max_rel = 0.0;
    const double eps = 1e-2;
    for (size_t i = 0; i < TEST_E * TEST_F * TEST_D; i += 7) {
        check_entry("w_gate", g_p.w_gate, g_p.g_w_gate, i, &cfg, eps);
        check_entry("w_up", g_p.w_up, g_p.g_w_up, i, &cfg, eps);
    }
    for (size_t i = 0; i < TEST_E * TEST_D * TEST_F; i += 5)
        check_entry("w_down", g_p.w_down, g_p.g_w_down, i, &cfg, eps);
    for (size_t i = 0; i < TEST_E * TEST_D; i += 3)
        check_entry("proto", g_p.proto, g_p.g_proto, i, &cfg, eps);
    if (!euclid) {
        for (uint32_t e = 0; e < TEST_E; e++) {
            uint32_t s0[TEST_T * TEST_K], s1[TEST_T * TEST_K];
            selection_of(&cfg, s0);
            float orig = g_p.curv_raw[e];
            g_p.curv_raw[e] = (float)((double)orig - eps);
            double lm = objective(&cfg);
            selection_of(&cfg, s1);
            int flipped = !selection_equal(s0, s1, TEST_T * TEST_K);
            g_p.curv_raw[e] = (float)((double)orig + eps);
            double lp = objective(&cfg);
            selection_of(&cfg, s1);
            if (!selection_equal(s0, s1, TEST_T * TEST_K)) flipped = 1;
            g_p.curv_raw[e] = orig;
            if (flipped) { skipped_flips++; continue; }
            double num = (lp - lm) / (2.0 * eps);
            double ana = g_p.g_curv_raw[e];
            double rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-8);
            if (rel > max_rel) max_rel = rel;
            if (rel > 2e-2 && (fabs(num) > 1e-6 || fabs(ana) > 1e-6)) {
                printf("FAIL curv_raw[%u] num=%.8g ana=%.8g rel=%.3g\n", e, num, ana, rel);
                CHECK(0, "curv_raw gradient mismatch");
            }
        }
    }
    /* input gradients */
    for (size_t i = 0; i < TEST_T * TEST_D; i += 4) {
        float orig = g_h[i];
        g_h[i] = (float)((double)orig + eps);
        double lp = objective(&cfg);
        g_h[i] = (float)((double)orig - eps);
        double lm = objective(&cfg);
        g_h[i] = orig;
        double num = (lp - lm) / (2.0 * eps);
        double ana = dh[i];
        double rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-8);
        if (rel > max_rel) max_rel = rel;
        if (rel > 2e-2 && (fabs(num) > 1e-6 || fabs(ana) > 1e-6)) {
            printf("FAIL d_h[%zu] num=%.8g ana=%.8g rel=%.3g\n", i, num, ana, rel);
            CHECK(0, "d_h gradient mismatch");
        }
    }
    for (size_t i = 0; i < TEST_T * TEST_D; i += 4) {
        float orig = g_x[i];
        g_x[i] = (float)((double)orig + eps);
        double lp = objective(&cfg);
        g_x[i] = (float)((double)orig - eps);
        double lm = objective(&cfg);
        g_x[i] = orig;
        double num = (lp - lm) / (2.0 * eps);
        double ana = dx[i];
        double rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-8);
        if (rel > max_rel) max_rel = rel;
        if (rel > 2e-2 && (fabs(num) > 1e-6 || fabs(ana) > 1e-6)) {
            printf("FAIL d_x[%zu] num=%.8g ana=%.8g rel=%.3g\n", i, num, ana, rel);
            CHECK(0, "d_x gradient mismatch");
        }
    }
    printf("grad_check euclid=%u max_rel=%.3g skipped_flips=%zu\n",
           euclid, max_rel, skipped_flips);
}

static void check_load_balance(void)
{
    WuBuCurvMoECfg cfg;
    cfg_fill(&cfg, 0u);
    cfg.balance = 0.0;            /* rely on the bias update alone */
    cfg.bias_rate = 0.05;
    cfg.bias_clamp = 2.0;
    cfg.update_bias = 1;
    double bias[TEST_E];
    memset(bias, 0, sizeof(bias));
    cfg.bias = bias;
    fill_params();
    /* skew: every token sits next to expert 0 but tokens differ slightly */
    for (size_t t = 0; t < TEST_T; t++)
        for (uint32_t d = 0; d < TEST_D; d++)
            g_h[t * TEST_D + d] = (float)(g_p.proto[d] + 0.01 * rng_n());
    WuBuCurvMoEParams p;
    params_view(&p);
    uint64_t loads[TEST_E];
    for (int step = 0; step < 200; step++) {
        WuBuCurvMoECache *cache = NULL;
        CHECK(wubu_curv_moe_forward(&cfg, &p, g_h, g_x, TEST_T, g_out, &cache) == 0,
              "balance forward");
        wubu_curv_moe_loads(cache, loads, TEST_E);
        wubu_curv_moe_cache_free(cache);
        if (step == 0) printf("skew loads before: %llu %llu %llu\n",
                              (unsigned long long)loads[0],
                              (unsigned long long)loads[1],
                              (unsigned long long)loads[2]);
    }
    double per = (double)(TEST_T * TEST_K) / (double)TEST_E;
    printf("balanced loads after: %llu %llu %llu (uniform=%.2f)\n",
           (unsigned long long)loads[0], (unsigned long long)loads[1],
           (unsigned long long)loads[2], per);
    for (uint32_t e = 0; e < TEST_E; e++) {
        if ((double)loads[e] < 0.5 * per || (double)loads[e] > 2.0 * per) {
            printf("FAIL load balance e=%u load=%llu target=%.2f\n", e,
                   (unsigned long long)loads[e], per);
            CHECK(0, "load balance out of band");
        }
    }
}

int main(void)
{
    check_grads(0u);
    check_grads(1u);
    check_load_balance();
    printf("PASS test_curv_moe\n");
    return 0;
}

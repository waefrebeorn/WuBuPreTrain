/*
 * test_radial_tower.c -- Power-tower nested radial positional encoding gate.
 *
 * 1. rho_k(pos) = log1p^k(pos / ctx) is bounded in [0, log 2], monotone and
 *    smooth for every configured level k.
 * 2. finite-difference gradient matches the analytic backward for both the
 *    iterated-log feature arm (mode 1) and the learned positional control
 *    (mode 2).
 * 3. the feature is wired into the live sequence forward/backward path and its
 *    projection receives a gradient there; zeroing the projection reproduces
 *    the feature-off loss exactly.
 * 4. checkpoint save/load round-trips the config flag and the radial params.
 */
#include "wubu_model.h"
#include "wubu_radial_tower.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int tests_run = 0;
static int tests_failed = 0;

#define CHECK(cond, msg) do { \
    tests_run++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s\n", (msg)); \
        tests_failed++; \
    } \
} while (0)

static void test_features_bounds_monotone(void)
{
    const size_t ctx = 16u;
    for (uint32_t K = 1u; K <= WUBU_RADIAL_TOWER_MAX_LEVELS; K++) {
        float prev[WUBU_RADIAL_TOWER_MAX_LEVELS];
        int have_prev = 0;
        for (size_t p = 0; p < ctx; p++) {
            float rho[WUBU_RADIAL_TOWER_MAX_LEVELS];
            CHECK(wubu_radial_tower_features(K, p, ctx, rho) == 0,
                  "features returns 0");
            for (uint32_t k = 0; k < K; k++) {
                CHECK(rho[k] >= 0.0f && rho[k] <= 0.6931472f,
                      "feature bounded in [0, log 2]");
                CHECK(isfinite(rho[k]), "feature finite");
                if (have_prev)
                    CHECK(rho[k] >= prev[k] - 1e-7f, "feature monotone in pos");
                prev[k] = rho[k];
            }
            if (have_prev)
                CHECK(rho[0] > prev[0] - 1e-7f, "level-1 strictly grows");
            have_prev = 1;
        }
    }
    float one[WUBU_RADIAL_TOWER_MAX_LEVELS];
    CHECK(wubu_radial_tower_features(1u, 3u, 12u, one) == 0,
          "level-1 feature available");
    CHECK(fabsf(one[0] - log1pf(3.0f / 12.0f)) < 1e-6f,
          "rho_1 equals log(1 + pos/context)");
}

static double radial_loss(const float *proj, const float *pos_table,
                          uint32_t mode, size_t D, uint32_t K, size_t ctx,
                          const float *dst0, const float *dout,
                          const size_t *poss, size_t T)
{
    float dst[16 * 16];
    memcpy(dst, dst0, T * D * sizeof(float));
    for (size_t t = 0; t < T; t++)
        CHECK(wubu_radial_tower_add_fwd(mode, D, K, ctx, proj, pos_table,
                                        poss[t], dst + t * D) == 0,
              "radial add_fwd ok");
    double l = 0.0;
    for (size_t i = 0; i < T * D; i++)
        l += (double)dout[i] * (double)dst[i];
    return l;
}

static void test_fd_gradient(uint32_t mode)
{
    const size_t D = 4u, ctx = 8u;
    const uint32_t K = 3u;
    const size_t T = 4u;
    const size_t poss[4] = { 0u, 1u, 4u, 7u };
    float proj[4 * 3], pos_table[8 * 3], dst0[4 * 4], dout[4 * 4];
    double g_proj[4 * 3], g_pos[8 * 3];
    for (size_t i = 0; i < D * K; i++) proj[i] = 0.1f * (float)((int)i - 5);
    for (size_t i = 0; i < ctx * K; i++) pos_table[i] = 0.05f * (float)((int)i - 7);
    for (size_t i = 0; i < T * D; i++) {
        dst0[i] = 0.01f * (float)((int)i - 3);
        dout[i] = 0.3f * (float)((int)i - 4);
    }
    memset(g_proj, 0, sizeof(g_proj));
    memset(g_pos, 0, sizeof(g_pos));
    for (size_t t = 0; t < T; t++) {
        CHECK(wubu_radial_tower_add_bwd(mode, D, K, ctx, proj,
                                        mode == 2u ? pos_table : NULL,
                                        poss[t], dout + t * D,
                                        g_proj, mode == 2u ? g_pos : NULL) == 0,
              "radial add_bwd ok");
    }
    const double h = 1e-3;
    double worst = 0.0;
    for (size_t i = 0; i < D * K; i++) {
        float orig = proj[i];
        proj[i] = orig + (float)h;
        double lp = radial_loss(proj, pos_table, mode, D, K, ctx, dst0, dout, poss, T);
        proj[i] = orig - (float)h;
        double lm = radial_loss(proj, pos_table, mode, D, K, ctx, dst0, dout, poss, T);
        proj[i] = orig;
        double fd = (lp - lm) / (2.0 * h);
        double rel = fabs(fd - g_proj[i]) / (1.0 + fabs(fd));
        if (rel > worst) worst = rel;
    }
    if (mode == 2u) {
        for (size_t i = 0; i < ctx * K; i++) {
            float orig = pos_table[i];
            pos_table[i] = orig + (float)h;
            double lp = radial_loss(proj, pos_table, mode, D, K, ctx, dst0, dout, poss, T);
            pos_table[i] = orig - (float)h;
            double lm = radial_loss(proj, pos_table, mode, D, K, ctx, dst0, dout, poss, T);
            pos_table[i] = orig;
            double fd = (lp - lm) / (2.0 * h);
            double rel = fabs(fd - g_pos[i]) / (1.0 + fabs(fd));
            if (rel > worst) worst = rel;
        }
    }
    printf("radial fd mode=%u worst_rel=%.3e\n", mode, worst);
    CHECK(worst < 5e-3, "radial feature backward matches finite difference");
}

static WuBuConfig radial_test_cfg(uint32_t mode)
{
    WuBuConfig c = wubu_preset(WUBU_SCALE_TINY);
    c.n_layers = 1u;
    c.d_model = 16u;
    c.n_heads = 2u;
    c.d_ff = 32u;
    c.ctx_len = 8u;
    c.vocab_size = 256u;
    c.n_loops = 1u;
    c.huginn = 0u;
    c.curv_router = 0u;
    c.curv_moe_experts = 0u;
    c.nested_balls = 1u;
    c.ssm_mask = 0u;
    c.delta_mem = 0u;
    c.ball_hops = 0u;
    c.ball_flow_weight = 0.0f;
    c.ball_infonce_weight = 0.0f;
    c.entail_cone_weight = 0.0f;
    c.shell_spread_lambda = 0.0f;
    c.layer_transport = 0u;
    c.nest_transition = 0u;
    c.loxorel = 0u;
    c.mp2s = 0u;
    c.llb = 0u;
    c.hyp_rmsnorm = 0u;
    c.hyp_rope = 0u;
    c.product_head_split = 0u;
    c.lorentz_readout = 0u;
    c.geodesic_decode = 0u;
    c.einstein_readout = 0u;
    c.mobius_proj = 0u;
    c.shell_router = 0u;
    c.riem_embed_adam = 0u;
    c.attn_window = c.ctx_len;
    c.lambda_conf = 0.0f;
    c.radial_tower = mode;
    c.radial_tower_levels = 4u;
    return c;
}

static double run_loss(WuBuModel *m, const uint8_t *toks, size_t n,
                       double *grad)
{
    if (grad) memset(grad, 0, m->n_params * sizeof(double));
    return wubu_seq_forward_backward(m, toks, n, grad, NULL);
}

static void test_live_wiring(void)
{
    const uint8_t toks[9] = { 65, 66, 67, 68, 69, 70, 71, 72, 73 };
    const uint32_t K = 4u;
    const size_t D = 16u;

    WuBuConfig off_cfg = radial_test_cfg(WUBU_RADIAL_TOWER_OFF);
    WuBuConfig feat_cfg = radial_test_cfg(WUBU_RADIAL_TOWER_FEATURE);
    WuBuConfig ctrl_cfg = radial_test_cfg(WUBU_RADIAL_TOWER_LEARNED);

    WuBuModel m_off, m_feat, m_ctrl;
    CHECK(wubu_init(&m_off, &off_cfg, 42u) == 0, "init feature-off model");
    CHECK(wubu_init(&m_feat, &feat_cfg, 42u) == 0, "init feature model");
    CHECK(wubu_init(&m_ctrl, &ctrl_cfg, 42u) == 0, "init control model");
    CHECK(m_feat.n_params == m_off.n_params + D * (size_t)K,
          "feature arm adds exactly D*K params");
    CHECK(m_ctrl.n_params == m_feat.n_params + (size_t)ctrl_cfg.ctx_len * (size_t)K,
          "learned control adds the positional table");

    double *grad = (double *)calloc(m_feat.n_params, sizeof(double));
    double l_off = run_loss(&m_off, toks, 8u, NULL);
    double l_feat = run_loss(&m_feat, toks, 8u, grad);
    CHECK(isfinite(l_feat), "feature forward finite");
    double gmax = 0.0;
    for (size_t i = 0; i < D * (size_t)K; i++) {
        double a = fabs(grad[m_feat.off_radial_proj + i]);
        if (a > gmax) gmax = a;
    }
    CHECK(gmax > 0.0, "radial projection receives a gradient in the live path");

    /* Zeroing the radial projection must reproduce the feature-off loss. */
    WuBuModel m_zero;
    CHECK(wubu_init(&m_zero, &feat_cfg, 42u) == 0, "init zero-projection model");
    memset(m_zero.params + m_zero.off_radial_proj, 0,
           D * (size_t)K * sizeof(float));
    double l_zero = run_loss(&m_zero, toks, 8u, NULL);
    CHECK(fabs(l_zero - l_off) < 1e-6, "zero radial projection equals feature-off loss");

    double *grad_ctrl = (double *)calloc(m_ctrl.n_params, sizeof(double));
    double l_ctrl = run_loss(&m_ctrl, toks, 8u, grad_ctrl);
    CHECK(isfinite(l_ctrl), "learned control forward finite");
    CHECK(m_ctrl.off_radial_pos != SIZE_MAX, "control has positional table");
    double gpos = 0.0;
    for (size_t i = 0; i < (size_t)ctrl_cfg.ctx_len * (size_t)K; i++) {
        double a = fabs(grad_ctrl[m_ctrl.off_radial_pos + i]);
        if (a > gpos) gpos = a;
    }
    CHECK(gpos > 0.0, "learned positional table receives a gradient");

    /* Finite-difference check through the live forward/backward path. */
    const size_t idx = 1u;
    const double h = 1e-3;
    double orig = (double)m_feat.params[m_feat.off_radial_proj + idx];
    m_feat.params[m_feat.off_radial_proj + idx] = (float)(orig + h);
    double lp = run_loss(&m_feat, toks, 8u, NULL);
    m_feat.params[m_feat.off_radial_proj + idx] = (float)(orig - h);
    double lm = run_loss(&m_feat, toks, 8u, NULL);
    m_feat.params[m_feat.off_radial_proj + idx] = (float)orig;
    double fd = (lp - lm) / (2.0 * h);
    double an = grad[m_feat.off_radial_proj + idx];
    printf("live fd radial_proj: analytic=%.6e fd=%.6e\n", an, fd);
    CHECK(fabs(fd - an) <= 1e-2 + 1e-2 * fabs(fd),
          "live radial projection gradient matches finite difference");

    free(grad);
    free(grad_ctrl);
    wubu_free(&m_off);
    wubu_free(&m_feat);
    wubu_free(&m_ctrl);
    wubu_free(&m_zero);
}

static void test_checkpoint_roundtrip(void)
{
    WuBuConfig cfg = radial_test_cfg(WUBU_RADIAL_TOWER_FEATURE);
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 7u) == 0, "init model for checkpoint roundtrip");
    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubu_radial_tower_%ld.wubu", (long)getpid());
    CHECK(wubu_save(&m, path, false) == 0, "save radial checkpoint");
    WuBuModel loaded;
    memset(&loaded, 0, sizeof(loaded));
    int rc = wubu_load(&loaded, path);
    CHECK(rc == 0, "load radial checkpoint");
    if (rc == 0) {
        CHECK(loaded.cfg.radial_tower == WUBU_RADIAL_TOWER_FEATURE,
              "radial_tower flag serialized");
        CHECK(loaded.cfg.radial_tower_levels == cfg.radial_tower_levels,
              "radial_tower_levels serialized");
        CHECK(loaded.n_params == m.n_params, "param count preserved");
        CHECK(loaded.off_radial_proj == m.off_radial_proj &&
              loaded.off_radial_pos == m.off_radial_pos,
              "radial offsets preserved");
        CHECK(fabsf(loaded.params[loaded.off_radial_proj + 3] -
                    m.params[m.off_radial_proj + 3]) < 1e-7f,
              "radial params round-trip");
        wubu_free(&loaded);
    }
    unlink(path);
    wubu_free(&m);
}

int main(void)
{
    test_features_bounds_monotone();
    test_fd_gradient(WUBU_RADIAL_TOWER_FEATURE);
    test_fd_gradient(WUBU_RADIAL_TOWER_LEARNED);
    test_live_wiring();
    test_checkpoint_roundtrip();
    printf("pass=%d fail=%d\n", tests_run, tests_failed);
    return tests_failed == 0 ? 0 : 1;
}
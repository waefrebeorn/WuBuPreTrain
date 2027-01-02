/*
 * tests/test_attn_entropy_specnorm.c -- attention monitors + sigmaReparam.
 *
 * Gate FO: the live attention path must (a) apply the WuBuMath specnorm power
 * iteration as a per-step spectral cap on W_q/W_k when attn_specnorm > 0,
 * (b) leave the control arm (attn_specnorm = 0) untouched, (c) accumulate
 * per-head mean attention entropy telemetry, and (d) emit it in the
 * --eval-history JSONL line.
 */
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static WuBuConfig attn_cfg(float specnorm)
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
    c.ssm_mask = 0u;
    c.attn_window = 4u;
    c.curv_router = 0u;
    c.curv_moe_experts = 0u;
    c.ball_hops = 0u;
    c.attn_specnorm = specnorm;
    c.attn_specnorm_iters = 8u;
    return c;
}

static double wq_sigma(const WuBuModel *m, size_t which)
{
    const size_t D = (size_t)m->cfg.d_model;
    const float *lp = m->params + m->off_layers;
    const size_t off = (which == 0u) ? m->lo_w_q : m->lo_w_k;
    return wubu_spectral_norm_power_iter(lp + off, D, D, 8);
}

static void test_power_iteration_cap(void)
{
    const int n = 8;
    float W[64];
    memset(W, 0, sizeof(W));
    W[0] = 3.0f;  /* diag(3,2,1,...) -> sigma = 3 */
    W[1 * n + 1] = 2.0f;
    for (int i = 2; i < n; i++) W[i * n + i] = 1.0f;
    double sigma = wubu_spectral_norm_power_iter(W, (size_t)n, (size_t)n, 16);
    CHECK(fabs(sigma - 3.0) < 1e-2, "power iteration finds diag sigma (%.6f)", sigma);

    float W2[64];
    memcpy(W2, W, sizeof(W));
    double sc = wubu_attn_specnorm_project(W2, (size_t)n, (size_t)n, 16, 1.5);
    CHECK(fabs(sc - 0.5) < 1e-3, "cap scale = cap/sigma (%.6f)", sc);
    double s2 = wubu_spectral_norm_power_iter(W2, (size_t)n, (size_t)n, 16);
    CHECK(s2 <= 1.5 + 1e-3, "projected sigma <= cap (%.6f)", s2);

    float W3[64];
    memcpy(W3, W, sizeof(W));
    double sc3 = wubu_attn_specnorm_project(W3, (size_t)n, (size_t)n, 16, 10.0);
    CHECK(sc3 == 1.0, "cap above sigma is inactive (%.6f)", sc3);
    CHECK(fabs(W3[0] - 3.0f) < 1e-6, "inactive cap leaves W unchanged");

    float W4[64];
    memcpy(W4, W, sizeof(W));
    double sc4 = wubu_attn_specnorm_project(W4, (size_t)n, (size_t)n, 16, 0.0);
    CHECK(sc4 == 1.0, "sigma=0 control leaves W unchanged (%.6f)", sc4);
}

static void fill_data(uint8_t *data, size_t n)
{
    const char *pat = "the quick brown fox jumps over the lazy dog. ";
    size_t plen = strlen(pat);
    for (size_t i = 0; i < n; i++) data[i] = (uint8_t)pat[i % plen];
}

static void test_live_projection_and_telemetry(void)
{
    uint8_t data[256];
    fill_data(data, sizeof(data));

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    WuBuConfig c = attn_cfg(0.5f);
    CHECK(wubu_init(&m, &c, 42u) == 0, "init specnorm model");
    CHECK(m.lo_w_q != SIZE_MAX, "attention W_q exists");
    double s_before = wq_sigma(&m, 0u);
    CHECK(s_before > 0.5, "init sigma above the cap (%.4f)", s_before);

    /* Per-head mean entropy telemetry from one live forward/backward. */
    wubu_attn_entropy_telemetry_reset();
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double loss = wubu_seq_forward_backward(&m, data, 8u, grad, NULL);
    CHECK(isfinite(loss), "forward loss finite (%.4f)", loss);
    CHECK(wubu_attn_entropy_telemetry_rows() > 0u, "entropy rows recorded (%zu)",
          wubu_attn_entropy_telemetry_rows());
    double ent = wubu_attn_entropy_telemetry_mean();
    double h0 = wubu_attn_entropy_telemetry_head_mean(0u);
    double h1 = wubu_attn_entropy_telemetry_head_mean(1u);
    CHECK(ent > 0.0 && isfinite(ent), "mean attention entropy finite positive (%.4f)", ent);
    CHECK(h0 > 0.0 && h1 > 0.0, "per-head mean entropy recorded (%.4f, %.4f)", h0, h1);
    CHECK(wubu_attn_entropy_telemetry_min_head() > 0.25,
          "no attention entropy collapse (min head %.4f nats)",
          wubu_attn_entropy_telemetry_min_head());
    free(grad);

    char jsonl_path[128];
    snprintf(jsonl_path, sizeof(jsonl_path), "/tmp/wubu_attn_gate_%ld.jsonl",
             (long)getpid());
    remove(jsonl_path);

    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 1; tc.batch_size = 1; tc.num_workers = 1;
    tc.lr_max = 1e-2; tc.lr_min = 1e-3; tc.weight_decay = 0.0;
    tc.grad_clip = 1.0; tc.eval_every = 1; tc.eval_batches = 1;
    tc.seed = 42u; tc.opt_type = WUBU_OPT_ADAMW;
    tc.lr_schedule = WUBU_LR_COSINE;
    tc.eval_history_path = jsonl_path;
    WuBuTrainStats st;
    memset(&st, 0, sizeof(st));
    int rc = wubu_train(&m, data, sizeof(data), data, sizeof(data), &tc, &st);
    CHECK(rc == 0, "specnorm train step rc=%d", rc);

    double s_after = wq_sigma(&m, 0u);
    double k_after = wq_sigma(&m, 1u);
    CHECK(s_after <= 0.5 + 1e-3, "W_q sigma capped after step (%.4f)", s_after);
    CHECK(k_after <= 0.5 + 1e-3, "W_k sigma capped after step (%.4f)", k_after);

    /* JSONL telemetry line carries the attention fields. */
    FILE *fp = fopen(jsonl_path, "r");
    CHECK(fp != NULL, "eval history jsonl written");
    if (fp) {
        char line[4096];
        int found = 0;
        while (fgets(line, sizeof(line), fp)) {
            if (strstr(line, "\"attn_entropy_mean\"") &&
                strstr(line, "\"attn_entropy_min_head\"") &&
                strstr(line, "\"attn_entropy_per_head\"") &&
                strstr(line, "\"attn_specnorm_q\"") &&
                strstr(line, "\"attn_specnorm_k\"")) {
                found = 1;
            }
        }
        fclose(fp);
        CHECK(found, "eval-history JSONL contains attention entropy + specnorm fields");
    }
    remove(jsonl_path);
    wubu_free(&m);
}

static void test_control_arm_not_projected(void)
{
    uint8_t data[256];
    fill_data(data, sizeof(data));

    WuBuModel mc, ma;
    memset(&mc, 0, sizeof(mc));
    memset(&ma, 0, sizeof(ma));
    WuBuConfig cc = attn_cfg(0.0f);
    WuBuConfig ca = attn_cfg(0.5f);
    CHECK(wubu_init(&mc, &cc, 42u) == 0, "init control model");
    CHECK(wubu_init(&ma, &ca, 42u) == 0, "init arm model");

    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 1; tc.batch_size = 1; tc.num_workers = 1;
    tc.lr_max = 1e-2; tc.lr_min = 1e-3; tc.weight_decay = 0.0;
    tc.grad_clip = 1.0; tc.eval_every = 100; tc.eval_batches = 1;
    tc.seed = 42u; tc.opt_type = WUBU_OPT_ADAMW;
    tc.lr_schedule = WUBU_LR_COSINE;
    WuBuTrainStats stc, sta;
    memset(&stc, 0, sizeof(stc));
    memset(&sta, 0, sizeof(sta));
    CHECK(wubu_train(&mc, data, sizeof(data), data, sizeof(data), &tc, &stc) == 0,
          "control train step");
    CHECK(wubu_train(&ma, data, sizeof(data), data, sizeof(data), &tc, &sta) == 0,
          "arm train step");
    double sc = wq_sigma(&mc, 0u);
    double sa = wq_sigma(&ma, 0u);
    CHECK(sc > 0.5, "control arm W_q sigma keeps growing unchecked (%.4f)", sc);
    CHECK(sa <= 0.5 + 1e-3, "arm W_q sigma capped (%.4f)", sa);
    CHECK(sc - sa > 0.1, "specnorm arm differs from the sigma=0 control (%.4f vs %.4f)",
          sc, sa);
    wubu_free(&mc);
    wubu_free(&ma);
}

int main(void)
{
    test_power_iteration_cap();
    test_live_projection_and_telemetry();
    test_control_arm_not_projected();
    printf("RESULT pass=%d fail=%d\n", g_pass, g_fail);
    printf("METRIC attn_specnorm_cap_enforced=%d\n", g_fail == 0 ? 1 : 0);
    return g_fail == 0 ? 0 : 1;
}

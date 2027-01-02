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

/* Minimal JSON field readers for the eval-history line. */
static int json_number(const char *line, const char *key, double *out)
{
    char pat[160];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(line, pat);
    if (!p) return 0;
    p += strlen(pat);
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return 0;
    *out = v;
    return 1;
}

static int json_head_array(const char *line, double *out, uint32_t cap)
{
    const char *p = strstr(line, "\"attn_entropy_per_head\":[");
    if (!p) return -1;
    p += strlen("\"attn_entropy_per_head\":[");
    int n = 0;
    while (*p && *p != ']') {
        while (*p == ' ' || *p == ',') p++;
        if (*p == ']' || !*p) break;
        char *end = NULL;
        double v = strtod(p, &end);
        if (end == p) return -1;
        if ((uint32_t)n < cap) out[n] = v;
        n++;
        p = end;
    }
    return n;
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

    /* Return contract: invalid input yields 0.0; inactive cap yields 1.0. */
    CHECK(wubu_attn_specnorm_project(NULL, 4u, 4u, 8u, 1.0) == 0.0,
          "project(NULL) returns 0.0");
    CHECK(wubu_attn_specnorm_project(W, 0u, 4u, 8u, 1.0) == 0.0,
          "project(zero dim) returns 0.0");
    CHECK(wubu_attn_specnorm_scale(NULL, 4u, 4u, 8u, 1.0) == 0.0,
          "scale(NULL) returns 0.0");
    CHECK(wubu_attn_specnorm_scale(W, 0u, 4u, 8u, 1.0) == 0.0,
          "scale(zero dim) returns 0.0");
    CHECK(wubu_attn_specnorm_scale(W, (size_t)n, (size_t)n, 8u, 0.0) == 1.0,
          "scale(cap=0) returns 1.0 inactive");
}

/* Ragged row counts: per-head means must be row-weighted like the global
 * mean, otherwise partial windows shift the two telemetry views apart. */
static void test_telemetry_row_weighting(void)
{
    wubu_attn_entropy_telemetry_reset();
    double h_a[2] = {1.0, 3.0};
    double h_b[2] = {5.0, 5.0};
    wubu_attn_entropy_telemetry_add(1.0, h_a, 2u, 9u);
    wubu_attn_entropy_telemetry_add(5.0, h_b, 2u, 1u);
    double mean = wubu_attn_entropy_telemetry_mean();
    double m0 = wubu_attn_entropy_telemetry_head_mean(0u);
    double m1 = wubu_attn_entropy_telemetry_head_mean(1u);
    CHECK(fabs(mean - 1.4) < 1e-9, "row-weighted overall mean (%.6f)", mean);
    CHECK(fabs(m0 - 1.4) < 1e-9, "row-weighted head0 mean (%.6f)", m0);
    CHECK(fabs(m1 - 3.2) < 1e-9, "row-weighted head1 mean (%.6f)", m1);
    CHECK(wubu_attn_entropy_telemetry_rows() == 10u, "rows summed (10)");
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

    /* JSONL telemetry line carries the attention fields with measured values. */
    FILE *fp = fopen(jsonl_path, "r");
    CHECK(fp != NULL, "eval history jsonl written");
    if (fp) {
        char line[4096];
        char last[4096];
        last[0] = '\0';
        int found = 0;
        while (fgets(line, sizeof(line), fp)) {
            if (strstr(line, "\"attn_entropy_mean\"") &&
                strstr(line, "\"attn_entropy_min_head\"") &&
                strstr(line, "\"attn_entropy_per_head\"") &&
                strstr(line, "\"attn_specnorm_cap\"") &&
                strstr(line, "\"attn_specnorm_q\"") &&
                strstr(line, "\"attn_specnorm_k\"")) {
                found = 1;
                snprintf(last, sizeof(last), "%s", line);
            }
        }
        fclose(fp);
        CHECK(found, "eval-history JSONL contains attention entropy + specnorm fields");
        CHECK(!strstr(last, "\"attn_specnorm_sigma\""),
              "cap field is labelled as the configured cap, not a measured sigma");
        double cap = -1.0, snq = -1.0, snk = -1.0, mean = -1.0, minh = -1.0;
        CHECK(json_number(last, "attn_specnorm_cap", &cap) && fabs(cap - 0.5) < 1e-6,
              "attn_specnorm_cap equals the configured cap (%.6f)", cap);
        CHECK(json_number(last, "attn_specnorm_q", &snq) && isfinite(snq) &&
              snq > 0.0 && snq <= 0.5 + 1e-3,
              "measured attn_specnorm_q within (0, cap] (%.6f)", snq);
        CHECK(json_number(last, "attn_specnorm_k", &snk) && isfinite(snk) &&
              snk > 0.0 && snk <= 0.5 + 1e-3,
              "measured attn_specnorm_k within (0, cap] (%.6f)", snk);
        CHECK(json_number(last, "attn_entropy_mean", &mean) && isfinite(mean) &&
              mean > 0.0 && mean <= log(4.0) + 1e-3,
              "attn_entropy_mean in (0, log W] (%.6f)", mean);
        CHECK(json_number(last, "attn_entropy_min_head", &minh) && isfinite(minh) &&
              minh > 0.0 && minh <= log(4.0) + 1e-3,
              "attn_entropy_min_head in (0, log W] (%.6f)", minh);
        double heads[8];
        int nh = json_head_array(last, heads, 8u);
        CHECK(nh == (int)m.cfg.n_heads,
              "attn_entropy_per_head has n_heads=%u entries (got %d)",
              m.cfg.n_heads, nh);
        int heads_ok = (nh == (int)m.cfg.n_heads);
        for (int h = 0; h < nh && h < 8; h++) {
            if (!isfinite(heads[h]) || heads[h] <= 0.0 ||
                heads[h] > log(4.0) + 1e-3) heads_ok = 0;
        }
        CHECK(heads_ok, "attn_entropy_per_head values finite in (0, log W]");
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
    test_telemetry_row_weighting();
    test_live_projection_and_telemetry();
    test_control_arm_not_projected();
    printf("RESULT pass=%d fail=%d\n", g_pass, g_fail);
    printf("METRIC attn_specnorm_cap_enforced=%d\n", g_fail == 0 ? 1 : 0);
    return g_fail == 0 ? 0 : 1;
}

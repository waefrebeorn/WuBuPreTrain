#include "wubu_model.h"
#include "wubu_mp2s.h"
#include "wubu_opt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void fill_corpus(uint8_t *data, size_t n)
{
    const char *corpus =
        "To be, or not to be, that is the question: whether tis nobler in the mind "
        "to suffer the slings and arrows of outrageous fortune, or to take arms. ";
    size_t clen = strlen(corpus);
    for (size_t i = 0; i < n; i++) data[i] = (uint8_t)corpus[i % clen];
}

static void make_tiny_cfg(WuBuConfig *cfg, WuBuOptType opt)
{
    *cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg->n_layers = 2u;
    cfg->d_model = 16u;
    cfg->n_heads = 4u;
    cfg->d_ff = 32u;
    cfg->ctx_len = 16u;
    cfg->opt_type = (uint32_t)opt;
    cfg->lr_schedule = WUBU_LR_ONE_MINUS_SQRT;
    cfg->warmup_frac = 0.05f;
    cfg->decay_frac = 0.20f;
    cfg->min_lr_ratio = 0.05f;
    cfg->muon_lr = 0.02f;
    cfg->muon_beta = 0.95f;
    cfg->ns_steps = 5u;
    cfg->mp2s = (opt == WUBU_OPT_MP2S) ? 1u : 0u;
    cfg->mp2s_crms = 0.45f;
}

static WuBuTrainConfig make_tiny_tc(WuBuOptType opt, int steps, uint64_t seed)
{
    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = steps;
    tc.batch_size = 2;
    tc.num_workers = 1;
    tc.lr_max = 3e-3;
    tc.lr_min = 3e-4;
    tc.weight_decay = 0.01;
    tc.grad_clip = 1.0;
    tc.hclip_riem = 2.0;
    tc.eval_every = steps;
    tc.eval_batches = 2;
    tc.seed = seed;
    tc.lr_schedule = WUBU_LR_ONE_MINUS_SQRT;
    tc.warmup_frac = 0.05;
    tc.decay_frac = 0.20;
    tc.min_lr_ratio = 0.05;
    tc.opt_type = opt;
    tc.muon_lr = 0.02;
    tc.muon_beta = 0.95;
    tc.ns_steps = 5;
    tc.ns_a = 3.4445;
    tc.ns_b = -4.7750;
    tc.ns_c = 2.0315;
    tc.mp2s = (opt == WUBU_OPT_MP2S);
    tc.mp2s_crms = 0.45;
    return tc;
}

static int params_equal(const WuBuModel *a, const WuBuModel *b)
{
    if (a->n_params != b->n_params) return 0;
    return memcmp(a->params, b->params, a->n_params * sizeof(float)) == 0;
}

static void test_unit_gate(void)
{
    char err[128];
    int rc = wubu_mp2s_unit_gate(err, sizeof(err));
    CHECK(rc == 0, "MP-2S unit gate (NS inv sqrt + polar5/polar_ex + fail-closed + determinism): %s",
          err[0] ? err : "ok");
    int op = wubu_opt_selftest();
    CHECK(op == 0, "wubu_opt_selftest failures=%d", op);
}

static void test_mp2s_train(void)
{
    uint8_t data[512];
    fill_corpus(data, sizeof(data));

    WuBuConfig cfg;
    make_tiny_cfg(&cfg, WUBU_OPT_MP2S);
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 4242ULL) == 0, "MP-2S model init");

    WuBuEvalStats before, after;
    wubu_eval_bytes(&m, data, sizeof(data), 4, &before);
    WuBuTrainConfig tc = make_tiny_tc(WUBU_OPT_MP2S, 8, 42ULL);
    WuBuTrainStats st;
    double w0 = now_sec();
    clock_t c0 = clock();
    int rc = wubu_train(&m, data, sizeof(data), data, sizeof(data), &tc, &st);
    clock_t c1 = clock();
    double w1 = now_sec();
    CHECK(rc == 0, "MP-2S train rc=%d", rc);
    CHECK(m.mp2s_ctx != NULL, "MP-2S state allocated");
    CHECK(wubu_mp2s_precond_ready((WuBuMp2sState *)m.mp2s_ctx, 0, WUBU_MP2S_W_IN) == 1,
          "MP-2S preconditioner refreshed");
    wubu_eval_bytes(&m, data, sizeof(data), 4, &after);
    CHECK(isfinite(after.loss), "MP-2S final loss finite");
    double wall = w1 - w0;
    double cpu = (double)(c1 - c0) / (double)CLOCKS_PER_SEC;
    double tokens = (double)(st.total_tokens > 0 ? st.total_tokens : 1);
    /* Assume 15 W CPU package power for the estimate (label: estimate). */
    double energy_j = cpu * 15.0;
    printf("[mp2s] params=%zu resident_bytes=%zu wall=%.4fs cpu=%.4fs "
           "latency_per_token=%.6fs energy_per_token_est=%.6fJ bpc_before=%.4f bpc_after=%.4f\n",
           m.n_params,
           m.n_params * sizeof(float) + (m.opt_m ? m.n_params * sizeof(float) * 4u : 0u) +
               wubu_mp2s_state_bytes((WuBuMp2sState *)m.mp2s_ctx),
           wall, cpu, wall / tokens, energy_j / tokens, before.bpc, after.bpc);
    wubu_free(&m);

    /* Same-seed determinism: two MP-2S runs produce bitwise-identical params. */
    WuBuModel m1, m2;
    CHECK(wubu_init(&m1, &cfg, 777ULL) == 0 && wubu_init(&m2, &cfg, 777ULL) == 0,
          "determinism models init");
    WuBuTrainConfig tc1 = make_tiny_tc(WUBU_OPT_MP2S, 4, 99ULL);
    WuBuTrainConfig tc2 = make_tiny_tc(WUBU_OPT_MP2S, 4, 99ULL);
    WuBuTrainStats s1, s2;
    CHECK(wubu_train(&m1, data, sizeof(data), NULL, 0, &tc1, &s1) == 0 &&
          wubu_train(&m2, data, sizeof(data), NULL, 0, &tc2, &s2) == 0,
          "determinism train runs");
    CHECK(params_equal(&m1, &m2), "MP-2S same-seed params bitwise identical");
    wubu_free(&m1);
    wubu_free(&m2);

    /* Same-seed baseline Muon arm (reported, never pooled). */
    WuBuConfig bcfg;
    make_tiny_cfg(&bcfg, WUBU_OPT_MUON);
    WuBuModel bm;
    CHECK(wubu_init(&bm, &bcfg, 4242ULL) == 0, "baseline Muon model init");
    WuBuEvalStats bbefore, bafter;
    wubu_eval_bytes(&bm, data, sizeof(data), 4, &bbefore);
    WuBuTrainConfig btc = make_tiny_tc(WUBU_OPT_MUON, 8, 42ULL);
    WuBuTrainStats bst;
    CHECK(wubu_train(&bm, data, sizeof(data), data, sizeof(data), &btc, &bst) == 0,
          "baseline Muon train rc");
    wubu_eval_bytes(&bm, data, sizeof(data), 4, &bafter);
    printf("[mp2s] same-seed tiny: baseline_muon_bpc_before=%.4f after=%.4f | mp2s_bpc_before=%.4f after=%.4f\n",
           bbefore.bpc, bafter.bpc, before.bpc, after.bpc);
    wubu_free(&bm);
}

int main(void)
{
    test_unit_gate();
    test_mp2s_train();
    printf("[mp2s] pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

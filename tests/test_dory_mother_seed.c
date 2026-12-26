/*
 * test_dory_mother_seed.c -- Regression and correctness tests for the
 * Dory2.0 Mother-Seed CPU shard ripper, Plato's Key projector and the
 * Elastic Latent Recurrence / Last-Loop KV / Householder GDP / relu2 SLERM.
 */
#include "wubu_model.h"
#include "wubu_wizard_shard.h"
#include "wubu_elastic_loop.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static double max_abs_diff(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

static double pairwise_cos_corr_float(const float *a, size_t n, uint32_t dim_a,
                                      const float *b, uint32_t dim_b)
{
    double sum_a = 0.0, sum_b = 0.0, sum_aa = 0.0, sum_bb = 0.0, sum_ab = 0.0;
    size_t cnt = 0u;
    for (size_t i = 0u; i < n; i++) {
        double nai = 0.0, nbi = 0.0;
        for (uint32_t k = 0u; k < dim_a; k++) nai += (double)a[i * dim_a + k] * (double)a[i * dim_a + k];
        for (uint32_t k = 0u; k < dim_b; k++) nbi += (double)b[i * dim_b + k] * (double)b[i * dim_b + k];
        nai = sqrt(nai); nbi = sqrt(nbi);
        if (nai < 1e-12 || nbi < 1e-12) continue;
        for (size_t j = i + 1u; j < n; j++) {
            double naj = 0.0, nbj = 0.0, dota = 0.0, dotb = 0.0;
            for (uint32_t k = 0u; k < dim_a; k++) {
                naj += (double)a[j * dim_a + k] * (double)a[j * dim_a + k];
                dota += (double)a[i * dim_a + k] * (double)a[j * dim_a + k];
            }
            for (uint32_t k = 0u; k < dim_b; k++) {
                nbj += (double)b[j * dim_b + k] * (double)b[j * dim_b + k];
                dotb += (double)b[i * dim_b + k] * (double)b[j * dim_b + k];
            }
            naj = sqrt(naj); nbj = sqrt(nbj);
            if (naj < 1e-12 || nbj < 1e-12) continue;
            double ca = dota / (nai * naj);
            double cb = dotb / (nbi * nbj);
            sum_a += ca; sum_b += cb;
            sum_aa += ca * ca; sum_bb += cb * cb; sum_ab += ca * cb;
            cnt++;
        }
    }
    if (cnt < 2u) return 1.0;
    double ma = sum_a / (double)cnt, mb = sum_b / (double)cnt;
    double cov = sum_ab / (double)cnt - ma * mb;
    double va = sum_aa / (double)cnt - ma * ma;
    double vb = sum_bb / (double)cnt - mb * mb;
    if (va <= 1e-18 || vb <= 1e-18) return 0.0;
    return cov / sqrt(va * vb);
}

/* ------------------------------------------------------------------------- *
 * Test 1: BF16/F16/F32 safetensors parse + exact slice read
 * ------------------------------------------------------------------------- */
static void test_safetensors_parse_and_slice(void)
{
    printf("[Test 1] BF16/F16/F32 safetensors header parse + exact slice read\n");
    const char *labels[3] = { "f32", "f16", "bf16" };
    WuBuShardDtype dts[3] = { WUBU_SHARD_DTYPE_F32, WUBU_SHARD_DTYPE_F16,
                              WUBU_SHARD_DTYPE_BF16 };
    pid_t pid = getpid();

    for (int di = 0; di < 3; di++) {
        uint64_t shape[2] = { 4u, 8u };
        float data[32];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 8; j++) {
                int v = ((i * 8 + j) % 17) - 8;
                data[i * 8 + j] = (float)v * 0.25f;
            }
        }
        char path[256];
        snprintf(path, sizeof(path), "/tmp/wubu_dory_t1_%d_%s.safetensors",
                 (int)pid, labels[di]);
        CHECK(wubu_shard_write(path, "test.tensor", dts[di], shape, 2u,
                               data, 32u) == 0, "write %s shard", labels[di]);

        WuBuShard sh;
        CHECK(wubu_shard_load_header(path, &sh) == 0, "parse %s header", labels[di]);
        CHECK(sh.count == 1u, "%s tensor count", labels[di]);
        const WuBuShardTensorInfo *ti = wubu_shard_find(&sh, "test.tensor");
        CHECK(ti != NULL, "%s find tensor", labels[di]);
        if (ti) {
            CHECK(ti->dtype == dts[di], "%s dtype", labels[di]);
            CHECK(ti->rank == 2u && ti->shape[0] == 4u && ti->shape[1] == 8u &&
                  ti->numel == 32u, "%s shape", labels[di]);

            float out[32];
            size_t nread = 0u;
            CHECK(wubu_shard_read_tensor_full(path, &sh, ti, out, 32u, &nread) == 0 &&
                  nread == 32u, "%s full read", labels[di]);
            CHECK(max_abs_diff(out, data, 32u) == 0.0, "%s full read exact", labels[di]);

            uint64_t st[2] = { 1u, 2u };
            uint64_t ct[2] = { 2u, 3u };
            float sl[6];
            size_t sn = 0u;
            CHECK(wubu_shard_read_tensor_slice(path, &sh, ti, st, ct, sl, 6u, &sn) == 0 &&
                  sn == 6u, "%s slice read", labels[di]);
            float exp_sl[6];
            for (int r = 0; r < 2; r++) {
                for (int c = 0; c < 3; c++) {
                    exp_sl[r * 3 + c] = data[(1 + r) * 8 + (2 + c)];
                }
            }
            CHECK(max_abs_diff(sl, exp_sl, 6u) == 0.0, "%s slice read exact", labels[di]);
        }
        wubu_shard_free(&sh);
        remove(path);
    }

    CHECK(wubu_bf16_to_f32(wubu_f32_to_bf16(1.0f)) == 1.0f, "bf16 1.0 roundtrip");
    CHECK(wubu_bf16_to_f32(wubu_f32_to_bf16(-2.25f)) == -2.25f, "bf16 -2.25 roundtrip");
    CHECK(wubu_f16_to_f32(wubu_f32_to_f16(0.25f)) == 0.25f, "f16 0.25 roundtrip");
    CHECK(wubu_f16_to_f32(wubu_f32_to_f16(-3.5f)) == -3.5f, "f16 -3.5 roundtrip");
}

/* ------------------------------------------------------------------------- *
 * Test 2: Plato's Key mother-seed absorption + .wubu provenance
 * ------------------------------------------------------------------------- */
static void test_plato_absorb_mother_seed(void)
{
    printf("[Test 2] Plato's Key spectral projection + interior ball + .wubu parity\n");
    const uint64_t rows = 64u, cols = 96u;
    float *teacher = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (!teacher) { CHECK(0, "alloc teacher"); return; }
    for (uint64_t i = 0u; i < rows; i++) {
        for (uint64_t j = 0u; j < cols; j++) {
            double a = (double)(i + 1u), b = (double)(j + 1u);
            teacher[i * cols + j] = (float)(0.35 * sin(0.37 * a + 0.11 * b) +
                                            0.25 * cos(0.07 * a * b) +
                                            0.10 * sin(0.9 * b) +
                                            0.05 * ((int)(i % 5u) - 2));
        }
    }

    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubu_dory_t2_%d.safetensors", (int)getpid());
    uint64_t shape[2] = { rows, cols };
    CHECK(wubu_shard_write(path, "model.embed_tokens.weight",
                           WUBU_SHARD_DTYPE_BF16, shape, 2u, teacher,
                           (size_t)rows * cols) == 0, "write teacher shard");

    WuBuShard sh;
    CHECK(wubu_shard_load_header(path, &sh) == 0, "parse teacher header");
    const WuBuShardTensorInfo *ti = wubu_shard_find(&sh, "model.embed_tokens.weight");
    CHECK(ti != NULL, "find teacher tensor");
    if (!ti) { wubu_shard_free(&sh); free(teacher); return; }

    /* Decode the teacher exactly as the projector will see it (BF16 rounded). */
    float *teacher_dec = (float *)malloc((size_t)rows * cols * sizeof(float));
    size_t nread = 0u;
    CHECK(teacher_dec != NULL &&
          wubu_shard_read_tensor_full(path, &sh, ti, teacher_dec,
                                      (size_t)rows * cols, &nread) == 0, "decode teacher");

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "init target model");

    WuBuMotherSeedCfg mc;
    wubu_mother_seed_default_cfg(&mc);
    mc.seed = 1234u;
    mc.power_iters = 2u;
    mc.max_rows = 0u;
    mc.target_row_offset = 0u;
    WuBuMotherSeedReport rep;
    int rc = wubu_plato_absorb_mother_seed_slice(&m, path, &sh, ti, 0u, 0u,
                                                  &mc, &rep);
    CHECK(rc == 0, "absorb mother seed slice");
    CHECK(rep.rows_written == rows, "rows written %llu", (unsigned long long)rep.rows_written);
    CHECK(rep.dim_in == cols && rep.dim_out == cfg.d_model, "dims %u -> %u",
          rep.dim_in, rep.dim_out);
    CHECK(rep.spectral_energy >= 0.90, "spectral energy %.4f >= 0.90", rep.spectral_energy);
    CHECK(rep.cosine_corr >= 0.85, "pairwise cosine corr %.4f >= 0.85", rep.cosine_corr);
    CHECK(rep.max_bn2 < 0.80, "interior ball max_bn2 %.4f < 0.80", rep.max_bn2);

    /* Independently verify ball closure + pairwise cosine correlation. */
    const float *emb = m.params + m.off_emb;
    double max_bn2 = 0.0;
    for (uint64_t i = 0u; i < rows; i++) {
        double r2 = 0.0;
        for (uint32_t j = 0u; j < cfg.d_model; j++) {
            double x = (double)emb[i * cfg.d_model + j];
            r2 += x * x;
        }
        double bn2 = rep.curvature * r2;
        if (bn2 > max_bn2) max_bn2 = bn2;
    }
    CHECK(max_bn2 < 0.80, "embedding rows max_bn2 %.4f < 0.80", max_bn2);
    double indep_corr = pairwise_cos_corr_float(teacher_dec, rows, (uint32_t)cols,
                                                emb, cfg.d_model);
    CHECK(indep_corr >= 0.85, "independent cosine corr %.4f >= 0.85", indep_corr);

    CHECK(strstr(m.mother_seed_repo, "Dory2.0") != NULL, "repo provenance set");
    CHECK(strcmp(m.mother_seed_license, "OpenMDW 1.1") == 0, "license provenance set");
    CHECK(m.mother_seed_tensors_absorbed == 1u, "tensors absorbed == 1");
    CHECK(m.mother_seed_spectral_energy > 0.90f, "spectral energy provenance");

    /* Save / reload and check 0.00e+00 logits parity + persisted provenance. */
    char ckpt[256];
    snprintf(ckpt, sizeof(ckpt), "/tmp/wubu_dory_t2_%d.wubu", (int)getpid());
    CHECK(wubu_save(&m, ckpt, false) == 0, "save .wubu");
    WuBuModel m2;
    memset(&m2, 0, sizeof(m2));
    CHECK(wubu_load(&m2, ckpt) == 0, "reload .wubu");

    uint8_t toks[8] = { 65u, 66u, 67u, 68u, 69u, 70u, 71u, 72u };
    WuBuState st1, st2;
    CHECK(wubu_state_init(&st1, &m.cfg) == 0, "state1 init");
    CHECK(wubu_state_init(&st2, &m2.cfg) == 0, "state2 init");
    float l1[256], l2[256];
    double max_lg = 0.0;
    for (int t = 0; t < 8; t++) {
        wubu_step_token(&m, &st1, toks[t], l1);
        wubu_step_token(&m2, &st2, toks[t], l2);
        double d = max_abs_diff(l1, l2, 256u);
        if (d > max_lg) max_lg = d;
    }
    CHECK(max_lg == 0.0, "reload logits parity %.2e == 0.00e+00", max_lg);
    CHECK(strcmp(m2.mother_seed_repo, m.mother_seed_repo) == 0, "repo provenance reloaded");
    CHECK(strcmp(m2.mother_seed_license, m.mother_seed_license) == 0, "license provenance reloaded");
    CHECK(m2.mother_seed_tensors_absorbed == 1u, "absorbed count reloaded");
    CHECK(m2.mother_seed_spectral_energy == m.mother_seed_spectral_energy,
          "spectral energy reloaded");

    wubu_state_free(&st1);
    wubu_state_free(&st2);
    wubu_free(&m2);
    wubu_free(&m);
    wubu_shard_free(&sh);
    free(teacher_dec);
    free(teacher);
    remove(path);
    remove(ckpt);
}

/* ------------------------------------------------------------------------- *
 * Test 3: Elastic latent recurrence + last-loop KV + GDP / relu2 gradients
 * ------------------------------------------------------------------------- */
static double gdp_loss(const double *S, const double *k, const double *beta,
                       const double *v, double alpha, const double *q,
                       const double *dO, const double *dS, uint32_t d, uint32_t H)
{
    double Sn[64], o[16];
    if (wubu_gdp_step_forward(S, k, beta, v, alpha, q, d, H, Sn, o) != 0) return 0.0;
    double L = 0.0;
    for (uint32_t i = 0u; i < d; i++) L += o[i] * dO[i];
    for (uint32_t i = 0u; i < d * d; i++) L += Sn[i] * dS[i];
    return L;
}

static void test_elastic_loop(void)
{
    printf("[Test 3] Elastic loop 1..4 + last-loop KV parity + GDP/relu2 FD gradients\n");
    WuBuElasticLoopCfg cfg;
    wubu_elastic_loop_default_cfg(&cfg);
    cfg.d_model = 16u;
    cfg.d_ff = 32u;
    cfg.n_heads = 4u;
    cfg.kv_heads = 2u;
    cfg.kv_head_dim = 8u;
    cfg.gdp_rank = 3u;
    cfg.adapter_rank = 4u;
    cfg.n_loops = 4u;
    cfg.ffn_act = (uint32_t)WUBU_ELASTIC_FFN_RELU2;

    WuBuElasticLoop *el = wubu_elastic_loop_new(&cfg, 77u);
    CHECK(el != NULL, "elastic loop init");
    if (!el) return;

    const uint32_t T = 6u;
    const uint32_t d = cfg.d_model;
    float *x = (float *)malloc((size_t)T * d * sizeof(float));
    float *out1 = (float *)malloc((size_t)T * d * sizeof(float));
    float *out2 = (float *)malloc((size_t)T * d * sizeof(float));
    float *out3 = (float *)malloc((size_t)T * d * sizeof(float));
    float *out4 = (float *)malloc((size_t)T * d * sizeof(float));
    float *out_full = (float *)malloc((size_t)T * d * sizeof(float));
    float *out_last = (float *)malloc((size_t)T * d * sizeof(float));
    float *out1b = (float *)malloc((size_t)T * d * sizeof(float));
    float *out2b = (float *)malloc((size_t)T * d * sizeof(float));
    if (!x || !out1 || !out2 || !out3 || !out4 || !out_full || !out_last ||
        !out1b || !out2b) {
        CHECK(0, "alloc elastic buffers");
        return;
    }
    for (uint32_t i = 0u; i < T * d; i++) {
        x[i] = (float)(0.7 * sin(0.31 * (double)(i + 1u)) + 0.2 * cos(0.17 * (double)i));
    }

    WuBuElasticLoopStats st1, st2, st3, st4, sf, sl;
    CHECK(wubu_elastic_loop_forward(el, x, T, 1u, WUBU_KV_CACHE_LAST, out1, &st1) == 0,
          "loop=1 forward");
    CHECK(wubu_elastic_loop_forward(el, x, T, 2u, WUBU_KV_CACHE_LAST, out2, &st2) == 0,
          "loop=2 forward");
    CHECK(wubu_elastic_loop_forward(el, x, T, 3u, WUBU_KV_CACHE_LAST, out3, &st3) == 0,
          "loop=3 forward");
    CHECK(wubu_elastic_loop_forward(el, x, T, 4u, WUBU_KV_CACHE_LAST, out4, &st4) == 0,
          "loop=4 forward");
    CHECK(st1.max_bn2 < 0.80 && st2.max_bn2 < 0.80 &&
          st3.max_bn2 < 0.80 && st4.max_bn2 < 0.80,
          "elastic loop interior bn2 < 0.80 (%.4f %.4f %.4f %.4f)",
          st1.max_bn2, st2.max_bn2, st3.max_bn2, st4.max_bn2);
    CHECK(max_abs_diff(out1, out4, T * d) > 1e-6, "loop depth changes output");

    /* Last-loop KV cache parity + 4x reduction. */
    CHECK(wubu_elastic_loop_forward(el, x, T, 4u, WUBU_KV_CACHE_FULL, out_full, &sf) == 0,
          "full KV forward");
    CHECK(wubu_elastic_loop_forward(el, x, T, 4u, WUBU_KV_CACHE_LAST, out_last, &sl) == 0,
          "last-loop KV forward");
    double kv_diff = max_abs_diff(out_full, out_last, T * d);
    CHECK(kv_diff < 1e-6, "last-loop KV logits drift %.2e < 1e-6", kv_diff);
    CHECK(fabs(sl.kv_reduction - 4.0) < 1e-12, "KV reduction %.2fx", sl.kv_reduction);
    CHECK(sl.kv_full_elems == 4u * sl.kv_last_elems, "KV elems 4x (%zu vs %zu)",
          sl.kv_full_elems, sl.kv_last_elems);

    /* loop=1 exactness with non-zero adapters. */
    CHECK(wubu_elastic_loop_inject_fill(el, 1u, 0.5f) == 0, "inject loop1 adapter");
    CHECK(wubu_elastic_loop_inject_fill(el, 2u, 0.5f) == 0, "inject loop2 adapter");
    CHECK(wubu_elastic_loop_inject_fill(el, 3u, 0.5f) == 0, "inject loop3 adapter");
    WuBuElasticLoopStats st1b, st2b;
    CHECK(wubu_elastic_loop_forward(el, x, T, 1u, WUBU_KV_CACHE_LAST, out1b, &st1b) == 0,
          "loop=1 forward after adapter");
    CHECK(wubu_elastic_loop_forward(el, x, T, 2u, WUBU_KV_CACHE_LAST, out2b, &st2b) == 0,
          "loop=2 forward after adapter");
    CHECK(max_abs_diff(out1, out1b, T * d) == 0.0,
          "loop=1 exactness %.2e == 0", max_abs_diff(out1, out1b, T * d));
    CHECK(max_abs_diff(out2, out2b, T * d) > 1e-7,
          "loop=2 changes with adapter (%.2e)", max_abs_diff(out2, out2b, T * d));

    /* Mobius mixing formula. */
    float hk[8], h0[8], mix[8], vk[8], v0[8], ref[8];
    for (int i = 0; i < 8; i++) {
        float tv = 0.3f * sinf(0.5f * (float)(i + 1));
        float tv0 = 0.2f * cosf(0.4f * (float)(i + 1));
        wubu_elastic_exp0(&tv, 1u, 1.0, 0.85, &hk[i]);
        wubu_elastic_exp0(&tv0, 1u, 1.0, 0.85, &h0[i]);
    }
    CHECK(wubu_elastic_mobius_mix(hk, h0, 0.3f, 0.7f, 8u, 1.0, 0.85, mix) == 0,
          "mobius mix");
    wubu_elastic_log0(hk, 8u, 1.0, vk);
    wubu_elastic_log0(h0, 8u, 1.0, v0);
    for (int i = 0; i < 8; i++) vk[i] = 0.3f * vk[i] + 0.7f * v0[i];
    wubu_elastic_exp0(vk, 8u, 1.0, 0.85, ref);
    CHECK(max_abs_diff(mix, ref, 8u) < 1e-6, "mobius mix formula");

    /* Rank-3 Householder GDP analytical vs finite-difference gradients. */
    {
        const uint32_t gd = 5u, gH = 3u;
        double S[25], k[15], beta[3], v[5], q[5], dO[5], dS[25];
        for (int i = 0; i < 25; i++) {
            S[i] = 0.13 * sin(0.7 * (double)(i + 1));
            dS[i] = 0.07 * cos(0.3 * (double)(i + 1));
        }
        for (int i = 0; i < 15; i++) k[i] = 0.4 * sin(0.5 * (double)(i + 1));
        for (int i = 0; i < 3; i++) beta[i] = 0.25 + 0.15 * (double)i;
        for (int i = 0; i < 5; i++) {
            v[i] = 0.3 * cos(0.4 * (double)(i + 1));
            q[i] = 0.2 * sin(0.9 * (double)(i + 1));
            dO[i] = 0.5 * cos(0.2 * (double)(i + 1));
        }
        double alpha = 0.7;
        double dS_prev[25], dk[15], dbeta[3], dv[5], dalpha, dq[5];
        CHECK(wubu_gdp_step_backward(S, k, beta, v, alpha, q, dO, dS, gd, gH,
                                     dS_prev, dk, dbeta, dv, &dalpha, dq) == 0,
              "gdp backward");

        const double eps = 1e-6;
        double max_err = 0.0;
        for (int i = 0; i < 25; i++) {
            double orig = S[i];
            S[i] = orig + eps; double lp = gdp_loss(S, k, beta, v, alpha, q, dO, dS, gd, gH);
            S[i] = orig - eps; double lm = gdp_loss(S, k, beta, v, alpha, q, dO, dS, gd, gH);
            S[i] = orig;
            double fd = (lp - lm) / (2.0 * eps);
            double e = fabs(fd - dS_prev[i]);
            if (e > max_err) max_err = e;
        }
        for (int i = 0; i < 15; i++) {
            double orig = k[i];
            k[i] = orig + eps; double lp = gdp_loss(S, k, beta, v, alpha, q, dO, dS, gd, gH);
            k[i] = orig - eps; double lm = gdp_loss(S, k, beta, v, alpha, q, dO, dS, gd, gH);
            k[i] = orig;
            double fd = (lp - lm) / (2.0 * eps);
            double e = fabs(fd - dk[i]);
            if (e > max_err) max_err = e;
        }
        for (int i = 0; i < 3; i++) {
            double orig = beta[i];
            beta[i] = orig + eps; double lp = gdp_loss(S, k, beta, v, alpha, q, dO, dS, gd, gH);
            beta[i] = orig - eps; double lm = gdp_loss(S, k, beta, v, alpha, q, dO, dS, gd, gH);
            beta[i] = orig;
            double fd = (lp - lm) / (2.0 * eps);
            double e = fabs(fd - dbeta[i]);
            if (e > max_err) max_err = e;
        }
        for (int i = 0; i < 5; i++) {
            double orig = v[i];
            v[i] = orig + eps; double lp = gdp_loss(S, k, beta, v, alpha, q, dO, dS, gd, gH);
            v[i] = orig - eps; double lm = gdp_loss(S, k, beta, v, alpha, q, dO, dS, gd, gH);
            v[i] = orig;
            double fd = (lp - lm) / (2.0 * eps);
            double e = fabs(fd - dv[i]);
            if (e > max_err) max_err = e;
        }
        for (int i = 0; i < 5; i++) {
            double orig = q[i];
            q[i] = orig + eps; double lp = gdp_loss(S, k, beta, v, alpha, q, dO, dS, gd, gH);
            q[i] = orig - eps; double lm = gdp_loss(S, k, beta, v, alpha, q, dO, dS, gd, gH);
            q[i] = orig;
            double fd = (lp - lm) / (2.0 * eps);
            double e = fabs(fd - dq[i]);
            if (e > max_err) max_err = e;
        }
        {
            double lp = gdp_loss(S, k, beta, v, alpha + eps, q, dO, dS, gd, gH);
            double lm = gdp_loss(S, k, beta, v, alpha - eps, q, dO, dS, gd, gH);
            double fd = (lp - lm) / (2.0 * eps);
            double e = fabs(fd - dalpha);
            if (e > max_err) max_err = e;
        }
        CHECK(max_err < 1e-6, "GDP rank-3 analytical vs FD max_err %.3e < 1e-6", max_err);
    }

    /* relu2 FFN analytical vs finite-difference gradients. */
    {
        const size_t di = 4u, df = 6u;
        double xin[4], w1[24], b1[6], w2[24], b2[4], dy[4];
        for (size_t i = 0u; i < 4u; i++) {
            xin[i] = 0.2 * sin(0.7 * (double)(i + 1));
            b2[i] = 0.05 * cos((double)(i + 1));
            dy[i] = 0.4 * sin(0.3 * (double)(i + 1));
        }
        for (size_t i = 0u; i < 24u; i++) {
            w1[i] = 0.3 * sin(0.5 * (double)(i + 1));
            w2[i] = 0.25 * cos(0.4 * (double)(i + 1));
        }
        for (size_t i = 0u; i < 6u; i++) b1[i] = 0.07 * sin(0.8 * (double)(i + 1));

        double dx[4], dw1[24], db1[6], dw2[24], db2[4];
        memset(dw1, 0, sizeof(dw1)); memset(db1, 0, sizeof(db1));
        memset(dw2, 0, sizeof(dw2)); memset(db2, 0, sizeof(db2));
        wubu_relu2_ffn_backward(xin, w1, b1, w2, b2, dy, di, df, dx, dw1, db1, dw2, db2);

        const double eps = 1e-6;
        double max_err = 0.0;
        /* w1 */
        for (size_t i = 0u; i < 24u; i++) {
            double orig = w1[i];
            double yp[4], ym[4];
            w1[i] = orig + eps; wubu_relu2_ffn_forward(xin, w1, b1, w2, b2, di, df, yp);
            w1[i] = orig - eps; wubu_relu2_ffn_forward(xin, w1, b1, w2, b2, di, df, ym);
            w1[i] = orig;
            double Lp = 0.0, Lm = 0.0;
            for (size_t k = 0u; k < di; k++) { Lp += yp[k] * dy[k]; Lm += ym[k] * dy[k]; }
            double e = fabs((Lp - Lm) / (2.0 * eps) - dw1[i]);
            if (e > max_err) max_err = e;
        }
        /* b1 */
        for (size_t i = 0u; i < 6u; i++) {
            double orig = b1[i];
            double yp[4], ym[4];
            b1[i] = orig + eps; wubu_relu2_ffn_forward(xin, w1, b1, w2, b2, di, df, yp);
            b1[i] = orig - eps; wubu_relu2_ffn_forward(xin, w1, b1, w2, b2, di, df, ym);
            b1[i] = orig;
            double Lp = 0.0, Lm = 0.0;
            for (size_t k = 0u; k < di; k++) { Lp += yp[k] * dy[k]; Lm += ym[k] * dy[k]; }
            double e = fabs((Lp - Lm) / (2.0 * eps) - db1[i]);
            if (e > max_err) max_err = e;
        }
        /* w2 */
        for (size_t i = 0u; i < 24u; i++) {
            double orig = w2[i];
            double yp[4], ym[4];
            w2[i] = orig + eps; wubu_relu2_ffn_forward(xin, w1, b1, w2, b2, di, df, yp);
            w2[i] = orig - eps; wubu_relu2_ffn_forward(xin, w1, b1, w2, b2, di, df, ym);
            w2[i] = orig;
            double Lp = 0.0, Lm = 0.0;
            for (size_t k = 0u; k < di; k++) { Lp += yp[k] * dy[k]; Lm += ym[k] * dy[k]; }
            double e = fabs((Lp - Lm) / (2.0 * eps) - dw2[i]);
            if (e > max_err) max_err = e;
        }
        /* b2 */
        for (size_t i = 0u; i < 4u; i++) {
            double orig = b2[i];
            double yp[4], ym[4];
            b2[i] = orig + eps; wubu_relu2_ffn_forward(xin, w1, b1, w2, b2, di, df, yp);
            b2[i] = orig - eps; wubu_relu2_ffn_forward(xin, w1, b1, w2, b2, di, df, ym);
            b2[i] = orig;
            double Lp = 0.0, Lm = 0.0;
            for (size_t k = 0u; k < di; k++) { Lp += yp[k] * dy[k]; Lm += ym[k] * dy[k]; }
            double e = fabs((Lp - Lm) / (2.0 * eps) - db2[i]);
            if (e > max_err) max_err = e;
        }
        /* x */
        for (size_t i = 0u; i < 4u; i++) {
            double orig = xin[i];
            double yp[4], ym[4];
            xin[i] = orig + eps; wubu_relu2_ffn_forward(xin, w1, b1, w2, b2, di, df, yp);
            xin[i] = orig - eps; wubu_relu2_ffn_forward(xin, w1, b1, w2, b2, di, df, ym);
            xin[i] = orig;
            double Lp = 0.0, Lm = 0.0;
            for (size_t k = 0u; k < di; k++) { Lp += yp[k] * dy[k]; Lm += ym[k] * dy[k]; }
            double e = fabs((Lp - Lm) / (2.0 * eps) - dx[i]);
            if (e > max_err) max_err = e;
        }
        CHECK(max_err < 1e-6, "relu2 analytical vs FD max_err %.3e < 1e-6", max_err);
    }

    free(x); free(out1); free(out2); free(out3); free(out4);
    free(out_full); free(out_last); free(out1b); free(out2b);
    wubu_elastic_loop_free(el);
}

int main(void)
{
    test_safetensors_parse_and_slice();
    test_plato_absorb_mother_seed();
    test_elastic_loop();

    printf("\n=== Dory2 Mother-Seed Test Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
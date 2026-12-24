#include "wubu_plato_key.h"
#include "wubu_register.h"
#include "wubu_tiling.h"
#include "wubu_space.h"
#include "wubu_hive.h"
#include "wubu_pretrain.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static void test_level0_register(void)
{
    printf("[Test 1] Level 0: WuBuRegister (exhaustive f16, 4x16 & 8x8 lanes, stacking)\n");

    int exact_ok = 0;
    for (uint32_t h = 0; h < 65536u; h++) {
        uint16_t h16 = (uint16_t)h;
        uint32_t f32 = wubu_f32_bits_from_f16(h16);
        uint16_t rt  = wubu_f16_from_f32_bits(f32);
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t man = h & 0x3FFu;
        if (exp == 31u && man != 0u) {
            if (((rt >> 10) & 0x1Fu) == 31u && (rt & 0x3FFu) != 0u) exact_ok++;
        } else {
            if (rt == h16) exact_ok++;
        }
    }
    CHECK(exact_ok == 65536, "exhaustive f16 round-trip: %d/65536", exact_ok);

    float a[16], b[16];
    float ref_dot = 0.0f;
    for (int i = 0; i < 16; i++) {
        a[i] = (float)(i - 7) * 0.125f;
        b[i] = (float)(5 - i) * 0.1f;
        ref_dot += a[i] * b[i];
    }
    uint64_t ra[4], rb[4];
    wubu_reg_pack_array_f16(a, 16, ra);
    wubu_reg_pack_array_f16(b, 16, rb);
    float f16_dot = wubu_reg_dot_f16(ra, rb, 16);
    CHECK(fabsf(f16_dot - ref_dot) < 1e-2f, "f16 dot diff=%g", (double)fabsf(f16_dot - ref_dot));

    float sa = 0.0f, sb = 0.0f;
    uint64_t qa = wubu_reg_pack8_i8(a, &sa);
    uint64_t qb = wubu_reg_pack8_i8(b, &sb);
    float ref8 = 0.0f;
    for (int i = 0; i < 8; i++) ref8 += a[i] * b[i];
    float i8_dot = wubu_reg_dot8_i8(qa, sa, qb, sb);
    CHECK(fabsf(i8_dot - ref8) < 5e-2f, "i8 dot diff=%g", (double)fabsf(i8_dot - ref8));

    WuBuRegisterStacking st = wubu_register_stacking_cost(1024);
    CHECK(st.f32_bytes == 4096 && st.reg4x16_bytes == 2048 && st.reg8x8_bytes == 1536,
          "stacking cost mismatch: %zu/%zu/%zu", st.f32_bytes, st.reg4x16_bytes, st.reg8x8_bytes);

    WuBuRegisterCtx rctx = { 2.0f };
    WuBuNestLevel lvl = wubu_register_nest_level(&rctx);
    CHECK(wubu_invariant_check(&lvl.inv, 1e-12), "Level 0 invariant check failed");
    float in4[4] = { 0.5f, -1.0f, 1.5f, -2.0f };
    float out4[4] = { 0 };
    uint64_t inner = 0;
    CHECK(wubu_nest_execute(&lvl, in4, &inner, sizeof(inner), out4) == 0, "Level 0 execute failed");
    for (int i = 0; i < 4; i++) {
        CHECK(fabsf(out4[i] - 2.0f * in4[i]) < 1e-3f, "Level 0 lane %d mismatch", i);
    }
}

static void test_level1_tiling(void)
{
    printf("[Test 2] Level 1: WuBuTiling (Z-order vs row-major exactness + hard RAM bounds)\n");

    size_t M = 37, N = 53, K = 71;
    float *A = (float *)malloc(M * K * sizeof(float));
    float *B = (float *)malloc(K * N * sizeof(float));
    float *C_ref = (float *)calloc(M * N, sizeof(float));
    float *C_row = (float *)calloc(M * N, sizeof(float));
    float *C_zor = (float *)calloc(M * N, sizeof(float));
    float *C_f16 = (float *)calloc(M * N, sizeof(float));

    for (size_t i = 0; i < M * K; i++) A[i] = sinf((float)i * 0.17f) * 0.5f;
    for (size_t i = 0; i < K * N; i++) B[i] = cosf((float)i * 0.13f) * 0.5f;

    wubu_ref_gemm(M, N, K, A, false, B, false, C_ref, false);

    WuBuTileConfig cfg_row = { 8192u, WUBU_TILE_ROW_MAJOR, false, 0, 0, 0 };
    WuBuTileConfig cfg_zor = { 8192u, WUBU_TILE_Z_ORDER,   false, 0, 0, 0 };
    WuBuTileConfig cfg_f16 = { 8192u, WUBU_TILE_Z_ORDER,   true,  0, 0, 0 };
    WuBuTileStats st_row, st_zor, st_f16;

    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C_row, false, &cfg_row, &st_row) == 0, "row tiled gemm");
    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C_zor, false, &cfg_zor, &st_zor) == 0, "zorder tiled gemm");
    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C_f16, false, &cfg_f16, &st_f16) == 0, "f16 tiled gemm");

    float max_row = 0.0f, max_zor = 0.0f, max_f16 = 0.0f;
    for (size_t i = 0; i < M * N; i++) {
        float dr = fabsf(C_row[i] - C_ref[i]);
        float dz = fabsf(C_zor[i] - C_ref[i]);
        float df = fabsf(C_f16[i] - C_ref[i]);
        if (dr > max_row) max_row = dr;
        if (dz > max_zor) max_zor = dz;
        if (df > max_f16) max_f16 = df;
    }
    CHECK(max_row < 1e-5f, "row-major max diff=%g", (double)max_row);
    CHECK(max_zor < 1e-5f, "z-order max diff=%g", (double)max_zor);
    CHECK(max_f16 < 5e-2f, "f16-reg tiled max diff=%g", (double)max_f16);
    CHECK(st_row.scratch_bytes_used <= 8192u && st_zor.scratch_bytes_used <= 8192u && st_f16.scratch_bytes_used <= 8192u,
          "scratch budget violated: %zu/%zu/%zu", st_row.scratch_bytes_used, st_zor.scratch_bytes_used, st_f16.scratch_bytes_used);

    size_t budgets[3] = { 4096u, 16384u, 65536u };
    for (int b = 0; b < 3; b++) {
        WuBuTileConfig bc = { budgets[b], WUBU_TILE_Z_ORDER, false, 0, 0, 0 };
        size_t mt, nt, kt, sb;
        wubu_tile_choose_shape(256, 256, 256, &bc, &mt, &nt, &kt, &sb);
        CHECK(sb <= budgets[b], "256^3 budget %zu exceeded: used %zu", budgets[b], sb);
    }

    WuBuTilingCtx tctx;
    memset(&tctx, 0, sizeof(tctx));
    tctx.M = M; tctx.N = N; tctx.K = K; tctx.B = B; tctx.cfg = cfg_zor;
    WuBuNestLevel lvl = wubu_tiling_nest_level(&tctx);
    CHECK(wubu_invariant_check(&lvl.inv, 1e-12), "Level 1 invariant check failed");
    unsigned char inner_handle[64];
    float *C_lvl = (float *)calloc(M * N, sizeof(float));
    CHECK(wubu_nest_execute(&lvl, A, inner_handle, sizeof(inner_handle), C_lvl) == 0, "Level 1 execute failed");
    float max_lvl = 0.0f;
    for (size_t i = 0; i < M * N; i++) {
        float d = fabsf(C_lvl[i] - C_ref[i]);
        if (d > max_lvl) max_lvl = d;
    }
    CHECK(max_lvl < 1e-5f, "Level 1 execute diff=%g", (double)max_lvl);

    free(A); free(B); free(C_ref); free(C_row); free(C_zor); free(C_f16); free(C_lvl);
}

static void test_level2_space(void)
{
    printf("[Test 3] Level 2: WuBuSpace (phi-chain isometry, ball closure, Riemannian SGD)\n");

    size_t dims[4] = { 4, 8, 16, 32 };
    WuBuNestingChain chain;
    CHECK(wubu_chain_init_golden(&chain, dims, 4) == 0, "chain init");

    for (size_t i = 0; i < 4; i++) {
        double prod = chain.shells[i].c * chain.shells[i].s * chain.shells[i].s;
        CHECK(fabs(prod - 1.0) < 1e-14, "shell %zu c*s^2 = %.15f", i, prod);
    }

    double x[32] = { 0.12, -0.18, 0.09, 0.15 };
    double y[32] = { -0.11, 0.14, -0.07, 0.10 };
    double xn[32], yn[32];

    for (size_t i = 0; i < 3; i++) {
        const WuBuBallShell *a = &chain.shells[i];
        const WuBuBallShell *b = &chain.shells[i + 1];
        CHECK(wubu_ball_contains(a->c, x, a->dim), "x in ball %zu", i);
        CHECK(wubu_ball_contains(a->c, y, a->dim), "y in ball %zu", i);

        double d_before = (1.0 / a->s) * wubu_poincare_dist(a->c, x, y, a->dim);
        wubu_shell_transition(a, b, x, xn);
        wubu_shell_transition(a, b, y, yn);
        CHECK(wubu_ball_contains(b->c, xn, b->dim), "xn in ball %zu", i + 1);
        double d_after = (1.0 / b->s) * wubu_poincare_dist(b->c, xn, yn, b->dim);
        CHECK(fabs(d_before - d_after) < 1e-12, "isometry shell %zu->%zu err=%g", i, i + 1, fabs(d_before - d_after));

        memcpy(x, xn, b->dim * sizeof(double));
        memcpy(y, yn, b->dim * sizeof(double));
    }

    double v[8] = { 0.2, -0.15, 0.08, 0.11, -0.05, 0.09, -0.12, 0.04 };
    double p[8], v_rt[8], neg_p[8], zero[8];
    double c = chain.shells[1].c;
    wubu_exp_map_zero(c, v, p, 8);
    wubu_log_map_zero(c, p, v_rt, 8);
    double rt_err = 0.0;
    for (int i = 0; i < 8; i++) rt_err += fabs(v[i] - v_rt[i]);
    CHECK(rt_err < 1e-13, "exp/log round-trip err=%g", rt_err);

    for (int i = 0; i < 8; i++) neg_p[i] = -p[i];
    wubu_mobius_add(c, p, neg_p, zero, 8);
    CHECK(sqrt(wubu_vec_norm_sq(zero, 8)) < 1e-14, "mobius inverse err");

    double big_grad[8] = { 100.0, -200.0, 150.0, -180.0, 90.0, -110.0, 120.0, -95.0 };
    wubu_riemannian_sgd_step(c, p, big_grad, 1.0, 8);
    CHECK(wubu_ball_contains(c, p, 8), "Riemannian SGD ball closure");

    WuBuSpaceCtx sctx;
    sctx.chain = chain;
    sctx.mobius_shift_scale = 0.0;
    WuBuNestLevel lvl = wubu_space_nest_level(&sctx);
    CHECK(wubu_invariant_check(&lvl.inv, 1e-12), "Level 2 invariant check");
    double tan_in[4] = { 0.1, -0.1, 0.05, 0.08 };
    double inner_buf[32], tan_out[32];
    CHECK(wubu_nest_execute(&lvl, tan_in, inner_buf, sizeof(inner_buf), tan_out) == 0, "Level 2 execute");
}

typedef struct {
    int id;
    double val;
} TestEntity;

static void dummy_hive_worker(int worker_id, int num_workers, void *shared_ctx,
                              float *local_grad, size_t n_params,
                              double *local_loss_out, size_t *local_samples_out)
{
    size_t total = *(size_t *)shared_ctx;
    size_t s = (total * (size_t)worker_id) / (size_t)num_workers;
    size_t e = (total * (size_t)(worker_id + 1)) / (size_t)num_workers;
    double loss = 0.0;
    for (size_t idx = s; idx < e; idx++) {
        loss += (double)(idx + 1);
        for (size_t p = 0; p < n_params; p++) {
            local_grad[p] += (float)(idx + 1) * 0.01f * (float)(p + 1);
        }
    }
    *local_loss_out = loss;
    *local_samples_out = e - s;
}

static void test_level3_hive(void)
{
    printf("[Test 4] Level 3: WuBuHive (stable-address store, multi-worker determinism, Frechet mean, checkpoint)\n");

    WuBuHiveStore store;
    CHECK(wubu_hive_store_init(&store, sizeof(TestEntity), 32) == 0, "hive store init");
    TestEntity *ptrs[500];
    for (int i = 0; i < 500; i++) {
        ptrs[i] = (TestEntity *)wubu_hive_emit(&store);
        ptrs[i]->id = i;
        ptrs[i]->val = (double)i * 1.5;
    }
    CHECK(store.total_live == 500, "live=500");

    for (int i = 0; i < 500; i += 2) {
        CHECK(wubu_hive_drop(&store, ptrs[i]) == 0, "drop %d", i);
    }
    CHECK(store.total_live == 250, "live=250");

    size_t blocks_before = store.num_blocks;
    for (int i = 0; i < 250; i++) {
        TestEntity *e = (TestEntity *)wubu_hive_emit(&store);
        e->id = 1000 + i;
        e->val = -1.0;
    }
    CHECK(store.num_blocks == blocks_before, "freelist reused without new blocks");
    int odd_intact = 0;
    for (int i = 1; i < 500; i += 2) {
        if (ptrs[i]->id == i && ptrs[i]->val == (double)i * 1.5) odd_intact++;
    }
    CHECK(odd_intact == 250, "all 250 surviving pointers stayed stable: %d/250", odd_intact);
    wubu_hive_store_destroy(&store);

    size_t total_samples = 128;
    size_t n_params = 16;
    float grad_w1[16], grad_w4[16];
    double loss_w1 = 0.0, loss_w4 = 0.0;

    WuBuComputeHive h1, h4;
    CHECK(wubu_compute_hive_init(&h1, 1, n_params) == 0, "hive W=1 init");
    CHECK(wubu_compute_hive_init(&h4, 4, n_params) == 0, "hive W=4 init");
    CHECK(wubu_compute_hive_step(&h1, dummy_hive_worker, &total_samples, &loss_w1) == 0, "hive W=1 step");
    CHECK(wubu_compute_hive_step(&h4, dummy_hive_worker, &total_samples, &loss_w4) == 0, "hive W=4 step");
    memcpy(grad_w1, h1.agg_grad, sizeof(grad_w1));
    memcpy(grad_w4, h4.agg_grad, sizeof(grad_w4));

    float max_gdiff = 0.0f;
    for (size_t i = 0; i < n_params; i++) {
        float d = fabsf(grad_w1[i] - grad_w4[i]);
        if (d > max_gdiff) max_gdiff = d;
    }
    CHECK(fabs(loss_w1 - loss_w4) < 1e-10, "W=1 vs W=4 loss diff=%g", fabs(loss_w1 - loss_w4));
    CHECK(max_gdiff < 1e-5f, "W=1 vs W=4 grad diff=%g", (double)max_gdiff);

    double p0[4] = { 0.2, -0.1, 0.05, 0.1 };
    double p1[4] = { 0.2, -0.1, 0.05, 0.1 };
    double p2[4] = { -0.1, 0.2, -0.05, 0.0 };
    const double *same_pts[2] = { p0, p1 };
    const double *diff_pts[2] = { p0, p2 };
    double mean_same[4], mean_diff[4];
    wubu_hive_frechet_mean(1.0, same_pts, 2, mean_same, 4);
    wubu_hive_frechet_mean(1.0, diff_pts, 2, mean_diff, 4);
    double fm_err = 0.0;
    for (int i = 0; i < 4; i++) fm_err += fabs(mean_same[i] - p0[i]);
    CHECK(fm_err < 1e-13, "Frechet mean identity err=%g", fm_err);
    CHECK(wubu_ball_contains(1.0, mean_diff, 4), "Frechet mean ball closure");

    const char *ckpt_path = "/tmp/wubu_test_ckpt.bin";
    CHECK(wubu_hive_checkpoint_save(ckpt_path, 2u, 42u, grad_w4, n_params) == 0, "ckpt save");
    float loaded[16] = { 0 };
    uint32_t sid = 0;
    uint64_t step = 0;
    CHECK(wubu_hive_checkpoint_load(ckpt_path, &sid, &step, loaded, n_params) == 0, "ckpt load");
    CHECK(sid == 2u && step == 42u && memcmp(loaded, grad_w4, sizeof(loaded)) == 0, "ckpt round-trip");

    FILE *fp = fopen(ckpt_path, "r+b");
    if (fp) {
        fseek(fp, -1, SEEK_END);
        int b = fgetc(fp);
        fseek(fp, -1, SEEK_END);
        fputc(b ^ 0xFF, fp);
        fclose(fp);
    }
    CHECK(wubu_hive_checkpoint_load(ckpt_path, &sid, &step, loaded, n_params) != 0, "ckpt corruption rejected");
    remove(ckpt_path);

    wubu_compute_hive_destroy(&h1);
    wubu_compute_hive_destroy(&h4);
}

static void test_end_to_end_pretrain(void)
{
    printf("[Test 5] End-to-End Pretraining: 3 WuBu Spaces x 3 Compute Tiers\n");
    WuBuSpaceKind spaces[3] = { WUBU_SPACE_SHAKESPEARE, WUBU_SPACE_GOKU_2D, WUBU_SPACE_JOINT };
    WuBuComputeTier tiers[3] = { WUBU_TIER_TINY, WUBU_TIER_MID, WUBU_TIER_HIVE };

    for (int s = 0; s < 3; s++) {
        for (int t = 0; t < 3; t++) {
            WuBuPretrainConfig cfg = wubu_pretrain_preset(spaces[s], tiers[t]);
            cfg.steps = 30;
            WuBuPretrainResult res;
            int rc = wubu_pretrain_run(&cfg, &res);
            CHECK(rc == 0, "pretrain rc=%d (space=%d tier=%d)", rc, s, t);
            CHECK(res.final_loss < res.initial_loss,
                  "loss did not decrease (space=%d tier=%d): %.4f -> %.4f",
                  s, t, res.initial_loss, res.final_loss);
            CHECK(res.max_ball_c_norm_sq < 1.0,
                  "ball closure violated: %.6f", res.max_ball_c_norm_sq);
            CHECK(res.peak_tile_scratch_bytes <= res.tile_budget_bytes,
                  "tile budget violated: %zu > %zu",
                  res.peak_tile_scratch_bytes, res.tile_budget_bytes);
            if (spaces[s] == WUBU_SPACE_GOKU_2D) {
                CHECK(res.final_metric > res.initial_metric,
                      "Goku PSNR did not increase: %.2f -> %.2f",
                      res.initial_metric, res.final_metric);
            }
            if (spaces[s] == WUBU_SPACE_SHAKESPEARE) {
                CHECK(res.final_metric < res.initial_metric,
                      "Shakespeare perplexity did not drop: %.2f -> %.2f",
                      res.initial_metric, res.final_metric);
            }
        }
    }
}

int main(void)
{
    test_level0_register();
    test_level1_tiling();
    test_level2_space();
    test_level3_hive();
    test_end_to_end_pretrain();

    printf("\n=== WuBuPreTrain Test Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

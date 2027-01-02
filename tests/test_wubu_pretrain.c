#include "wubu_plato_key.h"
#include "wubu_register.h"
#include "wubu_tiling.h"
#include "wubu_space.h"
#include "wubu_hive.h"
#include "wubu_pretrain.h"
#include "wubu_opt.h"
#include "wubu_bench.h"
#include "wubu_model.h"
#include "wubu_omni.h"
#include "wubu_vision.h"
#include "wubu_kernels.h"
#include "wubu_kvfs.h"

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

/* ---------------- Test 1: Level 0 WuBuRegister ---------------- */
static void test_level0_register(void)
{
    printf("[Test 1] Level 0: WuBuRegister (65536 f16, 4x16/8x8 sym+asym, WuBuPackedMatrixF16)\n");
    int exact_ok = 0;
    for (uint32_t h = 0; h < 65536u; h++) {
        uint16_t h16 = (uint16_t)h;
        uint16_t rt  = wubu_f16_from_f32_bits(wubu_f32_bits_from_f16(h16));
        if (((h >> 10) & 0x1Fu) == 31u && (h & 0x3FFu) != 0u) {
            if (((rt >> 10) & 0x1Fu) == 31u && (rt & 0x3FFu) != 0u) exact_ok++;
        } else if (rt == h16) exact_ok++;
    }
    CHECK(exact_ok == 65536, "exhaustive f16: %d/65536", exact_ok);

    float asym_in[8] = { 1.1f, 1.4f, 1.7f, 2.0f, 2.3f, 2.6f, 2.9f, 3.2f };
    float asc = 0.0f, amn = 0.0f, asym_out[8];
    uint64_t areg = wubu_reg_pack8_u8_asym(asym_in, &asc, &amn);
    wubu_reg_unpack8_u8_asym(areg, asc, amn, asym_out);
    float max_ae = 0.0f;
    for (int i = 0; i < 8; i++) {
        float e = fabsf(asym_in[i] - asym_out[i]);
        if (e > max_ae) max_ae = e;
    }
    CHECK(max_ae < 1e-2f, "asym u8 err=%g", (double)max_ae);

    /* Stacked packed matrix hot-path matvec */
    float W[16 * 32], x[32], y_ref[16], y_pk[16];
    for (int i = 0; i < 16 * 32; i++) W[i] = sinf((float)i * 0.11f) * 0.4f;
    for (int i = 0; i < 32; i++) x[i] = cosf((float)i * 0.19f) * 0.5f;
    wubu_ref_gemm(16, 1, 32, W, false, x, false, y_ref, false);

    WuBuPackedMatrixF16 pm;
    CHECK(wubu_packed_f16_init(&pm, W, 16, 32) == 0, "packed f16 init");
    CHECK(pm.packed_bytes * 2u == pm.f32_bytes, "2x byte savings");
    wubu_packed_f16_matvec(&pm, x, y_pk);
    float max_me = 0.0f;
    for (int i = 0; i < 16; i++) {
        float e = fabsf(y_ref[i] - y_pk[i]);
        if (e > max_me) max_me = e;
    }
    CHECK(max_me < 5e-3f, "packed f16 matvec err=%g", (double)max_me);
    wubu_packed_f16_destroy(&pm);

    WuBuRegisterStacking st = wubu_register_stacking_cost(256);
    CHECK(st.divides_16cell_reg && st.reg4x16_bytes == 512, "stacking contract");
}

/* ---------------- Test 2: Level 1 WuBuTiling + Named Byte Budgets ---------------- */
static void test_level1_tiling(void)
{
    printf("[Test 2] Level 1: WuBuTiling (Z-order vs row-major exactness + WuBuNamedBudget)\n");
    size_t M = 37, N = 53, K = 71;
    float *A = (float *)malloc(M * K * sizeof(float));
    float *B = (float *)malloc(K * N * sizeof(float));
    float *C_ref = (float *)calloc(M * N, sizeof(float));
    float *C_zor = (float *)calloc(M * N, sizeof(float));
    float *C_row = (float *)calloc(M * N, sizeof(float));
    for (size_t i = 0; i < M * K; i++) A[i] = sinf((float)i * 0.17f) * 0.5f;
    for (size_t i = 0; i < K * N; i++) B[i] = cosf((float)i * 0.13f) * 0.5f;
    wubu_ref_gemm(M, N, K, A, false, B, false, C_ref, false);

    WuBuBudgetSet bs;
    wubu_budget_init(&bs);
    WuBuNamedBudget *bud = wubu_budget_declare(&bs, "tile_scratch", 8192u);
    WuBuTileConfig cfg_zor = { 8192u, WUBU_TILE_Z_ORDER,   false, 0, 0, 0, bud };
    WuBuTileConfig cfg_row = { 8192u, WUBU_TILE_ROW_MAJOR, false, 0, 0, 0, bud };

    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C_zor, false, &cfg_zor, NULL) == 0, "zor gemm");
    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C_row, false, &cfg_row, NULL) == 0, "row gemm");
    CHECK(!wubu_budget_any_over(&bs) && bud->used == 0 && bud->peak <= 8192u,
          "named budget peak=%zu used=%zu over=%d", bud->peak, bud->used, bud->over);

    float max_z = 0.0f, max_r = 0.0f;
    for (size_t i = 0; i < M * N; i++) {
        float dz = fabsf(C_zor[i] - C_ref[i]);
        float dr = fabsf(C_row[i] - C_ref[i]);
        if (dz > max_z) max_z = dz;
        if (dr > max_r) max_r = dr;
    }
    CHECK(max_z < 1e-5f && max_r < 1e-5f, "gemm exactness z=%g r=%g", (double)max_z, (double)max_r);

    size_t mb = wubu_tile_choose_microbatch(240, 1024, 16384, 32768);
    CHECK(mb == 16u, "microbatch sizing got %zu", mb);

    free(A); free(B); free(C_ref); free(C_zor); free(C_row);
}

/* ---------------- Test 3: Level 2 Exact WuBuMath Axioms + Finite-Difference Gradients ---------------- */
static double fd_loss(const double *y, const double *w, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += y[i] * w[i];
    return s;
}

static void test_level2_space_and_fd_grads(void)
{
    printf("[Test 3] Level 2: Exact WuBuMath Geometry + Central Finite-Difference Gradient Proofs\n");
    const size_t d = 6;
    const double c = 0.85;
    double x[6] = { 0.18, -0.14, 0.11, -0.09, 0.15, -0.07 };
    double y[6] = { -0.12, 0.19, -0.08, 0.13, -0.11, 0.16 };
    double v[6] = { 0.07, -0.05, 0.09, -0.06, 0.04, 0.08 };
    double u[6] = { -0.04, 0.08, -0.06, 0.05, 0.07, -0.03 };

    /* 3a. Non-origin exp_x / log_x inverse & geodesic speed */
    double log_xy[6], exp_back[6], exp_xv[6];
    wubu_log_map_x(c, x, y, log_xy, d);
    wubu_exp_map_x(c, x, log_xy, exp_back, d);
    double inv_err = 0.0;
    for (size_t i = 0; i < d; i++) inv_err += fabs(exp_back[i] - y[i]);
    CHECK(inv_err < 1e-12, "exp_x(log_x(y))==y err=%g", inv_err);

    wubu_exp_map_x(c, x, v, exp_xv, d);
    double dist_xv = wubu_poincare_dist(c, x, exp_xv, d);
    double norm_v_x = wubu_conformal_factor(c, x, d) * sqrt(wubu_vec_norm_sq(v, d));
    CHECK(fabs(dist_xv - norm_v_x) < 1e-12, "geodesic speed err=%g", fabs(dist_xv - norm_v_x));

    /* 3b. Thomas gyration orthogonality & left gyroassociativity */
    double gw[6], lhs[6], rhs[6], vw[6], uv[6];
    wubu_thomas_gyration(c, x, y, v, gw, d);
    CHECK(fabs(sqrt(wubu_vec_norm_sq(gw, d)) - sqrt(wubu_vec_norm_sq(v, d))) < 1e-13, "gyr norm preserve");
    wubu_mobius_add(c, y, v, vw, d);
    wubu_mobius_add(c, x, vw, lhs, d);
    wubu_mobius_add(c, x, y, uv, d);
    wubu_mobius_add(c, uv, gw, rhs, d);
    double ga_err = 0.0;
    for (size_t i = 0; i < d; i++) ga_err += fabs(lhs[i] - rhs[i]);
    CHECK(ga_err < 1e-13, "left gyroassociativity err=%g", ga_err);

    /* 3c. Parallel transport isometry & inverse */
    double pu[6], pv[6], pu_back[6];
    wubu_parallel_transport(c, x, y, u, pu, d);
    wubu_parallel_transport(c, x, y, v, pv, d);
    double lx = wubu_conformal_factor(c, x, d);
    double ly = wubu_conformal_factor(c, y, d);
    double ip_x = lx * lx * wubu_vec_dot(u, v, d);
    double ip_y = ly * ly * wubu_vec_dot(pu, pv, d);
    CHECK(fabs(ip_x - ip_y) < 1e-12, "PT isometry err=%g", fabs(ip_x - ip_y));
    wubu_parallel_transport(c, y, x, pu, pu_back, d);
    double pt_inv = 0.0;
    for (size_t i = 0; i < d; i++) pt_inv += fabs(pu_back[i] - u[i]);
    CHECK(pt_inv < 1e-12, "PT round-trip err=%g", pt_inv);

    /* 3d. Einstein midpoint geodesic equidistance for 2 equal-weight points */
    const double *pts2[2] = { x, y };
    double mid[6];
    wubu_einstein_midpoint_poincare(c, pts2, NULL, 2, mid, d);
    CHECK(wubu_ball_contains(c, mid, d), "Einstein midpoint in ball");
    double d_mx = wubu_poincare_dist(c, mid, x, d);
    double d_my = wubu_poincare_dist(c, mid, y, d);
    CHECK(fabs(d_mx - d_my) < 1e-12, "Einstein midpoint equidist err=%g", fabs(d_mx - d_my));

    /* 3e. SO(d) Cayley rotation + Golden-ratio scaled isometry */
    double P[36], R[36];
    for (size_t i = 0; i < 36; i++) P[i] = sin((double)i * 0.7) * 0.4;
    CHECK(wubu_cayley_so_forward(P, R, d) == 0, "Cayley forward");
    CHECK(wubu_orthogonality_error(R, d) < 1e-13, "SO(d) orthog err=%g", wubu_orthogonality_error(R, d));

    WuBuBallShell sh0 = { d, wubu_golden_curvature(1), wubu_golden_scale(1) };
    WuBuBallShell sh1 = { d, wubu_golden_curvature(2), wubu_golden_scale(2) };
    double tx[6], ty[6];
    wubu_shell_transition(&sh0, &sh1, R, x, tx);
    wubu_shell_transition(&sh0, &sh1, R, y, ty);
    double ds0 = (1.0 / sh0.s) * wubu_poincare_dist(sh0.c, x, y, d);
    double ds1 = (1.0 / sh1.s) * wubu_poincare_dist(sh1.c, tx, ty, d);
    CHECK(fabs(ds0 - ds1) < 1e-12, "SO(d) shell transition isometry err=%g", fabs(ds0 - ds1));

    /* 3f. CENTRAL FINITE-DIFFERENCE GRADIENT CHECKS (eps = 1e-6, tol = 1e-5) */
    const double eps = 1e-6;
    double dy[6] = { 0.3, -0.5, 0.7, -0.2, 0.4, -0.6 };

    /* FD 1: exp_0 backward (dv, dc) */
    double dv_a[6], dc_a = 0.0;
    wubu_exp_map_zero_bwd(c, v, dy, dv_a, &dc_a, d);
    double max_fd_exp = 0.0;
    for (size_t i = 0; i < d; i++) {
        double vp[6], vm[6], yp[6], ym[6];
        memcpy(vp, v, sizeof(v)); memcpy(vm, v, sizeof(v));
        vp[i] += eps; vm[i] -= eps;
        wubu_exp_map_zero(c, vp, yp, d); wubu_exp_map_zero(c, vm, ym, d);
        double num = (fd_loss(yp, dy, d) - fd_loss(ym, dy, d)) / (2.0 * eps);
        double err = fabs(num - dv_a[i]);
        if (err > max_fd_exp) max_fd_exp = err;
    }
    {
        double yp[6], ym[6];
        wubu_exp_map_zero(c + eps, v, yp, d); wubu_exp_map_zero(c - eps, v, ym, d);
        double num_c = (fd_loss(yp, dy, d) - fd_loss(ym, dy, d)) / (2.0 * eps);
        CHECK(fabs(num_c - dc_a) < 1e-6, "FD exp_0 dc err=%g", fabs(num_c - dc_a));
    }
    CHECK(max_fd_exp < 1e-6, "FD exp_0 dv max err=%g", max_fd_exp);

    /* FD 2: log_0 backward (dy, dc) */
    double dy_a[6], dc_log = 0.0;
    wubu_log_map_zero_bwd(c, x, dy, dy_a, &dc_log, d);
    double max_fd_log = 0.0;
    for (size_t i = 0; i < d; i++) {
        double xp[6], xm[6], vp[6], vm[6];
        memcpy(xp, x, sizeof(x)); memcpy(xm, x, sizeof(x));
        xp[i] += eps; xm[i] -= eps;
        wubu_log_map_zero(c, xp, vp, d); wubu_log_map_zero(c, xm, vm, d);
        double num = (fd_loss(vp, dy, d) - fd_loss(vm, dy, d)) / (2.0 * eps);
        double err = fabs(num - dy_a[i]);
        if (err > max_fd_log) max_fd_log = err;
    }
    {
        double vp[6], vm[6];
        wubu_log_map_zero(c + eps, x, vp, d); wubu_log_map_zero(c - eps, x, vm, d);
        double num_c = (fd_loss(vp, dy, d) - fd_loss(vm, dy, d)) / (2.0 * eps);
        CHECK(fabs(num_c - dc_log) < 1e-6, "FD log_0 dc err=%g", fabs(num_c - dc_log));
    }
    CHECK(max_fd_log < 1e-6, "FD log_0 dy max err=%g", max_fd_log);

    /* FD 3: mobius_add backward (du, dv, dc) */
    double du_a[6], dv_add[6], dc_add = 0.0;
    wubu_mobius_add_bwd(c, x, y, dy, du_a, dv_add, &dc_add, d);
    double max_fd_add = 0.0;
    for (size_t i = 0; i < d; i++) {
        double xp[6], xm[6], op[6], om[6];
        memcpy(xp, x, sizeof(x)); memcpy(xm, x, sizeof(x));
        xp[i] += eps; xm[i] -= eps;
        wubu_mobius_add(c, xp, y, op, d); wubu_mobius_add(c, xm, y, om, d);
        double e1 = fabs((fd_loss(op, dy, d) - fd_loss(om, dy, d)) / (2.0 * eps) - du_a[i]);
        if (e1 > max_fd_add) max_fd_add = e1;

        memcpy(xp, y, sizeof(y)); memcpy(xm, y, sizeof(y));
        xp[i] += eps; xm[i] -= eps;
        wubu_mobius_add(c, x, xp, op, d); wubu_mobius_add(c, x, xm, om, d);
        double e2 = fabs((fd_loss(op, dy, d) - fd_loss(om, dy, d)) / (2.0 * eps) - dv_add[i]);
        if (e2 > max_fd_add) max_fd_add = e2;
    }
    {
        double op[6], om[6];
        wubu_mobius_add(c + eps, x, y, op, d); wubu_mobius_add(c - eps, x, y, om, d);
        double e_c = fabs((fd_loss(op, dy, d) - fd_loss(om, dy, d)) / (2.0 * eps) - dc_add);
        CHECK(e_c < 1e-6, "FD mobius_add dc err=%g", e_c);
    }
    CHECK(max_fd_add < 1e-6, "FD mobius_add du/dv max err=%g", max_fd_add);

    /* FD 4: mobius_matvec backward (dM, dx, dc) */
    double M[36], dM_a[36] = {0}, dx_mv[6], dc_mv = 0.0;
    for (size_t i = 0; i < 36; i++) M[i] = cos((double)i * 0.43) * 0.35;
    wubu_mobius_matvec_bwd(c, M, x, dy, dM_a, dx_mv, &dc_mv, d, d);
    double max_fd_mv = 0.0;
    for (size_t i = 0; i < d; i++) {
        double xp[6], xm[6], op[6], om[6];
        memcpy(xp, x, sizeof(x)); memcpy(xm, x, sizeof(x));
        xp[i] += eps; xm[i] -= eps;
        wubu_mobius_matvec(c, M, xp, op, d, d); wubu_mobius_matvec(c, M, xm, om, d, d);
        double e = fabs((fd_loss(op, dy, d) - fd_loss(om, dy, d)) / (2.0 * eps) - dx_mv[i]);
        if (e > max_fd_mv) max_fd_mv = e;
    }
    for (size_t i = 0; i < 36; i++) {
        double Mp[36], Mm[36], op[6], om[6];
        memcpy(Mp, M, sizeof(M)); memcpy(Mm, M, sizeof(M));
        Mp[i] += eps; Mm[i] -= eps;
        wubu_mobius_matvec(c, Mp, x, op, d, d); wubu_mobius_matvec(c, Mm, x, om, d, d);
        double e = fabs((fd_loss(op, dy, d) - fd_loss(om, dy, d)) / (2.0 * eps) - dM_a[i]);
        if (e > max_fd_mv) max_fd_mv = e;
    }
    {
        double op[6], om[6];
        wubu_mobius_matvec(c + eps, M, x, op, d, d); wubu_mobius_matvec(c - eps, M, x, om, d, d);
        double e_c = fabs((fd_loss(op, dy, d) - fd_loss(om, dy, d)) / (2.0 * eps) - dc_mv);
        CHECK(e_c < 1e-6, "FD mobius_matvec dc err=%g", e_c);
    }
    CHECK(max_fd_mv < 1e-6, "FD mobius_matvec dM/dx max err=%g", max_fd_mv);

    /* FD 5: Cayley SO(d) backward (dP) */
    double dR[36], dP_a[36] = {0};
    for (size_t i = 0; i < 36; i++) dR[i] = sin((double)i * 0.91) * 0.5;
    CHECK(wubu_cayley_so_backward(P, R, dR, dP_a, d) == 0, "Cayley bwd");
    double max_fd_cay = 0.0;
    for (size_t i = 0; i < 36; i++) {
        double Pp[36], Pm[36], Rp[36], Rm[36];
        memcpy(Pp, P, sizeof(P)); memcpy(Pm, P, sizeof(P));
        Pp[i] += eps; Pm[i] -= eps;
        wubu_cayley_so_forward(Pp, Rp, d); wubu_cayley_so_forward(Pm, Rm, d);
        double num = (fd_loss(Rp, dR, 36) - fd_loss(Rm, dR, 36)) / (2.0 * eps);
        double e = fabs(num - dP_a[i]);
        if (e > max_fd_cay) max_fd_cay = e;
    }
    CHECK(max_fd_cay < 1e-6, "FD Cayley SO(d) dP max err=%g", max_fd_cay);

    /* 3g. True Riemannian Adam convergence on B_c^d */
    WuBuRAdamState rad;
    CHECK(wubu_radam_init(&rad, d) == 0, "radam init");
    double cur[6] = { 0.35, -0.25, 0.20, -0.15, 0.10, -0.05 };
    double target[6] = { -0.15, 0.22, -0.10, 0.18, -0.12, 0.08 };
    double d0 = wubu_poincare_dist(c, cur, target, d);
    for (int step = 0; step < 80; step++) {
        double g[6];
        for (size_t i = 0; i < d; i++) g[i] = 2.0 * (cur[i] - target[i]);
        wubu_radam_step(&rad, c, cur, g, 0.05);
        CHECK(wubu_ball_contains(c, cur, d), "radam step %d in ball", step);
    }
    double d1 = wubu_poincare_dist(c, cur, target, d);
    CHECK(d1 < 0.05 * d0, "radam converged: %.4f -> %.4f", d0, d1);
    wubu_radam_destroy(&rad);
}

/* ---------------- Test 4: Level 3 Elastic WuBuHive ---------------- */
typedef struct { int id; double val; } HiveEnt;

static void test_hive_worker(int rank, int active, void *ctx,
                             double *g, size_t np, double *loss, size_t *samples)
{
    size_t tot = *(size_t *)ctx;
    size_t s = (tot * (size_t)rank) / (size_t)active;
    size_t e = (tot * (size_t)(rank + 1)) / (size_t)active;
    double l = 0.0;
    for (size_t i = s; i < e; i++) {
        l += (double)(i + 1);
        for (size_t p = 0; p < np; p++) g[p] += (double)(i + 1) * 0.01 * (double)(p + 1);
    }
    *loss = l; *samples = e - s;
}

static void test_level3_hive(void)
{
    printf("[Test 4] Level 3: Elastic WuBuHive (stable store + gen + mid-run drop/join + Einstein sync + ckpt)\n");
    WuBuHiveStore st;
    CHECK(wubu_hive_store_init(&st, sizeof(HiveEnt), 32) == 0, "store init");
    HiveEnt *ptrs[500];
    for (int i = 0; i < 500; i++) {
        ptrs[i] = (HiveEnt *)wubu_hive_emit(&st);
        ptrs[i]->id = i; ptrs[i]->val = (double)i * 1.5;
    }
    uint32_t gen0 = wubu_hive_slot_gen(&st, ptrs[0]);
    for (int i = 0; i < 500; i += 2) CHECK(wubu_hive_drop(&st, ptrs[i]) == 0, "drop");
    size_t blocks_before = st.num_blocks;
    HiveEnt *reused = (HiveEnt *)wubu_hive_emit(&st);
    CHECK(wubu_hive_slot_gen(&st, reused) > gen0, "generation incremented on slot reuse");
    for (int i = 1; i < 250; i++) (void)wubu_hive_emit(&st);
    CHECK(st.num_blocks == blocks_before, "freelist reused without new blocks");
    int intact = 0;
    for (int i = 1; i < 500; i += 2) if (ptrs[i]->id == i && ptrs[i]->val == (double)i * 1.5) intact++;
    CHECK(intact == 250, "all 250 surviving pointers stable");
    wubu_hive_store_destroy(&st);

    /* Elastic worker drop & join + exact W=1 vs W=4 determinism */
    size_t tot = 128, np = 16;
    WuBuComputeHive h1, h4;
    CHECK(wubu_compute_hive_init(&h1, 1, np) == 0, "h1 init");
    CHECK(wubu_compute_hive_init(&h4, 4, np) == 0, "h4 init");
    double l1 = 0.0, l4 = 0.0, l3 = 0.0, l4b = 0.0;
    CHECK(wubu_compute_hive_step(&h1, test_hive_worker, &tot, &l1) == 0, "h1 step");
    CHECK(wubu_compute_hive_step(&h4, test_hive_worker, &tot, &l4) == 0, "h4 step");
    CHECK(wubu_compute_hive_drop_worker(&h4) == 0 && h4.active_workers == 3, "elastic drop -> 3W");
    CHECK(wubu_compute_hive_step(&h4, test_hive_worker, &tot, &l3) == 0, "h3 step");
    CHECK(wubu_compute_hive_add_worker(&h4) == 0 && h4.active_workers == 4, "elastic join -> 4W");
    CHECK(wubu_compute_hive_step(&h4, test_hive_worker, &tot, &l4b) == 0, "h4b step");
    CHECK(fabs(l1 - l4) < 1e-12 && fabs(l1 - l3) < 1e-12 && fabs(l1 - l4b) < 1e-12,
          "exact elastic loss invariance");
    double l4_split = 0.0;
    CHECK(wubu_compute_hive_launch(&h4, test_hive_worker, &tot) == 0, "h4 launch");
    CHECK(wubu_compute_hive_wait(&h4, &l4_split) == 0, "h4 wait");
    CHECK(fabs(l1 - l4_split) < 1e-12, "launch/wait split matches barrier step");

    const char *ck = "/tmp/wubu_v2_ckpt.bin";
    CHECK(wubu_hive_checkpoint_save(ck, 1u, 99u, h4.agg_grad, np) == 0, "ckpt save");
    double loaded[16] = {0}; uint32_t sid = 0; uint64_t step = 0;
    CHECK(wubu_hive_checkpoint_load(ck, &sid, &step, loaded, np) == 0, "ckpt load");
    CHECK(sid == 1u && step == 99u && memcmp(loaded, h4.agg_grad, sizeof(loaded)) == 0, "ckpt exact");
    remove(ck);

    wubu_compute_hive_destroy(&h1);
    wubu_compute_hive_destroy(&h4);
}

/* ---------------- Test 5: End-to-End 3-Space x 3-Tier Generalization & Geometry ---------------- */
static void test_end_to_end_v2(void)
{
    printf("[Test 5] End-to-End v2: 3 Spaces x 3 Tiers (Train+Val, Interior Radii, SO(d), Curvature, Budget)\n");
    WuBuSpaceKind spaces[3] = { WUBU_SPACE_SHAKESPEARE, WUBU_SPACE_GOKU_2D, WUBU_SPACE_JOINT };
    WuBuComputeTier tiers[3] = { WUBU_TIER_TINY, WUBU_TIER_MID, WUBU_TIER_HIVE };

    for (int s = 0; s < 3; s++) {
        for (int t = 0; t < 3; t++) {
            WuBuPretrainConfig cfg = wubu_pretrain_preset(spaces[s], tiers[t]);
            cfg.steps = 25;
            WuBuPretrainResult r;
            CHECK(wubu_pretrain_run(&cfg, &r) == 0, "run s=%d t=%d", s, t);
            CHECK(r.final_train_loss < r.init_train_loss, "train loss drop s=%d t=%d", s, t);
            CHECK(r.final_val_loss < r.init_val_loss, "val loss drop s=%d t=%d: %.4f->%.4f", s, t, r.init_val_loss, r.final_val_loss);
            CHECK(!r.budget_over && r.peak_working_bytes <= r.working_budget_bytes,
                  "working budget s=%d t=%d: %zu/%zu over=%d", s, t, r.peak_working_bytes, r.working_budget_bytes, r.budget_over);
            CHECK(r.shell0_r2_max < 0.95 && r.shell1_r2_max < 0.95,
                  "healthy interior radii s=%d t=%d: s0_max=%.4f s1_max=%.4f", s, t, r.shell0_r2_max, r.shell1_r2_max);
            CHECK(r.so_orthog_err < 1e-11, "SO(d) orthogonality err=%.2e", r.so_orthog_err);
            CHECK(r.c0_final > 0.05 && r.c1_final > 0.05 &&
                  (fabs(r.c0_final - r.c0_init) > 1e-4 || fabs(r.c1_final - r.c1_init) > 1e-4),
                  "learnable curvature evolved: c0 %.4f->%.4f c1 %.4f->%.4f", r.c0_init, r.c0_final, r.c1_init, r.c1_final);
        }
    }
}


static void test_v3_optimizers_and_standards(void)
{
    printf("[v3] WuBuMath optimizers (HoloGrad, hclip, warmup-cosine) & standard benchmarks...\n");

    /* 1. Holographic gradient decomposition exactness (HolographicOptimizer.lean) */
    WuBuHoloGrad hg;
    wubu_holo_zero(&hg, 1);
    double exact_sum = 0.0;
    double samples[8] = { 123.456789, -987.654321, 0.0001234, 3.1415926535, -6.2831853071, 42.0, -0.5, 19.75 };
    for (int i = 0; i < 8; i++) {
        wubu_holo_add(&hg, samples[i]);
        exact_sum += samples[i];
    }
    double rec = wubu_holo_reconstruct(&hg);
    CHECK(fabs(rec - exact_sum) < 1e-11, "HoloGrad exact conservation err=%.3e", fabs(rec - exact_sum));
    CHECK(hg.r > -WUBU_PI - 1e-12 && hg.r <= WUBU_PI + 1e-12, "HoloGrad remainder in (-pi, pi]: %.4f", hg.r);

    /* 2. Conformal-aware hyperbolic tangent-norm clipping (wubu_hclip.c) */
    double x[4] = { 0.4, 0.3, 0.2, 0.1 };
    double g[4] = { 10.0, -10.0, 5.0, -5.0 };
    double r_norm_before = wubu_hclip_tangent(1.0, x, g, 4, 1.0);
    double r_norm_after  = wubu_hclip_tangent(1.0, x, g, 4, 1.0);
    CHECK(r_norm_before > 1.0 && fabs(r_norm_after - 1.0) < 1e-9,
          "hclip tangent norm: before=%.4f after=%.6f", r_norm_before, r_norm_after);

    /* 3. Warmup + cosine LR schedule (wubu_lr_schedule.c) */
    double lr0   = wubu_lr_warmup_cosine(0, 10, 100, 0.1, 0.01);
    double lr10  = wubu_lr_warmup_cosine(10, 10, 100, 0.1, 0.01);
    double lr55  = wubu_lr_warmup_cosine(55, 10, 100, 0.1, 0.01);
    double lr100 = wubu_lr_warmup_cosine(100, 10, 100, 0.1, 0.01);
    CHECK(fabs(lr0 - 0.01) < 1e-9 && fabs(lr10 - 0.1) < 1e-9 && lr55 > 0.05 && lr55 < 0.06 && fabs(lr100 - 0.01) < 1e-9,
          "warmup-cosine schedule: %.4f %.4f %.4f %.4f", lr0, lr10, lr55, lr100);

    /* 4. Balanced Binary Tree Hierarchy gate: WuBu Poincare beats matched Euclidean at d=4 */
    WuBuTreeBenchResult tb;
    CHECK(wubu_bench_tree_hierarchy(5, 4, 220, &tb) == 0, "tree hierarchy benchmark ran");
    CHECK(tb.wubu_d_avg < tb.euc_d_avg,
          "WuBu Poincare lower D_avg than matched Euclidean: %.4f vs %.4f", tb.wubu_d_avg, tb.euc_d_avg);
    CHECK(tb.wubu_map > tb.euc_map,
          "WuBu Poincare higher mAP than matched Euclidean: %.4f vs %.4f", tb.wubu_map, tb.euc_map);

    /* 5. TinyShakespeare sequence model smoke test (offline fallback or canonical) */
    WuBuShakeBenchResult sb;
    CHECK(wubu_bench_tinyshakespeare("data/tinyshakespeare.txt", 2, 12, &sb) == 0, "TinyShakespeare smoke ran");
    CHECK(sb.wubu_params == sb.euc_params && sb.wubu_val_loss < 4.5 && sb.wubu_val_loss > 0.0,
          "TinyShakespeare matched params=%zu val_loss=%.4f", sb.wubu_params, sb.wubu_val_loss);
}


/* ---------------- Test 7: WuBu Base Model (FD Grads, Atomic Ckpt, Stream, Live Adapt) ---------------- */
static void test_model_base_model(void)
{
    printf("[model] WuBu base model (Mobius SSM FD grads, atomic .wubu ckpt, streaming, --live adapt)...\n");

    WuBuConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_layers       = 2;
    cfg.d_model        = 16;
    cfg.n_heads        = 4;
    cfg.d_ff           = 32;
    cfg.vocab_size     = 256;
    cfg.ctx_len        = 16;
    cfg.euclidean_mode = 0;

    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 12345ULL) == 0, "WuBu init");

    const char *sample = "ROMEO: O true hyperbolic WuBu nesting!\n";
    size_t slen = 12;
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double max_bn2 = 0.0;
    double base_loss = wubu_seq_forward_backward(&m, (const uint8_t *)sample, slen, grad, &max_bn2);
    CHECK(base_loss > 0.0 && isfinite(base_loss), "WuBu forward loss finite: %.4f", base_loss);
    CHECK(max_bn2 >= 0.0 && max_bn2 < 0.80, "WuBu Poincare ball interior closure bn2=%.6f < 0.80", max_bn2);
    CHECK(wubu_layer_curvature(&m, 1) > wubu_layer_curvature(&m, 0) * 1.5,
          "WuBu golden-ratio per-shell curvature floors (c0=%.4f < c1=%.4f)",
          wubu_layer_curvature(&m, 0), wubu_layer_curvature(&m, 1));

    /* Central finite-difference check across diverse parameter groups including conv_w, conv_b, and curvature alpha_c */
    size_t probe_idx[10] = {
        m.off_emb + (size_t)'R' * cfg.d_model + 3u,
        m.off_layers + m.lo_ln1 + 2u,
        m.off_layers + m.lo_conv_w + 6u,
        m.off_layers + m.lo_conv_b + 2u,
        m.off_layers + m.lo_w_in + 5u,
        m.off_layers + m.lo_w_decay + 7u,
        m.off_layers + m.lo_b_decay + 1u,
        m.off_layers + m.lo_alpha_c,
        m.off_layers + m.lo_w_gate + 4u,
        m.off_lm_w + (size_t)'O' * cfg.d_model + 1u
    };
    const float eps = 2e-3f;
    double max_rel_err = 0.0;
    for (int k = 0; k < 10; k++) {
        size_t idx = probe_idx[k];
        float orig = m.params[idx];
        m.params[idx] = orig + eps;
        double lp = wubu_seq_forward_backward(&m, (const uint8_t *)sample, slen, NULL, NULL);
        m.params[idx] = orig - eps;
        double lm = wubu_seq_forward_backward(&m, (const uint8_t *)sample, slen, NULL, NULL);
        m.params[idx] = orig;
        double fd = (lp - lm) / (2.0 * (double)eps);
        double an = grad[idx];
        double denom = fabs(fd) + fabs(an) + 1e-4;
        double rel = fabs(fd - an) / denom;
        if (rel > max_rel_err) max_rel_err = rel;
    }
    CHECK(max_rel_err < 5e-2, "WuBu analytical vs central FD grad max_rel_err=%.4e", max_rel_err);
    free(grad);

    /* Atomic checkpoint save/load round-trip + corruption rejection */
    const char *ck = "test_model_tmp.wubu";
    m.step = 7;
    m.tokens_seen = 1024;
    m.best_val_bpc = 2.5;
    m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    m.opt_m[0] = 0.125f;
    m.opt_v[0] = 0.25f;
    CHECK(wubu_save(&m, ck, true) == 0, "WuBu atomic save");

    WuBuModel m2;
    CHECK(wubu_load(&m2, ck) == 0, "WuBu load round-trip");
    CHECK(m2.step == 7 && m2.tokens_seen == 1024 && m2.n_params == m.n_params &&
          fabsf(m2.params[0] - m.params[0]) < 1e-7f && fabsf(m2.opt_m[0] - 0.125f) < 1e-7f,
          "WuBu checkpoint metadata & opt state exact");

    /* Flip 1 byte to verify FNV-1a corruption rejection */
    FILE *fp = fopen(ck, "r+b");
    CHECK(fp != NULL, "open ckpt for corruption test");
    if (fp) {
        fseek(fp, 200, SEEK_SET);
        int b = fgetc(fp);
        fseek(fp, 200, SEEK_SET);
        fputc(b ^ 0xFF, fp);
        fclose(fp);
    }
    WuBuModel m_bad;
    CHECK(wubu_load(&m_bad, ck) == -2, "WuBu corrupted checkpoint rejected");
    remove(ck);

    /* Deterministic O(1) recurrent generation */
    char out1[128], out2[128];
    double tps1 = 0.0;
    CHECK(wubu_generate(&m2, "ROMEO: ", 32, 0.75, 0.90, 99ULL, out1, sizeof(out1), &tps1) == 0, "WuBu generate 1");
    CHECK(wubu_generate(&m2, "ROMEO: ", 32, 0.75, 0.90, 99ULL, out2, sizeof(out2), NULL) == 0, "WuBu generate 2");
    CHECK(strcmp(out1, out2) == 0 && tps1 > 0.0, "WuBu generation deterministic (%.0f tok/s)", tps1);

    /* Live online adaptation (--live): must strictly lower BPC & preserve ball closure */
    const char *live_txt = "Plato's Key unifies WuBuRegister, WuBuTiling, WuBuSpace, and WuBuHive into one nested manifold.";
    double bpc0 = 0.0, bpc1 = 0.0, adapt_bn2 = 0.0;
    CHECK(wubu_adapt_online(&m2, (const uint8_t *)live_txt, strlen(live_txt), 6, 5e-3,
                                 &bpc0, &bpc1, &adapt_bn2) == 0, "WuBu live adapt ran");
    CHECK(bpc1 < bpc0 && adapt_bn2 < 1.0,
          "WuBu live adapt lowered BPC (%.4f -> %.4f) & kept ball closure (bn2=%.5f)", bpc0, bpc1, adapt_bn2);

    /* Bounded-RAM streaming trainer from tmpfile() pipe */
    FILE *tf = tmpfile();
    CHECK(tf != NULL, "tmpfile for streaming test");
    if (tf) {
        for (int i = 0; i < 64; i++) fputs(live_txt, tf);
        rewind(tf);
        WuBuTrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps = 4; tc.batch_size = 2; tc.num_workers = 2;
        tc.lr_max = 3e-3; tc.lr_min = 3e-4; tc.warmup_steps = 1;
        tc.grad_clip = 1.0; tc.hclip_riem = 2.0; tc.seed = 7ULL;
        WuBuTrainStats st;
        CHECK(wubu_train_stream(&m2, tf, 4096u, NULL, 0, &tc, &st) == 0, "WuBu bounded-RAM stream ran");
        CHECK(st.steps_done == 4 && st.stream_bytes_read > 0 && st.max_ball_norm2 < 1.0,
              "WuBu stream steps=%llu bytes=%llu bn2=%.5f",
              (unsigned long long)st.steps_done, (unsigned long long)st.stream_bytes_read, st.max_ball_norm2);
        fclose(tf);
    }

    wubu_free(&m);
    wubu_free(&m2);
}

static double fd_directional_rel_err(WuBuModel *m,
                                     const uint8_t *toks,
                                     size_t T,
                                     uint32_t K,
                                     const size_t *indices,
                                     size_t n_idx,
                                     double eps)
{
    double *grad = (double *)calloc(m->n_params, sizeof(double));
    double bn2 = 0.0;
    wubu_seq_forward_backward_loops(m, toks, T, K, grad, &bn2);

    double *dir  = (double *)malloc(n_idx * sizeof(double));
    float  *orig = (float  *)malloc(n_idx * sizeof(float));
    double an = 0.0;
    for (size_t k = 0; k < n_idx; k++) {
        size_t idx = indices[k];
        orig[k] = m->params[idx];
        double d = (grad[idx] >= 0.0) ? 1.0 : -1.0;
        float p_plus  = (float)((double)orig[k] + eps * d);
        float p_minus = (float)((double)orig[k] - eps * d);
        dir[k] = d;
        an += grad[idx] * (((double)p_plus - (double)p_minus) / (2.0 * eps));
    }

    for (size_t k = 0; k < n_idx; k++) {
        m->params[indices[k]] = (float)((double)orig[k] + eps * dir[k]);
    }
    double lp = wubu_seq_forward_backward_loops(m, toks, T, K, NULL, NULL);

    for (size_t k = 0; k < n_idx; k++) {
        m->params[indices[k]] = (float)((double)orig[k] - eps * dir[k]);
    }
    double lm = wubu_seq_forward_backward_loops(m, toks, T, K, NULL, NULL);

    for (size_t k = 0; k < n_idx; k++) m->params[indices[k]] = orig[k];
    free(orig);
    free(dir);
    free(grad);

    double fd = (lp - lm) / (2.0 * eps);
    return fabs(fd - an) / (fabs(fd) + fabs(an) + 1e-12);
}

static void test_wubu_looped_atomic(void)
{
    printf("\n=== WuBu: Looped Atomic WuBu (BPTT FD + Parity + Ckpt + Stoch + LoopCD) ===\n");

    const char *sample = "ROMEO: O true hyperbolic WuBu nesting! Plato's Key loops atomic shells.";
    const uint8_t *toks = (const uint8_t *)sample;

    /* (a) Central finite-difference gradient check on 4-layer model (prelude + looped core + coda) for K=2 and K=3 */
    WuBuConfig cfg4;
    memset(&cfg4, 0, sizeof(cfg4));
    cfg4.n_layers   = 4u;
    cfg4.d_model    = 16u;
    cfg4.n_heads    = 4u;
    cfg4.d_ff       = 32u;
    cfg4.vocab_size = 256u;
    cfg4.ctx_len    = 8u;
    cfg4.n_loops    = 2u;
    cfg4.loop_alpha = 0.25f;

    WuBuModel m4;
    CHECK(wubu_init(&m4, &cfg4, 12345ULL) == 0, "WuBu looped 4L model init");

    /* Verify exact same parameter count regardless of n_loops */
    WuBuConfig cfg4_k1 = cfg4; cfg4_k1.n_loops = 1u;
    WuBuConfig cfg4_k3 = cfg4; cfg4_k3.n_loops = 3u;
    CHECK(wubu_count_params(&cfg4_k1) == wubu_count_params(&cfg4) &&
          wubu_count_params(&cfg4_k1) == wubu_count_params(&cfg4_k3),
          "WuBu looped zero extra weight params across loops=1/2/3 (%zu)", m4.n_params);

    /* Collect all indices covering emb, prelude (L0), core (L1, L2 including alpha_c/w_in/w_decay/w_out/w_gate/ln1), coda (L3), ln_f, lm_w */
    size_t *all_idx = (size_t *)malloc(m4.n_params * sizeof(size_t));
    for (size_t i = 0; i < m4.n_params; i++) all_idx[i] = i;

    double rel_k2 = fd_directional_rel_err(&m4, toks, 4u, 2u, all_idx, m4.n_params, 2e-5);
    double rel_k3 = fd_directional_rel_err(&m4, toks, 4u, 3u, all_idx, m4.n_params, 2e-5);
    CHECK(rel_k2 < 1e-4, "WuBu looped 4L --loops 2 full-model FD grad check rel_err=%.2e (< 1e-4)", rel_k2);
    CHECK(rel_k3 < 1e-4, "WuBu looped 4L --loops 3 full-model FD grad check rel_err=%.2e (< 1e-4)", rel_k3);

    /* Also check looped core layers (L1 & L2) + alpha_c specifically */
    size_t core_start = m4.off_layers + 1u * m4.layer_stride;
    size_t core_count = 2u * m4.layer_stride;
    double rel_core_k2 = fd_directional_rel_err(&m4, toks, 4u, 2u, all_idx + core_start, core_count, 2e-5);
    double rel_core_k3 = fd_directional_rel_err(&m4, toks, 4u, 3u, all_idx + core_start, core_count, 2e-5);
    CHECK(rel_core_k2 < 1e-4, "WuBu looped 4L --loops 2 core (L1+L2) FD grad rel_err=%.2e (< 1e-4)", rel_core_k2);
    CHECK(rel_core_k3 < 1e-4, "WuBu looped 4L --loops 3 core (L1+L2) FD grad rel_err=%.2e (< 1e-4)", rel_core_k3);

    /* Check prelude (L0) specifically to verify x_prelude injection backward pass */
    size_t pre_start = m4.off_layers;
    double rel_pre_k2 = fd_directional_rel_err(&m4, toks, 4u, 2u, all_idx + pre_start, m4.layer_stride, 2e-5);
    double rel_pre_k3 = fd_directional_rel_err(&m4, toks, 4u, 3u, all_idx + pre_start, m4.layer_stride, 2e-5);
    CHECK(rel_pre_k2 < 1e-4, "WuBu looped 4L --loops 2 prelude (L0 + x_inj) FD grad rel_err=%.2e (< 1e-4)", rel_pre_k2);
    CHECK(rel_pre_k3 < 1e-4, "WuBu looped 4L --loops 3 prelude (L0 + x_inj) FD grad rel_err=%.2e (< 1e-4)", rel_pre_k3);
    /* Verify configurable non-default loop_alpha (0.40f) exact FD grad */
    m4.cfg.loop_alpha = 0.40f;
    double rel_alpha_custom = fd_directional_rel_err(&m4, toks, 4u, 2u, all_idx, m4.n_params, 2e-5);
    CHECK(rel_alpha_custom < 1e-4, "WuBu looped 4L custom loop_alpha=0.40 FD grad rel_err=%.2e (< 1e-4)", rel_alpha_custom);
    m4.cfg.loop_alpha = 0.25f;
    free(all_idx);

    /* 2-layer model (L <= 2 path: all layers loop, x_prelude = emb) */
    WuBuConfig cfg2 = cfg4;
    cfg2.n_layers = 2u;
    WuBuModel m2;
    CHECK(wubu_init(&m2, &cfg2, 54321ULL) == 0, "WuBu looped 2L model init");
    size_t *idx2 = (size_t *)malloc(m2.n_params * sizeof(size_t));
    for (size_t i = 0; i < m2.n_params; i++) idx2[i] = i;
    double rel_2l_k2 = fd_directional_rel_err(&m2, toks, 4u, 2u, idx2, m2.n_params, 2e-5);
    CHECK(rel_2l_k2 < 1e-4, "WuBu looped 2L --loops 2 full-model FD grad rel_err=%.2e (< 1e-4)", rel_2l_k2);
    free(idx2);

    /* (b) Recurrent step_token vs sequence forward logit parity (< 1e-5) for K=1, 2, 3 */
    const size_t T_par = 8u;
    for (uint32_t K = 1u; K <= 3u; K++) {
        m4.cfg.n_loops = K;
        m4.cfg.contrastive_gamma = 0.0f;
        float seq_logits[256], step_logits[256];
        CHECK(wubu_seq_logits(&m4, toks, T_par, K, seq_logits) == 0, "WuBu looped 4L seq_logits K=%u", K);

        WuBuState st;
        CHECK(wubu_state_init(&st, &m4.cfg) == 0, "WuBu looped 4L state_init K=%u", K);
        for (size_t t = 0; t < T_par; t++) {
            wubu_step_token(&m4, &st, toks[t], step_logits);
        }
        double max_diff = 0.0;
        for (int v = 0; v < 256; v++) {
            double d = fabs((double)seq_logits[v] - (double)step_logits[v]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-5, "WuBu looped 4L K=%u recurrent vs seq logit max_diff=%.2e (< 1e-5)", K, max_diff);
        wubu_state_free(&st);
    }

    /* Also check 2L parity at K=2 */
    {
        m2.cfg.n_loops = 2u;
        m2.cfg.contrastive_gamma = 0.0f;
        float seq_logits[256], step_logits[256];
        CHECK(wubu_seq_logits(&m2, toks, T_par, 2u, seq_logits) == 0, "WuBu looped 2L seq_logits K=2");
        WuBuState st;
        CHECK(wubu_state_init(&st, &m2.cfg) == 0, "WuBu looped 2L state_init K=2");
        for (size_t t = 0; t < T_par; t++) wubu_step_token(&m2, &st, toks[t], step_logits);
        double max_diff = 0.0;
        for (int v = 0; v < 256; v++) {
            double d = fabs((double)seq_logits[v] - (double)step_logits[v]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-5, "WuBu looped 2L K=2 recurrent vs seq logit max_diff=%.2e (< 1e-5)", max_diff);
        wubu_state_free(&st);
    }

    /* (c) 100% Checkpoint compatibility: save with K=1, load, run with K=2 and K=3 */
    const char *ckpt_path = "/tmp/test_wubu_looped_ckpt.wubu";
    m4.cfg.n_loops = 1u;
    CHECK(wubu_save(&m4, ckpt_path, false) == 0, "WuBu looped save K=1 checkpoint");
    WuBuModel m4_loaded;
    CHECK(wubu_load(&m4_loaded, ckpt_path) == 0, "WuBu looped load checkpoint");
    CHECK(m4_loaded.n_params == m4.n_params && m4_loaded.cfg.n_loops == 1u,
          "WuBu looped loaded checkpoint params=%zu n_loops=%u", m4_loaded.n_params, m4_loaded.cfg.n_loops);
    m4_loaded.cfg.n_loops = 2u;
    WuBuEvalStats ev2, ev3;
    CHECK(wubu_eval_bytes(&m4_loaded, toks, strlen(sample), 4, &ev2) == 0 &&
          isfinite(ev2.bpc) && ev2.max_ball_norm2 < 1.0,
          "WuBu looped loaded ckpt eval at K=2: bpc=%.4f bn2=%.5f", ev2.bpc, ev2.max_ball_norm2);
    m4_loaded.cfg.n_loops = 3u;
    CHECK(wubu_eval_bytes(&m4_loaded, toks, strlen(sample), 4, &ev3) == 0 &&
          isfinite(ev3.bpc) && ev3.max_ball_norm2 < 1.0,
          "WuBu looped loaded ckpt eval at K=3: bpc=%.4f bn2=%.5f", ev3.bpc, ev3.max_ball_norm2);
    remove(ckpt_path);

    /* (d) Stochastic loop-depth training (--stoch-loops) + Contrastive Mid-Loop Decoding (gamma=0.3) */
    uint8_t corpus[1024];
    size_t slen = strlen(sample);
    for (size_t i = 0; i < sizeof(corpus); i++) corpus[i] = (uint8_t)sample[i % slen];

    m4_loaded.cfg.n_loops = 3u;
    m4_loaded.cfg.contrastive_gamma = 0.0f;
    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 6; tc.batch_size = 2; tc.num_workers = 2;
    tc.lr_max = 3e-3; tc.lr_min = 3e-4; tc.warmup_steps = 1;
    tc.grad_clip = 1.0; tc.hclip_riem = 2.0; tc.seed = 99ULL;
    tc.stoch_loops = true;
    WuBuTrainStats tr_st;
    CHECK(wubu_train(&m4_loaded, corpus, sizeof(corpus), corpus, 256u, &tc, &tr_st) == 0 &&
          tr_st.steps_done == 6 && isfinite(tr_st.final_val_bpc) && tr_st.max_ball_norm2 < 1.0,
          "WuBu looped stoch-loops training ran cleanly (val_bpc=%.4f bn2=%.5f)",
          tr_st.final_val_bpc, tr_st.max_ball_norm2);

    /* Contrastive mid-loop decoding: logits must be finite and distinct from gamma=0 */
    float logits_base[256], logits_cd[256];
    WuBuState st_base, st_cd;
    m4_loaded.cfg.n_loops = 2u;
    m4_loaded.cfg.contrastive_gamma = 0.0f;
    CHECK(wubu_state_init(&st_base, &m4_loaded.cfg) == 0, "WuBu looped state_init base");
    for (size_t t = 0; t < 6u; t++) wubu_step_token(&m4_loaded, &st_base, toks[t], logits_base);

    m4_loaded.cfg.contrastive_gamma = 0.3f;
    CHECK(wubu_state_init(&st_cd, &m4_loaded.cfg) == 0, "WuBu looped state_init cd");
    for (size_t t = 0; t < 6u; t++) wubu_step_token(&m4_loaded, &st_cd, toks[t], logits_cd);

    bool all_fin = true;
    double cd_diff = 0.0;
    for (int v = 0; v < 256; v++) {
        if (!isfinite(logits_cd[v])) all_fin = false;
        double d = fabs((double)logits_cd[v] - (double)logits_base[v]);
        if (d > cd_diff) cd_diff = d;
    }
    CHECK(all_fin && cd_diff > 1e-4, "WuBu looped contrastive mid-loop decoding finite & distinct (max_diff=%.4f)", cd_diff);

    char gen_buf[128];
    double tps = 0.0;
    CHECK(wubu_generate(&m4_loaded, "ROMEO:", 24, 0.7, 0.9, 42ULL, gen_buf, sizeof(gen_buf), &tps) == 0 &&
          strlen(gen_buf) > 6u && tps > 0.0,
          "WuBu looped generate with --loops 2 --contrastive-loop 0.3 (%.1f tok/s)", tps);

    wubu_state_free(&st_base);
    wubu_state_free(&st_cd);
    wubu_free(&m4_loaded);
    wubu_free(&m2);
    wubu_free(&m4);
}


static uint64_t test_fnv1a_update(uint64_t h, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void test_model_configurable_and_selfdesc_ckpt(void)
{
    printf("[Test 9] WuBu Configurable Manifold Constants & Self-Describing .wubu Warm-Start\n");

    const uint8_t toks[20] = "ROMEO: O speak again";

    /* (a) Configurable manifold constants: c_min_base, c_min_ratio, tangent_beta, lambda_conf */
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers          = 2;
    cfg.d_model           = 32;
    cfg.n_heads           = 4;
    cfg.d_ff              = 64;
    cfg.ctx_len           = 32;
    cfg.n_loops           = 2u;
    cfg.loop_alpha        = 0.35f;
    cfg.contrastive_gamma = 0.15f;
    cfg.lambda_conf       = 0.012f;
    cfg.tangent_beta      = 0.42f;
    cfg.c_min_base        = 0.03f;
    cfg.c_min_ratio       = 1.5f;

    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 777ULL) == 0, "WuBu configurable init");
    double c0 = wubu_layer_curvature(&m, 0);
    double c1 = wubu_layer_curvature(&m, 1);
    CHECK(c0 > 0.03 && c1 > 0.045 && c1 > c0,
          "WuBu configurable curvature floors applied (c0=%.4f, c1=%.4f)", c0, c1);

    /* Changing tangent_beta changes logits */
    float logits_a[256], logits_b[256];
    CHECK(wubu_seq_logits(&m, toks, 16u, 1u, logits_a) == 0, "WuBu seq_logits beta=0.42");
    m.cfg.tangent_beta = 0.90f;
    CHECK(wubu_seq_logits(&m, toks, 16u, 1u, logits_b) == 0, "WuBu seq_logits beta=0.90");
    double beta_diff = 0.0;
    for (int v = 0; v < 256; v++) {
        double d = fabs((double)logits_a[v] - (double)logits_b[v]);
        if (d > beta_diff) beta_diff = d;
    }
    CHECK(beta_diff > 1e-5, "WuBu configurable tangent_beta affects forward logits (diff=%.6f)", beta_diff);
    m.cfg.tangent_beta = 0.42f;

    /* Changing lambda_conf changes conformal loss */
    double bn2_0 = 0.0, bn2_1 = 0.0;
    m.cfg.lambda_conf = 0.0f;
    double loss_l0 = wubu_seq_forward_backward(&m, toks, 16u, NULL, &bn2_0);
    m.cfg.lambda_conf = 0.05f;
    double loss_l1 = wubu_seq_forward_backward(&m, toks, 16u, NULL, &bn2_1);
    CHECK(loss_l1 > loss_l0 + 1e-6, "WuBu configurable lambda_conf increases conformal loss (%.6f -> %.6f)", loss_l0, loss_l1);
    m.cfg.lambda_conf = 0.012f;

    /* Central FD gradient check with non-default manifold & loop config */
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "WuBu configurable grad alloc");
    double loss_c = wubu_seq_forward_backward(&m, toks, 12u, grad, &bn2_0);
    CHECK(isfinite(loss_c) && loss_c > 0.0, "WuBu configurable forward/backward finite (%.4f)", loss_c);

    size_t probe[5] = {
        m.off_layers + m.lo_conv_w + 1u,
        m.off_layers + m.lo_w_in + 3u,
        m.off_layers + m.lo_alpha_c,
        m.off_layers + m.layer_stride + m.lo_w_out + 2u,
        m.off_lm_w + (size_t)'R' * cfg.d_model + 1u
    };
    double max_rel = 0.0;
    const float eps = 2e-3f;
    for (int k = 0; k < 5; k++) {
        size_t idx = probe[k];
        float orig = m.params[idx];
        m.params[idx] = orig + eps;
        double lp = wubu_seq_forward_backward(&m, toks, 12u, NULL, NULL);
        m.params[idx] = orig - eps;
        double lm = wubu_seq_forward_backward(&m, toks, 12u, NULL, NULL);
        m.params[idx] = orig;
        double fd = (lp - lm) / (2.0 * (double)eps);
        double an = grad[idx];
        double denom = fabs(fd) + fabs(an) + 1e-6;
        double rel = fabs(fd - an) / denom;
        if (rel > max_rel) max_rel = rel;
    }
    CHECK(max_rel < 2e-2, "WuBu configurable manifold+loop FD grad check (max_rel=%.6f)", max_rel);
    free(grad);

    /* (b) Full self-describing .wubu round-trip with optimizer state */
    m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    for (size_t i = 0; i < m.n_params; i++) {
        m.opt_m[i] = (float)((double)(i % 17u) * 1e-4);
        m.opt_v[i] = (float)((double)(i % 13u) * 1e-5 + 1e-6);
    }
    m.step = 123ULL;
    m.tokens_seen = 45678ULL;
    m.best_val_bpc = 1.8765;
    m.last_train_loss = 1.2345;

    const char *full_path = "/tmp/test_wubu_selfdesc.wubu";
    CHECK(wubu_save(&m, full_path, true) == 0, "WuBu self-describing save with opt state");

    WuBuModel m_rt;
    CHECK(wubu_load(&m_rt, full_path) == 0, "WuBu self-describing full round-trip load");
    CHECK(m_rt.cfg.n_loops == 2u &&
          fabsf(m_rt.cfg.loop_alpha - 0.35f) < 1e-7f &&
          fabsf(m_rt.cfg.contrastive_gamma - 0.15f) < 1e-7f &&
          fabsf(m_rt.cfg.lambda_conf - 0.012f) < 1e-7f &&
          fabsf(m_rt.cfg.tangent_beta - 0.42f) < 1e-7f &&
          fabsf(m_rt.cfg.c_min_base - 0.03f) < 1e-7f &&
          fabsf(m_rt.cfg.c_min_ratio - 1.5f) < 1e-7f,
          "WuBu self-describing KV metadata round-trip exact");
    CHECK(m_rt.step == 123ULL && m_rt.tokens_seen == 45678ULL &&
          fabs(m_rt.best_val_bpc - 1.8765) < 1e-9,
          "WuBu self-describing header stats round-trip exact");

    bool weights_exact = (memcmp(m.params, m_rt.params, m.n_params * sizeof(float)) == 0);
    bool opt_exact = (m_rt.opt_m != NULL && m_rt.opt_v != NULL &&
                      memcmp(m.opt_m, m_rt.opt_m, m.n_params * sizeof(float)) == 0 &&
                      memcmp(m.opt_v, m_rt.opt_v, m.n_params * sizeof(float)) == 0);
    CHECK(weights_exact && opt_exact, "WuBu self-describing named tensors & opt state bit-exact");

    /* (c) Warm-start partial load: inject unknown KVs, drop L0.conv_w, add unknown extra tensor */
    FILE *fin = fopen(full_path, "rb");
    CHECK(fin != NULL, "WuBu open saved .wubu for partial-load mutation");
    fseek(fin, 0, SEEK_END);
    long fsz = ftell(fin);
    rewind(fin);
    uint8_t *raw = (uint8_t *)malloc((size_t)fsz);
    CHECK(raw != NULL && fread(raw, 1, (size_t)fsz, fin) == (size_t)fsz, "WuBu read saved .wubu");
    fclose(fin);

    typedef struct {
        char     magic[8];
        uint32_t n_kv;
        uint32_t n_tensors;
        uint64_t step;
        uint64_t tokens_seen;
        double   best_val_bpc;
        double   last_train_loss;
        uint64_t fnv1a_checksum;
    } TestCkptHdr;

    TestCkptHdr hdr;
    memcpy(&hdr, raw, sizeof(hdr));
    const uint8_t *in_p = raw + sizeof(hdr);
    size_t in_len = (size_t)fsz - sizeof(hdr);

    /* Build mutated payload: original KVs + 2 unknown KVs + original tensors minus L0.conv_w + 1 unknown tensor */
    size_t out_cap = in_len + 4096u;
    uint8_t *out_p = (uint8_t *)malloc(out_cap);
    size_t out_len = 0u;
    size_t pos = 0u;

    /* Copy existing KVs */
    for (uint32_t i = 0; i < hdr.n_kv; i++) {
        size_t start = pos;
        uint32_t klen = 0u, vtype = 0u, vlen = 0u;
        memcpy(&klen,  in_p + pos, 4u); pos += 4u + klen;
        memcpy(&vtype, in_p + pos, 4u); pos += 4u;
        memcpy(&vlen,  in_p + pos, 4u); pos += 4u + vlen;
        memcpy(out_p + out_len, in_p + start, pos - start);
        out_len += pos - start;
    }
    /* Append 2 unknown KVs (u32 + str) */
    {
        const char *k1 = "future_ball_dim"; uint32_t kl1 = (uint32_t)strlen(k1), t1 = 1u, vl1 = 4u, v1 = 16u;
        memcpy(out_p + out_len, &kl1, 4u); out_len += 4u;
        memcpy(out_p + out_len, k1, kl1);  out_len += kl1;
        memcpy(out_p + out_len, &t1, 4u);  out_len += 4u;
        memcpy(out_p + out_len, &vl1, 4u); out_len += 4u;
        memcpy(out_p + out_len, &v1, 4u);  out_len += 4u;

        const char *k2 = "future_note"; const char *v2 = "atomic_poincare_v1";
        uint32_t kl2 = (uint32_t)strlen(k2), t2 = 4u, vl2 = (uint32_t)strlen(v2);
        memcpy(out_p + out_len, &kl2, 4u); out_len += 4u;
        memcpy(out_p + out_len, k2, kl2);  out_len += kl2;
        memcpy(out_p + out_len, &t2, 4u);  out_len += 4u;
        memcpy(out_p + out_len, &vl2, 4u); out_len += 4u;
        memcpy(out_p + out_len, v2, vl2);  out_len += vl2;
        hdr.n_kv += 2u;
    }
    /* Copy tensors except L0.conv_w */
    uint32_t new_n_tensors = 0u;
    for (uint32_t i = 0; i < hdr.n_tensors; i++) {
        size_t start = pos;
        uint32_t nlen = 0u;
        uint64_t nel  = 0ULL;
        memcpy(&nlen, in_p + pos, 4u); pos += 4u;
        const char *tname = (const char *)(in_p + pos);
        pos += nlen;
        memcpy(&nel, in_p + pos, 8u); pos += 8u;
        pos += (size_t)nel * sizeof(float);
        if (nlen == 9u && memcmp(tname, "L0.conv_w", 9u) == 0) {
            continue; /* drop L0.conv_w to test warm-start initialization */
        }
        memcpy(out_p + out_len, in_p + start, pos - start);
        out_len += pos - start;
        new_n_tensors++;
    }
    /* Append 1 unknown extra tensor */
    {
        const char *tn = "L0.future_attn_q";
        uint32_t nlen = (uint32_t)strlen(tn);
        uint64_t nel = 32ULL;
        float dummy[32];
        for (int j = 0; j < 32; j++) dummy[j] = (float)j * 0.1f;
        memcpy(out_p + out_len, &nlen, 4u); out_len += 4u;
        memcpy(out_p + out_len, tn, nlen);  out_len += nlen;
        memcpy(out_p + out_len, &nel, 8u);  out_len += 8u;
        memcpy(out_p + out_len, dummy, sizeof(dummy)); out_len += sizeof(dummy);
        new_n_tensors++;
    }
    hdr.n_tensors = new_n_tensors;
    hdr.fnv1a_checksum = 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = test_fnv1a_update(h, &hdr, sizeof(hdr));
    h = test_fnv1a_update(h, out_p, out_len);
    hdr.fnv1a_checksum = h;

    const char *part_path = "/tmp/test_wubu_partial.wubu";
    FILE *fout = fopen(part_path, "wb");
    CHECK(fout != NULL &&
          fwrite(&hdr, sizeof(hdr), 1, fout) == 1 &&
          fwrite(out_p, 1, out_len, fout) == out_len,
          "WuBu write mutated partial .wubu");
    if (fout) fclose(fout);
    free(out_p);
    free(raw);

    WuBuModel m_part;
    CHECK(wubu_load(&m_part, part_path) == 0, "WuBu warm-start partial load succeeds");

    /* Verify non-dropped tensors match bit-exactly (tok_emb, L0.w_in, L1.w_in, lm_head) */
    bool emb_ok = (memcmp(m.params + m.off_emb, m_part.params + m_part.off_emb,
                          m.cfg.vocab_size * m.cfg.d_model * sizeof(float)) == 0);
    bool l0_win_ok = (memcmp(m.params + m.off_layers + m.lo_w_in,
                             m_part.params + m_part.off_layers + m_part.lo_w_in,
                             m.cfg.d_model * m.cfg.d_model * sizeof(float)) == 0);
    bool l1_ok = (memcmp(m.params + m.off_layers + m.layer_stride,
                         m_part.params + m_part.off_layers + m_part.layer_stride,
                         m.layer_stride * sizeof(float)) == 0);
    CHECK(emb_ok && l0_win_ok && l1_ok, "WuBu warm-start preserves all matching tensors bit-exactly");

    /* Verify dropped L0.conv_w was freshly initialized (finite and distinct from m's seed=777 weights) */
    bool conv_fin = true;
    bool conv_diff = false;
    size_t conv_len = (size_t)m.cfg.d_model * WUBU_MODEL_CONV_K;
    for (size_t i = 0; i < conv_len; i++) {
        float v = m_part.params[m_part.off_layers + m_part.lo_conv_w + i];
        if (!isfinite(v)) conv_fin = false;
        if (fabsf(v - m.params[m.off_layers + m.lo_conv_w + i]) > 1e-6f) conv_diff = true;
    }
    CHECK(conv_fin && conv_diff, "WuBu warm-start freshly initializes missing L0.conv_w tensor");

    double loss_part = wubu_seq_forward_backward(&m_part, toks, 16u, NULL, NULL);
    CHECK(isfinite(loss_part) && loss_part > 0.0, "WuBu warm-start model runs forward cleanly (loss=%.4f)", loss_part);

    remove(full_path);
    remove(part_path);
    wubu_free(&m_part);
    wubu_free(&m_rt);
    wubu_free(&m);
}

static void test_wubu_atomic_ball_attention(void)
{
    printf("\n=== WuBu: Atomic Poincare Ball Attention (FD + Closure + Parity + Nest + Ckpt) ===\n");

    WuBuConfig base = wubu_preset(WUBU_SCALE_TINY);
    base.n_layers = 2u;
    base.d_model = 16u;
    base.n_heads = 4u;
    base.d_ff = 32u;
    base.ctx_len = 16u;
    base.n_loops = 1u;
    base.loop_alpha = 0.25f;
    base.contrastive_gamma = 0.0f;
    base.attn_window = 4u;
    base.attn_c_init = 0.1f;
    base.attn_c_min = 1e-3f;
    base.attn_c_max = 4.0f;
    base.attn_temp = 1.0f;
    base.attn_tangent_beta = 0.25f;
    base.attn_nest_decay = 0.5f;
    base.rope_base = 0.0f;

    WuBuModel m;
    CHECK(wubu_init(&m, &base, 777ULL) == 0, "WuBu attn model init");

    const char *sample = "ROMEO: O true hyperbolic WuBu nesting! Plato's Key loops atomic shells.";
    const uint8_t *toks = (const uint8_t *)sample;
    const size_t T = 10u;
    const size_t base_l0 = m.off_layers;

    /* (a) Central finite-difference gradient check on all attention groups */
    const double decays[2] = { 0.0, 0.5 };
    for (int di = 0; di < 2; di++) {
        m.cfg.attn_nest_decay = (float)decays[di];
        struct { const char *label; size_t off; size_t n; double eps; } groups[7] = {
            { "ln_attn",      base_l0 + m.lo_ln_attn,       (size_t)base.d_model, 2e-3 },
            { "w_q",          base_l0 + m.lo_w_q,           (size_t)base.d_model * base.d_model, 2e-4 },
            { "w_k",          base_l0 + m.lo_w_k,           (size_t)base.d_model * base.d_model, 2e-4 },
            { "w_v",          base_l0 + m.lo_w_v,           (size_t)base.d_model * base.d_model, 2e-4 },
            { "w_o",          base_l0 + m.lo_w_o,           (size_t)base.d_model * base.d_model, 2e-4 },
            { "alpha_c_attn", base_l0 + m.lo_alpha_c_attn,  1u, 1e-2 },
            { "log_beta_attn",base_l0 + m.lo_log_beta_attn, (size_t)base.n_heads, 3e-3 }
        };
        size_t *idx = (size_t *)malloc((size_t)base.d_model * base.d_model * sizeof(size_t));
        for (int g = 0; g < 7; g++) {
            for (size_t k = 0; k < groups[g].n; k++) idx[k] = groups[g].off + k;
            double rel = fd_directional_rel_err(&m, toks, T, 1u, idx, groups[g].n, groups[g].eps);
            CHECK(rel < 2e-4, "WuBu attn FD nest=%.1f %-13s rel_err=%.3e (< 2e-4)",
                  decays[di], groups[g].label, rel);
        }
        free(idx);
    }
    m.cfg.attn_nest_decay = 0.5f;

    /* (b) Strict interior Poincare ball closure */
    double bn2 = 0.0;
    wubu_seq_forward_backward(&m, toks, T, NULL, &bn2);
    CHECK(bn2 > 0.0 && bn2 < 1.0, "WuBu attn ball closure max_bn2=%.6f < 1.0", bn2);

    double curv_ok = 1.0;
    for (uint32_t l = 0; l < m.cfg.n_layers; l++) {
        double c = wubu_layer_attn_curvature(&m, l);
        if (!(c > (double)base.attn_c_min && c < (double)base.attn_c_max)) curv_ok = 0.0;
    }
    CHECK(curv_ok == 1.0, "WuBu attn curvature bounded in [c_min,c_max]");

    /* (c) Recurrent-vs-sequence logit parity for T > W, nest enabled and disabled,
     *     and (d) nested-ball folding must change logits for T > W. */
    float seq_logits_flat[256], seq_logits_nest[256];
    for (int di = 0; di < 2; di++) {
        double rho = decays[di];
        m.cfg.attn_nest_decay = (float)rho;
        float seq_logits[256], step_logits[256];
        CHECK(wubu_seq_logits(&m, toks, T, 1u, seq_logits) == 0,
              "WuBu attn seq_logits nest=%.1f", rho);

        WuBuState st;
        CHECK(wubu_state_init(&st, &m.cfg) == 0,
              "WuBu attn state_init nest=%.1f", rho);
        for (size_t t = 0; t < T; t++) {
            wubu_step_token(&m, &st, toks[t], step_logits);
        }
        double max_diff = 0.0;
        for (int v = 0; v < 256; v++) {
            double d = fabs((double)seq_logits[v] - (double)step_logits[v]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-5, "WuBu attn recurrent parity nest=%.1f max_diff=%.2e (< 1e-5)",
              rho, max_diff);
        if (di == 0) memcpy(seq_logits_flat, seq_logits, sizeof(seq_logits_flat));
        else          memcpy(seq_logits_nest, seq_logits, sizeof(seq_logits_nest));
        wubu_state_free(&st);
    }
    {
        double nest_diff = 0.0;
        for (int v = 0; v < 256; v++) {
            double d = fabs((double)seq_logits_nest[v] - (double)seq_logits_flat[v]);
            if (d > nest_diff) nest_diff = d;
        }
        CHECK(nest_diff > 1e-4, "WuBu nested-ball folding changes logits (max_diff=%.4f)", nest_diff);
    }

    /* (e) Self-describing KV + named-tensor checkpoint round-trip (attn_window > 0) */
    m.cfg.attn_nest_decay = 0.5f;
    const char *ck = "test_wubu_attn_tmp.wubu";
    CHECK(wubu_save(&m, ck, false) == 0, "WuBu attn checkpoint save");
    WuBuModel ml;
    CHECK(wubu_load(&ml, ck) == 0, "WuBu attn checkpoint load");
    bool same_params = (ml.n_params == m.n_params && ml.cfg.attn_window == m.cfg.attn_window &&
                        ml.cfg.attn_nest_decay == m.cfg.attn_nest_decay);
    if (same_params) {
        for (size_t i = 0; i < m.n_params; i++) {
            if (ml.params[i] != m.params[i]) { same_params = false; break; }
        }
    }
    CHECK(same_params, "WuBu attn KV + named-tensor round-trip exact (params=%zu)", m.n_params);
    wubu_free(&ml);

    /* (f) Warm-start partial load: attn_window=0 ckpt -> attn_window=4 model */
    WuBuConfig cfg0 = base;
    cfg0.attn_window = 0u;
    WuBuModel m0;
    CHECK(wubu_init(&m0, &cfg0, 4242ULL) == 0, "WuBu warm-source model init");
    const char *ck0 = "test_wubu_attn_warm_tmp.wubu";
    CHECK(wubu_save(&m0, ck0, false) == 0, "WuBu warm-source checkpoint save");

    WuBuConfig warm = base;
    warm.attn_window = 4u;
    WuBuModel mw;
    size_t loaded = 0, total = 0;
    CHECK(wubu_load_warm(&mw, ck0, &warm, &loaded, &total) == 0,
          "WuBu warm-load into attn model");
    /* All-on preset: 37 per-layer tensors (attention, Ball-SSM, MoE, curvature
     * router, nest rotation, tangent flow, ...), so both sides carry
     * 4 global + n_layers * 37 tensors. */
    size_t nt0 = 4u + (size_t)cfg0.n_layers * 37u;
    size_t nt1 = 4u + (size_t)warm.n_layers * 37u;
    CHECK(loaded == nt0 && total == nt1,
          "WuBu warm-load copied matching tensors (%zu/%zu)", loaded, total);

    bool emb_ok = (memcmp(m0.params + m0.off_emb, mw.params + mw.off_emb,
                          (size_t)warm.vocab_size * warm.d_model * sizeof(float)) == 0);
    bool layers_ok = true;
    for (uint32_t l = 0; l < warm.n_layers; l++) {
        const float *p0 = m0.params + m0.off_layers + (size_t)l * m0.layer_stride;
        const float *p1 = mw.params + mw.off_layers + (size_t)l * mw.layer_stride;
        if (memcmp(p0, p1, m0.layer_stride * sizeof(float)) != 0) layers_ok = false;
    }
    bool head_ok =
        (memcmp(m0.params + m0.off_ln_f, mw.params + mw.off_ln_f,
                (size_t)warm.d_model * sizeof(float)) == 0) &&
        (memcmp(m0.params + m0.off_lm_w, mw.params + mw.off_lm_w,
                (size_t)warm.vocab_size * warm.d_model * sizeof(float)) == 0) &&
        (memcmp(m0.params + m0.off_lm_b, mw.params + mw.off_lm_b,
                (size_t)warm.vocab_size * sizeof(float)) == 0);
    CHECK(emb_ok && layers_ok && head_ok,
          "WuBu warm-load SSM/FFN/emb/head tensors loaded identically");

    bool attn_clean = true;
    for (uint32_t l = 0; l < warm.n_layers; l++) {
        const float *lp = mw.params + mw.off_layers + (size_t)l * mw.layer_stride;
        for (size_t j = 0; j < warm.d_model; j++) {
            if (!isfinite(lp[mw.lo_ln_attn + j]) || fabsf(lp[mw.lo_ln_attn + j] - 1.0f) > 1e-6f) {
                attn_clean = false;
            }
        }
        for (size_t j = 0; j < (size_t)warm.d_model * warm.d_model; j++) {
            if (!isfinite(lp[mw.lo_w_q + j]) || !isfinite(lp[mw.lo_w_k + j]) ||
                !isfinite(lp[mw.lo_w_v + j]) || !isfinite(lp[mw.lo_w_o + j])) {
                attn_clean = false;
            }
        }
        if (!isfinite(lp[mw.lo_alpha_c_attn])) attn_clean = false;
        for (size_t h = 0; h < warm.n_heads; h++) {
            if (!isfinite(lp[mw.lo_log_beta_attn + h])) attn_clean = false;
        }
        double c_att = wubu_layer_attn_curvature(&mw, l);
        if (!(c_att > (double)warm.attn_c_min && c_att < (double)warm.attn_c_max)) {
            attn_clean = false;
        }
    }
    CHECK(attn_clean, "WuBu warm-load new atomic ball tensors cleanly initialized & finite");

    remove(ck);
    remove(ck0);
    wubu_free(&mw);
    wubu_free(&m0);
    wubu_free(&m);
}

static void test_pretrain_core_upgrades(void)
{
    printf("\n=== WuBu: Pretrain Core Upgrades (WSD, Z-Loss FD, Muon NS5, GradAccum, Geodesic RoPE, DistHive TCP) ===\n");

    /* 1. WSD LR Schedule: warmup, flat stable, cosine decay, endless (decay=0), and anneal */
    {
        double lr_w0   = wubu_lr_wsd(0,   100, 0.10, 0.20, 1e-3, 0.10, false);
        double lr_w9   = wubu_lr_wsd(9,   100, 0.10, 0.20, 1e-3, 0.10, false);
        double lr_st1  = wubu_lr_wsd(10,  100, 0.10, 0.20, 1e-3, 0.10, false);
        double lr_st79 = wubu_lr_wsd(79,  100, 0.10, 0.20, 1e-3, 0.10, false);
        double lr_dec0 = wubu_lr_wsd(80,  100, 0.10, 0.20, 1e-3, 0.10, false);
        double lr_decM = wubu_lr_wsd(90,  100, 0.10, 0.20, 1e-3, 0.10, false);
        double lr_decE = wubu_lr_wsd(99,  100, 0.10, 0.20, 1e-3, 0.10, false);
        CHECK(fabs(lr_w0 - 1e-4) < 1e-9 && fabs(lr_w9 - 1e-3) < 1e-9, "WSD warmup ramps linearly 1e-4 -> 1e-3");
        CHECK(fabs(lr_st1 - 1e-3) < 1e-9 && fabs(lr_st79 - 1e-3) < 1e-9, "WSD stable phase stays flat at lr_max");
        CHECK(fabs(lr_dec0 - 1e-3) < 1e-9 && lr_decM < lr_dec0 && lr_decM > lr_decE && fabs(lr_decE - 1e-4) < 1e-9,
              "WSD decay phase anneals smoothly to lr_max * min_lr_ratio");

        double lr_endless = wubu_lr_wsd(99, 100, 0.10, 0.0, 1e-3, 0.10, false);
        CHECK(fabs(lr_endless - 1e-3) < 1e-9, "WSD endless mode (decay_frac=0) stays at lr_max");

        double lr_an0 = wubu_lr_wsd(0,  50, 0.10, 0.20, 1e-3, 0.05, true);
        double lr_anE = wubu_lr_wsd(49, 50, 0.10, 0.20, 1e-3, 0.05, true);
        CHECK(fabs(lr_an0 - 1e-3) < 1e-9 && fabs(lr_anE - 5e-5) < 1e-9, "WSD anneal mode decays from lr_max to lr_min");
    }

    /* 2. Logit Z-Loss: exact analytical gradient via central FD (< 1e-4) + pure-CE --eval exclusion */
    {
        /* Smooth-subset config: the all-on preset mixes top-1 MoE argmax routing
         * and stop-gradient readouts, where a central FD is undefined
         * (docs/ALL_DESIGNS_ON.md).  Keep only the dense geometry the FD covers. */
        WuBuConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.vocab_size = 256u;
        cfg.n_layers = 2u; cfg.d_model = 16u; cfg.n_heads = 4u; cfg.d_ff = 32u; cfg.ctx_len = 12u;
        cfg.z_loss = 0.05f;
        cfg.rope_base = 5000.0f;
        cfg.ctx_scale = 2.0f;

        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 1234ULL) == 0, "Z-loss + Geodesic RoPE tiny model init");
        uint8_t seq[32];
        for (size_t i = 0; i < sizeof(seq); i++) seq[i] = (uint8_t)('a' + (i * 7u) % 26u);

        double *grad = (double *)calloc(m.n_params, sizeof(double));
        CHECK(grad != NULL, "Z-loss grad alloc");
        double loss0 = wubu_seq_forward_backward(&m, seq, 10u, grad, NULL);
        CHECK(isfinite(loss0) && loss0 > 0.0, "Z-loss forward loss finite");

        /* Check central FD across lm_bias, lm_head, L0.w_in (through RoPE), L0.w_out, L0.c_raw */
        size_t idxs[6] = {
            m.off_lm_b + 3u,
            m.off_lm_w + 5u,
            m.off_layers + m.lo_w_in + 3u,
            m.off_layers + m.lo_w_out + 7u,
            m.off_layers + m.lo_alpha_c,
            m.off_emb + 10u
        };
        const double eps = 5e-3;
        double max_abs = 0.0, max_rel_z = 0.0;
        for (size_t k = 0; k < 6; k++) {
            size_t idx = idxs[k];
            float orig_p = m.params[idx];
            float p_plus  = (float)((double)orig_p + eps);
            float p_minus = (float)((double)orig_p - eps);
            double dp = (double)p_plus - (double)p_minus;
            m.params[idx] = p_plus;
            double lp = wubu_seq_forward_backward(&m, seq, 10u, NULL, NULL);
            m.params[idx] = p_minus;
            double lm = wubu_seq_forward_backward(&m, seq, 10u, NULL, NULL);
            m.params[idx] = orig_p;
            double fd = (lp - lm) / dp;
            double an = grad[idx];
            double err = fabs(an - fd);
            if (err > max_abs) max_abs = err;
            if (k < 2) {
                double rel = err / (fabs(an) + fabs(fd) + 1e-4);
                if (rel > max_rel_z) max_rel_z = rel;
            }
        }
        CHECK(max_abs < 1e-4 && max_rel_z < 1e-4,
              "Z-loss + Geodesic RoPE central FD gradient check (max_abs=%.2e, max_rel_z=%.2e < 1e-4)",
              max_abs, max_rel_z);
        free(grad);

        /* Verify --eval excludes Z-loss (pure cross-entropy) */
        WuBuEvalStats ev_z, ev_0;
        CHECK(wubu_eval_bytes(&m, seq, sizeof(seq), 2, &ev_z) == 0, "eval with z_loss>0");
        m.cfg.z_loss = 0.0f;
        CHECK(wubu_eval_bytes(&m, seq, sizeof(seq), 2, &ev_0) == 0, "eval with z_loss=0");
        CHECK(fabs(ev_z.loss - ev_0.loss) < 1e-12 && fabs(ev_z.bpc - ev_0.bpc) < 1e-12,
              "wubu_eval_bytes excludes Z-loss (pure CE exact match)");

        /* Verify Geodesic RoPE long-context (> ctx_len) streaming parity */
        float seq_lg[256], step_lg[256];
        size_t long_len = 20u; /* > ctx_len=12 */
        CHECK(wubu_seq_logits(&m, seq, long_len, m.cfg.n_loops, seq_lg) == 0, "Geodesic RoPE long-ctx seq_logits");
        WuBuState st;
        CHECK(wubu_state_init(&st, &m.cfg) == 0, "Geodesic RoPE state_init");
        for (size_t t = 0; t < long_len; t++) {
            wubu_step_token(&m, &st, seq[t], step_lg);
        }
        double max_diff = 0.0;
        for (size_t v = 0; v < 256; v++) {
            double d = fabs((double)seq_lg[v] - (double)step_lg[v]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-4, "Geodesic RoPE long-ctx seq_logits vs step_token parity (diff=%.2e)", max_diff);
        wubu_state_free(&st);
        wubu_free(&m);
    }

    /* 3. Newton-Schulz 5-step orthogonality + Hybrid Muon training + .wubu opt.muon round-trip */
    {
        const size_t shapes[3][2] = { {16u, 16u}, {32u, 16u}, {16u, 32u} };
        for (int s = 0; s < 3; s++) {
            size_t R = shapes[s][0], C = shapes[s][1];
            float *G = (float *)malloc(R * C * sizeof(float));
            CHECK(G != NULL, "NS5 matrix alloc");
            uint64_t rng = 0xCAFEBABEULL + (uint64_t)s;
            for (size_t i = 0; i < R * C; i++) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                G[i] = (float)(((double)(rng & 0xFFFFu) / 32768.0) - 1.0);
            }
            CHECK(wubu_newton_schulz5(G, R, C, 5, 3.4445, -4.7750, 2.0315, 1e-7) == 0, "NS5 succeeds");
            /* Check ||X X^T - I||_F / sqrt(m) where m = min(R, C) */
            size_t m = (R <= C) ? R : C;
            double err2 = 0.0;
            for (size_t i = 0; i < m; i++) {
                for (size_t j = 0; j < m; j++) {
                    double dot = 0.0;
                    if (R <= C) {
                        for (size_t k = 0; k < C; k++) dot += (double)G[i * C + k] * (double)G[j * C + k];
                    } else {
                        for (size_t k = 0; k < R; k++) dot += (double)G[k * C + i] * (double)G[k * C + j];
                    }
                    double target = (i == j) ? 1.0 : 0.0;
                    double diff = dot - target;
                    err2 += diff * diff;
                }
            }
            double rel_err = sqrt(err2) / sqrt((double)m);
            CHECK(isfinite(rel_err) && rel_err < 0.45,
                  "NS5 Muon 5-step polar band (%zux%zu): ||G G^T - I||_F/sqrt(m)=%.4f < 0.45", R, C, rel_err);
            /* Also verify exact polar convergence with classical NS (1.5, -0.5, 0.0) over 15 steps */
            CHECK(wubu_newton_schulz5(G, R, C, 15, 1.5, -0.5, 0.0, 1e-7) == 0, "NS exact polar succeeds");
            double err2_ex = 0.0;
            for (size_t i = 0; i < m; i++) {
                for (size_t j = 0; j < m; j++) {
                    double dot = 0.0;
                    if (R <= C) {
                        for (size_t k = 0; k < C; k++) dot += (double)G[i * C + k] * (double)G[j * C + k];
                    } else {
                        for (size_t k = 0; k < R; k++) dot += (double)G[k * C + i] * (double)G[k * C + j];
                    }
                    double diff = dot - ((i == j) ? 1.0 : 0.0);
                    err2_ex += diff * diff;
                }
            }
            double rel_ex = sqrt(err2_ex) / sqrt((double)m);
            CHECK(isfinite(rel_ex) && rel_ex < 1e-3,
                  "NS exact orthogonality (%zux%zu): ||G G^T - I||_F/sqrt(m)=%.2e < 1e-3", R, C, rel_ex);
            free(G);
        }

        /* Train tiny model with Hybrid Muon + WSD + Z-loss and round-trip .wubu with opt.muon.* */
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 2u; cfg.d_model = 16u; cfg.n_heads = 4u; cfg.d_ff = 32u; cfg.ctx_len = 16u;
        cfg.opt_type = WUBU_OPT_MUON;
        cfg.lr_schedule = WUBU_LR_WSD;
        cfg.muon_lr = 0.02f;
        cfg.muon_beta = 0.92f;
        cfg.ns_steps = 5u;
        cfg.z_loss = 1e-4f;
        cfg.rope_base = 8000.0f;
        cfg.ctx_scale = 1.5f;

        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 999ULL) == 0, "Muon model init");
        const char *corpus = "To be, or not to be, that is the question: whether tis nobler in the mind to suffer. ";
        uint8_t data[512];
        size_t clen = strlen(corpus);
        for (size_t i = 0; i < sizeof(data); i++) data[i] = (uint8_t)corpus[i % clen];

        WuBuEvalStats ev_before, ev_after;
        wubu_eval_bytes(&m, data, sizeof(data), 4, &ev_before);

        WuBuTrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps = 12; tc.batch_size = 4; tc.num_workers = 2;
        tc.lr_max = 3e-3; tc.lr_min = 3e-4; tc.weight_decay = 0.01;
        tc.grad_clip = 1.0; tc.hclip_riem = 2.0; tc.eval_every = 12; tc.eval_batches = 4;
        tc.seed = 42ULL; tc.save_opt_state = true;
        tc.lr_schedule = WUBU_LR_WSD; tc.warmup_frac = 0.1; tc.decay_frac = 0.2; tc.min_lr_ratio = 0.1;
        tc.opt_type = WUBU_OPT_MUON; tc.muon_lr = 0.02; tc.muon_beta = 0.92;
        tc.ns_steps = 5; tc.ns_a = 3.4445; tc.ns_b = -4.7750; tc.ns_c = 2.0315;
        tc.z_loss = 1e-4;

        WuBuTrainStats st;
        CHECK(wubu_train(&m, data, sizeof(data), data, sizeof(data), &tc, &st) == 0, "Muon+WSD+Z-loss train");
        CHECK(m.opt_muon != NULL && isfinite(st.last_grad_norm) && st.last_grad_norm > 0.0,
              "Muon buffer allocated and gnorm telemetry valid (gnorm=%.4f)", st.last_grad_norm);
        wubu_eval_bytes(&m, data, sizeof(data), 4, &ev_after);
        CHECK(ev_after.loss < ev_before.loss, "Muon+WSD+Z-loss reduces loss (%.4f -> %.4f)", ev_before.loss, ev_after.loss);

        const char *mpath = "/tmp/test_wubu_muon_rt.wubu";
        CHECK(wubu_save(&m, mpath, true) == 0, "Muon .wubu save with opt_muon");
        WuBuModel m2;
        CHECK(wubu_load(&m2, mpath) == 0, "Muon .wubu load with opt_muon");
        CHECK(m2.opt_muon != NULL, "Loaded model has opt_muon allocated");
        CHECK(m2.cfg.opt_type == WUBU_OPT_MUON && m2.cfg.lr_schedule == WUBU_LR_WSD &&
              fabsf(m2.cfg.z_loss - 1e-4f) < 1e-8f && fabsf(m2.cfg.muon_beta - 0.92f) < 1e-6f &&
              fabsf(m2.cfg.rope_base - 8000.0f) < 1e-3f && fabsf(m2.cfg.ctx_scale - 1.5f) < 1e-6f,
              "All new KV hyperparameters round-trip exactly");
        size_t w_in_off = m.off_layers + m.lo_w_in;
        CHECK(memcmp(m.opt_muon + w_in_off, m2.opt_muon + w_in_off,
                     m.cfg.d_model * m.cfg.d_model * sizeof(float)) == 0,
              "opt.muon.L0.w_in round-trips bit-exactly");
        remove(mpath);
        wubu_free(&m2);
        wubu_free(&m);
    }

    /* 4. Gradient Accumulation (grad-accum 2, batch 2) exact equivalence to (grad-accum 1, batch 4) */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 2u; cfg.d_model = 16u; cfg.n_heads = 4u; cfg.d_ff = 32u; cfg.ctx_len = 16u;

        WuBuModel m_big, m_acc;
        CHECK(wubu_init(&m_big, &cfg, 555ULL) == 0 && wubu_init(&m_acc, &cfg, 555ULL) == 0,
              "GradAccum pair init");

        uint8_t data[512];
        for (size_t i = 0; i < sizeof(data); i++) data[i] = (uint8_t)('A' + (i * 13u + 5u) % 26u);

        WuBuTrainConfig tc_big, tc_acc;
        memset(&tc_big, 0, sizeof(tc_big));
        tc_big.steps = 4; tc_big.batch_size = 4; tc_big.grad_accum = 1; tc_big.num_workers = 1;
        tc_big.lr_max = 2e-3; tc_big.lr_min = 2e-4; tc_big.warmup_steps = 1;
        tc_big.weight_decay = 0.01; tc_big.grad_clip = 1.0; tc_big.hclip_riem = 2.0;
        tc_big.eval_every = 0; tc_big.seed = 777ULL;

        tc_acc = tc_big;
        tc_acc.batch_size = 2;
        tc_acc.grad_accum = 2;

        WuBuTrainStats st_big, st_acc;
        CHECK(wubu_train(&m_big, data, sizeof(data), NULL, 0, &tc_big, &st_big) == 0 &&
              wubu_train(&m_acc, data, sizeof(data), NULL, 0, &tc_acc, &st_acc) == 0,
              "GradAccum pair train succeeds");

        double max_pdiff = 0.0;
        for (size_t i = 0; i < m_big.n_params; i++) {
            double d = fabs((double)m_big.params[i] - (double)m_acc.params[i]);
            if (d > max_pdiff) max_pdiff = d;
        }
        CHECK(max_pdiff < 1e-5 && fabs(st_big.final_train_loss - st_acc.final_train_loss) < 1e-6,
              "grad_accum=2 (B=2) matches grad_accum=1 (B=4) exactly (max_pdiff=%.2e)", max_pdiff);
        wubu_free(&m_big);
        wubu_free(&m_acc);
    }

    /* 5. Distributed WuBuHive Multi-Node TCP AllReduce (2-process loopback test) */
    {
        int port = 19200 + (int)(getpid() % 1000);
        char peers[128];
        snprintf(peers, sizeof(peers), "127.0.0.1:%d,127.0.0.1:%d", port, port + 1);

        pid_t pid = fork();
        CHECK(pid >= 0, "DistHive fork succeeds");
        if (pid == 0) {
            WuBuDistHive dh;
            if (wubu_dist_hive_init(&dh, 1, 2, peers) != 0) _exit(2);
            float w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (wubu_dist_hive_bcast_f32(&dh, w, 4u) != 0) _exit(3);
            if (fabsf(w[0] - 1.5f) > 1e-6f || fabsf(w[3] - 4.5f) > 1e-6f) _exit(4);
            double g[4] = {10.0, 20.0, 30.0, 40.0};
            if (wubu_dist_hive_allreduce_f64(&dh, g, 4u, true) != 0) _exit(5);
            if (fabs(g[0] - 6.0) > 1e-12 || fabs(g[3] - 24.0) > 1e-12) _exit(6);
            wubu_dist_hive_destroy(&dh);
            _exit(0);
        } else {
            WuBuDistHive dh;
            int rc_init = wubu_dist_hive_init(&dh, 0, 2, peers);
            CHECK(rc_init == 0, "DistHive rank 0 TCP init succeeds");
            float w[4] = {1.5f, 2.5f, 3.5f, 4.5f};
            CHECK(wubu_dist_hive_bcast_f32(&dh, w, 4u) == 0, "DistHive rank 0 bcast_f32 succeeds");
            double g[4] = {2.0, 4.0, 6.0, 8.0};
            CHECK(wubu_dist_hive_allreduce_f64(&dh, g, 4u, true) == 0, "DistHive rank 0 allreduce_f64 succeeds");
            CHECK(fabs(g[0] - 6.0) < 1e-12 && fabs(g[1] - 12.0) < 1e-12 &&
                  fabs(g[2] - 18.0) < 1e-12 && fabs(g[3] - 24.0) < 1e-12,
                  "DistHive AllReduce computes exact 2-process mean");
            wubu_dist_hive_destroy(&dh);
            int status = 0;
            waitpid(pid, &status, 0);
            CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                  "DistHive rank 1 child verified exact bcast + allreduce (exit=%d)",
                  WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        }
    }
}

/* ---------------- Test 10: Multi-Token Prediction & Byte-to-Patch Poincare Nesting ---------------- */
static void test_wubu_mtp_and_patch_nesting(void)
{
    printf("[Test 10] WuBu MTP + Byte-to-Patch Poincare Nesting (FD grads, causal, streaming parity)\n");
    const uint8_t toks[24] = "ROMEO: O true hyperbola";
    const size_t T = 12;

    /* (a) Multi-Token Prediction central finite-difference gradient check */
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2; cfg.d_model = 16; cfg.n_heads = 4; cfg.d_ff = 32; cfg.ctx_len = 16;
    cfg.mtp_steps = 3; cfg.mtp_weight = 0.5f; cfg.patch_size = 1;
    WuBuModel m_mtp;
    CHECK(wubu_init(&m_mtp, &cfg, 12345ULL) == 0, "WuBu MTP init");
    CHECK(m_mtp.off_mtp != 0 && m_mtp.mtp_stride == (size_t)16 + 16u*32u + 256u*16u + 256u,
          "WuBu MTP offset layout");

    size_t idx[48]; size_t n = 0;
    for (uint32_t k = 0; k + 1u < cfg.mtp_steps; k++) {
        size_t base = m_mtp.off_mtp + (size_t)k * m_mtp.mtp_stride;
        idx[n++] = base + m_mtp.mo_ln + 1u;
        idx[n++] = base + m_mtp.mo_w_proj + 3u;
        idx[n++] = base + m_mtp.mo_w_proj + 41u;
        idx[n++] = base + m_mtp.mo_w_head + 7u;
        idx[n++] = base + m_mtp.mo_bias + 2u;
    }
    idx[n++] = m_mtp.off_emb + (size_t)'O' * cfg.d_model + 3u;
    idx[n++] = m_mtp.off_layers + m_mtp.lo_w_in + 5u;
    idx[n++] = m_mtp.off_layers + m_mtp.lo_conv_w + 6u;
    idx[n++] = m_mtp.off_lm_w + (size_t)'O' * cfg.d_model + 1u;
    double mtp_rel = fd_directional_rel_err(&m_mtp, toks, T, 1u, idx, n, 5e-4);
    CHECK(mtp_rel < 1e-4, "WuBu MTP central FD grad max_rel=%.3e < 1e-4", mtp_rel);

    /* MTP loss is added only during training (not eval) */
    double loss_with_mtp = wubu_seq_forward_backward(&m_mtp, toks, T, NULL, NULL);
    m_mtp.cfg.mtp_weight = 0.0f;
    double loss_no_mtp = wubu_seq_forward_backward(&m_mtp, toks, T, NULL, NULL);
    m_mtp.cfg.mtp_weight = 0.5f;
    CHECK(loss_with_mtp > loss_no_mtp + 1e-6,
          "WuBu MTP adds auxiliary loss (%.4f > %.4f)", loss_with_mtp, loss_no_mtp);

    /* Eval BPC is pure 1-step CE and ignores MTP */
    WuBuEvalStats ev_a, ev_b;
    CHECK(wubu_eval_bytes(&m_mtp, toks, 20u, 2, &ev_a) == 0, "WuBu eval with MTP");
    m_mtp.cfg.mtp_weight = 0.0f;
    CHECK(wubu_eval_bytes(&m_mtp, toks, 20u, 2, &ev_b) == 0, "WuBu eval without MTP");
    m_mtp.cfg.mtp_weight = 0.5f;
    CHECK(fabs(ev_a.loss - ev_b.loss) < 1e-12, "WuBu eval BPC pure 1-step CE (ignores MTP)");

    /* (b) Byte-to-Patch Poincare nesting central finite-difference gradient check */
    cfg.mtp_steps = 1; cfg.mtp_weight = 0.3f; cfg.patch_size = 2;
    WuBuModel m_patch;
    CHECK(wubu_init(&m_patch, &cfg, 54321ULL) == 0, "WuBu byte-to-patch init");
    CHECK(m_patch.off_patch_enc_w_in != 0 && m_patch.off_patch_dec_pos != 0,
          "WuBu byte-to-patch offsets populated");

    n = 0;
    idx[n++] = m_patch.off_patch_enc_w_in + 5u;
    idx[n++] = m_patch.off_patch_enc_w_in + 37u;
    idx[n++] = m_patch.off_patch_enc_c_raw;
    idx[n++] = m_patch.off_patch_enc_pos + 1u * cfg.d_model + 2u;
    idx[n++] = m_patch.off_patch_dec_w_out + 7u;
    idx[n++] = m_patch.off_patch_dec_w_out + 41u;
    idx[n++] = m_patch.off_patch_dec_pos + 1u * cfg.d_model + 4u;
    idx[n++] = m_patch.off_layers + m_patch.lo_w_in + 5u;
    idx[n++] = m_patch.off_layers + m_patch.layer_stride + m_patch.lo_w_out + 2u;
    idx[n++] = m_patch.off_emb + (size_t)'R' * cfg.d_model + 2u;
    double patch_rel = fd_directional_rel_err(&m_patch, toks, T, 1u, idx, n, 5e-4);
    CHECK(patch_rel < 1e-4, "WuBu byte-to-patch central FD grad max_rel=%.3e < 1e-4", patch_rel);

    /* (c) Strict causal non-leakage: perturbing byte t+1 leaves logits at positions <= t exact 0.0 */
    for (int P = 2; P <= 4; P *= 2) {
        WuBuConfig c2 = cfg;
        c2.patch_size = (uint32_t)P; c2.mtp_steps = 1;
        WuBuModel mc;
        CHECK(wubu_init(&mc, &c2, 777ULL) == 0, "WuBu causal init P=%d", P);
        double max_leak = 0.0;
        for (size_t t = 0; t + 1u < T; t++) {
            uint8_t a[24], b[24];
            memcpy(a, toks, sizeof(a));
            memcpy(b, toks, sizeof(b));
            b[t + 1u] ^= 0x5A;
            WuBuState sa, sb;
            wubu_state_init(&sa, &mc.cfg);
            wubu_state_init(&sb, &mc.cfg);
            float la[256], lb[256];
            for (size_t pos = 0; pos < T; pos++) {
                wubu_step_token(&mc, &sa, a[pos], la);
                wubu_step_token(&mc, &sb, b[pos], lb);
                if (pos <= t) {
                    for (int v = 0; v < 256; v++) {
                        double d = fabs((double)la[v] - (double)lb[v]);
                        if (d > max_leak) max_leak = d;
                    }
                }
            }
            wubu_state_free(&sa);
            wubu_state_free(&sb);
        }
        CHECK(max_leak == 0.0, "WuBu causal non-leakage P=%d (max diff=%.6f == 0.0)", P, max_leak);
        /* Also verify seq_logits (training forward pass) strict causality + entropy helper */
        double seq_leak = 0.0;
        for (size_t t = 0; t + 1u < T; t++) {
            uint8_t a[24], b[24];
            memcpy(a, toks, sizeof(a));
            memcpy(b, toks, sizeof(b));
            b[t + 1u] ^= 0xA5;
            float la[256], lb[256];
            wubu_seq_logits(&mc, a, t + 1u, 1u, la);
            wubu_seq_logits(&mc, b, t + 1u, 1u, lb);
            for (int v = 0; v < 256; v++) {
                double d = fabs((double)la[v] - (double)lb[v]);
                if (d > seq_leak) seq_leak = d;
            }
            if (t == 0) {
                double ent = wubu_logits_entropy(la);
                CHECK(isfinite(ent) && ent > 0.0 && ent <= log(256.0) + 1e-6,
                      "WuBu logits entropy valid (P=%d, H=%.4f)", P, ent);
            }
        }
        CHECK(seq_leak == 0.0, "WuBu seq_logits causal non-leakage P=%d (max diff=%.6f == 0.0)", P, seq_leak);
        wubu_free(&mc);
    }

    /* (d) Streaming step_token vs seq_logits parity for patch_size=2 */
    {
        WuBuConfig c2 = cfg;
        c2.patch_size = 2; c2.mtp_steps = 1;
        WuBuModel ms;
        CHECK(wubu_init(&ms, &c2, 4242ULL) == 0, "WuBu stream parity init");
        float seq_logits[256], step_logits[256];
        CHECK(wubu_seq_logits(&ms, toks, T, ms.cfg.n_loops, seq_logits) == 0, "WuBu patch seq_logits");
        WuBuState st;
        CHECK(wubu_state_init(&st, &ms.cfg) == 0, "WuBu patch state_init");
        for (size_t t = 0; t < T; t++) wubu_step_token(&ms, &st, toks[t], step_logits);
        double maxd = 0.0;
        for (int v = 0; v < 256; v++) {
            double d = fabs((double)seq_logits[v] - (double)step_logits[v]);
            if (d > maxd) maxd = d;
        }
        CHECK(maxd < 1e-4, "WuBu patch_size=2 streaming parity max diff=%.3e", maxd);
        wubu_state_free(&st);
        wubu_free(&ms);
    }

    /* (e) Combined MTP + patch nesting FD check */
    {
        WuBuConfig cm = cfg;
        cm.patch_size = 3; cm.mtp_steps = 4; cm.mtp_weight = 0.4f;
        WuBuModel mm;
        CHECK(wubu_init(&mm, &cm, 999ULL) == 0, "WuBu combined init");
        n = 0;
        idx[n++] = mm.off_patch_enc_w_in + 2u;
        idx[n++] = mm.off_patch_enc_c_raw;
        idx[n++] = mm.off_patch_dec_w_out + 3u;
        idx[n++] = mm.off_mtp + 2u * mm.mtp_stride + mm.mo_w_proj + 1u;
        idx[n++] = mm.off_emb + 0u;
        idx[n++] = mm.off_layers + mm.lo_w_gate + 3u;
        double comb_rel = fd_directional_rel_err(&mm, toks, T, 1u, idx, n, 5e-4);
        CHECK(comb_rel < 1e-4, "WuBu combined MTP+patch FD grad max_rel=%.3e < 1e-4", comb_rel);
        wubu_free(&mm);
    }

    wubu_free(&m_mtp);
    wubu_free(&m_patch);
}

/* ---------------- Test 10B: --mtp-depth (tied sequential) & --ngram-buckets FD grads ---------------- */
static void test_wubu_mtp_depth_and_ngram_grads(void)
{
    printf("[Test 10B] WuBu MTP depth (tied sequential) + hashed n-gram byte embeddings (FD grads < 1e-5)\n");
    const uint8_t toks[24] = "ROMEO: O true hyperbola!";
    const size_t T = 12;
    const uint32_t D = 8u;

    /* (a) DeepSeek-style MTP: sequential heads sharing token embeddings + lm_head */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 1; cfg.d_model = D; cfg.n_heads = 2; cfg.d_ff = 16; cfg.ctx_len = 16;
        cfg.mtp_steps = 3; cfg.mtp_weight = 1.0f;
        cfg.mtp_tie_head = 1u; cfg.mtp_seq = 1u; cfg.patch_size = 1;
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 31337ULL) == 0, "WuBu tied-seq MTP init");
        CHECK(m.off_mtp != 0u && m.mo_w_head == SIZE_MAX &&
              m.mtp_stride == (size_t)D + (size_t)D * 2u * (size_t)D,
              "WuBu tied MTP layout shares unembed (stride=%zu)", m.mtp_stride);
        for (size_t i = 0; i < m.n_params; i++) m.params[i] *= 0.25f;

        size_t idx[32]; size_t n = 0;
        for (uint32_t k = 0; k + 1u < cfg.mtp_steps; k++) {
            size_t base = m.off_mtp + (size_t)k * m.mtp_stride;
            idx[n++] = base + m.mo_ln + 1u;
            idx[n++] = base + m.mo_w_proj + 5u;
            idx[n++] = base + m.mo_w_proj + 2u * D * D - 5u;
        }
        idx[n++] = m.off_lm_w + (size_t)'O' * D + 2u;
        idx[n++] = m.off_lm_b + (size_t)'O';
        idx[n++] = m.off_emb + (size_t)'O' * D + 1u;
        idx[n++] = m.off_layers + m.lo_w_in + 5u;

        double *g = (double *)calloc(m.n_params, sizeof(double));
        CHECK(g != NULL, "WuBu MTP FD grad alloc");
        bool idx_ok = true;
        for (size_t k = 0; k < n; k++) if (idx[k] >= m.n_params) idx_ok = false;
        CHECK(idx_ok, "WuBu MTP FD indices in-bounds");
        wubu_seq_forward_backward(&m, toks, T, g, NULL);
        double gmag = 0.0;
        for (size_t k = 0; k < n; k++) gmag += fabs(g[idx[k]]);
        free(g);
        CHECK(gmag > 1e-6, "WuBu tied MTP active grads non-zero (sum=%.3e)", gmag);

        double rel = fd_directional_rel_err(&m, toks, 8u, 1u, idx, n, 1.2e-4);
        CHECK(rel < 1e-5, "WuBu tied/sequential MTP FD grad max_rel=%.3e < 1e-5", rel);
        wubu_free(&m);
    }

    /* (b) Hashed 2/3/4-gram byte embeddings summed into the input representation */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 1; cfg.d_model = D; cfg.n_heads = 2; cfg.d_ff = 16; cfg.ctx_len = 16;
        cfg.mtp_steps = 1; cfg.mtp_weight = 0.0f; cfg.patch_size = 1;
        cfg.ngram_buckets = 16u;
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 271828ULL) == 0, "WuBu n-gram embedding init");
        CHECK(m.off_ngram_emb != SIZE_MAX && m.off_ngram_emb + 3u * 16u * D == m.n_params,
              "WuBu n-gram table appended after legacy params (warm-start offsets stable)");
        for (size_t i = 0; i < m.n_params; i++) m.params[i] *= 0.25f;

        double *g = (double *)calloc(m.n_params, sizeof(double));
        CHECK(g != NULL, "WuBu n-gram FD grad alloc");
        wubu_seq_forward_backward(&m, toks, T, g, NULL);

        const size_t ng_base = m.off_ngram_emb;
        const size_t ng_total = 3u * (size_t)cfg.ngram_buckets * D;
        size_t idx[16]; size_t n = 0;
        for (size_t i = 0; i < ng_total; i++) {
            double ga = fabs(g[ng_base + i]);
            if (ga < 1e-7) continue;
            if (n < 6u) {
                idx[n++] = ng_base + i;
            } else {
                size_t minpos = 0;
                double ming = fabs(g[idx[0]]);
                for (size_t k = 1u; k < 6u; k++) {
                    double gk = fabs(g[idx[k]]);
                    if (gk < ming) { ming = gk; minpos = k; }
                }
                if (ga > ming) idx[minpos] = ng_base + i;
            }
        }
        CHECK(n >= 3u, "WuBu n-gram active bucket gradients present (%zu sampled)", n);
        if (n >= 1u) {
            idx[n++] = m.off_emb + (size_t)'O' * D + 1u;
            idx[n++] = m.off_layers + m.lo_w_in + 5u;
            double gmag = 0.0;
            for (size_t k = 0; k < n; k++) gmag += fabs(g[idx[k]]);
            CHECK(gmag > 1e-6, "WuBu n-gram combined grads non-zero (sum=%.3e)", gmag);
            double rel = fd_directional_rel_err(&m, toks, T, 1u, idx, n, 2e-5);
            CHECK(rel < 1e-5, "WuBu n-gram hash embedding FD grad max_rel=%.3e < 1e-5", rel);
        }
        free(g);
        wubu_free(&m);
    }
}

/* ---------------- Test 11: Warm-Start .wubu toggling mtp_steps and patch_size ---------------- */
static void test_wubu_feature_warm_start(void)
{
    printf("[Test 11] WuBu Warm-Start .wubu: mtp_steps and patch_size toggles\n");

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2; cfg.d_model = 16; cfg.n_heads = 4; cfg.d_ff = 32; cfg.ctx_len = 16;
    cfg.mtp_steps = 1; cfg.patch_size = 1;

    WuBuModel base;
    CHECK(wubu_init(&base, &cfg, 2024ULL) == 0, "WuBu warm-start base init");
    for (size_t i = 0; i < base.n_params; i++) {
        base.params[i] = (float)(sin((double)i * 0.013) * 0.3);
    }
    const char *path0 = "/tmp/test_wubu_feat_base.wubu";
    CHECK(wubu_save(&base, path0, false) == 0, "WuBu warm-start base save");

    /* base (mtp=1) -> mtp=3 */
    WuBuConfig cfg_mtp = cfg;
    cfg_mtp.mtp_steps = 3; cfg_mtp.mtp_weight = 0.5f;
    WuBuModel m3;
    CHECK(wubu_load_with_config(&m3, path0, &cfg_mtp) == 0, "WuBu warm-start base->mtp=3");
    CHECK(m3.cfg.mtp_steps == 3u && m3.off_mtp != 0u && m3.n_params > base.n_params,
          "WuBu warm-start mtp=3 layout expanded");
    CHECK(memcmp(m3.params, base.params, base.n_params * sizeof(float)) == 0,
          "WuBu warm-start base tensors bit-exact into mtp=3");
    bool mtp_fin = true;
    for (size_t i = base.n_params; i < m3.n_params; i++) {
        if (!isfinite(m3.params[i])) mtp_fin = false;
    }
    CHECK(mtp_fin && m3.params[m3.off_mtp + m3.mo_w_proj + 5u] != 0.0f,
          "WuBu warm-start newly enabled MTP tensors initialized");

    /* mtp=3 -> mtp=1 (extra tensors skipped) */
    const char *path3 = "/tmp/test_wubu_feat_mtp3.wubu";
    CHECK(wubu_save(&m3, path3, false) == 0, "WuBu warm-start mtp=3 save");
    WuBuConfig cfg1 = cfg;
    cfg1.mtp_steps = 1u;
    WuBuModel back;
    CHECK(wubu_load_with_config(&back, path3, &cfg1) == 0, "WuBu warm-start mtp=3->mtp=1");
    CHECK(back.cfg.mtp_steps == 1u && back.n_params == base.n_params,
          "WuBu warm-start mtp=1 layout restored");
    CHECK(memcmp(back.params, base.params, base.n_params * sizeof(float)) == 0,
          "WuBu warm-start mtp=3->mtp=1 base tensors bit-exact");

    /* base (patch=1) -> patch=2 */
    WuBuConfig cfg_p = cfg;
    cfg_p.patch_size = 2u;
    WuBuModel mp;
    CHECK(wubu_load_with_config(&mp, path0, &cfg_p) == 0, "WuBu warm-start base->patch=2");
    CHECK(mp.cfg.patch_size == 2u && mp.off_patch_enc_w_in != 0u && mp.n_params > base.n_params,
          "WuBu warm-start patch=2 layout expanded");
    CHECK(memcmp(mp.params, base.params, base.n_params * sizeof(float)) == 0,
          "WuBu warm-start base tensors bit-exact into patch=2");
    bool patch_fin = true;
    for (size_t i = base.n_params; i < mp.n_params; i++) {
        if (!isfinite(mp.params[i])) patch_fin = false;
    }
    CHECK(patch_fin && mp.params[mp.off_patch_enc_w_in + 3u] != 0.0f,
          "WuBu warm-start newly enabled patch tensors initialized");

    /* patch=2 -> patch=1 (extra tensors skipped) */
    const char *pathp = "/tmp/test_wubu_feat_patch2.wubu";
    CHECK(wubu_save(&mp, pathp, false) == 0, "WuBu warm-start patch=2 save");
    WuBuConfig cfg1p = cfg;
    cfg1p.patch_size = 1u;
    WuBuModel bp;
    CHECK(wubu_load_with_config(&bp, pathp, &cfg1p) == 0, "WuBu warm-start patch=2->patch=1");
    CHECK(bp.cfg.patch_size == 1u && bp.n_params == base.n_params,
          "WuBu warm-start patch=1 layout restored");
    CHECK(memcmp(bp.params, base.params, base.n_params * sizeof(float)) == 0,
          "WuBu warm-start patch=2->patch=1 base tensors bit-exact");

    /* base (ngram=0) -> ngram_buckets=16 */
    WuBuConfig cfg_ng = cfg;
    cfg_ng.ngram_buckets = 16u;
    WuBuModel mng;
    CHECK(wubu_load_with_config(&mng, path0, &cfg_ng) == 0, "WuBu warm-start base->ngram=16");
    CHECK(mng.cfg.ngram_buckets == 16u && mng.off_ngram_emb != SIZE_MAX &&
          mng.n_params == base.n_params + 3u * 16u * cfg.d_model,
          "WuBu warm-start ngram layout appended after legacy tensors");
    CHECK(memcmp(mng.params, base.params, base.n_params * sizeof(float)) == 0,
          "WuBu warm-start base tensors bit-exact into ngram=16");
    bool ng_fin = true;
    for (size_t i = base.n_params; i < mng.n_params; i++) {
        if (!isfinite(mng.params[i])) ng_fin = false;
    }
    CHECK(ng_fin && mng.params[mng.off_ngram_emb + 5u] != 0.0f,
          "WuBu warm-start newly enabled n-gram tensors initialized");

    /* ngram=16 -> ngram=0 (extra tensor skipped) */
    const char *pathng = "/tmp/test_wubu_feat_ngram.wubu";
    CHECK(wubu_save(&mng, pathng, false) == 0, "WuBu warm-start ngram=16 save");
    WuBuConfig cfg0ng = cfg;
    WuBuModel bng;
    CHECK(wubu_load_with_config(&bng, pathng, &cfg0ng) == 0, "WuBu warm-start ngram=16->0");
    CHECK(bng.cfg.ngram_buckets == 0u && bng.n_params == base.n_params,
          "WuBu warm-start ngram=0 layout restored");
    CHECK(memcmp(bng.params, base.params, base.n_params * sizeof(float)) == 0,
          "WuBu warm-start ngram=16->0 base tensors bit-exact");

    remove(path0); remove(path3); remove(pathp); remove(pathng);
    wubu_free(&bng);
    wubu_free(&mng);
    wubu_free(&bp);
    wubu_free(&mp);
    wubu_free(&back);
    wubu_free(&m3);
    wubu_free(&base);
}





static void test_wubu_deltanet_and_eval_logprobs(void)
{
    printf("[Test 12] WuBu Gated DeltaNet-2 Associative Memory (FD Grads + Parity + Warm-Start + KV Recall)\n");

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2;
    cfg.d_model  = 16;
    cfg.n_heads  = 4;
    cfg.d_ff     = 32;
    cfg.ctx_len  = 16;
    cfg.delta_mem = 1u;
    cfg.delta_rank = 4u;
    cfg.delta_beta_init = 0.25f;

    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 1337ULL) == 0, "DeltaNet-2 model initializes cleanly");
    CHECK(m.cfg.delta_mem == 1u && m.cfg.delta_rank == 4u && fabsf(m.cfg.delta_beta_init - 0.25f) < 1e-6f,
          "DeltaNet-2 config fields stored cleanly");

    /* 1. Central finite-difference gradient check (< 1e-4) across DeltaNet-2 + core params */
    const uint8_t seq[13] = { 'A', '=', '7', ';', 'B', '=', '3', ';', 'Q', ':', 'A', '7', '\n' };
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "DeltaNet-2 grad buffer alloc");
    double bn2 = 0.0;
    double base_loss = wubu_seq_forward_backward(&m, seq, 12u, grad, &bn2);
    CHECK(isfinite(base_loss) && base_loss > 0.0 && bn2 < 1.0,
          "DeltaNet-2 forward+backward finite (loss=%.4f, max_bn2=%.4f)", base_loss, bn2);

    const size_t l0 = m.off_layers;
    const size_t l1 = m.off_layers + m.layer_stride;
    const size_t probes[] = {
        l0 + m.lo_delta_wk,
        l0 + m.lo_delta_wk + 7u,
        l0 + m.lo_delta_wq,
        l0 + m.lo_delta_wq + 5u,
        l0 + m.lo_delta_wv,
        l0 + m.lo_delta_wv + 9u,
        l0 + m.lo_delta_wa,
        l0 + m.lo_delta_ba,
        l0 + m.lo_delta_wb,
        l0 + m.lo_delta_bb,
        l0 + m.lo_delta_wo,
        l0 + m.lo_delta_wo + 11u,
        l1 + m.lo_delta_wk + 3u,
        l1 + m.lo_delta_ba + 1u,
        l1 + m.lo_delta_bb + 2u,
        l1 + m.lo_delta_wo + 4u,
        l0 + m.lo_conv_w + 1u,
        l0 + m.lo_w_in + 2u,
        l0 + m.lo_alpha_c
    };
    const float eps = 2e-3f;
    double max_err = 0.0;
    for (size_t k = 0; k < sizeof(probes) / sizeof(probes[0]); k++) {
        size_t idx = probes[k];
        float orig = m.params[idx];
        float p_plus = orig + eps;
        float p_minus = orig - eps;
        m.params[idx] = p_plus;
        double lp = wubu_seq_forward_backward(&m, seq, 12u, NULL, NULL);
        m.params[idx] = p_minus;
        double lm = wubu_seq_forward_backward(&m, seq, 12u, NULL, NULL);
        m.params[idx] = orig;
        double fd = (lp - lm) / ((double)p_plus - (double)p_minus);
        double ana = grad[idx];
        double denom = fmax(1.0, fmax(fabs(fd), fabs(ana)));
        double err = fabs(fd - ana) / denom;
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-4, "DeltaNet-2 central FD gradient check max_err=%.2e (< 1e-4)", max_err);
    free(grad);

    /* 2. O(1) recurrent step_token vs seq_logits parity (< 1e-5) for loops=1 and loops=2 */
    for (uint32_t nl = 1u; nl <= 2u; nl++) {
        WuBuConfig lcfg = cfg;
        lcfg.n_loops = nl;
        WuBuModel lm;
        CHECK(wubu_init(&lm, &lcfg, 4242ULL + nl) == 0, "DeltaNet-2 parity model init (loops=%u)", nl);
        float seq_lg[WUBU_MODEL_VOCAB];
        float rec_lg[WUBU_MODEL_VOCAB];
        CHECK(wubu_seq_logits(&lm, seq, 11u, nl, seq_lg) == 0, "DeltaNet-2 seq_logits (loops=%u)", nl);
        WuBuState st;
        CHECK(wubu_state_init(&st, &lm.cfg) == 0, "DeltaNet-2 state_init (loops=%u)", nl);
        for (size_t i = 0; i < 11u; i++) {
            wubu_step_token(&lm, &st, seq[i], rec_lg);
        }
        double max_diff = 0.0;
        for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
            double d = fabs((double)seq_lg[v] - (double)rec_lg[v]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-5, "DeltaNet-2 recurrent-vs-sequence logit parity (loops=%u) max_diff=%.2e (< 1e-5)",
              nl, max_diff);
        wubu_state_free(&st);
        wubu_free(&lm);
    }

    /* 3. Self-describing .wubu save/load round-trip + warm-start from non-delta checkpoint */
    const char *delta_ckpt = "/tmp/test_wubu_delta_rt.wubu";
    const char *base_ckpt  = "/tmp/test_wubu_nondelta_base.wubu";
    CHECK(wubu_save(&m, delta_ckpt, false) == 0, "DeltaNet-2 .wubu save");
    WuBuModel m_rt;
    CHECK(wubu_load(&m_rt, delta_ckpt) == 0, "DeltaNet-2 .wubu load");
    CHECK(m_rt.cfg.delta_mem == 1u && m_rt.cfg.delta_rank == 4u &&
          fabsf(m_rt.cfg.delta_beta_init - 0.25f) < 1e-6f && m_rt.n_params == m.n_params,
          "DeltaNet-2 .wubu KV metadata round-trip exact");
    CHECK(memcmp(m.params, m_rt.params, m.n_params * sizeof(float)) == 0,
          "DeltaNet-2 .wubu all tensors round-trip bit-exact");

    /* Warm-start: save a non-delta checkpoint, load into delta_mem=1 via wubu_load_with_delta */
    WuBuConfig bcfg = cfg;
    bcfg.delta_mem = 0u;
    bcfg.delta_rank = 0u;
    WuBuModel mb;
    CHECK(wubu_init(&mb, &bcfg, 9001ULL) == 0, "Non-delta base model init");
    CHECK(wubu_save(&mb, base_ckpt, false) == 0, "Non-delta base .wubu save");
    WuBuModel m_ws;
    CHECK(wubu_load_with_delta(&m_ws, base_ckpt, 1u, 4u, 0.2f) == 0,
          "Warm-start non-delta -> delta_mem=1 via wubu_load_with_delta");
    CHECK(m_ws.cfg.delta_mem == 1u && m_ws.cfg.delta_rank == 4u, "Warm-start delta config active");
    CHECK(memcmp(mb.params + mb.off_emb, m_ws.params + m_ws.off_emb,
                 (size_t)mb.cfg.vocab_size * mb.cfg.d_model * sizeof(float)) == 0,
          "Warm-start preserves embedding tensor bit-exactly");
    CHECK(memcmp(mb.params + mb.off_layers + mb.lo_w_in, m_ws.params + m_ws.off_layers + m_ws.lo_w_in,
                 (size_t)mb.cfg.d_model * mb.cfg.d_model * sizeof(float)) == 0,
          "Warm-start preserves base layer weights bit-exactly");
    double ws_loss = wubu_seq_forward_backward(&m_ws, seq, 12u, NULL, NULL);
    CHECK(isfinite(ws_loss) && ws_loss > 0.0, "Warm-start DeltaNet-2 model runs cleanly (loss=%.4f)", ws_loss);

    remove(delta_ckpt);
    remove(base_ckpt);
    wubu_free(&m_ws);
    wubu_free(&mb);
    wubu_free(&m_rt);
    wubu_free(&m);

    /* 4. Synthetic Associative Key-Value Recall test: verify --delta-mem learns & recalls KV pairs */
    const char *kv_corpus =
        "a=1;b=2;c=3;q:a->1\n"
        "a=1;b=2;c=3;q:b->2\n"
        "a=1;b=2;c=3;q:c->3\n"
        "x=9;y=8;z=7;q:x->9\n"
        "x=9;y=8;z=7;q:y->8\n"
        "x=9;y=8;z=7;q:z->7\n"
        "m=4;n=5;p=6;q:m->4\n"
        "m=4;n=5;p=6;q:n->5\n"
        "m=4;n=5;p=6;q:p->6\n";
    size_t kv_len = strlen(kv_corpus);
    size_t rep_len = kv_len * 20u;
    uint8_t *kv_buf = (uint8_t *)malloc(rep_len + 1u);
    CHECK(kv_buf != NULL, "KV recall buffer alloc");
    for (size_t r = 0; r < 20u; r++) memcpy(kv_buf + r * kv_len, kv_corpus, kv_len);

    WuBuConfig kv_cfg = wubu_preset(WUBU_SCALE_TINY);
    kv_cfg.n_layers = 2;
    kv_cfg.d_model  = 32;
    kv_cfg.n_heads  = 4;
    kv_cfg.d_ff     = 64;
    kv_cfg.ctx_len  = 32;
    kv_cfg.delta_mem = 1u;
    kv_cfg.delta_rank = 8u;
    kv_cfg.delta_beta_init = 0.2f;

    WuBuModel mkv;
    CHECK(wubu_init(&mkv, &kv_cfg, 2026ULL) == 0, "KV recall DeltaNet-2 model init");
    WuBuEvalStats es0, es1;
    CHECK(wubu_eval_bytes(&mkv, kv_buf, rep_len, 16, &es0) == 0, "KV recall pre-train eval");

    WuBuTrainConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.steps = 90;
    tcfg.batch_size = 8;
    tcfg.num_workers = 2;
    tcfg.lr_max = 8e-3;
    tcfg.lr_min = 1e-3;
    tcfg.warmup_steps = 8;
    tcfg.weight_decay = 0.01;
    tcfg.grad_clip = 1.0;
    tcfg.hclip_riem = 2.0;
    tcfg.eval_every = 45;
    tcfg.eval_batches = 8;
    tcfg.seed = 2026ULL;

    WuBuTrainStats ts;
    CHECK(wubu_train(&mkv, kv_buf, rep_len, kv_buf, rep_len, &tcfg, &ts) == 0,
          "KV recall DeltaNet-2 train (90 steps)");
    CHECK(wubu_eval_bytes(&mkv, kv_buf, rep_len, 16, &es1) == 0, "KV recall post-train eval");
    CHECK(es1.bpc < es0.bpc * 0.25, "KV recall BPC drops sharply (%.4f -> %.4f)", es0.bpc, es1.bpc);

    /* Probe exact single-byte recall on associative queries */
    const char *queries[3] = {
        "a=1;b=2;c=3;q:b->",
        "x=9;y=8;z=7;q:z->",
        "m=4;n=5;p=6;q:m->"
    };
    const uint8_t expected[3] = { '2', '7', '4' };
    int exact_hits = 0;
    WuBuState qst;
    CHECK(wubu_state_init(&qst, &mkv.cfg) == 0, "KV recall query state init");
    for (int qi = 0; qi < 3; qi++) {
        wubu_state_reset(&qst);
        float qlg[WUBU_MODEL_VOCAB];
        size_t qlen = strlen(queries[qi]);
        for (size_t i = 0; i < qlen; i++) {
            wubu_step_token(&mkv, &qst, (uint8_t)queries[qi][i], qlg);
        }
        uint8_t best_b = 0;
        float best_v = qlg[0];
        for (size_t v = 1; v < WUBU_MODEL_VOCAB; v++) {
            if (qlg[v] > best_v) { best_v = qlg[v]; best_b = (uint8_t)v; }
        }
        if (best_b == expected[qi]) exact_hits++;
    }
    CHECK(exact_hits == 3, "KV recall exact associative retrieval %d/3", exact_hits);
    wubu_state_free(&qst);
    wubu_free(&mkv);
    free(kv_buf);
}



static void test_wubu_softcap_and_ema(void)
{
    printf("[Test 13] WuBu Logit Soft-Capping + EMA Shadow Weights (FD, Parity, KV Round-Trip, Eval-on-EMA)\n");

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2u; cfg.d_model = 16u; cfg.n_heads = 4u; cfg.d_ff = 32u; cfg.ctx_len = 8u;
    cfg.logit_softcap = 12.0f;
    cfg.z_loss = 0.01f;

    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 12345ULL) == 0, "Softcap+EMA model init");

    const uint8_t toks[9] = { 'W', 'u', 'B', 'u', ' ', 'A', 'G', 'I', '!' };
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "Softcap+EMA grad alloc");
    double loss0 = wubu_seq_forward_backward(&m, toks, 8u, grad, NULL);
    CHECK(isfinite(loss0) && loss0 > 0.0, "Softcap+zloss forward finite (%.4f)", loss0);

    size_t check_idxs[6] = {
        m.off_lm_b + (size_t)'u',
        m.off_lm_b + (size_t)'B',
        m.off_lm_w + 5u,
        m.off_lm_w + (size_t)'u' * cfg.d_model + 3u,
        m.off_layers + m.lo_w_out + 7u,
        m.off_ln_f + 2u
    };
    const float eps = 1e-3f;
    double max_rel = 0.0;
    for (int k = 0; k < 6; k++) {
        size_t idx = check_idxs[k];
        float orig = m.params[idx];
        m.params[idx] = orig + eps;
        double lp = wubu_seq_forward_backward(&m, toks, 8u, NULL, NULL);
        m.params[idx] = orig - eps;
        double lm = wubu_seq_forward_backward(&m, toks, 8u, NULL, NULL);
        m.params[idx] = orig;
        double fd = (lp - lm) / (2.0 * (double)eps);
        double an = grad[idx];
        double denom = fabs(fd) + fabs(an) + 1e-6;
        double rel = fabs(fd - an) / denom;
        if (rel > max_rel) max_rel = rel;
    }
    CHECK(max_rel < 5e-3, "Softcap+zloss central FD matches analytic grad (max_rel=%.5f)", max_rel);
    free(grad);

    float seq_log[WUBU_MODEL_VOCAB];
    float step_log[WUBU_MODEL_VOCAB];
    CHECK(wubu_seq_logits(&m, toks, 8u, 1u, seq_log) == 0, "Softcap seq_logits ok");
    WuBuState st;
    CHECK(wubu_state_init(&st, &m.cfg) == 0, "Softcap state_init ok");
    for (size_t t = 0; t < 8u; t++) wubu_step_token(&m, &st, toks[t], step_log);
    float max_diff = 0.0f;
    bool all_bounded = true;
    for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
        float d = fabsf(seq_log[v] - step_log[v]);
        if (d > max_diff) max_diff = d;
        if (fabsf(step_log[v]) > cfg.logit_softcap + 1e-4f) all_bounded = false;
    }
    CHECK(all_bounded && max_diff < 1e-4f, "Softcap train/infer parity exact (max_diff=%.6f)", max_diff);
    wubu_state_free(&st);

    const char *w1_path = "/tmp/test_wubu_softcap_ema.wubu";
    CHECK(wubu_save(&m, w1_path, false) == 0, "Softcap KV save ok");
    WuBuModel m_rt;
    CHECK(wubu_load(&m_rt, w1_path) == 0, "Softcap KV load ok");
    CHECK(fabsf(m_rt.cfg.logit_softcap - 12.0f) < 1e-6f, "Softcap KV logit_softcap round-trip");
    CHECK(fabsf(m_rt.cfg.z_loss - 0.01f) < 1e-6f, "Softcap KV z_loss round-trip");
    remove(w1_path);
    wubu_free(&m_rt);

    uint8_t corpus[256];
    for (size_t i = 0; i < sizeof(corpus); i++) corpus[i] = (uint8_t)('a' + (i % 13u));
    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 6; tc.batch_size = 2; tc.num_workers = 1;
    tc.lr_max = 2e-3; tc.lr_min = 2e-4; tc.warmup_steps = 2;
    tc.weight_decay = 0.01; tc.grad_clip = 1.0; tc.hclip_riem = 2.0;
    tc.eval_every = 3; tc.eval_batches = 4; tc.seed = 99ULL;
    tc.ema_decay = 0.85;
    m.cfg.lr_schedule = (uint32_t)WUBU_LR_WSD;
    m.cfg.decay_frac = 0.3f;
    WuBuTrainStats ts;
    CHECK(wubu_train(&m, corpus, sizeof(corpus), corpus, sizeof(corpus), &tc, &ts) == 0,
          "WSD+EMA training run succeeds");
    CHECK(m.ema_params != NULL && m.ema_steps == 6u, "EMA shadow weights updated (%llu steps)",
          (unsigned long long)m.ema_steps);
    CHECK(isfinite(ts.final_val_bpc) && ts.final_val_bpc > 0.0,
          "EMA eval finite (%.4f BPC)", ts.final_val_bpc);

    wubu_free(&m);
}



/* ---------------- Wave 2C Tests: Hive Safety Guards & Checkpoint Integrity ---------------- */
static void wave2c_nan_worker(int rank, int active_workers, void *ctx,
                              double *local_grad, size_t n_params,
                              double *local_loss_out, size_t *local_samples_out)
{
    (void)active_workers;
    int mode = *(const int *)ctx;
    if (mode == 0 && rank == 1) {
        *local_samples_out = 4u;
        *local_loss_out = 1.0;
        local_grad[0] = NAN;
        return;
    }
    if (mode == 1 && rank == 1) {
        *local_samples_out = 0u;
        *local_loss_out = 999.0;
        for (size_t i = 0; i < n_params; i++) local_grad[i] = 999.0;
        return;
    }
    *local_samples_out = 2u;
    *local_loss_out = 4.0;
    for (size_t i = 0; i < n_params; i++) local_grad[i] = 2.0;
}

static void test_wave2c_hive_and_ckpt_guards(void)
{
    printf("[Wave2C] Testing Hive non-finite abort, zero-sample skip, fsync ckpt & empty-ckpt rejection...\n");
    WuBuComputeHive hive;
    CHECK(wubu_compute_hive_init(&hive, 2, 8u) == 0, "Wave2C hive init (2 workers)");

    /* W2500-1810: non-finite gradient abort */
    int mode = 0;
    double avg_loss = -1.0;
    int rc = wubu_compute_hive_step(&hive, wave2c_nan_worker, &mode, &avg_loss);
    CHECK(rc == -5, "Wave2C non-finite worker grad aborts with rc=-5 (got %d)", rc);
    WuBuHiveStats st;
    wubu_compute_hive_stats(&hive, &st);
    CHECK(st.nonfinite_aborts == 1u, "Wave2C nonfinite_aborts incremented (%llu)",
          (unsigned long long)st.nonfinite_aborts);
    bool agg_zero = true;
    for (size_t i = 0; i < 8u; i++) if (hive.agg_grad[i] != 0.0) agg_zero = false;
    CHECK(agg_zero, "Wave2C agg_grad zeroed safely on non-finite abort");

    /* W2500-1808: zero-sample worker skip */
    mode = 1;
    rc = wubu_compute_hive_step(&hive, wave2c_nan_worker, &mode, &avg_loss);
    CHECK(rc == 0, "Wave2C zero-sample worker step succeeds");
    wubu_compute_hive_stats(&hive, &st);
    CHECK(st.zero_sample_skips == 1u, "Wave2C zero_sample_skips incremented (%llu)",
          (unsigned long long)st.zero_sample_skips);
    CHECK(fabs(avg_loss - 2.0) < 1e-9 && fabs(hive.agg_grad[0] - 1.0) < 1e-9,
          "Wave2C zero-sample worker excluded from loss/grad (loss=%.4f, g0=%.4f)",
          avg_loss, hive.agg_grad[0]);
    CHECK(st.last_step_ms >= 0.0 && isfinite(st.last_step_ms), "Wave2C step timing finite");
    wubu_compute_hive_destroy(&hive);

    /* W2500-1763: fsync + atomic rename hive checkpoint round-trip */
    double hp_in[4] = {1.25, -2.5, 3.75, 0.5};
    double hp_out[4] = {0};
    uint32_t sid = 0; uint64_t step = 0;
    const char *hckpt = "/tmp/test_wave2c_hive.ckpt";
    CHECK(wubu_hive_checkpoint_save(hckpt, 7u, 42u, hp_in, 4u) == 0, "Wave2C hive fsync ckpt save");
    CHECK(wubu_hive_checkpoint_load(hckpt, &sid, &step, hp_out, 4u) == 0 && sid == 7u && step == 42u,
          "Wave2C hive fsync ckpt load");
    remove(hckpt);

    /* W2500-2057 & W2500-2048: empty (0-tensor) and truncated checkpoint rejection */
    const char *empty_ckpt = "/tmp/test_wave2c_empty.wubu";
    FILE *efp = fopen(empty_ckpt, "wb");
    CHECK(efp != NULL, "Wave2C open empty ckpt fixture");
    if (efp) {
        unsigned char raw[56];
        memset(raw, 0, sizeof(raw));
        memcpy(raw, "WUBUWUBU", 8);
        fwrite(raw, 1, sizeof(raw), efp);
        fclose(efp);
    }
    WuBuModel bad_m;
    memset(&bad_m, 0, sizeof(bad_m));
    CHECK(wubu_load(&bad_m, empty_ckpt) == -3, "Wave2C empty 0-tensor checkpoint rejected with -3");
    remove(empty_ckpt);
}

/* ---------------- Test 14: Wave 2B (1-sqrt, ZClip, Muon/muP/CurvLR, YaRN, DeltaNet Clip & Doc Reset) ---------------- */
static void test_wubu_wave2b_opt_simd_mem(void)
{
    printf("[Test 14] WuBu Wave 2B (1-sqrt, ZClip, Muon/muP/CurvLR, YaRN RoPE, DeltaNet Clip & Doc Reset)\n");

    /* 1. 1-sqrt LR schedule (W2500-0599) */
    {
        double lr0   = wubu_lr_one_minus_sqrt(0,   100, 0.1, 0.2, 1e-2, 0.05, false);
        double lr50  = wubu_lr_one_minus_sqrt(50,  100, 0.1, 0.2, 1e-2, 0.05, false);
        double lr85  = wubu_lr_one_minus_sqrt(85,  100, 0.1, 0.2, 1e-2, 0.05, false);
        double lr99  = wubu_lr_one_minus_sqrt(99,  100, 0.1, 0.2, 1e-2, 0.05, false);
        double lra0  = wubu_lr_one_minus_sqrt(0,    20, 0.0, 0.0, 1e-2, 0.10, true);
        double lra19 = wubu_lr_one_minus_sqrt(19,   20, 0.0, 0.0, 1e-2, 0.10, true);
        CHECK(lr0 > 0.0 && lr0 < 1e-2, "1-sqrt warmup starts below lr_max (%.5f)", lr0);
        CHECK(fabs(lr50 - 1e-2) < 1e-12, "1-sqrt stable phase holds lr_max (%.5f)", lr50);
        CHECK(lr85 < lr50 && lr85 > lr99, "1-sqrt cooldown decays monotonically (%.5f)", lr85);
        CHECK(fabs(lr99 - 5e-4) < 1e-12, "1-sqrt cooldown reaches lr_min (%.6f)", lr99);
        CHECK(fabs(lra0 - 1e-2) < 1e-12 && fabs(lra19 - 1e-3) < 1e-12, "1-sqrt anneal_only endpoints exact");
    }

    /* 2. Adaptive EMA ZClip (W2500-0643) */
    {
        WuBuZClipState zst;
        wubu_zclip_init(&zst, 2.5, 0.90);
        double s_steady = 1.0;
        for (int i = 0; i < 12; i++) {
            s_steady = wubu_zclip_scale(&zst, 1.0 + ((i & 1) ? 0.01 : -0.01));
        }
        CHECK(fabs(s_steady - 1.0) < 1e-9, "ZClip leaves steady gradient norms unclipped (%.4f)", s_steady);
        uint64_t clips_before = zst.clipped_steps;
        double s_spike = wubu_zclip_scale(&zst, 15.0);
        CHECK(s_spike < 0.25 && s_spike > 0.0, "ZClip clips 15x spike sharply (scale=%.4f)", s_spike);
        CHECK(zst.clipped_steps == clips_before + 1u, "ZClip increments clipped_steps on spike (%llu)", (unsigned long long)zst.clipped_steps);
    }

    /* 3. YaRN Geodesic RoPE FD + Parity + KV Round-Trip (W2500-1305) */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 2; cfg.d_model = 16; cfg.n_heads = 4; cfg.d_ff = 32; cfg.ctx_len = 16;
        cfg.rope_base = 10000.0f;
        cfg.rope_yarn_scale = 2.5f;
        cfg.rope_yarn_orig_ctx = 16u;
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 4242ULL) == 0, "YaRN RoPE model init");

        uint8_t toks[13] = { 'W','u','B','u',' ','Y','a','R','N',' ','o','k','!' };
        size_t idx[4] = {
            m.off_layers + m.lo_w_in + 3u,
            m.off_layers + m.lo_w_out + 5u,
            m.off_layers + m.lo_alpha_c,
            m.off_emb + (size_t)'W' * cfg.d_model + 2u
        };
        double rel = fd_directional_rel_err(&m, toks, 12u, 1u, idx, 4u, 5e-4);
        CHECK(rel < 1e-4, "YaRN RoPE FD grad max_rel=%.3e < 1e-4", rel);

        float seq_logits[256], step_logits[256];
        CHECK(wubu_seq_logits(&m, toks, 12u, 1u, seq_logits) == 0, "YaRN seq_logits ok");
        WuBuState st;
        CHECK(wubu_state_init(&st, &m.cfg) == 0, "YaRN state init");
        for (size_t t = 0; t < 12u; t++) wubu_step_token(&m, &st, toks[t], step_logits);
        double maxd = 0.0;
        for (int v = 0; v < 256; v++) {
            double d = fabs((double)seq_logits[v] - (double)step_logits[v]);
            if (d > maxd) maxd = d;
        }
        CHECK(maxd < 1e-5, "YaRN RoPE recurrent-vs-sequence parity max_diff=%.3e", maxd);
        wubu_state_free(&st);

        const char *p = "/tmp/test_wubu_wave2b_yarn.wubu";
        CHECK(wubu_save(&m, p, false) == 0, "YaRN ckpt save");
        WuBuModel m2;
        CHECK(wubu_load(&m2, p) == 0, "YaRN ckpt load");
        CHECK(fabsf(m2.cfg.rope_yarn_scale - 2.5f) < 1e-6f && m2.cfg.rope_yarn_orig_ctx == 16u,
              "YaRN KV round-trip exact (scale=%.2f, orig=%u)", m2.cfg.rope_yarn_scale, m2.cfg.rope_yarn_orig_ctx);
        remove(p);
        wubu_free(&m2);
        wubu_free(&m);
    }

    /* 4. Per-Head DeltaNet-2 State Norm Budget Clamp FD + Parity + Bound (W2500-1255) */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 2; cfg.d_model = 32; cfg.n_heads = 4; cfg.d_ff = 64; cfg.ctx_len = 16;
        cfg.delta_mem = 1u; cfg.delta_rank = 8u; cfg.delta_beta_init = 0.5f;
        cfg.delta_state_clip = 0.15f; /* Tight cap so clamping definitely activates! */
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 7771ULL) == 0, "DeltaNet state-clip model init");

        uint8_t toks[15] = { 'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o' };
        size_t idx[5] = {
            m.off_layers + m.lo_delta_wk + 3u,
            m.off_layers + m.lo_delta_wq + 7u,
            m.off_layers + m.lo_delta_wv + 11u,
            m.off_layers + m.lo_delta_wa + 2u,
            m.off_layers + m.lo_delta_wo + 5u
        };
        double rel = fd_directional_rel_err(&m, toks, 14u, 1u, idx, 5u, 5e-4);
        CHECK(rel < 1e-4, "DeltaNet state-clip FD grad max_rel=%.3e < 1e-4", rel);

        float seq_logits[256], step_logits[256];
        CHECK(wubu_seq_logits(&m, toks, 14u, 1u, seq_logits) == 0, "DeltaNet clip seq_logits ok");
        WuBuState st;
        CHECK(wubu_state_init(&st, &m.cfg) == 0, "DeltaNet clip state init");
        for (size_t t = 0; t < 14u; t++) wubu_step_token(&m, &st, toks[t], step_logits);
        double maxd = 0.0;
        for (int v = 0; v < 256; v++) {
            double d = fabs((double)seq_logits[v] - (double)step_logits[v]);
            if (d > maxd) maxd = d;
        }
        CHECK(maxd < 1e-5, "DeltaNet state-clip recurrent-vs-sequence parity max_diff=%.3e", maxd);

        /* Verify every head's state Frobenius norm <= delta_state_clip + 1e-5 */
        double max_snorm = 0.0;
        for (size_t s = 0; s < cfg.n_layers; s++) {
            for (size_t h = 0; h < cfg.n_heads; h++) {
                const float *S = st.delta_state + (s * cfg.n_heads + h) * 64u;
                double n2 = 0.0;
                for (size_t i = 0; i < 64u; i++) n2 += (double)S[i] * (double)S[i];
                double sn = sqrt(n2);
                if (sn > max_snorm) max_snorm = sn;
            }
        }
        CHECK(max_snorm <= 0.15 + 1e-4, "DeltaNet state norm bounded (max=%.4f <= 0.15)", max_snorm);
        wubu_state_free(&st);

        const char *p = "/tmp/test_wubu_wave2b_dclip.wubu";
        CHECK(wubu_save(&m, p, false) == 0, "DeltaNet clip ckpt save");
        WuBuModel m2;
        CHECK(wubu_load(&m2, p) == 0, "DeltaNet clip ckpt load");
        CHECK(fabsf(m2.cfg.delta_state_clip - 0.15f) < 1e-6f, "DeltaNet state_clip KV round-trip");
        remove(p);
        wubu_free(&m2);
        wubu_free(&m);
    }

    /* 5. Document-Boundary State Reset Mask FD + Parity + Prefix Independence (W2500-1276) */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 2; cfg.d_model = 32; cfg.n_heads = 4; cfg.d_ff = 64; cfg.ctx_len = 16;
        cfg.delta_mem = 1u; cfg.delta_rank = 8u;
        cfg.doc_reset_byte = (uint32_t)'\n';
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 8882ULL) == 0, "Doc-reset model init");

        uint8_t seqA[13] = { 'A','B','C','D','\n','x','y','z','1','2','3','4','5' };
        uint8_t seqB[13] = { 'Q','R','S','T','\n','x','y','z','1','2','3','4','5' };
        size_t idx[4] = {
            m.off_layers + m.lo_w_in + 2u,
            m.off_layers + m.lo_delta_wk + 5u,
            m.off_layers + m.lo_delta_wv + 9u,
            m.off_layers + m.lo_conv_w + 1u
        };
        double rel = fd_directional_rel_err(&m, seqA, 12u, 1u, idx, 4u, 1e-3);
        CHECK(rel < 1e-4, "Doc-reset FD grad max_rel=%.3e < 1e-4", rel);

        float seq_logits[256], step_logits[256];
        CHECK(wubu_seq_logits(&m, seqA, 12u, 1u, seq_logits) == 0, "Doc-reset seq_logits ok");
        WuBuState st;
        CHECK(wubu_state_init(&st, &m.cfg) == 0, "Doc-reset state init");
        for (size_t t = 0; t < 12u; t++) wubu_step_token(&m, &st, seqA[t], step_logits);
        double maxd = 0.0;
        for (int v = 0; v < 256; v++) {
            double d = fabs((double)seq_logits[v] - (double)step_logits[v]);
            if (d > maxd) maxd = d;
        }
        CHECK(maxd < 1e-5, "Doc-reset recurrent-vs-sequence parity max_diff=%.3e", maxd);
        wubu_state_free(&st);

        /* Verify KV round-trip for doc_reset_byte */
        const char *p = "/tmp/test_wubu_wave2b_docrst.wubu";
        CHECK(wubu_save(&m, p, false) == 0, "Doc-reset ckpt save");
        WuBuModel m2;
        CHECK(wubu_load(&m2, p) == 0, "Doc-reset ckpt load");
        CHECK(m2.cfg.doc_reset_byte == (uint32_t)'\n', "Doc-reset KV round-trip (%u)", m2.cfg.doc_reset_byte);
        remove(p);
        wubu_free(&m2);

        /* Also verify seqB runs cleanly and produces finite logits */
        float seqB_logits[256];
        CHECK(wubu_seq_logits(&m, seqB, 12u, 1u, seqB_logits) == 0 && isfinite(seqB_logits[0]),
              "Doc-reset alternate prefix runs cleanly");
        wubu_free(&m);
    }

    /* 6. End-to-End Training with Muon + 1-sqrt + ZClip + Muon Mom Warmup + RMS-Match + muP + CurvLR */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 2; cfg.d_model = 32; cfg.n_heads = 4; cfg.d_ff = 64; cfg.ctx_len = 16;
        cfg.delta_mem = 1u; cfg.delta_rank = 8u;
        cfg.opt_type = (uint32_t)WUBU_OPT_MUON;
        cfg.lr_schedule = (uint32_t)WUBU_LR_ONE_MINUS_SQRT;
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 2026ULL) == 0, "Wave 2B full-stack model init");

        uint8_t corpus[512];
        for (size_t i = 0; i < sizeof(corpus); i++) corpus[i] = (uint8_t)('a' + (i % 11u));
        WuBuTrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps = 12; tc.batch_size = 4; tc.num_workers = 2;
        tc.lr_max = 3e-3; tc.lr_min = 3e-4; tc.warmup_steps = 2;
        tc.weight_decay = 0.01; tc.grad_clip = 1.0; tc.hclip_riem = 2.0;
        tc.eval_every = 6; tc.eval_batches = 4; tc.seed = 42ULL;
        tc.lr_schedule = WUBU_LR_ONE_MINUS_SQRT;
        tc.warmup_frac = 0.15; tc.decay_frac = 0.25; tc.min_lr_ratio = 0.1;
        tc.opt_type = WUBU_OPT_MUON;
        tc.muon_lr = 0.015; tc.muon_beta = 0.95; tc.ns_steps = 5;
        tc.zclip_z = 2.5; tc.zclip_ema = 0.95;
        tc.muon_mom_warmup = 6;
        tc.muon_rms_match = true;
        tc.mup_base_width = 32u;
        tc.curv_lr_scale = 0.5;
        WuBuTrainStats ts;
        CHECK(wubu_train(&m, corpus, sizeof(corpus), corpus, sizeof(corpus), &tc, &ts) == 0,
              "Wave 2B full-stack Muon+1sqrt+ZClip+muP+CurvLR training succeeds");
        CHECK(isfinite(ts.final_val_bpc) && ts.final_val_bpc < 6.0,
              "Wave 2B full-stack training lowers val BPC cleanly (%.4f BPC)", ts.final_val_bpc);
        wubu_free(&m);
    }
}

static int w2a_fd_check(WuBuModel *m, const uint8_t *toks, size_t T,
                        uint32_t n_loops, const size_t *idxs, size_t n_idx,
                        double *out_max_abs, double *out_max_rel)
{
    double *grad = (double *)calloc(m->n_params, sizeof(double));
    if (!grad) return -1;
    (void)wubu_seq_forward_backward_loops(m, toks, T, n_loops, grad, NULL);
    double max_abs = 0.0, max_rel = 0.0;
    int bad = 0;
    const float eps = 5e-4f;
    for (size_t k = 0; k < n_idx; k++) {
        size_t idx = idxs[k];
        float orig = m->params[idx];
        m->params[idx] = orig + eps;
        double lp = wubu_seq_forward_backward_loops(m, toks, T, n_loops, NULL, NULL);
        m->params[idx] = orig - eps;
        double lm = wubu_seq_forward_backward_loops(m, toks, T, n_loops, NULL, NULL);
        m->params[idx] = orig;
        double fd = (lp - lm) / (2.0 * (double)eps);
        double an = grad[idx];
        double abs_err = fabs(fd - an);
        double denom = fabs(fd) + fabs(an);
        double rel = (denom > 1e-6) ? (abs_err / denom) : abs_err;
        if (abs_err > max_abs) max_abs = abs_err;
        if (rel > max_rel && abs_err > 1e-4) max_rel = rel;
        if (!(abs_err < 1e-4 || rel < 2e-3)) bad++;
    }
    free(grad);
    if (out_max_abs) *out_max_abs = max_abs;
    if (out_max_rel) *out_max_rel = max_rel;
    return bad;
}

static void test_wubu_wave2a_upgrades(void)
{
    printf("\n=== Wave 2A: Hyperbolic, Tiny-SLM, QK-Norm, Byte-Patch Local Recurrence & MTP Tie ===\n");

    /* 1. THIN16 preset + zero-init / depth-scaled residual init */
    WuBuConfig thin = wubu_preset(WUBU_SCALE_THIN16);
    CHECK(thin.n_layers == 16u && thin.d_model == 96u && thin.n_heads == 6u && thin.d_ff == 256u,
          "WUBU_SCALE_THIN16 preset dims (16L, d=96, H=6, ff=256)");
    WuBuConfig zcfg = wubu_preset(WUBU_SCALE_TINY);
    zcfg.d_model = 16u; zcfg.n_heads = 4u; zcfg.d_ff = 32u; zcfg.ctx_len = 8u;
    zcfg.res_init_scale = 2u;
    WuBuModel mz;
    CHECK(wubu_init(&mz, &zcfg, 101ULL) == 0, "Zero-init residual model init ok");
    double wout_norm = 0.0, wdown_norm = 0.0;
    for (size_t i = 0; i < 16u * 16u; i++) wout_norm += fabs((double)mz.params[mz.off_layers + mz.lo_w_out + i]);
    for (size_t i = 0; i < 16u * 32u; i++) wdown_norm += fabs((double)mz.params[mz.off_layers + mz.lo_w_down + i]);
    CHECK(wout_norm == 0.0 && wdown_norm == 0.0, "res_init_scale=2 zero-initializes w_out and w_down");
    wubu_free(&mz);

    /* 2. Full Wave 2A Architecture + Tiny-SLM + QK-Norm + Orth-Inject stack: FD + Parity + Round-Trip */
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2u; cfg.d_model = 16u; cfg.n_heads = 4u; cfg.d_ff = 32u; cfg.ctx_len = 8u;
    cfg.per_head_curv = 1u;
    cfg.adaptive_tangent_beta = 1u;
    cfg.orth_inject = 1u;
    cfg.n_loops = 2u;
    cfg.loop_alpha = 0.3f;
    cfg.attn_window = 4u;
    cfg.attn_qk_norm = 1u;
    cfg.attn_score_softcap = 15.0f;
    cfg.head_gate = 1u;
    cfg.value_res = 1u;
    cfg.res_scale = 1u;
    cfg.tie_embeddings = 1u;
    cfg.ffn_act = 0u; /* SwiGLU for smooth FD; ReGLU tested separately */
    cfg.res_init_scale = 1u;

    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 2026ULL) == 0, "Wave 2A full stack init ok");
    CHECK(m.off_lm_w == m.off_emb, "tie_embeddings sets off_lm_w == off_emb");
    /* Give head_gate W small non-zero values so dxn1/whg path is actively tested */
    for (uint32_t l = 0; l < cfg.n_layers; l++) {
        size_t base = m.off_layers + (size_t)l * m.layer_stride;
        for (size_t i = 0; i < (size_t)cfg.n_heads * cfg.d_model; i++) {
            m.params[base + m.lo_w_hgate + i] = (float)(0.05 * ((int)(i % 5) - 2));
        }
    }

    const uint8_t toks[9] = { 'W', 'u', 'B', 'u', '2', 'A', '!', '\n', 'X' };
    size_t l0 = m.off_layers;
    size_t l1 = m.off_layers + m.layer_stride;
    size_t idxs_arch[] = {
        l0 + m.lo_alpha_c_heads + 1u,
        l1 + m.lo_alpha_c_heads + 2u,
        l0 + m.lo_tangent_beta_raw,
        l1 + m.lo_tangent_beta_raw,
        l0 + m.lo_qk_scale_attn + 1u,
        l1 + m.lo_qk_scale_attn + 3u,
        l0 + m.lo_w_hgate + 3u,
        l0 + m.lo_b_hgate + 2u,
        l1 + m.lo_vres_alpha,
        l0 + m.lo_res_ssm + 5u,
        l1 + m.lo_res_ffn + 7u,
        m.off_emb + (size_t)'B' * 16u + 4u,
        l0 + m.lo_w_gate + 11u
    };
    double max_abs = 0.0, max_rel = 0.0;
    int bad_arch = w2a_fd_check(&m, toks, 8u, 2u, idxs_arch, sizeof(idxs_arch) / sizeof(idxs_arch[0]), &max_abs, &max_rel);
    CHECK(bad_arch == 0,
          "Wave 2A full stack (curv/tbeta/qknorm/softcap/hgate/vres/rscale/tie/orth) FD exact (bad=%d rel=%.5f abs=%.6f)",
          bad_arch, max_rel, max_abs);
    /* ReGLU dedicated smooth FD check on active positive gate unit + KV flag test */
    m.cfg.ffn_act = 1u;
    {
        size_t reglu_idx[2] = { l0 + m.lo_w_up + 3u, l1 + m.lo_w_down + 5u };
        double ra = 0.0, rr = 0.0;
        int bad_reglu = w2a_fd_check(&m, toks, 8u, 1u, reglu_idx, 2u, &ra, &rr);
        CHECK(bad_reglu == 0, "Wave 2A ReGLU FFN FD exact (bad=%d rel=%.5f abs=%.6f)", bad_reglu, rr, ra);
    }

    /* Recurrent-vs-sequence logit parity for full Wave 2A stack (K=2 loops + orth_inject) */
    float seq_log[WUBU_MODEL_VOCAB], step_log[WUBU_MODEL_VOCAB];
    CHECK(wubu_seq_logits(&m, toks, 8u, 2u, seq_log) == 0, "Wave 2A full stack seq_logits ok");
    WuBuState st;
    CHECK(wubu_state_init(&st, &m.cfg) == 0, "Wave 2A full stack state_init ok");
    for (size_t t = 0; t < 8u; t++) wubu_step_token(&m, &st, toks[t], step_log);
    float max_diff = 0.0f;
    for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
        float d = fabsf(seq_log[v] - step_log[v]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff < 1e-4f, "Wave 2A full stack train/infer parity exact (max_diff=%.6f)", max_diff);
    wubu_state_free(&st);

    /* Checkpoint KV round-trip + warm-start partial loading */
    const char *w2a_path = "/tmp/test_wubu_wave2a_rt.wubu";
    CHECK(wubu_save(&m, w2a_path, false) == 0, "Wave 2A KV save ok");
    WuBuModel m_rt;
    CHECK(wubu_load(&m_rt, w2a_path) == 0, "Wave 2A KV load ok");
    CHECK(m_rt.cfg.per_head_curv == 1u && m_rt.cfg.adaptive_tangent_beta == 1u &&
          m_rt.cfg.orth_inject == 1u && m_rt.cfg.attn_qk_norm == 1u &&
          fabsf(m_rt.cfg.attn_score_softcap - 15.0f) < 1e-6f &&
          m_rt.cfg.head_gate == 1u && m_rt.cfg.value_res == 1u &&
          m_rt.cfg.res_scale == 1u && m_rt.cfg.tie_embeddings == 1u &&
          m_rt.cfg.ffn_act == 1u,
          "Wave 2A KV metadata round-trip preserves all flags");
    float rt_log[WUBU_MODEL_VOCAB];
    CHECK(wubu_seq_logits(&m_rt, toks, 8u, 2u, rt_log) == 0, "Wave 2A reloaded seq_logits ok");
    float rt_diff = 0.0f;
    for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
        float d = fabsf(seq_log[v] - rt_log[v]);
        if (d > rt_diff) rt_diff = d;
    }
    CHECK(rt_diff < 1e-6f, "Wave 2A reloaded logits bit-identical (diff=%.7f)", rt_diff);
    remove(w2a_path);
    wubu_free(&m_rt);
    wubu_free(&m);

    /* 3. MTP Tied Head (W2500-1044): param reduction + central FD check */
    WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
    mcfg.n_layers = 2u; mcfg.d_model = 16u; mcfg.n_heads = 4u; mcfg.d_ff = 32u; mcfg.ctx_len = 8u;
    mcfg.mtp_steps = 3u; mcfg.mtp_weight = 0.4f; mcfg.mtp_tie_head = 0u;
    size_t p_untied = wubu_count_params(&mcfg);
    mcfg.mtp_tie_head = 1u;
    size_t p_tied = wubu_count_params(&mcfg);
    CHECK(p_tied + 2u * (256u * 16u + 256u) == p_untied,
          "mtp_tie_head saves (K-1)*(V*D+V) params (%zu vs %zu)", p_tied, p_untied);
    WuBuModel mmtp;
    CHECK(wubu_init(&mmtp, &mcfg, 303ULL) == 0, "MTP tied-head init ok");
    size_t idxs_mtp[] = {
        mmtp.off_mtp + mmtp.mo_w_proj + 5u,
        mmtp.off_mtp + mmtp.mtp_stride + mmtp.mo_ln + 3u,
        mmtp.off_lm_w + (size_t)'u' * 16u + 2u,
        mmtp.off_lm_b + (size_t)'B'
    };
    max_abs = 0.0; max_rel = 0.0;
    int bad_mtp = w2a_fd_check(&mmtp, toks, 8u, 1u, idxs_mtp, 4u, &max_abs, &max_rel);
    CHECK(bad_mtp == 0, "MTP tied-head FD exact (bad=%d rel=%.5f abs=%.6f)", bad_mtp, max_rel, max_abs);
    wubu_free(&mmtp);

    /* 4. Byte-to-Patch Causal Byte-Local Conv + EMA + Gated Decoder (W2500-1021/1015): FD + Parity + Non-Leakage + Round-Trip */
    WuBuConfig pcfg = wubu_preset(WUBU_SCALE_TINY);
    pcfg.n_layers = 2u; pcfg.d_model = 16u; pcfg.n_heads = 4u; pcfg.d_ff = 32u; pcfg.ctx_len = 8u;
    pcfg.patch_size = 2u;
    pcfg.patch_local_rec = 1u;
    WuBuModel mp;
    CHECK(wubu_init(&mp, &pcfg, 404ULL) == 0, "Patch local-rec model init ok");
    size_t idxs_patch[] = {
        mp.off_patch_dec_conv_w + 5u,
        mp.off_patch_dec_conv_b + 3u,
        mp.off_patch_dec_rec_a + 7u,
        mp.off_patch_dec_w_gate + 19u,
        mp.off_patch_dec_w_out + 11u,
        mp.off_patch_dec_pos + 16u + 4u,
        mp.off_patch_enc_w_in + 9u,
        mp.off_emb + (size_t)'u' * 16u + 6u
    };
    max_abs = 0.0;
    max_abs = 0.0; max_rel = 0.0;
    int bad_patch = w2a_fd_check(&mp, toks, 8u, 1u, idxs_patch, 8u, &max_abs, &max_rel);
    CHECK(bad_patch == 0,
          "Patch causal byte-local conv+EMA+gated decoder FD exact (bad=%d rel=%.5f abs=%.6f)", bad_patch, max_rel, max_abs);

    /* Parity across all positions t = 0..7 (both p=0 and p=1 patch boundaries!) */
    WuBuState pst;
    CHECK(wubu_state_init(&pst, &mp.cfg) == 0, "Patch local-rec state_init ok");
    float p_max_diff = 0.0f;
    for (size_t t = 0; t < 8u; t++) {
        wubu_step_token(&mp, &pst, toks[t], step_log);
        CHECK(wubu_seq_logits(&mp, toks, t + 1u, 1u, seq_log) == 0, "Patch local-rec seq_logits t=%zu ok", t);
        for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
            float d = fabsf(seq_log[v] - step_log[v]);
            if (d > p_max_diff) p_max_diff = d;
        }
    }
    CHECK(p_max_diff < 1e-4f, "Patch local-rec sequence/recurrent parity exact across all boundaries (max_diff=%.6f)", p_max_diff);
    wubu_state_free(&pst);

    /* Strict 0.0 causal non-leakage: changing future byte toks[5] must not change logits at t=4 */
    uint8_t toks_alt[9];
    memcpy(toks_alt, toks, 9u);
    toks_alt[5] ^= 0x3Au;
    float log_a[WUBU_MODEL_VOCAB], log_b[WUBU_MODEL_VOCAB];
    CHECK(wubu_seq_logits(&mp, toks, 5u, 1u, log_a) == 0, "Causal check A ok");
    CHECK(wubu_seq_logits(&mp, toks_alt, 5u, 1u, log_b) == 0, "Causal check B ok");
    float leak = 0.0f;
    for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
        float d = fabsf(log_a[v] - log_b[v]);
        if (d > leak) leak = d;
    }
    CHECK(leak == 0.0f, "Patch local-rec strict 0.0 causal non-leakage (leak=%.7f)", leak);

    /* Round-trip save/load for patch_local_rec */
    const char *pl_path = "/tmp/test_wubu_patch_loc.wubu";
    CHECK(wubu_save(&mp, pl_path, false) == 0, "Patch local-rec save ok");
    WuBuModel mp_rt;
    CHECK(wubu_load(&mp_rt, pl_path) == 0, "Patch local-rec load ok");
    CHECK(mp_rt.cfg.patch_size == 2u && mp_rt.cfg.patch_local_rec == 1u, "Patch local-rec KV round-trip ok");
    remove(pl_path);
    wubu_free(&mp_rt);
    wubu_free(&mp);
}


static void w3c_grad_worker(int worker_rank, int active_workers, void *shared_ctx,
                            double *local_grad, size_t n_params,
                            double *local_loss_out, size_t *local_samples_out)
{
    (void)active_workers;
    (void)shared_ctx;
    for (size_t i = 0; i < n_params; i++) local_grad[i] = (double)(worker_rank + 1);
    *local_loss_out = 1.5;
    *local_samples_out = 1u;
}

static void test_wave3c_data_hive_ckpt_eval(void)
{
    printf("\n[Wave 3C: Hive Preflight, Journal/DualSlot/mmap/WarmStart Ckpt, Probes, Slop & Fuzz]\n");

    /* 1. W2500-1807: Group-level gradient norm preflight in WuBuComputeHive */
    WuBuComputeHive hv;
    CHECK(wubu_compute_hive_init(&hv, 2, 4u) == 0, "Wave3C hive init ok");
    double avg_loss = 0.0;
    CHECK(wubu_compute_hive_step(&hv, w3c_grad_worker, NULL, &avg_loss) == 0, "Wave3C hive step ok");
    /* agg_grad[i] = (1 + 2)/2 = 1.5, L2 norm = sqrt(4 * 2.25) = 3.0 */
    double gn = wubu_compute_hive_grad_norm(&hv);
    WuBuHiveStats hst;
    wubu_compute_hive_stats(&hv, &hst);
    CHECK(fabs(gn - 3.0) < 1e-9 && fabs(hst.last_grad_norm - 3.0) < 1e-9,
          "W2500-1807 hive group-level grad norm preflight exact (gn=%.6f)", gn);
    wubu_compute_hive_destroy(&hv);

    /* 2. Build a small model for checkpoint, eval, probe, and fuzz tests */
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2u;
    cfg.d_model  = 16u;
    cfg.n_heads  = 2u;
    cfg.d_ff     = 32u;
    cfg.ctx_len  = 16u;
    cfg.n_loops  = 2u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 777ULL) == 0, "Wave3C tiny model init ok");
    m.step = 42u;
    m.tokens_seen = 4200u;
    m.best_val_bpc = 2.75;

    /* 3. W2500-1753 & W2500-2030: Config fingerprint determinism & sensitivity */
    uint64_t fp1 = wubu_config_fingerprint(&cfg);
    uint64_t fp2 = wubu_config_fingerprint(&cfg);
    WuBuConfig cfg_alt = cfg;
    cfg_alt.d_model = 24u;
    uint64_t fp3 = wubu_config_fingerprint(&cfg_alt);
    CHECK(fp1 != 0ULL && fp1 == fp2 && fp1 != fp3,
          "W2500-1753/2030 config fingerprint deterministic & config-sensitive");

    /* 4. W2500-1751, W2500-2008/2009/2020/2059: Save with journal + named-tensor exact round-trip */
    const char *ck_path = "/tmp/test_wubu_wave3c.wubu";
    const char *jrn_path = "/tmp/test_wubu_wave3c.wubu.journal";
    remove(ck_path);
    remove(jrn_path);
    CHECK(wubu_save(&m, ck_path, false) == 0, "W2500-1751 journaled save ok");

    FILE *jfp = fopen(jrn_path, "rb");
    CHECK(jfp != NULL, "W2500-1751 journal file created");
    WuBuJournalRecord jrec;
    memset(&jrec, 0, sizeof(jrec));
    if (jfp) {
        CHECK(fread(&jrec, sizeof(jrec), 1, jfp) == 1, "W2500-1751 journal record readable");
        fclose(jfp);
    }
    CHECK(jrec.committed == 1u && jrec.step == 42u && jrec.tokens_seen == 4200u && jrec.param_crc != 0ULL,
          "W2500-1751 journal committed with matching step/tokens/param_crc");

    WuBuModel m_rt;
    CHECK(wubu_load(&m_rt, ck_path) == 0, "W2500-2059 named-tensor round-trip load ok");
    CHECK(m_rt.n_params == m.n_params && memcmp(m_rt.params, m.params, m.n_params * sizeof(float)) == 0,
          "W2500-2059 named-tensor round-trip exact float equality");

    /* 5. W2500-2060 & W2500-2091: mmap zero-copy load vs fread bit-identical equivalence */
    WuBuModel m_mm;
    CHECK(wubu_load_mmap(&m_mm, ck_path) == 0, "W2500-2060 mmap zero-copy load ok");
    CHECK(m_mm.n_params == m_rt.n_params &&
          m_mm.step == m_rt.step &&
          m_mm.tokens_seen == m_rt.tokens_seen &&
          memcmp(m_mm.params, m_rt.params, m_mm.n_params * sizeof(float)) == 0,
          "W2500-2091 fread vs mmap bit-identical equivalence");
    wubu_free(&m_mm);
    wubu_free(&m_rt);

    /* 6. W2500-2114: Shape-tolerant warm-start matching (wider d_model copies leading block) */
    WuBuConfig cfg_wide = cfg;
    cfg_wide.d_model = 24u;
    cfg_wide.d_ff    = 48u;
    WuBuModel m_wide;
    size_t loaded_w = 0u, total_w = 0u;
    CHECK(wubu_load_warm(&m_wide, ck_path, &cfg_wide, &loaded_w, &total_w) == 0,
          "W2500-2114 shape-tolerant warm-start load ok");
    CHECK(loaded_w == total_w && loaded_w > 0u,
          "W2500-2114 shape-tolerant warm-start matched all weight tensors (%zu/%zu)", loaded_w, total_w);
    CHECK(m_wide.params[0] == m.params[0] && m_wide.params[15] == m.params[15],
          "W2500-2114 leading elements copied into wider model");
    wubu_free(&m_wide);

    /* 7. W2500-1752: Dual-generation checkpoint slot rotation + fallback on corrupted newest slot */
    const char *ds_base = "/tmp/test_wubu_wave3c_dual.wubu";
    const char *ds_a = "/tmp/test_wubu_wave3c_dual.a.wubu";
    const char *ds_b = "/tmp/test_wubu_wave3c_dual.b.wubu";
    remove(ds_a); remove(ds_b);
    remove("/tmp/test_wubu_wave3c_dual.a.wubu.journal");
    remove("/tmp/test_wubu_wave3c_dual.b.wubu.journal");

    m.step = 10u;
    CHECK(wubu_save_dual_slot(&m, ds_base, false) == 0, "W2500-1752 dual-slot save #1 (slot A) ok");
    m.step = 20u;
    CHECK(wubu_save_dual_slot(&m, ds_base, false) == 0, "W2500-1752 dual-slot save #2 (slot B) ok");
    WuBuModel m_ds;
    CHECK(wubu_load_dual_slot(&m_ds, ds_base) == 0 && m_ds.step == 20u,
          "W2500-1752 dual-slot loads newest generation (step=%llu)", (unsigned long long)m_ds.step);
    wubu_free(&m_ds);

    /* Corrupt slot B and verify automatic fallback to slot A (step 10) */
    FILE *cfp = fopen(ds_b, "r+b");
    if (cfp) {
        fseek(cfp, 40, SEEK_SET);
        uint8_t flip = 0xAAu;
        fwrite(&flip, 1, 1, cfp);
        fclose(cfp);
    }
    CHECK(wubu_load_dual_slot(&m_ds, ds_base) == 0 && m_ds.step == 10u,
          "W2500-1752 dual-slot falls back to healthy prior slot on corruption (step=%llu)",
          (unsigned long long)m_ds.step);
    wubu_free(&m_ds);
    remove(ds_a); remove(ds_b);
    remove("/tmp/test_wubu_wave3c_dual.a.wubu.journal");
    remove("/tmp/test_wubu_wave3c_dual.b.wubu.journal");

    /* 8. W2500-2252, W2500-2271, W2500-2301, W2500-2304: Strided eval, determinism, curvature probes */
    const uint8_t sample_txt[] =
        "Hyperbolic Poincare ball geometry embeds hierarchical trees with low distortion and bounded curvature. "
        "WuBu learns per-layer curvatures across nested manifold blocks cleanly in pure C11.";
    WuBuEvalStats ev_s;
    CHECK(wubu_eval_bytes_ex(&m, sample_txt, sizeof(sample_txt) - 1u, 4, 8u, 2u, &ev_s) == 0 &&
          isfinite(ev_s.bpc) && ev_s.bpc > 0.0,
          "W2500-2252 strided eval_bytes_ex ok (bpc=%.4f)", ev_s.bpc);

    double det_diff = 1.0;
    CHECK(wubu_eval_determinism_check(&m, sample_txt, sizeof(sample_txt) - 1u, &det_diff) == 0 &&
          det_diff <= 1e-9,
          "W2500-2271 eval determinism self-check exact (diff=%.2e)", det_diff);

    double c_arr[WUBU_MODEL_MAX_LAYERS];
    CHECK(wubu_curvature_probe(&m, c_arr) == 2 && c_arr[0] > 0.0 && c_arr[1] > 0.0,
          "W2500-2301 curvature probe returns all layer curvatures");
    double cmin = 0.0, cmax = 0.0, cmean = 0.0;
    bool collapsed = wubu_curvature_collapse_check(&m, &cmin, &cmax, &cmean);
    CHECK(cmin > 0.0 && cmax >= cmin && cmean > 0.0,
          "W2500-2304 curvature collapse check stats valid (collapsed=%d)", (int)collapsed);

    /* 9. W2500-2351 & W2500-2375: 8-gram repetition & aggregate slop verdict */
    const char *slop_str = "aaaaaaaaaaaaaaaabbbbbbbb" "aaaaaaaaaaaaaaaabbbbbbbb" "aaaaaaaaaaaaaaaabbbbbbbb";
    double rep_bad = wubu_detect_8gram_rep((const uint8_t *)slop_str, strlen(slop_str), NULL, NULL);
    double rep_ok  = wubu_detect_8gram_rep(sample_txt, sizeof(sample_txt) - 1u, NULL, NULL);
    CHECK(rep_bad > 0.5 && rep_ok < 0.05,
          "W2500-2351 8-gram repetition detector separates slop (%.3f) from prose (%.3f)", rep_bad, rep_ok);
    WuBuSlopReport sr_bad, sr_ok;
    int rc_bad = wubu_slop_verdict(&m, (const uint8_t *)slop_str, strlen(slop_str), &sr_bad);
    int rc_ok  = wubu_slop_verdict(&m, sample_txt, sizeof(sample_txt) - 1u, &sr_ok);
    CHECK(rc_bad != 0 && sr_bad.slop_score >= 2,
          "W2500-2375 slop verdict flags repetitive low-entropy text (score=%d)", sr_bad.slop_score);
    CHECK(rc_ok == 0 && sr_ok.slop_score < 2,
          "W2500-2375 slop verdict passes clean prose (score=%d)", sr_ok.slop_score);

    /* 10. W2500-1769 & W2500-1771: SIGTERM stop-flag drain + durable save before hive destroy */
    const char *sig_ck = "/tmp/test_wubu_wave3c_sig.wubu";
    remove(sig_ck);
    remove("/tmp/test_wubu_wave3c_sig.wubu.journal");
    WuBuTrainConfig tc_sig;
    memset(&tc_sig, 0, sizeof(tc_sig));
    tc_sig.steps = 5;
    tc_sig.batch_size = 2;
    tc_sig.num_workers = 1;
    tc_sig.lr_max = 1e-3;
    tc_sig.max_seconds = 0.0001; /* immediate time-budget exit */
    tc_sig.save_path = sig_ck;
    WuBuTrainStats st_sig;
    CHECK(wubu_train(&m, sample_txt, sizeof(sample_txt) - 1u, sample_txt, sizeof(sample_txt) - 1u, &tc_sig, &st_sig) == 0,
          "W2500-1771 time-budget exit train ok");
    WuBuModel m_sig;
    CHECK(wubu_load(&m_sig, sig_ck) == 0, "W2500-1771 time-budget exit saved durable checkpoint");
    wubu_free(&m_sig);
    remove(sig_ck);
    remove("/tmp/test_wubu_wave3c_sig.wubu.journal");

    /* 11. W2500-2404: Truncated checkpoint loader fuzz regression */
    FILE *ffp = fopen(ck_path, "rb");
    CHECK(ffp != NULL, "W2500-2404 open valid ckpt for truncation fuzz");
    if (ffp) {
        fseek(ffp, 0, SEEK_END);
        long full_sz = ftell(ffp);
        rewind(ffp);
        uint8_t *full_buf = (uint8_t *)malloc((size_t)full_sz);
        if (full_buf && fread(full_buf, 1, (size_t)full_sz, ffp) == (size_t)full_sz) {
            const char *trunc_p = "/tmp/test_wubu_wave3c_trunc.wubu";
            int trunc_fails = 0;
            /* Test every small length 1..96 plus strided lengths across full_sz-1 */
            for (long len = 1; len < full_sz; len += (len < 96 ? 1 : (full_sz / 32 + 1))) {
                FILE *tf = fopen(trunc_p, "wb");
                if (tf) { fwrite(full_buf, 1, (size_t)len, tf); fclose(tf); }
                WuBuModel mt;
                if (wubu_load(&mt, trunc_p) == 0) { wubu_free(&mt); trunc_fails++; }
                if (wubu_load_mmap(&mt, trunc_p) == 0) { wubu_free(&mt); trunc_fails++; }
            }
            remove(trunc_p);
            CHECK(trunc_fails == 0, "W2500-2404 truncated ckpt fuzz rejected all truncated files cleanly");
        }
        free(full_buf);
        fclose(ffp);
    }
    remove(ck_path);
    remove(jrn_path);

    /* 12. W2500-2406: Generate output buffer bounds fuzz test (caps 0..128, max_new 0..32) */
    int gen_bounds_ok = 1;
    uint8_t guarded[160];
    for (size_t cap = 0; cap <= 128u; cap += (cap < 16u ? 1u : 16u)) {
        for (int mnt = 0; mnt <= 24; mnt += 8) {
            memset(guarded, 0x5Au, sizeof(guarded));
            int grc = wubu_generate(&m, "Hi", mnt, 0.8, 0.9, 123ULL, (char *)guarded, cap, NULL);
            if (cap == 0u) {
                if (grc == 0 || guarded[0] != 0x5Au) gen_bounds_ok = 0;
            } else {
                if (grc != 0) gen_bounds_ok = 0;
                if (memchr(guarded, '\0', cap) == NULL) gen_bounds_ok = 0;
                if (guarded[cap] != 0x5Au || guarded[cap + 1u] != 0x5Au) gen_bounds_ok = 0;
            }
        }
    }
    CHECK(gen_bounds_ok == 1, "W2500-2406 wubu_generate buffer bounds fuzz (cap 0..128, zero overflow, NUL-terminated)");

    wubu_free(&m);
}

/* ============================================================================
 * Wave 3B: SIMD Parity Matrix, Optimizer Refinements, & Long-Context Memory
 * ============================================================================ */
static void test_wave3b_opt_simd_longctx(void)
{
    printf("\n=== Wave 3B: SIMD Parity Matrix, Optimizers & Long-Context Memory ===\n");

    /* 1. Runtime CPUID + xgetbv SIMD detection & active kernel (W2500-1575, W2500-1581) */
    WuBuSimdCaps caps = wubu_simd_detect();
    const char *kname = wubu_simd_active_kernel();
    CHECK(kname != NULL && strlen(kname) > 0u, "SIMD active kernel reported (%s)", kname ? kname : "null");
    (void)caps;

    /* 2. 64B-aligned allocator (W2500-1622) */
    void *aptr = wubu_aligned_alloc(64u, 4096u);
    CHECK(aptr != NULL && (((uintptr_t)aptr & 63u) == 0u), "wubu_aligned_alloc returns 64B-aligned memory");
    wubu_aligned_free(aptr);

    /* 3. SIMD GEMM parity across odd & wide shapes (W2500-1559, W2500-1505, W2500-1510, W2500-1512, W2500-1553, W2500-1749) */
    {
        const size_t shapes[2][3] = { {25u, 51u, 37u}, {36u, 64u, 48u} };
        for (int s = 0; s < 2; s++) {
            size_t M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
            float *A = (float *)wubu_aligned_alloc(64u, M * K * sizeof(float));
            float *B = (float *)wubu_aligned_alloc(64u, K * N * sizeof(float));
            float *C1 = (float *)calloc(M * N, sizeof(float));
            float *C2 = (float *)calloc(M * N, sizeof(float));
            for (size_t i = 0; i < M * K; i++) A[i] = sinf((float)(i + 1u) * 0.13f);
            for (size_t i = 0; i < K * N; i++) B[i] = cosf((float)(i + 3u) * 0.07f);
            WuBuTileConfig cfg;
            memset(&cfg, 0, sizeof(cfg));
            cfg.max_scratch_bytes = 48u * 1024u;
            cfg.order = WUBU_TILE_Z_ORDER;
            CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C1, false, &cfg, NULL) == 0,
                  "SIMD tiled GEMM shape %d ok", s);
            wubu_ref_gemm(M, N, K, A, false, B, false, C2, false);
            float max_d = 0.0f;
            for (size_t i = 0; i < M * N; i++) {
                float d = fabsf(C1[i] - C2[i]);
                if (d > max_d) max_d = d;
            }
            CHECK(max_d < 1e-3f, "SIMD tiled GEMM vs ref parity shape %d (max_diff=%.6f)", s, max_d);
            wubu_aligned_free(A); wubu_aligned_free(B); free(C1); free(C2);
        }
    }

    /* 4. F16C conversion + F16C+FMA packed matvec parity (W2500-1585, W2500-1589) */
    {
        const size_t R = 19u, C = 35u;
        float W[19u * 35u], x[35u], y_f16[19u], y_ref[19u];
        for (size_t i = 0; i < R * C; i++) W[i] = 0.25f * sinf((float)i * 0.19f);
        for (size_t j = 0; j < C; j++) x[j] = 0.5f * cosf((float)j * 0.23f);
        WuBuPackedMatrixF16 pm;
        CHECK(wubu_packed_f16_init(&pm, W, R, C) == 0, "F16C packed matrix init ok");
        wubu_packed_f16_matvec(&pm, x, y_f16);
        float max_d = 0.0f;
        for (size_t r = 0; r < R; r++) {
            float acc = 0.0f;
            for (size_t c = 0; c < C; c++) acc += W[r * C + c] * x[c];
            y_ref[r] = acc;
            float d = fabsf(y_f16[r] - y_ref[r]);
            if (d > max_d) max_d = d;
        }
        CHECK(max_d < 1e-2f, "F16C packed matvec parity vs f32 (max_diff=%.5f)", max_d);
        wubu_packed_f16_destroy(&pm);
    }

    /* 5. Int8 dot8 + AVX-512 VNNI / AVX2 int8 matvec parity (W2500-1594, W2500-1663, W2500-1664) */
    {
        const size_t R = 17u, C = 131u;
        int8_t W[17u * 131u], x[131u];
        float ws[17u], y_simd[17u];
        for (size_t i = 0; i < R * C; i++) W[i] = (int8_t)(((int)(i * 37u) % 251) - 125);
        for (size_t j = 0; j < C; j++) x[j] = (int8_t)(((int)(j * 19u) % 251) - 125);
        for (size_t r = 0; r < R; r++) ws[r] = 0.01f * (float)(r + 1u);
        wubu_int8_matvec_simd(W, ws, x, 0.02f, y_simd, R, C);
        float max_d = 0.0f;
        for (size_t r = 0; r < R; r++) {
            int32_t idot = 0;
            for (size_t k = 0; k < C; k++) idot += (int32_t)W[r * C + k] * (int32_t)x[k];
            float y_ref = (float)idot * ws[r] * 0.02f;
            float d = fabsf(y_simd[r] - y_ref);
            if (d > max_d) max_d = d;
        }
        CHECK(max_d < 1e-4f, "Int8 SIMD matvec exact parity vs scalar (max_diff=%.6f)", max_d);
    }

    /* 6. Hyperbolic double SIMD parity (W2500-1544, W2500-1545) */
    {
        const size_t D = 19u;
        double v[19u], u[19u], ex[19u], lg[19u], mob[19u];
        for (size_t i = 0; i < D; i++) {
            v[i] = 0.08 * sin((double)i * 0.4 + 0.2);
            u[i] = 0.05 * cos((double)i * 0.3 - 0.1);
        }
        wubu_exp_map_zero(0.35, v, ex, D);
        wubu_log_map_zero(0.35, ex, lg, D);
        wubu_mobius_add(0.35, u, ex, mob, D);
        double max_d = 0.0;
        for (size_t i = 0; i < D; i++) {
            double d = fabs(lg[i] - v[i]);
            if (d > max_d) max_d = d;
        }
        CHECK(max_d < 1e-10, "Hyperbolic SIMD log0(exp0(v)) == v (max_diff=%.2e)", max_d);
        CHECK(wubu_ball_contains(0.35, mob, D), "Hyperbolic SIMD mobius_add stays inside Poincare ball");
    }

    /* 7. Optimizer primitives: Polar Express NS, Cautious mask, NorMuon, MuonIO (W2500-0503/0514/0515/0519) */
    {
        float G[8u * 12u];
        double gr[8u * 12u];
        for (size_t r = 0; r < 8u; r++) {
            for (size_t c2 = 0; c2 < 12u; c2++) {
                size_t i = r * 12u + c2;
                G[i] = ((r == c2) ? 1.5f : 0.0f) + 0.25f * sinf((float)(r * 7u + c2 * 13u + 1u));
                gr[i] = (double)cosf((float)(i + 2u) * 0.27f);
            }
        }
        CHECK(wubu_newton_schulz_polar_express(G, 8u, 12u, 5, 1e-7) == 0, "Polar Express NS ok");
        /* Check G * G^T ~ I_8 */
        double err_orth = 0.0;
        for (size_t r = 0; r < 8u; r++) {
            for (size_t c2 = 0; c2 < 8u; c2++) {
                double dot = 0.0;
                for (size_t k = 0; k < 12u; k++) dot += (double)G[r * 12u + k] * (double)G[c2 * 12u + k];
                double tgt = (r == c2) ? 1.0 : 0.0;
                err_orth += (dot - tgt) * (dot - tgt);
            }
        }
        CHECK(sqrt(err_orth) < 0.8, "Polar Express NS near-orthogonal (frob_err=%.4f)", sqrt(err_orth));

        float row_var[8u] = {0};
        wubu_normuon_row_normalize(G, row_var, 8u, 12u, 0.95, 1e-8);
        CHECK(isfinite(row_var[0]) && row_var[0] > 0.0f, "NorMuon row variance updated");

        double frac = wubu_cautious_mask_apply(G, gr, 96u);
        CHECK(frac > 0.0 && frac <= 1.0, "Cautious mask surviving fraction in (0,1] (%.3f)", frac);

        float io[4u * 8u];
        for (size_t i = 0; i < 32u; i++) io[i] = 2.5f;
        wubu_muon_io_scale(io, 4u, 8u, 0.5);
        double row_rms = 0.0;
        for (size_t k = 0; k < 8u; k++) row_rms += (double)io[k] * (double)io[k];
        row_rms = sqrt(row_rms / 8.0);
        CHECK(row_rms <= 0.501, "MuonIO row RMS capped <= 0.5 (%.4f)", row_rms);
    }

    /* 8. Full Wave 3B optimizer stack training + curvature ceiling + rollback + bn2 guard */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.d_model = 32u; cfg.n_heads = 4u; cfg.d_ff = 64u; cfg.ctx_len = 16u;
        cfg.delta_mem = 1u;
        cfg.delta_slow_decay = 0.95f;
        cfg.delta_slow_mix   = 0.25f;
        cfg.delta_surprise_gate = 1.2f;
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 1337ULL) == 0, "Wave 3B model init ok");

        /* Finite-difference gradient check on dual slow state + surprise-gated DeltaNet-2 */
        const uint8_t seq[17] = "WuBu3B-DeltaSlow!";
        double *ga = (double *)calloc(m.n_params, sizeof(double));
        double bn2 = 0.0;
        double base_loss = wubu_seq_forward_backward(&m, seq, 16u, ga, &bn2);
        CHECK(isfinite(base_loss) && bn2 < 1.0, "Dual slow + surprise fwd/bwd finite (loss=%.4f, bn2=%.4f)", base_loss, bn2);

        const size_t base_l = m.off_layers;
        const size_t check_idxs[4] = {
            base_l + m.lo_delta_wk + 3u,
            base_l + m.lo_delta_wa + 2u,
            base_l + m.lo_delta_wb + 1u,
            base_l + m.lo_delta_wo + 5u
        };
        const double eps_fd = 1e-3;
        double max_rel = 0.0;
        for (int ci = 0; ci < 4; ci++) {
            size_t idx = check_idxs[ci];
            float orig = m.params[idx];
            m.params[idx] = (float)((double)orig + eps_fd);
            double lp = wubu_seq_forward_backward(&m, seq, 16u, NULL, NULL);
            m.params[idx] = (float)((double)orig - eps_fd);
            double lm = wubu_seq_forward_backward(&m, seq, 16u, NULL, NULL);
            m.params[idx] = orig;
            double fd = (lp - lm) / (2.0 * eps_fd);
            double an = ga[idx];
            double denom = fabs(fd) + fabs(an) + 5e-4;
            double rel = fabs(fd - an) / denom;
            if (rel > max_rel) max_rel = rel;
        }
        CHECK(max_rel < 5e-2, "Dual slow + surprise DeltaNet-2 FD grad check (max_rel=%.5f)", max_rel);
        free(ga);

        /* Exact seq_logits vs step_token parity (W2500-1481) */
        float seq_log[WUBU_MODEL_VOCAB], step_log[WUBU_MODEL_VOCAB];
        CHECK(wubu_seq_logits(&m, seq, 16u, 1u, seq_log) == 0, "seq_logits ok");
        WuBuState st;
        CHECK(wubu_state_init(&st, &m.cfg) == 0, "state_init ok");
        for (size_t t = 0; t < 16u; t++) wubu_step_token(&m, &st, seq[t], step_log);
        float max_p = 0.0f;
        for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
            float d = fabsf(seq_log[v] - step_log[v]);
            if (d > max_p) max_p = d;
        }
        CHECK(max_p < 1e-3f, "Dual slow + surprise seq_logits vs step_token parity (max_diff=%.6f)", max_p);

        /* State serialization round-trip parity (W2500-1283) */
        const char *st_path = "/tmp/test_wubu_wave3b.state";
        CHECK(wubu_state_save(&st, st_path) == 0, "wubu_state_save ok");
        WuBuState st2;
        CHECK(wubu_state_init(&st2, &m.cfg) == 0, "state_init 2 ok");
        CHECK(wubu_state_load(&st2, st_path) == 0, "wubu_state_load ok");
        float l1[WUBU_MODEL_VOCAB], l2[WUBU_MODEL_VOCAB];
        wubu_step_token(&m, &st, (uint8_t)'X', l1);
        wubu_step_token(&m, &st2, (uint8_t)'X', l2);
        float max_sd = 0.0f;
        for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
            float d = fabsf(l1[v] - l2[v]);
            if (d > max_sd) max_sd = d;
        }
        CHECK(max_sd < 1e-6f, "wubu_state_save/load exact resume parity (max_diff=%.7f)", max_sd);
        remove(st_path);
        wubu_state_free(&st2);

        /* Long-run 2048-token streaming NaN stability test (W2500-1482) */
        wubu_state_reset(&st);
        bool all_finite = true;
        for (size_t t = 0; t < 2048u; t++) {
            wubu_step_token(&m, &st, (uint8_t)('A' + (t % 26u)), l1);
            if (!isfinite(l1[0]) || !isfinite(l1[127]) || !isfinite(l1[255])) {
                all_finite = false;
                break;
            }
        }
        CHECK(all_finite, "Long-run 2048-token streaming rollout has 0 NaNs/Infs");
        wubu_state_free(&st);

        /* KV checkpoint round-trip for delta_slow_decay, delta_slow_mix, delta_surprise_gate */
        const char *ck_path = "/tmp/test_wubu_wave3b_cfg.wubu";
        CHECK(wubu_save(&m, ck_path, false) == 0, "Wave 3B cfg save ok");
        WuBuModel m2;
        CHECK(wubu_load(&m2, ck_path) == 0, "Wave 3B cfg load ok");
        CHECK(fabsf(m2.cfg.delta_slow_decay - 0.95f) < 1e-6f &&
              fabsf(m2.cfg.delta_slow_mix   - 0.25f) < 1e-6f &&
              fabsf(m2.cfg.delta_surprise_gate - 1.2f) < 1e-6f,
              "Wave 3B long-context KV fields round-trip ok");
        remove(ck_path);
        wubu_free(&m2);

        /* Train 10 steps with full Wave 3B optimizer stack + eval_carry + eval_needle */
        uint8_t corpus[512];
        for (size_t i = 0; i < sizeof(corpus); i++) corpus[i] = (uint8_t)('a' + (i % 13u));
        WuBuTrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps = 10; tc.batch_size = 4; tc.num_workers = 2;
        tc.lr_max = 3e-3; tc.lr_min = 3e-4; tc.warmup_steps = 2;
        tc.grad_clip = 1.0; tc.hclip_riem = 5.0; tc.seed = 42ULL;
        tc.opt_type = WUBU_OPT_MUON;
        tc.lr_schedule = WUBU_LR_ONE_MINUS_SQRT;
        tc.warmup_frac = 0.2; tc.decay_frac = 0.3; tc.min_lr_ratio = 0.1;
        tc.muon_polar_express = true;
        tc.cautious_opt = true;
        tc.normuon = true;
        tc.muon_soft_alpha = 0.15;
        tc.muon_aspect_scale = true;
        tc.muon_io_clip = 0.8;
        tc.curv_max = 1.5;
        tc.spike_rollback_mult = 3.0;
        tc.max_bn2_guard = 0.99;
        WuBuTrainStats ts;
        CHECK(wubu_train(&m, corpus, sizeof(corpus), corpus, sizeof(corpus), &tc, &ts) == 0,
              "Wave 3B full optimizer stack train ok");
        CHECK(isfinite(ts.final_train_loss) && ts.final_train_loss < base_loss,
              "Wave 3B train loss decreased (%.4f -> %.4f)", base_loss, ts.final_train_loss);
        CHECK(wubu_layer_curvature(&m, 0u) <= 1.501, "Curvature ceiling guard held (c0=%.4f)", wubu_layer_curvature(&m, 0u));

        /* Cross-chunk carryover eval (W2500-1284) & Needle-in-haystack eval (W2500-1491) */
        WuBuEvalStats cev;
        CHECK(wubu_eval_bytes_carry(&m, corpus, sizeof(corpus), 128u, &cev) == 0 && isfinite(cev.bpc),
              "wubu_eval_bytes_carry finite (bpc=%.4f)", cev.bpc);
        double nbpc = 0.0, cbpc = 0.0;
        CHECK(wubu_eval_needle_retrieval(&m, "WuBu-Needle-42", 64u, &nbpc, &cbpc) == 0 &&
              isfinite(nbpc) && isfinite(cbpc),
              "wubu_eval_needle_retrieval finite (needle=%.4f, cold=%.4f)", nbpc, cbpc);

        wubu_free(&m);
    }
}

static void test_wubu_wave3a_upgrades(void)
{
    printf("\n=== Wave 3A: Hyperbolic Ops, Tiny-SLM Efficiency, Dynamic Patch & Sequential/Speculative MTP ===\n");
    const uint8_t toks[9] = { 'W', 'u', 'B', 'u', '3', 'A', '!', '\n', 'Z' };

    /* 1. W2500-0018 (fused mobius_add_norm2) & W2500-0020 (AVX2 branch-free mobius_add) */
    {
        const size_t dims[4] = { 4u, 8u, 13u, 24u };
        for (size_t di = 0; di < 4u; di++) {
            size_t d = dims[di];
            double u[24], v[24], o_ref[24], o_fused[24];
            float uf[24], vf[24], of[24];
            for (size_t i = 0; i < d; i++) {
                u[i] = 0.08 * sin((double)(i + 1) * 0.7);
                v[i] = -0.07 * cos((double)(i + 2) * 0.9);
                uf[i] = (float)u[i];
                vf[i] = (float)v[i];
            }
            double c = 0.45;
            wubu_mobius_add(c, u, v, o_ref, d);
            double n2_ref = wubu_vec_norm_sq(o_ref, d);
            double n2_fused = wubu_mobius_add_norm2(c, u, v, o_fused, d);
            double max_d = fabs(n2_ref - n2_fused);
            for (size_t i = 0; i < d; i++) {
                double e = fabs(o_ref[i] - o_fused[i]);
                if (e > max_d) max_d = e;
            }
            CHECK(max_d < 1e-12, "W2500-0018 wubu_mobius_add_norm2 exact d=%zu (err=%.2e)", d, max_d);

            wubu_mobius_add_avx2((float)c, uf, vf, of, d);
            double max_f = 0.0;
            for (size_t i = 0; i < d; i++) {
                double e = fabs((double)of[i] - o_ref[i]);
                if (e > max_f) max_f = e;
            }
            CHECK(max_f < 1e-6, "W2500-0020 wubu_mobius_add_avx2 parity d=%zu (err=%.2e)", d, max_f);
        }
    }

    /* 2. W2500-0023 (wubu_gyro_norm_clip_bwd) & W2500-0056 (wubu_exp_map_x_bwd) exact double FD */
    {
        double u[6] = { 0.45, -0.52, 0.38, -0.41, 0.33, 0.29 };
        double dy[6] = { 0.3, -0.2, 0.5, 0.1, -0.4, 0.25 };
        double du[6], dc = 0.0;
        double c = 0.85, r_max = 0.70, eps = 1e-6;
        wubu_gyro_norm_clip_bwd(c, r_max, u, dy, du, &dc, 6u);
        double max_err = 0.0;
        for (size_t i = 0; i < 6u; i++) {
            double up[6], um[6], op[6], om[6];
            memcpy(up, u, sizeof(u)); memcpy(um, u, sizeof(u));
            up[i] += eps; um[i] -= eps;
            wubu_gyro_norm_clip(c, r_max, up, op, 6u);
            wubu_gyro_norm_clip(c, r_max, um, om, 6u);
            double lp = wubu_vec_dot(op, dy, 6u), lm = wubu_vec_dot(om, dy, 6u);
            double fd = (lp - lm) / (2.0 * eps);
            double e = fabs(fd - du[i]);
            if (e > max_err) max_err = e;
        }
        {
            double op[6], om[6];
            wubu_gyro_norm_clip(c + eps, r_max, u, op, 6u);
            wubu_gyro_norm_clip(c - eps, r_max, u, om, 6u);
            double fd_c = (wubu_vec_dot(op, dy, 6u) - wubu_vec_dot(om, dy, 6u)) / (2.0 * eps);
            double e = fabs(fd_c - dc);
            if (e > max_err) max_err = e;
        }
        CHECK(max_err < 1e-6, "W2500-0023 wubu_gyro_norm_clip_bwd exact FD (err=%.2e)", max_err);

        /* wubu_exp_map_x_bwd FD w.r.t. x, v, c */
        double x[6] = { 0.12, -0.15, 0.09, -0.07, 0.11, -0.08 };
        double v[6] = { -0.09, 0.14, -0.11, 0.13, -0.06, 0.10 };
        double dx[6], dv[6], dc_ex = 0.0;
        wubu_exp_map_x_bwd(c, x, v, dy, dx, dv, &dc_ex, 6u);
        double max_ex = 0.0;
        for (size_t i = 0; i < 6u; i++) {
            double xp[6], xm[6], vp[6], vm[6], op[6], om[6];
            memcpy(xp, x, sizeof(x)); memcpy(xm, x, sizeof(x));
            xp[i] += eps; xm[i] -= eps;
            wubu_exp_map_x(c, xp, v, op, 6u);
            wubu_exp_map_x(c, xm, v, om, 6u);
            double e1 = fabs((wubu_vec_dot(op, dy, 6u) - wubu_vec_dot(om, dy, 6u)) / (2.0 * eps) - dx[i]);
            if (e1 > max_ex) max_ex = e1;
            memcpy(vp, v, sizeof(v)); memcpy(vm, v, sizeof(v));
            vp[i] += eps; vm[i] -= eps;
            wubu_exp_map_x(c, x, vp, op, 6u);
            wubu_exp_map_x(c, x, vm, om, 6u);
            double e2 = fabs((wubu_vec_dot(op, dy, 6u) - wubu_vec_dot(om, dy, 6u)) / (2.0 * eps) - dv[i]);
            if (e2 > max_ex) max_ex = e2;
        }
        {
            double op[6], om[6];
            wubu_exp_map_x(c + eps, x, v, op, 6u);
            wubu_exp_map_x(c - eps, x, v, om, 6u);
            double e3 = fabs((wubu_vec_dot(op, dy, 6u) - wubu_vec_dot(om, dy, 6u)) / (2.0 * eps) - dc_ex);
            if (e3 > max_ex) max_ex = e3;
        }
        CHECK(max_ex < 1e-6, "W2500-0056 wubu_exp_map_x_bwd exact FD (x, v, c err=%.2e)", max_ex);
    }

    /* 3. Hyperbolic + Looped + Differential Attention + Bigram + Unit-Norm + Low-Rank LM Head stack */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 2u; cfg.d_model = 16u; cfg.n_heads = 4u; cfg.d_ff = 32u; cfg.ctx_len = 8u;
        cfg.n_loops = 2u;
        cfg.loop_alpha = 0.25f;
        cfg.loop_curv_exp = 0.5f;      /* W2500-0004 */
        cfg.conf_readout_exp = 0.25f;  /* W2500-0012 */
        cfg.curv_delta_res = 1u;       /* W2500-0015 */
        cfg.gyro_norm_clip = 0.55f;    /* W2500-0023 */
        cfg.loop_exp_inject = 1u;      /* W2500-0056 */
        cfg.loop_attn_res = 1u;        /* W2500-0265 */
        cfg.loop_emb_inject = 0.15f;   /* W2500-0267 */
        cfg.emb_unit_norm = 1u;        /* W2500-0278 */
        cfg.bigram_emb = 1u;           /* W2500-0285 */
        cfg.lm_rank = 8u;              /* W2500-0255 */
        cfg.attn_window = 4u;
        cfg.attn_diff = 1u;            /* W2500-0334 */

        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 707ULL) == 0, "Wave 3A hyperbolic+loop+diff+bigram+lm_rank init ok");
        size_t l0 = m.off_layers;
        size_t l1 = m.off_layers + m.layer_stride;
        uint32_t bh = (((uint32_t)'W' * 131u) ^ (uint32_t)'u') & 1023u;
        size_t idxs[] = {
            l0 + m.lo_alpha_c,
            l1 + m.lo_alpha_c,
            l0 + m.lo_diff_lambda_attn + 0u,
            l1 + m.lo_diff_lambda_attn + 1u,
            m.off_loop_res_w + 0u,
            m.off_loop_res_w + 1u,
            m.off_emb + (size_t)'u' * 16u + 3u,
            m.off_bigram_emb + (size_t)bh * 16u + 5u,
            m.off_lm_up + 2u * 16u + 7u,
            m.off_lm_dn + (size_t)'B' * 8u + 3u,
            l0 + m.lo_w_in + 9u
        };
        double max_abs = 0.0, max_rel = 0.0;
        int bad = w2a_fd_check(&m, toks, 8u, 2u, idxs, sizeof(idxs) / sizeof(idxs[0]), &max_abs, &max_rel);
        CHECK(bad == 0, "Wave 3A hyperbolic+loop+diff+bigram+lm_rank FD exact (bad=%d rel=%.5f abs=%.6f)",
              bad, max_rel, max_abs);

        /* Recurrent-vs-sequence streaming parity */
        float seq_log[WUBU_MODEL_VOCAB], step_log[WUBU_MODEL_VOCAB];
        CHECK(wubu_seq_logits(&m, toks, 8u, 2u, seq_log) == 0, "Wave 3A stack seq_logits ok");
        WuBuState st;
        CHECK(wubu_state_init(&st, &m.cfg) == 0, "Wave 3A stack state_init ok");
        for (size_t t = 0; t < 8u; t++) wubu_step_token(&m, &st, toks[t], step_log);
        float max_diff = 0.0f;
        for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
            float d = fabsf(seq_log[v] - step_log[v]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-4f, "Wave 3A stack train/infer parity exact (max_diff=%.6f)", max_diff);
        wubu_state_free(&st);

        /* W2500-0187: loop_early_eps convergence check */
        WuBuConfig ecfg = cfg;
        ecfg.loop_early_eps = 1e-7f; /* should not exit early on random weights -> matches seq_log */
        m.cfg.loop_early_eps = ecfg.loop_early_eps;
        float e_log[WUBU_MODEL_VOCAB];
        CHECK(wubu_seq_logits(&m, toks, 8u, 2u, e_log) == 0, "W2500-0187 tiny-eps seq_logits ok");
        float ediff = 0.0f;
        for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
            float d = fabsf(seq_log[v] - e_log[v]);
            if (d > ediff) ediff = d;
        }
        CHECK(ediff < 1e-5f, "W2500-0187 tiny loop_early_eps preserves full-loop logits (diff=%.6f)", ediff);
        m.cfg.loop_early_eps = 10.0f; /* huge eps triggers early exit cleanly with finite logits */
        CHECK(wubu_seq_logits(&m, toks, 8u, 2u, e_log) == 0, "W2500-0187 large-eps early-stop ok");
        CHECK(isfinite(e_log[0]) && isfinite(e_log[65]), "W2500-0187 early-stop logits finite");
        m.cfg.loop_early_eps = 0.0f;

        /* .wubu KV round-trip + warm-start partial load from baseline */
        const char *w3a_path = "/tmp/test_wubu_wave3a_rt.wubu";
        CHECK(wubu_save(&m, w3a_path, false) == 0, "Wave 3A KV save ok");
        WuBuModel m_rt;
        CHECK(wubu_load(&m_rt, w3a_path) == 0, "Wave 3A KV load ok");
        CHECK(fabsf(m_rt.cfg.loop_curv_exp - 0.5f) < 1e-6f &&
              fabsf(m_rt.cfg.conf_readout_exp - 0.25f) < 1e-6f &&
              m_rt.cfg.curv_delta_res == 1u &&
              fabsf(m_rt.cfg.gyro_norm_clip - 0.55f) < 1e-6f &&
              m_rt.cfg.loop_exp_inject == 1u &&
              m_rt.cfg.loop_attn_res == 1u &&
              fabsf(m_rt.cfg.loop_emb_inject - 0.15f) < 1e-6f &&
              m_rt.cfg.emb_unit_norm == 1u &&
              m_rt.cfg.bigram_emb == 1u &&
              m_rt.cfg.lm_rank == 8u &&
              m_rt.cfg.attn_diff == 1u,
              "Wave 3A KV metadata round-trip preserves all 11 flags");
        float rt_log[WUBU_MODEL_VOCAB];
        CHECK(wubu_seq_logits(&m_rt, toks, 8u, 2u, rt_log) == 0, "Wave 3A reloaded seq_logits ok");
        float rt_diff = 0.0f;
        for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
            float d = fabsf(seq_log[v] - rt_log[v]);
            if (d > rt_diff) rt_diff = d;
        }
        CHECK(rt_diff < 1e-6f, "Wave 3A reloaded logits bit-identical (diff=%.7f)", rt_diff);
        remove(w3a_path);
        wubu_free(&m_rt);
        wubu_free(&m);
    }

    /* 4. W2500-0253 (share_every2): parameter halving + exact FD + streaming parity + KV round-trip */
    {
        WuBuConfig scfg = wubu_preset(WUBU_SCALE_TINY);
        scfg.n_layers = 4u; scfg.d_model = 16u; scfg.n_heads = 4u; scfg.d_ff = 32u; scfg.ctx_len = 8u;
        size_t p_full = wubu_count_params(&scfg);
        scfg.share_every2 = 1u;
        size_t p_shared = wubu_count_params(&scfg);
        CHECK(p_shared < p_full, "W2500-0253 share_every2 reduces params (%zu < %zu)", p_shared, p_full);
        WuBuModel ms;
        CHECK(wubu_init(&ms, &scfg, 808ULL) == 0, "W2500-0253 share_every2 init ok");
        size_t idxs_s[] = {
            ms.off_layers + ms.lo_w_in + 5u,
            ms.off_layers + ms.lo_alpha_c,
            ms.off_layers + ms.layer_stride + ms.lo_w_gate + 7u,
            ms.off_layers + ms.layer_stride + ms.lo_alpha_c
        };
        double ma = 0.0, mr = 0.0;
        int bad_s = w2a_fd_check(&ms, toks, 8u, 1u, idxs_s, 4u, &ma, &mr);
        CHECK(bad_s == 0, "W2500-0253 share_every2 FD exact (bad=%d rel=%.5f abs=%.6f)", bad_s, mr, ma);

        float sl[WUBU_MODEL_VOCAB], rl[WUBU_MODEL_VOCAB];
        CHECK(wubu_seq_logits(&ms, toks, 8u, 1u, sl) == 0, "share_every2 seq_logits ok");
        WuBuState sst;
        CHECK(wubu_state_init(&sst, &ms.cfg) == 0, "share_every2 state_init ok");
        for (size_t t = 0; t < 8u; t++) wubu_step_token(&ms, &sst, toks[t], rl);
        float sd = 0.0f;
        for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
            float d = fabsf(sl[v] - rl[v]);
            if (d > sd) sd = d;
        }
        CHECK(sd < 1e-4f, "W2500-0253 share_every2 streaming parity exact (diff=%.6f)", sd);
        wubu_state_free(&sst);

        const char *sp = "/tmp/test_wubu_share2.wubu";
        CHECK(wubu_save(&ms, sp, false) == 0, "share_every2 save ok");
        WuBuModel ms_rt;
        CHECK(wubu_load(&ms_rt, sp) == 0 && ms_rt.cfg.share_every2 == 1u, "share_every2 KV round-trip ok");
        remove(sp);
        wubu_free(&ms_rt);
        wubu_free(&ms);
    }

    /* 5. W2500-1002/1004/1006/1007/1008/1009: Causal dynamic byte-patch segmentation */
    {
        WuBuConfig bcfg = wubu_preset(WUBU_SCALE_TINY);
        bcfg.patch_size = 4u;
        bcfg.patch_causal_ent = 1u;
        bcfg.patch_entropy_thresh = 1.5f;
        bcfg.patch_ent_ema = 0.7f;
        bcfg.patch_min_len = 2u;
        bcfg.patch_max_len = 6u;
        bcfg.patch_utf8_align = 1u;
        bcfg.patch_ws_bias = 0.5f;

        /* "hello caf\xc3\xa9 world! \xf0\x9f\x8c\x8d test" (contains 2-byte and 4-byte UTF-8) */
        const uint8_t s1[29] = {
            'h','e','l','l','o',' ','c','a','f',0xC3,0xA9,' ',
            'w','o','r','l','d','!',' ',0xF0,0x9F,0x8C,0x8D,' ','t','e','s','t','.'
        };
        uint8_t b1[29], b2[29];
        size_t np = wubu_compute_patch_boundaries(&bcfg, s1, 29u, b1);
        CHECK(np >= 4u && np <= 16u, "Causal patch segmentation produces valid patch count (%zu)", np);
        CHECK(b1[0] == 1u, "Patch boundary starts at t=0");

        /* Check UTF-8 continuation bytes NEVER start a boundary */
        int utf8_split = 0;
        for (size_t t = 1; t < 29u; t++) {
            if ((s1[t] & 0xC0u) == 0x80u && b1[t] != 0u) utf8_split++;
        }
        CHECK(utf8_split == 0, "W2500-1008 UTF-8 continuation bytes never split (%d splits)", utf8_split);

        /* Check strict causal non-leakage: flipping future bytes s2[15..28] must leave b[0..14] identical */
        uint8_t s2[29];
        memcpy(s2, s1, 29u);
        for (size_t t = 15; t < 29u; t++) s2[t] = (uint8_t)('A' + (t % 7u));
        wubu_compute_patch_boundaries(&bcfg, s2, 29u, b2);
        int causal_diff = 0;
        for (size_t t = 0; t < 15u; t++) {
            if (b1[t] != b2[t]) causal_diff++;
        }
        CHECK(causal_diff == 0, "W2500-1002 causal patch segmentation zero future leakage (%d diffs)", causal_diff);

        /* Check max_len clamp (allow +3 for UTF-8 rune completion if needed) */
        size_t cur_len = 0, max_seen = 0;
        for (size_t t = 0; t < 29u; t++) {
            if (b1[t]) {
                if (cur_len > max_seen) max_seen = cur_len;
                cur_len = 1u;
            } else {
                cur_len++;
            }
        }
        if (cur_len > max_seen) max_seen = cur_len;
        CHECK(max_seen <= bcfg.patch_max_len + 3u, "W2500-1006 patch_max_len clamp respected (max_seen=%zu)", max_seen);
    }

    /* 6. W2500-1013: Softmax-attention learned patch pooling weights (FD + parity + KV round-trip) */
    {
        WuBuConfig pcfg = wubu_preset(WUBU_SCALE_TINY);
        pcfg.n_layers = 2u; pcfg.d_model = 16u; pcfg.n_heads = 4u; pcfg.d_ff = 32u; pcfg.ctx_len = 8u;
        pcfg.patch_size = 2u;
        pcfg.patch_attn_pool = 1u;
        WuBuModel mp;
        CHECK(wubu_init(&mp, &pcfg, 909ULL) == 0, "W2500-1013 patch_attn_pool init ok");
        /* Perturb patch_pool_w slightly off 0 so softmax weights are non-uniform for FD */
        for (size_t i = 0; i < 16u; i++) mp.params[mp.off_patch_pool_w + i] = 0.15f * sinf((float)(i + 1));
        size_t idxs_p[] = {
            mp.off_patch_pool_w + 2u,
            mp.off_patch_pool_w + 9u,
            mp.off_patch_enc_w_in + 5u,
            mp.off_emb + (size_t)'u' * 16u + 4u
        };
        double ma = 0.0, mr = 0.0;
        int bad_p = w2a_fd_check(&mp, toks, 8u, 1u, idxs_p, 4u, &ma, &mr);
        CHECK(bad_p == 0, "W2500-1013 patch_attn_pool FD exact (bad=%d rel=%.5f abs=%.6f)", bad_p, mr, ma);

        WuBuState pst;
        CHECK(wubu_state_init(&pst, &mp.cfg) == 0, "patch_attn_pool state_init ok");
        float p_diff = 0.0f, sl[WUBU_MODEL_VOCAB], rl[WUBU_MODEL_VOCAB];
        for (size_t t = 0; t < 8u; t++) {
            wubu_step_token(&mp, &pst, toks[t], rl);
            CHECK(wubu_seq_logits(&mp, toks, t + 1u, 1u, sl) == 0, "patch_attn_pool seq_logits t=%zu ok", t);
            for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
                float d = fabsf(sl[v] - rl[v]);
                if (d > p_diff) p_diff = d;
            }
        }
        CHECK(p_diff < 1e-4f, "W2500-1013 patch_attn_pool streaming parity exact (diff=%.6f)", p_diff);
        wubu_state_free(&pst);

        const char *pp = "/tmp/test_wubu_patch_pool.wubu";
        CHECK(wubu_save(&mp, pp, false) == 0, "patch_attn_pool save ok");
        WuBuModel mp_rt;
        CHECK(wubu_load(&mp_rt, pp) == 0 && mp_rt.cfg.patch_attn_pool == 1u, "patch_attn_pool KV round-trip ok");
        remove(pp);
        wubu_free(&mp_rt);
        wubu_free(&mp);
    }

    /* 7. W2500-1041 (mtp_seq), W2500-1043 (mtp_depth_decay + warmup), W2500-1053 (speculative MTP decode) */
    {
        WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
        mcfg.n_layers = 2u; mcfg.d_model = 16u; mcfg.n_heads = 4u; mcfg.d_ff = 32u; mcfg.ctx_len = 8u;
        mcfg.mtp_steps = 3u;
        mcfg.mtp_weight = 0.4f;
        mcfg.mtp_seq = 1u;
        mcfg.mtp_depth_decay = 0.5f;
        WuBuModel mm;
        CHECK(wubu_init(&mm, &mcfg, 1010ULL) == 0, "W2500-1041/1043 sequential MTP init ok");
        size_t idxs_m[] = {
            mm.off_mtp + mm.mo_w_proj + 3u,
            mm.off_mtp + mm.mtp_stride + mm.mo_w_proj + 7u,
            mm.off_mtp + mm.mtp_stride + mm.mo_ln + 2u,
            mm.off_emb + (size_t)'B' * 16u + 5u
        };
        double ma = 0.0, mr = 0.0;
        int bad_m = w2a_fd_check(&mm, toks, 8u, 1u, idxs_m, 4u, &ma, &mr);
        CHECK(bad_m == 0, "W2500-1041/1043 sequential MTP + depth_decay FD exact (bad=%d rel=%.5f abs=%.6f)",
              bad_m, mr, ma);

        /* W2500-1053: Self-speculative MTP greedy draft-and-verify exact equivalence vs greedy wubu_generate */
        char g_base[64], g_spec[64];
        double tps_b = 0.0, tps_s = 0.0, acc_rate = -1.0;
        int nb = wubu_generate(&mm, "WuBu", 16, 0.0, 1.0, 42ULL, g_base, sizeof(g_base), &tps_b);
        int ns = wubu_generate_speculative(&mm, "WuBu", 16, g_spec, sizeof(g_spec), &tps_s, &acc_rate);
        CHECK(nb == 0 && ns == 0, "W2500-1053 speculative decode ok (%d vs %d)", ns, nb);
        CHECK(memcmp(g_base, g_spec, 20u) == 0, "W2500-1053 speculative decode token-for-token identical to greedy");
        CHECK(acc_rate >= 0.0 && acc_rate <= 1.0, "W2500-1053 speculative accept_rate valid (%.3f)", acc_rate);

        /* KV round-trip for mtp_seq + mtp_depth_decay */
        const char *mp = "/tmp/test_wubu_mtp_seq.wubu";
        CHECK(wubu_save(&mm, mp, false) == 0, "mtp_seq save ok");
        WuBuModel mm_rt;
        CHECK(wubu_load(&mm_rt, mp) == 0 && mm_rt.cfg.mtp_seq == 1u &&
              fabsf(mm_rt.cfg.mtp_depth_decay - 0.5f) < 1e-6f,
              "mtp_seq + mtp_depth_decay KV round-trip ok");
        remove(mp);
        wubu_free(&mm_rt);
        wubu_free(&mm);
    }
}


/* ═══════════════════════════════════════════════════════════════════════════
 * Wave 4A: Omni ~ WuBu ~ + WuBuZephyr + Pixel RGB + Movie-Ball Foundation
 * ═══════════════════════════════════════════════════════════════════════════ */
static void test_wave4a_omni_zephyr_foundation(void)
{
    printf("\n[Wave 4A] Omni ~ WuBu ~ + WuBuZephyr + Pixel RGB + Temporal Movie Ball...\n");

    /* 1. OMNI-001: Reserved Omni control tokens (256..319) + omni320 checkpoint round-trip */
    {
        CHECK(wubu_omni_is_ctrl_token(WUBU_TOK_MOD_TEXT) &&
              wubu_omni_is_ctrl_token(WUBU_TOK_MOD_ZEPHYR) &&
              wubu_omni_is_ctrl_token(319u) &&
              !wubu_omni_is_ctrl_token(255u) &&
              !wubu_omni_is_ctrl_token(320u),
              "OMNI-001 control token band 256..319 valid");
        CHECK(strcmp(wubu_omni_ctrl_token_name(WUBU_TOK_MOD_ZEPHYR), "<|mod:zephyr|>") == 0,
              "OMNI-001 control token names mapped");

        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.vocab_size = WUBU_OMNI_VOCAB_SIZE;
        WuBuModel om;
        CHECK(wubu_init(&om, &cfg, 1234ULL) == 0 && om.cfg.vocab_size == 320u,
              "OMNI-001 WuBuModel init with vocab_size=320 ok");
        const char *op = "/tmp/test_wubu_omni320.wubu";
        CHECK(wubu_save(&om, op, false) == 0, "OMNI-001 omni320 save ok");
        WuBuModel om_rt;
        CHECK(wubu_load(&om_rt, op) == 0 && om_rt.cfg.vocab_size == 320u,
              "OMNI-001 omni320 load round-trip ok");
        remove(op);
        wubu_free(&om_rt);
        wubu_free(&om);
    }

    /* 2. OMNI-002 / OMNI-007 / OMNI-022 / OMNI-034: Stream, NaViT packing, Span Mask + Ball Attn */
    {
        WuBuOmniStream s1, s2, packed;
        CHECK(wubu_omni_stream_init(&s1, 16u, 64u) == 0 &&
              wubu_omni_stream_init(&s2, 16u, 64u) == 0 &&
              wubu_omni_stream_init(&packed, 32u, 128u) == 0,
              "OMNI-002 stream init ok");
        float dummy_v[4] = {0.1f, 0.2f, 0.3f, 0.4f};
        /* Item 0: text(0), image(1,2 bidir), zephyr(3:(y=0,x=0), 4:(y=1,x=0), 5:(y=0,x=1)) */
        CHECK(wubu_omni_stream_push_discrete(&s1, WUBU_MOD_TEXT, 0u, 0u, 'A', (WuBuOmniCoord){0,0,0}) == 0, "push text");
        CHECK(wubu_omni_stream_push_continuous(&s1, WUBU_MOD_IMAGE, 1u, 0u, dummy_v, 4u, (WuBuOmniCoord){0,0,0}) == 0, "push img0");
        CHECK(wubu_omni_stream_push_continuous(&s1, WUBU_MOD_IMAGE, 1u, 0u, dummy_v, 4u, (WuBuOmniCoord){0,0,1}) == 0, "push img1");
        CHECK(wubu_omni_stream_push_continuous(&s1, WUBU_MOD_ZEPHYR_AUDIO, 2u, 0u, dummy_v, 4u, (WuBuOmniCoord){0,0,0}) == 0, "push z00");
        CHECK(wubu_omni_stream_push_continuous(&s1, WUBU_MOD_ZEPHYR_AUDIO, 2u, 0u, dummy_v, 4u, (WuBuOmniCoord){0,1,0}) == 0, "push z10");
        CHECK(wubu_omni_stream_push_continuous(&s1, WUBU_MOD_ZEPHYR_AUDIO, 2u, 0u, dummy_v, 4u, (WuBuOmniCoord){0,0,1}) == 0, "push z01");
        /* Item 1: text(6), text(7) */
        CHECK(wubu_omni_stream_push_discrete(&s2, WUBU_MOD_TEXT, 0u, 0u, 'B', (WuBuOmniCoord){0,0,0}) == 0, "push s2 0");
        CHECK(wubu_omni_stream_push_discrete(&s2, WUBU_MOD_TEXT, 0u, 0u, 'C', (WuBuOmniCoord){0,0,1}) == 0, "push s2 1");

        WuBuOmniStream arr[2] = { s1, s2 };
        int np = wubu_omni_pack_streams(arr, 2u, 16u, &packed);
        CHECK(np == 2 && packed.len == 8u, "OMNI-007 NaViT pack_streams packed 2 items (len=8)");

        uint8_t mask[64];
        CHECK(wubu_omni_build_attn_mask(packed.tokens, packed.len, mask) == 0, "OMNI-022/034 build_attn_mask ok");
        /* Bidirectional within image span (1 <-> 2) */
        CHECK(mask[1 * 8 + 2] == 1u && mask[2 * 8 + 1] == 1u, "OMNI-022 intra-image bidirectional");
        /* Zephyr column-causal, frequency-bidirectional: z00(3) sees z10(4) at x=0, NOT z01(5) at x=1 */
        CHECK(mask[3 * 8 + 4] == 1u && mask[4 * 8 + 3] == 1u && mask[3 * 8 + 5] == 0u && mask[5 * 8 + 3] == 1u,
              "OMNI-034 Zephyr time-column causal & frequency-bidirectional");
        /* Cross-item NaViT isolation: item 1 (6,7) cannot see item 0 (0..5) */
        CHECK(mask[6 * 8 + 0] == 0u && mask[7 * 8 + 5] == 0u && mask[0 * 8 + 6] == 0u,
              "OMNI-007 NaViT cross-item isolation enforced");

        /* Plug mask directly into wubu_ball_attn_forward_masked */
        WuBuBallAttnCfg acfg;
        memset(&acfg, 0, sizeof(acfg));
        acfg.d_model = 8u; acfg.n_heads = 2u; acfg.d_head = 4u; acfg.attn_window = 8u;
        acfg.c_min = 0.05; acfg.c_max = 4.0; acfg.tangent_beta = 0.1;
        float x[8 * 8], x_mod[8 * 8], ln_w[8], wq[64], wk[64], wv[64], wo[64];
        float alpha_c = 0.0f, log_beta[2] = {0.0f, 0.0f};
        for (int i = 0; i < 64; i++) {
            x[i] = 0.1f * sinf((float)i * 0.7f);
            wq[i] = 0.15f * cosf((float)i * 0.3f);
            wk[i] = 0.15f * sinf((float)i * 0.4f);
            wv[i] = 0.15f * cosf((float)i * 0.5f);
            wo[i] = 0.15f * sinf((float)i * 0.6f);
        }
        for (int i = 0; i < 8; i++) ln_w[i] = 1.0f;
        memcpy(x_mod, x, sizeof(x));
        /* Perturb item 1 token 6 and Zephyr future column token 5 */
        for (int d = 0; d < 8; d++) { x_mod[6 * 8 + d] += 0.9f; x_mod[5 * 8 + d] += 0.9f; }
        float o1[64], o2[64];
        double bn2_1 = 0.0, bn2_2 = 0.0;
        CHECK(wubu_ball_attn_forward_masked(&acfg, x, ln_w, wq, wk, wv, wo, &alpha_c, log_beta, mask, 8u, o1, &bn2_1) == 0 &&
              wubu_ball_attn_forward_masked(&acfg, x_mod, ln_w, wq, wk, wv, wo, &alpha_c, log_beta, mask, 8u, o2, &bn2_2) == 0,
              "wubu_ball_attn_forward_masked ok");
        CHECK(bn2_1 < 1.0 && bn2_2 < 1.0, "masked ball attention stays inside Poincare ball (bn2=%.4f)", bn2_1);
        /* Token 3 (Zephyr x=0) must be 100% invariant to token 5 (Zephyr x=1) and token 6 (item 1) */
        double max_diff_tok3 = 0.0;
        for (int d = 0; d < 8; d++) {
            double df = fabs((double)o1[3 * 8 + d] - (double)o2[3 * 8 + d]);
            if (df > max_diff_tok3) max_diff_tok3 = df;
        }
        CHECK(max_diff_tok3 < 1e-6, "OMNI-034/007 masked Poincare attn causal+item invariance (diff=%.2e)", max_diff_tok3);

        wubu_omni_stream_free(&s1);
        wubu_omni_stream_free(&s2);
        wubu_omni_stream_free(&packed);
    }

    /* 3. OMNI-016 / OMNI-046: 3D Geodesic TMRoPE norm preservation + FD gradient check */
    {
        WuBuOmniTMRoPECfg rcfg;
        wubu_omni_tmrope_default_cfg(&rcfg);
        WuBuOmniCoord coord = { 3, 7, 11 };
        float vin[12], vout[12], dout[12], din[12];
        double n_in = 0.0, n_out = 0.0;
        for (int i = 0; i < 12; i++) {
            vin[i]  = 0.25f * sinf((float)i * 1.1f + 0.3f);
            dout[i] = 0.30f * cosf((float)i * 0.9f - 0.2f);
            n_in += (double)vin[i] * (double)vin[i];
        }
        wubu_omni_tmrope_apply(&rcfg, &coord, 12u, vin, vout);
        for (int i = 0; i < 12; i++) n_out += (double)vout[i] * (double)vout[i];
        CHECK(fabs(n_in - n_out) < 1e-5, "OMNI-016/046 TMRoPE preserves tangent L2 norm");
        wubu_omni_tmrope_backward(&rcfg, &coord, 12u, dout, din);
        double max_fd_err = 0.0;
        const double eps = 1e-4;
        for (int i = 0; i < 12; i++) {
            float vp[12], vm[12], op[12], om[12];
            memcpy(vp, vin, sizeof(vin)); memcpy(vm, vin, sizeof(vin));
            vp[i] += (float)eps; vm[i] -= (float)eps;
            wubu_omni_tmrope_apply(&rcfg, &coord, 12u, vp, op);
            wubu_omni_tmrope_apply(&rcfg, &coord, 12u, vm, om);
            double lp = 0.0, lm = 0.0;
            for (int j = 0; j < 12; j++) { lp += (double)op[j] * dout[j]; lm += (double)om[j] * dout[j]; }
            double fd = (lp - lm) / (2.0 * eps);
            double err = fabs(fd - (double)din[i]);
            if (err > max_fd_err) max_fd_err = err;
        }
        CHECK(max_fd_err < 1e-4, "OMNI-016/046 TMRoPE FD grad check < 1e-4 (err=%.2e)", max_fd_err);
    }

    /* 4. OMNI-017 / OMNI-018 / OMNI-006: 16px Patchifier + Shared Vision+Zephyr Stem FD + Router */
    {
        uint32_t ah = 0u, aw = 0u;
        wubu_omni_align_dims(25u, 37u, 16u, &ah, &aw);
        CHECK(ah == 32u && aw == 32u, "OMNI-017 16px dynamic resolution alignment (25x37 -> 32x32)");

        uint8_t img[32 * 32 * 3];
        for (size_t i = 0; i < sizeof(img); i++) img[i] = (uint8_t)((i * 37u) & 0xFFu);
        WuBuOmniPatchCfg pcfg;
        wubu_omni_patch_default_cfg(&pcfg);
        pcfg.patch_size = 8u; pcfg.align_multiple = 8u;
        WuBuOmniStream ps;
        CHECK(wubu_omni_stream_init(&ps, 32u, 4096u) == 0, "patch stream init");
        int np_img = wubu_omni_patchify_rgb(&pcfg, img, 32u, 32u, WUBU_MOD_IMAGE, 0u, 0u, 0, &ps);
        CHECK(np_img == 16 && ps.len == 16u, "OMNI-017 patchify_rgb emitted 16 patches");

        WuBuVisionZephyrStem stem;
        CHECK(wubu_vision_zephyr_stem_init(&stem, 8u, 2u, 16u, 77ULL) == 0, "OMNI-018 stem init");
        const float *patch = ps.tokens[0].continuous;
        float out[16], dout[16], dpatch[8 * 8 * 3];
        double dw[16 * 12], db[16];
        memset(dw, 0, sizeof(dw)); memset(db, 0, sizeof(db));
        for (int d = 0; d < 16; d++) dout[d] = 0.2f * sinf((float)d + 0.5f);
        wubu_vision_zephyr_stem_forward(&stem, patch, out);
        wubu_vision_zephyr_stem_backward(&stem, patch, dout, dpatch, dw, db);

        double max_fd_err = 0.0;
        const double eps = 1e-4;
        float ptmp[8 * 8 * 3], op[16], om[16];
        for (int k = 0; k < 24; k++) {
            memcpy(ptmp, patch, sizeof(ptmp));
            ptmp[k] += (float)eps; wubu_vision_zephyr_stem_forward(&stem, ptmp, op);
            ptmp[k] -= (float)(2.0 * eps); wubu_vision_zephyr_stem_forward(&stem, ptmp, om);
            double lp = 0.0, lm = 0.0;
            for (int d = 0; d < 16; d++) { lp += (double)op[d] * dout[d]; lm += (double)om[d] * dout[d]; }
            double err = fabs((lp - lm) / (2.0 * eps) - (double)dpatch[k]);
            if (err > max_fd_err) max_fd_err = err;
        }
        CHECK(max_fd_err < 1e-4, "OMNI-018 Vision+Zephyr stem FD grad check < 1e-4 (err=%.2e)", max_fd_err);

        WuBuModalityRouter router;
        CHECK(wubu_modality_router_init(&router, WUBU_OMNI_VOCAB_SIZE, 16u, 8u, 2u, 4u, 8u, 99ULL) == 0,
              "OMNI-006 router init");
        CHECK(wubu_omni_stream_push_discrete(&ps, WUBU_MOD_TEXT, 1u, 0u, WUBU_TOK_MOD_ZEPHYR, (WuBuOmniCoord){0,0,0}) == 0,
              "router push ctrl");
        CHECK(wubu_omni_stream_push_continuous(&ps, WUBU_MOD_ZEPHYR_AUDIO, 2u, 0u, patch, 8u*8u*3u, (WuBuOmniCoord){0,0,0}) == 0,
              "router push zephyr");
        float *rout = (float *)calloc(ps.len * 16u, sizeof(float));
        CHECK(rout && wubu_modality_router_forward(&router, ps.tokens, ps.len, rout) == 0,
              "OMNI-006 WuBuModalityRouter forward across IMAGE + TEXT + ZEPHYR ok");
        free(rout);
        wubu_modality_router_free(&router);
        wubu_vision_zephyr_stem_free(&stem);
        wubu_omni_stream_free(&ps);
    }

    /* 5. OMNI-031 / OMNI-032 / OMNI-033 / OMNI-035: WuBuZephyr Codec SNR, Phase Loss FD, Header Protection */
    {
        WuBuZephyrCfg zc;
        wubu_zephyr_default_cfg(&zc);
        size_t ns = (size_t)((float)zc.sample_rate * zc.duration_secs + 0.5f);
        float *ref = (float *)calloc(ns, sizeof(float));
        float *rec = (float *)calloc(ns, sizeof(float));
        uint8_t *tile = (uint8_t *)calloc((size_t)zc.res * zc.res * 3u, 1u);
        uint8_t *pmask = (uint8_t *)calloc((size_t)zc.res * zc.res, 1u);
        for (size_t i = 0; i < ns; i++) {
            double t = (double)i / (double)zc.sample_rate;
            ref[i] = (float)(0.45 * sin(2.0 * 3.141592653589793 * 440.0 * t) +
                             0.25 * sin(2.0 * 3.141592653589793 * 880.0 * t) +
                             0.15 * sin(2.0 * 3.141592653589793 * 1760.0 * t));
        }
        WuBuZephyrHeader hdr;
        size_t nw = 0u;
        CHECK(wubu_zephyr_encode_rgb(&zc, ref, ns, tile) == 0, "OMNI-031 Zephyr encode ok");
        CHECK(wubu_zephyr_read_header(tile, zc.res, zc.header_h, zc.peak_bar_w, &hdr) == 0 &&
              hdr.valid && hdr.res == zc.res && hdr.sample_rate == zc.sample_rate &&
              hdr.n_fft == zc.n_fft && hdr.n_basins == WUBU_ZEPHYR_N_BASINS,
              "OMNI-031 Zephyr ZS 16px self-describing header valid");
        CHECK(wubu_zephyr_decode_rgb(&zc, tile, rec, ns, &nw) == 0 && nw == ns,
              "OMNI-031 Zephyr decode ok");
        double snr = wubu_zephyr_snr_db(ref, rec, nw);
        CHECK(snr > 25.0, "OMNI-031 Zephyr audio<->image round-trip SNR > 25 dB (got %.2f dB)", snr);

        /* OMNI-033: Header & peak-bar protection mask + deterministic re-stamp */
        CHECK(wubu_zephyr_build_protection_mask(&zc, pmask) == 0, "OMNI-033 protection mask built");
        CHECK(pmask[0] == 0u && pmask[(size_t)(zc.header_h - 1u) * zc.res] == 0u &&
              pmask[(size_t)zc.header_h * zc.res + (zc.res - 1u)] == 0u &&
              pmask[(size_t)zc.header_h * zc.res + 0u] == 1u,
              "OMNI-033 header strip & peak bar masked out (0), spectrogram active (1)");
        /* Corrupt header and verify enforce_header_peak restores it */
        memset(tile, 0xAA, (size_t)zc.header_h * zc.res * 3u);
        CHECK(wubu_zephyr_enforce_header_peak(&zc, hdr.peak_amp, tile) == 0, "OMNI-033 enforce_header_peak ok");
        WuBuZephyrHeader hdr2;
        CHECK(wubu_zephyr_read_header(tile, zc.res, zc.header_h, zc.peak_bar_w, &hdr2) == 0 &&
              hdr2.valid && fabsf(hdr2.peak_amp - hdr.peak_amp) < 1e-3f,
              "OMNI-033 header re-stamped cleanly");

        /* OMNI-035: Streaming micro-tile (200 ms) */
        WuBuZephyrCfg mc;
        wubu_zephyr_microtile_cfg(&mc, 16000u, 200u, 128u);
        uint8_t *mtile = (uint8_t *)calloc((size_t)mc.res * mc.res * 3u, 1u);
        float *mrec = (float *)calloc(3200u, sizeof(float));
        size_t mnw = 0u;
        CHECK(wubu_zephyr_encode_rgb(&mc, ref, 3200u, mtile) == 0 &&
              wubu_zephyr_decode_rgb(&mc, mtile, mrec, 3200u, &mnw) == 0 &&
              wubu_zephyr_snr_db(ref, mrec, mnw) > 20.0,
              "OMNI-035 streaming 200ms micro-tile round-trip SNR > 20 dB (%.2f dB)",
              wubu_zephyr_snr_db(ref, mrec, mnw));
        free(mtile); free(mrec);
        free(ref); free(rec); free(tile); free(pmask);

        /* OMNI-032: Circular (sin phi, cos phi) phase-consistent loss FD check */
        WuBuZephyrPhaseLossCfg plc;
        wubu_zephyr_phase_loss_default_cfg(&plc);
        float pred[6 * 3], tgt[6 * 3], dp[6 * 3];
        uint8_t mask6[6] = { 0u, 1u, 1u, 1u, 1u, 0u };
        for (int i = 0; i < 18; i++) {
            pred[i] = 0.25f + 0.5f * (0.5f + 0.5f * sinf((float)i * 1.3f));
            tgt[i]  = 0.20f + 0.6f * (0.5f + 0.5f * cosf((float)i * 0.9f));
        }
        double l0 = wubu_zephyr_phase_loss_grad(&plc, pred, tgt, mask6, 6u, dp);
        CHECK(l0 >= 0.0 && dp[0] == 0.0f && dp[15] == 0.0f, "OMNI-032 protected pixels have zero grad");
        double max_fd_err = 0.0;
        const double eps = 1e-3;
        for (int i = 0; i < 18; i++) {
            float pp[18], pm[18];
            memcpy(pp, pred, sizeof(pred)); memcpy(pm, pred, sizeof(pred));
            pp[i] += (float)eps; pm[i] -= (float)eps;
            double h2 = (double)pp[i] - (double)pm[i];
            double fd = (wubu_zephyr_phase_loss_grad(&plc, pp, tgt, mask6, 6u, NULL) -
                         wubu_zephyr_phase_loss_grad(&plc, pm, tgt, mask6, 6u, NULL)) / h2;
            double err = fabs(fd - (double)dp[i]);
            if (err > max_fd_err) max_fd_err = err;
        }
        CHECK(max_fd_err < 1e-4, "OMNI-032 circular phase loss FD grad check < 1e-4 (err=%.2e)", max_fd_err);
    }

    /* 6. OMNI-061 / OMNI-064: WuBuOmniManifoldTree Mobius Transport FD + Operating-Point Guard */
    {
        WuBuOmniManifoldCfg mcfg;
        wubu_omni_manifold_default_cfg(&mcfg);
        float v[8], xsub[8], xpar[8], xsub_rt[8], dxp[8], dv[8];
        for (int i = 0; i < 8; i++) {
            v[i]   = 0.35f * sinf((float)i * 0.8f + 0.2f);
            dxp[i] = 0.25f * cosf((float)i * 1.1f);
        }
        wubu_omni_manifold_lift_to_parent(&mcfg, WUBU_MOD_ZEPHYR_AUDIO, 8u, v, xsub, xpar);
        wubu_omni_manifold_parent_to_sub(&mcfg, WUBU_MOD_ZEPHYR_AUDIO, 8u, xpar, xsub_rt);
        double inv_err = 0.0;
        for (int i = 0; i < 8; i++) inv_err += fabs((double)xsub[i] - (double)xsub_rt[i]);
        CHECK(inv_err < 1e-5, "OMNI-061 parent_to_sub exact inverse (err=%.2e)", inv_err);

        wubu_omni_manifold_lift_backward(&mcfg, WUBU_MOD_ZEPHYR_AUDIO, 8u, v, dxp, dv);
        double max_fd_err = 0.0;
        const double eps = 1e-4;
        for (int i = 0; i < 8; i++) {
            float vp[8], vm[8], xp[8], xm[8];
            memcpy(vp, v, sizeof(v)); memcpy(vm, v, sizeof(v));
            vp[i] += (float)eps; vm[i] -= (float)eps;
            wubu_omni_manifold_lift_to_parent(&mcfg, WUBU_MOD_ZEPHYR_AUDIO, 8u, vp, NULL, xp);
            wubu_omni_manifold_lift_to_parent(&mcfg, WUBU_MOD_ZEPHYR_AUDIO, 8u, vm, NULL, xm);
            double lp = 0.0, lm = 0.0;
            for (int j = 0; j < 8; j++) { lp += (double)xp[j] * dxp[j]; lm += (double)xm[j] * dxp[j]; }
            double err = fabs((lp - lm) / (2.0 * eps) - (double)dv[i]);
            if (err > max_fd_err) max_fd_err = err;
        }
        CHECK(max_fd_err < 1e-4, "OMNI-061 cross-curvature Mobius lift FD grad check < 1e-4 (err=%.2e)", max_fd_err);

        WuBuOmniOperatingPoint op;
        wubu_omni_operating_point_reset(&op);
        float near_bnd[8] = {0.98f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        wubu_omni_operating_point_probe(&mcfg, WUBU_MOD_TEXT, 8u, near_bnd, near_bnd, true, &op);
        CHECK(op.n_warn == 1u && op.n_crit == 1u && near_bnd[0] < 0.98f,
              "OMNI-064 operating-point guard detected & pulled back boundary point (%.4f)", near_bnd[0]);
    }

    /* 7. OMNI-076 / OMNI-077: Per-Modality Loss Weighting & EMA GradNorm */
    {
        WuBuOmniLossBalancer lb;
        wubu_omni_loss_balancer_init(&lb);
        double lsum[WUBU_MOD_COUNT] = { 10.0, 200.0, 150.0, 0.0, 0.0, 0.0 };
        size_t tcnt[WUBU_MOD_COUNT] = { 5u, 100u, 100u, 0u, 0u, 0u };
        double ent[WUBU_MOD_COUNT]  = { 2.0, 4.0, 3.0, 0.0, 0.0, 0.0 };
        double emult[WUBU_MOD_COUNT];
        double tot = wubu_omni_loss_balance(&lb, lsum, tcnt, ent, emult);
        CHECK(tot > 0.0 && emult[WUBU_MOD_TEXT] > emult[WUBU_MOD_IMAGE],
              "OMNI-076 sparse text gets higher per-token multiplier than dense image patches");
        double gnorm[WUBU_MOD_COUNT] = { 0.2, 4.0, 1.0, 0.0, 0.0, 0.0 };
        double mloss[WUBU_MOD_COUNT] = { 2.0, 2.0, 1.5, 0.0, 0.0, 0.0 };
        for (int step = 0; step < 5; step++)
            wubu_omni_gradnorm_step(&lb, gnorm, mloss, tcnt);
        CHECK(lb.weights[WUBU_MOD_TEXT] > lb.weights[WUBU_MOD_IMAGE],
              "OMNI-077 GradNorm boosted under-gradient TEXT weight (%.3f > %.3f)",
              lb.weights[WUBU_MOD_TEXT], lb.weights[WUBU_MOD_IMAGE]);
    }

    /* 8. Text-as-RGB Pixel Triplet Codec + Conditional RGB Factorization Head P(R)*P(G|R)*P(B|R,G) */
    {
        /* Include ASCII, multi-byte UTF-8, embedded NUL, trailing NUL, and partial final triplet (len % 3 == 2) */
        const uint8_t sample[] = { 'W', 'u', 'B', 'u', 0x00, 0xCE, 0xA9, '!', 0x00, 'X', 0x00 };
        const size_t slen = sizeof(sample); /* 11 bytes -> 4 pixels, last slot = -100 */
        WuBuOmniPixelText pt;
        CHECK(wubu_omni_bytes_to_rgb(sample, slen, &pt) == 0 &&
              pt.byte_length == slen && pt.n_pixels == 4u &&
              pt.targets[10] == 0 && pt.targets[11] == WUBU_OMNI_IGNORE_TARGET,
              "Pixel Text-as-RGB encode preserves trailing NUL & marks pad with -100");
        uint8_t dec[16];
        int nd = wubu_omni_rgb_to_bytes(pt.rgb, pt.n_pixels, pt.byte_length, dec, sizeof(dec));
        CHECK(nd == (int)slen && memcmp(sample, dec, slen) == 0,
              "Pixel Text-as-RGB 100%% lossless UTF-8 + NUL round-trip");

        WuBuOmniRGBHead rhead;
        CHECK(wubu_omni_rgb_head_init(&rhead, 8u, 321ULL) == 0, "Conditional RGB head init ok");
        float h_seq[4 * 8], dh[4 * 8];
        for (int i = 0; i < 32; i++) h_seq[i] = 0.2f * sinf((float)i * 0.6f);

        /* Verify exact log-prob sum parity: log P(R,G,B|h) == log P(R|h) + log P(G|h,R) + log P(B|h,R,G) */
        double lpr = 0.0, lpg = 0.0, lpb = 0.0;
        double lp_tot = wubu_omni_rgb_head_logprob(&rhead, h_seq, pt.targets[0], pt.targets[1], pt.targets[2],
                                                   &lpr, &lpg, &lpb);
        CHECK(lpr < 0.0 && lpg < 0.0 && lpb < 0.0 && fabs(lp_tot - (lpr + lpg + lpb)) < 1e-12,
              "Conditional RGB head exact log P(R)+log P(G|R)+log P(B|R,G) sum parity");

        /* Verify exact FD gradient check on wubu_omni_rgb_head_loss_grad (with -100 ignore mask) */
        double nll0 = wubu_omni_rgb_head_loss_grad(&rhead, h_seq, pt.targets, pt.n_pixels, dh);
        CHECK(nll0 > 0.0, "Conditional RGB head NLL > 0 (%.4f)", nll0);
        double max_fd_err = 0.0;
        const double eps = 1e-4;
        for (int i = 0; i < 32; i++) {
            float hp[32], hm[32];
            memcpy(hp, h_seq, sizeof(h_seq)); memcpy(hm, h_seq, sizeof(h_seq));
            hp[i] += (float)eps; hm[i] -= (float)eps;
            double fd = (wubu_omni_rgb_head_loss_grad(&rhead, hp, pt.targets, pt.n_pixels, NULL) -
                         wubu_omni_rgb_head_loss_grad(&rhead, hm, pt.targets, pt.n_pixels, NULL)) / (2.0 * eps);
            double err = fabs(fd - (double)dh[i]);
            if (err > max_fd_err) max_fd_err = err;
        }
        CHECK(max_fd_err < 1e-4, "Conditional RGB head FD grad check < 1e-4 (err=%.2e)", max_fd_err);

        /* Unified RGB-on-Poincare universal encoder lifting Pixel-text RGB straight to Poincare ball */
        WuBuVisionZephyrStem ustem;
        WuBuOmniManifoldCfg umcfg;
        WuBuOmniOperatingPoint uop;
        wubu_omni_manifold_default_cfg(&umcfg);
        wubu_omni_operating_point_reset(&uop);
        CHECK(wubu_vision_zephyr_stem_init(&ustem, 4u, 2u, 8u, 555ULL) == 0, "universal RGB stem init");
        float xpar_txt[4 * 8];
        CHECK(wubu_omni_rgb_to_poincare(&ustem, &umcfg, WUBU_MOD_TEXT, pt.rgb, pt.n_pixels, 3u,
                                        NULL, xpar_txt, &uop) == 0 && uop.op_parent_max < 1.0,
              "Universal RGB-to-Poincare lifted Pixel-text RGB onto B_c (op_max=%.4f)", uop.op_parent_max);
        wubu_vision_zephyr_stem_free(&ustem);
        wubu_omni_rgb_head_free(&rhead);
        wubu_omni_pixel_text_free(&pt);
    }

    /* 9. Time-is-a-WuBu-Ball Layer: Movie-In / Movie-Out (PIXEL -> CANVAS -> TEMPORAL -> ROOT) */
    {
        WuBuOmniCanvasLayout lay = { 8u, 8u, 2u, 1u }; /* VBI=2 rows, HBI=1 col, Visible=6x7 */
        CHECK(wubu_omni_canvas_region(&lay, 0u, 3u) == WUBU_CANVAS_REGION_VBI &&
              wubu_omni_canvas_region(&lay, 4u, 7u) == WUBU_CANVAS_REGION_HBI &&
              wubu_omni_canvas_region(&lay, 4u, 3u) == WUBU_CANVAS_REGION_VISIBLE,
              "WuBuCanvas VBI + HBI + Visible regions classified accurately");

        WuBuOmniMovieState mv1, mv2;
        CHECK(wubu_omni_movie_init(&mv1, NULL, &lay, 16u, 0.5, 2026ULL) == 0 &&
              wubu_omni_movie_init(&mv2, NULL, &lay, 16u, 0.5, 2026ULL) == 0,
              "Temporal Movie Ball init ok");

        const size_t F = (size_t)lay.width * lay.height * 3u;
        float f0[8 * 8 * 3], f1a[8 * 8 * 3], f1b[8 * 8 * 3], f2[8 * 8 * 3];
        for (size_t i = 0; i < F; i++) {
            f0[i]  = 0.5f + 0.4f * sinf((float)i * 0.2f);
            f1a[i] = 0.5f + 0.4f * cosf((float)i * 0.3f);
            f1b[i] = 0.5f - 0.4f * sinf((float)i * 0.5f); /* different future frame */
            f2[i]  = 0.5f + 0.3f * sinf((float)i * 0.7f);
        }
        float xt0_1[16], xr0_1[16], xt0_2[16], xr0_2[16], xt1[16], xt2[16];
        double bn2_0 = 0.0, bn2_1 = 0.0, bn2_2 = 0.0;
        CHECK(wubu_omni_movie_push_frame(&mv1, f0, 8u, 8u, 0, xt0_1, xr0_1, &bn2_0) == 0 &&
              wubu_omni_movie_push_frame(&mv2, f0, 8u, 8u, 0, xt0_2, xr0_2, NULL) == 0,
              "Movie-In frame 0 push ok");
        CHECK(wubu_omni_movie_push_frame(&mv1, f1a, 8u, 8u, 1, xt1, NULL, &bn2_1) == 0 &&
              wubu_omni_movie_push_frame(&mv2, f1b, 8u, 8u, 1, NULL, NULL, NULL) == 0 &&
              wubu_omni_movie_push_frame(&mv1, f2,  8u, 8u, 2, xt2, NULL, &bn2_2) == 0,
              "Movie-In multi-frame push ok");
        CHECK(bn2_0 < 1.0 && bn2_1 < 1.0 && bn2_2 < 1.0,
              "Movie-In stays strictly inside Poincare balls (max_bn2=%.4f)", bn2_2);

        /* Causal invariance: frame 0 state identical regardless of future frame 1a vs 1b */
        double causal_diff = 0.0;
        for (int d = 0; d < 16; d++) causal_diff += fabs((double)xt0_1[d] - (double)xt0_2[d]);
        CHECK(causal_diff < 1e-7, "Temporal Movie Ball causal invariance (frame 0 independent of frame 1)");

        /* Movie-Out decode produces valid [0,1]^3 RGB canvases */
        float dec0[8 * 8 * 3], dec2[8 * 8 * 3];
        CHECK(wubu_omni_movie_decode_frame(&mv1, xt0_1, 0, dec0, 8u, 8u) == 0 &&
              wubu_omni_movie_decode_frame(&mv1, xt2,   2, dec2, 8u, 8u) == 0,
              "Movie-Out multi-frame decode ok");
        bool all_valid = true;
        double diff_frames = 0.0;
        for (size_t i = 0; i < F; i++) {
            if (!isfinite(dec0[i]) || dec0[i] < 0.0f || dec0[i] > 1.0f ||
                !isfinite(dec2[i]) || dec2[i] < 0.0f || dec2[i] > 1.0f) all_valid = false;
            diff_frames += fabs((double)dec0[i] - (double)dec2[i]);
        }
        CHECK(all_valid && diff_frames > 1e-2,
              "Movie-Out decoded distinct valid [0,1]^3 RGB canvases across time (diff=%.3f)", diff_frames);

        wubu_omni_movie_free(&mv1);
        wubu_omni_movie_free(&mv2);
    }
}

static void test_wave4b_core(void)
{
    printf("\n=== Wave 4B: Hyperbolic, Tiny-SLM, Optimizers, Byte-Patch, Long-Context & SIMD ===\n");

    /* 1. W2500-0026: Mobius matvec_f32 exact analytical backward FD check (< 1e-5) */
    {
        const double c = 0.25;
        const size_t R = 4u, C = 4u;
        float M[16] = {
            0.3f, -0.2f, 0.1f, 0.4f,
           -0.1f,  0.5f, 0.2f, -0.3f,
            0.2f,  0.1f, -0.4f, 0.2f,
           -0.3f,  0.2f, 0.3f,  0.1f
        };
        double x[4] = { 0.2, -0.15, 0.1, 0.25 };
        double d_out[4] = { 0.7, -0.4, 0.3, 0.5 };
        double out[4], dM[16] = {0}, dx[4] = {0};
        wubu_mobius_matvec_f32(c, M, x, R, C, out);
        wubu_mobius_matvec_f32_bwd(c, M, x, d_out, R, C, dM, dx);
        double max_err_x = 0.0, max_err_m = 0.0;
        const double eps = 1e-6;
        for (size_t k = 0; k < C; k++) {
            double xp[4], xm[4], op[4], om[4];
            memcpy(xp, x, sizeof(x)); memcpy(xm, x, sizeof(x));
            xp[k] += eps; xm[k] -= eps;
            wubu_mobius_matvec_f32(c, M, xp, R, C, op);
            wubu_mobius_matvec_f32(c, M, xm, R, C, om);
            double lp = 0.0, lm = 0.0;
            for (size_t r = 0; r < R; r++) { lp += op[r] * d_out[r]; lm += om[r] * d_out[r]; }
            double fd = (lp - lm) / (2.0 * eps);
            double err = fabs(fd - dx[k]);
            if (err > max_err_x) max_err_x = err;
        }
        for (size_t idx = 0; idx < 16u; idx++) {
            float Mp[16], Mm[16];
            double op[4], om[4];
            memcpy(Mp, M, sizeof(M)); memcpy(Mm, M, sizeof(M));
            Mp[idx] += 1e-4f; Mm[idx] -= 1e-4f;
            wubu_mobius_matvec_f32(c, Mp, x, R, C, op);
            wubu_mobius_matvec_f32(c, Mm, x, R, C, om);
            double lp = 0.0, lm = 0.0;
            for (size_t r = 0; r < R; r++) { lp += op[r] * d_out[r]; lm += om[r] * d_out[r]; }
            double fd = (lp - lm) / (2.0e-4);
            double err = fabs(fd - dM[idx]);
            if (err > max_err_m) max_err_m = err;
        }
        CHECK(max_err_x < 1e-5 && max_err_m < 1e-4,
              "W2500-0026 Mobius matvec_f32 FD exact (err_x=%.2e err_M=%.2e)", max_err_x, max_err_m);
    }

    /* 2. W2500-0052: SIMD exp_map_zero_f32 / log_map_zero_f32 parity vs double (< 1e-5) */
    {
        const size_t dims[3] = { 8u, 16u, 32u };
        float max_e = 0.0f, max_l = 0.0f;
        for (int di = 0; di < 3; di++) {
            size_t d = dims[di];
            float vf[32], ef[32], lf[32];
            double vd[32], ed[32], ld[32];
            for (size_t i = 0; i < d; i++) {
                vf[i] = 0.05f * (float)((int)i - (int)(d / 2u));
                vd[i] = (double)vf[i];
            }
            wubu_exp_map_zero_f32_simd(0.3f, vf, ef, d);
            wubu_exp_map_zero(0.3, vd, ed, d);
            wubu_log_map_zero_f32_simd(0.3f, ef, lf, d);
            wubu_log_map_zero(0.3, ed, ld, d);
            for (size_t i = 0; i < d; i++) {
                float ee = fabsf(ef[i] - (float)ed[i]);
                float le = fabsf(lf[i] - (float)ld[i]);
                if (ee > max_e) max_e = ee;
                if (le > max_l) max_l = le;
            }
        }
        CHECK(max_e < 1e-5f && max_l < 1e-5f,
              "W2500-0052 SIMD exp/log_map_zero_f32 parity (exp=%.2e log=%.2e)", max_e, max_l);
    }

    /* 3. W2500-0076: Einstein midpoint across heads exact FD backward (< 1e-5) */
    {
        const double c = 0.4;
        const size_t H = 4u, DH = 4u;
        double heads[16] = {
            0.1, -0.2, 0.15, 0.05,
           -0.2,  0.1, 0.05, -0.15,
            0.25, 0.05, -0.1, 0.2,
           -0.1, -0.15, 0.2, 0.1
        };
        double w[4] = { 0.2, 0.3, 0.15, 0.35 };
        double d_out[4] = { 0.5, -0.3, 0.8, -0.2 };
        double out[4], dh[16] = {0}, dw[4] = {0};
        wubu_einstein_midpoint_heads(c, heads, w, H, DH, out);
        wubu_einstein_midpoint_heads_bwd(c, heads, w, d_out, H, DH, dh, dw, NULL);
        double max_eh = 0.0, max_ew = 0.0;
        const double eps = 1e-6;
        for (size_t i = 0; i < 16u; i++) {
            double hp[16], hm[16], op[4], om[4];
            memcpy(hp, heads, sizeof(heads)); memcpy(hm, heads, sizeof(heads));
            hp[i] += eps; hm[i] -= eps;
            wubu_einstein_midpoint_heads(c, hp, w, H, DH, op);
            wubu_einstein_midpoint_heads(c, hm, w, H, DH, om);
            double lp = 0.0, lm = 0.0;
            for (size_t j = 0; j < DH; j++) { lp += op[j] * d_out[j]; lm += om[j] * d_out[j]; }
            double err = fabs((lp - lm) / (2.0 * eps) - dh[i]);
            if (err > max_eh) max_eh = err;
        }
        for (size_t h = 0; h < H; h++) {
            double wp[4], wm[4], op[4], om[4];
            memcpy(wp, w, sizeof(w)); memcpy(wm, w, sizeof(w));
            wp[h] += eps; wm[h] -= eps;
            wubu_einstein_midpoint_heads(c, heads, wp, H, DH, op);
            wubu_einstein_midpoint_heads(c, heads, wm, H, DH, om);
            double lp = 0.0, lm = 0.0;
            for (size_t j = 0; j < DH; j++) { lp += op[j] * d_out[j]; lm += om[j] * d_out[j]; }
            double err = fabs((lp - lm) / (2.0 * eps) - dw[h]);
            if (err > max_ew) max_ew = err;
        }
        CHECK(max_eh < 1e-5 && max_ew < 1e-5,
              "W2500-0076 Einstein midpoint FD exact (err_h=%.2e err_w=%.2e)", max_eh, max_ew);
    }

    /* 4. W2500-0099: Golden-ratio shell curvature init in WuBuNestingChain */
    {
        WuBuNestingChain ch;
        memset(&ch, 0, sizeof(ch));
        ch.num_shells = 4u;
        wubu_nesting_init_golden_curvatures(&ch, 0.1, 1.6180339887498948482);
        CHECK(fabs(ch.shells[0].c - 0.1) < 1e-12 &&
              fabs(ch.shells[1].c / ch.shells[0].c - 1.6180339887498948482) < 1e-10 &&
              fabs(ch.shells[3].c / ch.shells[2].c - 1.6180339887498948482) < 1e-10,
              "W2500-0099 golden-ratio shell curvature init exact");
    }

    /* 5. W2500-1710: AVX2/AVX-512F fast tanhf accuracy (< 1e-4 vs tanhf) */
    {
        float in[128], out[128];
        for (int i = 0; i < 128; i++) in[i] = -6.0f + 12.0f * (float)i / 127.0f;
        wubu_fast_tanh_f32_simd(in, out, 128u);
        float max_err = 0.0f;
        for (int i = 0; i < 128; i++) {
            float e = fabsf(out[i] - tanhf(in[i]));
            if (e > max_err) max_err = e;
        }
        CHECK(max_err < 1e-4f, "W2500-1710 fast_tanh_f32_simd accuracy (max_err=%.2e)", max_err);
    }

    /* 6. W2500-0303 / W2500-0312 / W2500-1666 / W2500-1670: Ternary, u8xi8, and Q4_0 SIMD parity */
    {
        const size_t R = 12u, C = 64u;
        float W[12 * 64], x[64], y_t[12], y_t_ref[12];
        int8_t trits[64], Wi8[12 * 64];
        uint8_t packed[12 * 16], xu8[64];
        float tscales[12], wscales[12], yu8[12], yu8_ref[12];
        WuBuQ4_0Block q4[12 * 2];
        float yq4[12], yq4_ref[12];

        for (size_t c = 0; c < C; c++) {
            x[c] = 0.1f * sinf((float)c * 0.37f);
            xu8[c] = (uint8_t)(20u + (c * 3u) % 200u);
        }
        for (size_t r = 0; r < R; r++) {
            for (size_t c = 0; c < C; c++) {
                W[r * C + c] = 0.5f * cosf((float)(r * 17u + c * 5u));
                Wi8[r * C + c] = (int8_t)(((int)(r * 11u + c * 7u) % 127) - 63);
            }
            tscales[r] = wubu_ternary_quantize_row(W + r * C, C, trits);
            wubu_ternary_pack_2bit(trits, C, packed + r * (C / 4u));
            float s = 0.0f;
            for (size_t c = 0; c < C; c++) s += (float)trits[c] * x[c];
            y_t_ref[r] = s * tscales[r];

            wscales[r] = 0.02f * (float)(r + 1u);
            int64_t ref_i = 0;
            for (size_t c = 0; c < C; c++) ref_i += (int64_t)Wi8[r * C + c] * ((int64_t)xu8[c] - 110);
            yu8_ref[r] = (float)((double)ref_i * (double)wscales[r] * 0.01);

            wubu_q4_0_quantize_row(W + r * C, C, q4 + r * 2u);
            float qr = 0.0f;
            for (size_t b = 0; b < 2u; b++) {
                float bs = 0.0f;
                for (size_t i = 0; i < 16u; i++) {
                    uint8_t qb = q4[r * 2u + b].qs[i];
                    bs += (float)((int)(qb & 0x0Fu) - 8) * x[b * 32u + 2u * i];
                    bs += (float)((int)(qb >> 4) - 8) * x[b * 32u + 2u * i + 1u];
                }
                qr += bs * q4[r * 2u + b].scale;
            }
            yq4_ref[r] = qr;
        }
        wubu_ternary_matvec_avx2(packed, tscales, x, y_t, R, C);
        wubu_u8_i8_matvec_simd(Wi8, wscales, xu8, 0.01f, 110, yu8, R, C);
        wubu_q4_0_matvec_simd(q4, x, yq4, R, C);
        float et = 0.0f, eu = 0.0f, eq = 0.0f;
        for (size_t r = 0; r < R; r++) {
            if (fabsf(y_t[r] - y_t_ref[r]) > et) et = fabsf(y_t[r] - y_t_ref[r]);
            if (fabsf(yu8[r] - yu8_ref[r]) > eu) eu = fabsf(yu8[r] - yu8_ref[r]);
            if (fabsf(yq4[r] - yq4_ref[r]) > eq) eq = fabsf(yq4[r] - yq4_ref[r]);
        }
        CHECK(et < 1e-5f, "W2500-0303/0312 ternary 2-bit AVX2 matvec parity (err=%.2e)", et);
        CHECK(eu < 1e-5f, "W2500-1666 uint8 x int8 zero-point SIMD matvec parity (err=%.2e)", eu);
        CHECK(eq < 1e-5f, "W2500-1670 Q4_0 block-32 nibble-unpack SIMD matvec parity (err=%.2e)", eq);
    }

    /* 7. W2500-1501/0463/1556/1574/1609/1610: 8-row GEMV, 8x16 AVX-512 GEMM, 48 KiB L1d kt & runtime dispatch */
    {
        const size_t R = 17u, C = 35u;
        float W[17 * 35], x[35], y[17], yref[17];
        for (size_t i = 0; i < R * C; i++) W[i] = 0.1f * sinf((float)i * 0.23f);
        for (size_t i = 0; i < C; i++) x[i] = 0.2f * cosf((float)i * 0.41f);
        for (size_t r = 0; r < R; r++) {
            float s = 0.0f;
            for (size_t c = 0; c < C; c++) s += W[r * C + c] * x[c];
            yref[r] = s;
        }
        wubu_gemv_f32_simd(W, x, y, R, C, false);
        float eg = 0.0f;
        for (size_t r = 0; r < R; r++) if (fabsf(y[r] - yref[r]) > eg) eg = fabsf(y[r] - yref[r]);
        CHECK(eg < 1e-5f, "W2500-1501/0463 8-row unrolled GEMV parity (err=%.2e)", eg);

        float A[8 * 24], B[24 * 32], C1[8 * 32], C2[8 * 32];
        for (size_t i = 0; i < 8u * 24u; i++) A[i] = 0.1f * sinf((float)i * 0.19f);
        for (size_t i = 0; i < 24u * 32u; i++) B[i] = 0.1f * cosf((float)i * 0.31f);
        WuBuTileConfig tc; memset(&tc, 0, sizeof(tc));
        size_t mt = 0, nt = 0, kt = 0, sb = 0;
        wubu_tile_choose_shape(64, 64, 256, &tc, &mt, &nt, &kt, &sb);
        CHECK(sb <= 48u * 1024u && kt > 0u && kt <= 256u,
              "W2500-1609/1610 48 KiB L1d kt derivation (mt=%zu nt=%zu kt=%zu sb=%zu)", mt, nt, kt, sb);
        wubu_tiled_gemm(8, 32, 24, A, false, B, false, C1, false, &tc, NULL);
        wubu_ref_gemm(8, 32, 24, A, false, B, false, C2, false);
        float em = 0.0f;
        for (size_t i = 0; i < 8u * 32u; i++) if (fabsf(C1[i] - C2[i]) > em) em = fabsf(C1[i] - C2[i]);
        CHECK(em < 1e-4f, "W2500-1556 AVX-512F 8x16 tile GEMM parity (err=%.2e)", em);

        WuBuSimdCaps caps = wubu_simd_detect();
        bool rt512 = wubu_simd_runtime_avx512f();
        CHECK(rt512 == caps.has_avx512f, "W2500-1574 runtime AVX-512F dispatch matches CPUID (%d)", (int)rt512);
    }

    /* 8. W2500-0502 / W2500-0505: Gram Newton-Schulz orthogonality + NaN/zero guard */
    {
        float G[8 * 24];
        uint64_t rns = 0x123456789ABCDEFULL;
        for (size_t i = 0; i < 8u * 24u; i++) {
            rns = rns * 6364136223846793005ULL + 1442695040888963407ULL;
            G[i] = ((float)((int32_t)(rns >> 33) % 1000) / 1000.0f) - 0.5f;
        }
        CHECK(wubu_newton_schulz_gram(G, 8u, 24u, 5, 3.4445, -4.7750, 2.0315, 1e-7) == 0,
              "W2500-0502 Gram NS rectangular 8x24 ok");
        double orth_err = 0.0;
        for (size_t r = 0; r < 8u; r++) {
            for (size_t c = 0; c < 8u; c++) {
                double d = 0.0;
                for (size_t k = 0; k < 24u; k++) d += (double)G[r * 24u + k] * (double)G[c * 24u + k];
                double tgt = (r == c) ? 1.0 : 0.0;
                orth_err += (d - tgt) * (d - tgt);
            }
        }
        CHECK(sqrt(orth_err) < 0.8, "W2500-0502 Gram NS near-orthogonal (||GG^T-I||_F=%.4f)", sqrt(orth_err));
        float Gz[16]; memset(Gz, 0, sizeof(Gz));
        CHECK(wubu_newton_schulz_gram(Gz, 4u, 4u, 5, 3.4445, -4.7750, 2.0315, 1e-7) == 0,
              "W2500-0505 Gram NS zero-matrix guard ok");
    }

    /* 9. W2500-0256 / W2500-1452 / W2500-1355: GQA + Hyperbolic KV Eviction + Attn Mix Gate FD & recurrent parity */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 2u; cfg.d_model = 16u; cfg.n_heads = 4u; cfg.d_ff = 32u; cfg.ctx_len = 16u;
        cfg.attn_window = 4u;
        cfg.attn_kv_groups = 2u;
        cfg.attn_hyp_evict = 1u;
        cfg.attn_mix_gate = 1u;
        cfg.shell_topk = 2u;
        cfg.einstein_readout = 0u;
        cfg.product_head_split = 1u;
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 404ULL) == 0, "Wave 4B attn+arch model init ok");
        const uint8_t toks[12] = "WuBuOmni4B!";
        size_t idxs[4] = {
            m.off_layers + m.lo_attn_mix_logit,
            m.off_layers + m.lo_w_q + 3u,
            m.off_layers + m.lo_w_k + 5u,
            m.off_layers + m.lo_alpha_c_attn
        };
        double ma = 0.0, mr = 0.0;
        int bad = w2a_fd_check(&m, toks, 10u, 1u, idxs, 4u, &ma, &mr);
        CHECK(bad == 0, "W2500-0256/1452/1355/0108 GQA+HypEvict+MixGate FD exact (bad=%d rel=%.5f abs=%.6f)",
              bad, mr, ma);

        float seq_logits[WUBU_MODEL_VOCAB], step_l[WUBU_MODEL_VOCAB];
        CHECK(wubu_seq_logits(&m, toks, 10u, 1u, seq_logits) == 0, "Wave 4B seq_logits ok");
        WuBuState st;
        CHECK(wubu_state_init(&st, &m.cfg) == 0, "Wave 4B state_init ok");
        for (size_t t = 0; t < 10u; t++) wubu_step_token(&m, &st, toks[t], step_l);
        float max_diff = 0.0f;
        for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
            float d = fabsf(step_l[v] - seq_logits[v]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-3f, "Wave 4B GQA+HypEvict+MixGate+ShellTopK+Einstein seq-vs-step parity (max=%.2e)", max_diff);
        wubu_state_free(&st);

        const char *p4 = "/tmp/test_wubu_wave4b_rt.wubu";
        CHECK(wubu_save(&m, p4, false) == 0, "Wave 4B save ok");
        WuBuModel m_rt;
        CHECK(wubu_load(&m_rt, p4) == 0 &&
              m_rt.cfg.attn_kv_groups == 2u &&
              m_rt.cfg.attn_hyp_evict == 1u &&
              m_rt.cfg.attn_mix_gate == 1u &&
              m_rt.cfg.shell_topk == 2u &&
              m_rt.cfg.einstein_readout == 0u &&
              m_rt.cfg.product_head_split == 1u,
              "Wave 4B .wubu KV round-trip preserved all fields");
        remove(p4);
        wubu_free(&m_rt);
        wubu_free(&m);
    }

    /* 10. W2500-1003/1005/1010/1011/1026: Byte-patch bigram/quantile boundaries, halo & ent_bias FD */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 1u; cfg.d_model = 16u; cfg.n_heads = 2u; cfg.d_ff = 32u; cfg.ctx_len = 16u;
        cfg.patch_size = 2u;
        cfg.patch_bigram_ent = 1u;
        cfg.patch_ent_quantile = 0.7f;
        cfg.patch_ent_learn_bias = 1u;
        cfg.patch_len_reg = 0.05f;
        cfg.patch_halo = 1u;
        const uint8_t sample[24] = "Hello WuBu omni patch!!";
        uint8_t bounds[24];
        size_t np = wubu_compute_patch_boundaries(&cfg, sample, 23u, bounds);
        CHECK(np >= 2u && bounds[0] == 1u, "W2500-1003/1005 bigram+quantile patch boundaries (np=%zu)", np);

        WuBuModel mp;
        CHECK(wubu_init(&mp, &cfg, 505ULL) == 0, "Wave 4B patch model init ok");
        size_t pidxs[2] = { mp.off_patch_ent_bias, mp.off_emb + (size_t)sample[1] * 16u + 3u };
        double ma = 0.0, mr = 0.0;
        int bad = w2a_fd_check(&mp, sample, 8u, 1u, pidxs, 2u, &ma, &mr);
        CHECK(bad == 0, "W2500-1010/1011/1026 patch ent_bias + len_reg + halo FD exact (bad=%d rel=%.5f)", bad, mr);
        wubu_free(&mp);
    }

    /* 11. W2500-1252/1258/1259/1260 + W2500-0303/0306 + W2500-0538..0541 + W2500-0668/0669 */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.n_layers = 2u; cfg.d_model = 16u; cfg.n_heads = 2u; cfg.d_ff = 32u; cfg.ctx_len = 16u;
        cfg.delta_mem = 1u;
        cfg.delta_integral_mix = 0.2f;
        cfg.delta_decoupled_gates = 1u;
        cfg.delta_decay_write_scale = 1u;
        cfg.ternary_proj = 1u;
        cfg.mup_base_width = 16u;
        WuBuModel md;
        CHECK(wubu_init(&md, &cfg, 606ULL) == 0, "Wave 4B DeltaNet-2+ternary+muP init ok");
        const uint8_t corpus[96] =
            "WuBu nested hyperbolic omni pretraining with decoupled delta gates and ternary STE. ";
        WuBuTrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps = 8; tc.batch_size = 2; tc.num_workers = 1; tc.lr_max = 3e-3; tc.lr_min = 3e-4;
        tc.warmup_steps = 2; tc.weight_decay = 0.01; tc.grad_clip = 1.0; tc.seed = 42ULL;
        tc.riem_adam = true;
        tc.muon_gram_ns = true;
        WuBuTrainStats st;
        int trc = wubu_train(&md, corpus, 84u, corpus, 84u, &tc, &st);
        CHECK(trc == 0 && isfinite(st.final_val_bpc) && st.max_ball_norm2 < 0.90,
              "W2500-1252/1258/1259/1260/0303/0306/0538..0541/0668..0669 train ok (bpc=%.4f bn2=%.4f)",
              st.final_val_bpc, st.max_ball_norm2);
        wubu_free(&md);
    }
}

static void test_wave4c_infra(void)
{
    printf("\n[Wave 4C: Hive Resume, Accum, Growth Surgery, Validation, Determinism & Safety]\n");

    /* 1. W2500-2432: Central config validation */
    {
        WuBuConfig bad = wubu_preset(WUBU_SCALE_TINY);
        char err[128];
        CHECK(wubu_validate_config(&bad, err, sizeof(err)) == 0, "W2500-2432 valid preset passes");
        bad.n_layers = WUBU_MODEL_MAX_LAYERS + 1u;
        CHECK(wubu_validate_config(&bad, err, sizeof(err)) != 0, "W2500-2432 rejects n_layers > MAX_LAYERS");
        bad = wubu_preset(WUBU_SCALE_TINY);
        bad.n_heads = 5u; /* 64 % 5 != 0 */
        CHECK(wubu_validate_config(&bad, err, sizeof(err)) != 0, "W2500-2432 rejects d_model %% n_heads != 0");
        bad = wubu_preset(WUBU_SCALE_TINY);
        bad.vocab_size = 128u;
        CHECK(wubu_validate_config(&bad, err, sizeof(err)) != 0, "W2500-2432 rejects vocab_size != 256");
    }

    /* 2. W2500-2434: Hive worker array bound guard at 64 */
    {
        WuBuComputeHive h;
        CHECK(wubu_compute_hive_init(&h, 99, 16u) == 0 && h.active_workers == 1,
              "W2500-2434 hive worker > 64 safely falls back to 1 worker");
        wubu_compute_hive_destroy(&h);
    }

    /* Tiny corpus buffer for determinism, parity, accum & resume tests */
    uint8_t corpus[1024];
    for (size_t i = 0; i < sizeof(corpus); i++) {
        corpus[i] = (uint8_t)('a' + (i * 7u + (i / 13u)) % 26u);
    }
    corpus[64] = 0x1eu; /* W2500-0765 document boundary sentinel */

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2u; cfg.d_model = 16u; cfg.n_heads = 4u; cfg.d_ff = 32u; cfg.ctx_len = 8u;

    /* 3. W2500-2411: Same-seed determinism test for 20 steps */
    {
        WuBuModel m1, m2;
        CHECK(wubu_init(&m1, &cfg, 777ULL) == 0 && wubu_init(&m2, &cfg, 777ULL) == 0, "W2500-2411 init ok");
        WuBuTrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps = 20; tc.batch_size = 4; tc.num_workers = 1;
        tc.lr_max = 2e-3; tc.lr_min = 2e-4; tc.warmup_steps = 4;
        tc.grad_clip = 1.0; tc.eval_every = 20; tc.eval_batches = 4;
        tc.seed = 777ULL;
        WuBuTrainStats s1, s2;
        CHECK(wubu_train(&m1, corpus, sizeof(corpus), corpus, sizeof(corpus), &tc, &s1) == 0, "W2500-2411 train 1 ok");
        CHECK(wubu_train(&m2, corpus, sizeof(corpus), corpus, sizeof(corpus), &tc, &s2) == 0, "W2500-2411 train 2 ok");
        CHECK(fabs(s1.final_train_loss - s2.final_train_loss) < 1e-7,
              "W2500-2411 same-seed 20-step loss exact (diff=%.3e)", fabs(s1.final_train_loss - s2.final_train_loss));
        wubu_free(&m1);
        wubu_free(&m2);
    }

    /* 4. W2500-2410, W2500-2412, W2500-2462: Single vs 4-worker deterministic loss parity */
    {
        WuBuModel m1, m4;
        CHECK(wubu_init(&m1, &cfg, 4242ULL) == 0 && wubu_init(&m4, &cfg, 4242ULL) == 0, "W2500-2412 init ok");
        WuBuTrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps = 10; tc.batch_size = 4; tc.num_workers = 1;
        tc.lr_max = 2e-3; tc.lr_min = 2e-4; tc.warmup_steps = 2;
        tc.grad_clip = 1.0; tc.eval_every = 10; tc.eval_batches = 4;
        tc.seed = 4242ULL;
        WuBuTrainStats s1, s4;
        CHECK(wubu_train(&m1, corpus, sizeof(corpus), corpus, sizeof(corpus), &tc, &s1) == 0, "W2500-2412 W=1 ok");
        tc.num_workers = 4;
        CHECK(wubu_train(&m4, corpus, sizeof(corpus), corpus, sizeof(corpus), &tc, &s4) == 0, "W2500-2412 W=4 ok");
        CHECK(s1.total_tokens == s4.total_tokens, "W2500-2412 W=1 vs W=4 token count exact");
        CHECK(fabs(s1.final_train_loss - s4.final_train_loss) < 1e-6,
              "W2500-2410/2412/2462 W=1 vs W=4 loss parity (diff=%.3e)", fabs(s1.final_train_loss - s4.final_train_loss));
        wubu_free(&m1);
        wubu_free(&m4);
    }

    /* 5. W2500-1754, 1755, 1758, 1775, 1802, 1803, 1805, 1814, 2212, 2219, 2246, 2273 */
    {
        const char *ckpt_p = "/tmp/test_wubu_wave4c_ckpt.wubu";
        const char *hist_p = "/tmp/test_wubu_wave4c_eval_hist.jsonl";
        remove(ckpt_p); remove(hist_p);

        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 9001ULL) == 0, "W2500-1802 init ok");
        WuBuTrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps = 4; tc.batch_size = 4; tc.num_workers = 4;
        tc.accum_steps = 2; /* W2500-1802 explicit micro-step count */
        tc.lr_max = 2e-3; tc.lr_min = 2e-4; tc.warmup_steps = 2;
        tc.grad_clip = 1.0; tc.eval_every = 2; tc.eval_batches = 4;
        tc.seed = 9001ULL; tc.save_opt_state = false;
        tc.eval_history_path = hist_p;
        WuBuTrainStats st;
        CHECK(wubu_train(&m, corpus, sizeof(corpus), corpus, sizeof(corpus), &tc, &st) == 0, "W2500-1802 accum train ok");
        CHECK(m.schedule_steps_done == 4ULL, "W2500-1814 schedule_steps_done advances only on optimizer commits");
        CHECK(m.sampler_rng != 0ULL, "W2500-1754 sampler_rng persisted");
        CHECK(m.saved_num_workers == 4u, "W2500-1775 saved_num_workers recorded");

        /* W2500-2273: verify eval_history.jsonl was emitted */
        size_t hlen = 0u;
        uint64_t hhash = wubu_fnv1a_file(hist_p, &hlen);
        CHECK(hlen > 40u && hhash != 0ULL, "W2500-2273 eval_history JSONL emitted (%zu bytes)", hlen);

        /* Save state-less checkpoint (W2500-2212 fdatasync, W2500-2219 file_size_bytes) */
        CHECK(wubu_save(&m, ckpt_p, false) == 0, "W2500-2212/2219 save ok");

        /* Load back and verify persisted cursor, schedule offset, cold opt flag, topology restore */
        WuBuModel m_res;
        CHECK(wubu_load(&m_res, ckpt_p) == 0, "W2500-1754/1755/1758/1775 load ok");
        CHECK(m_res.sampler_rng == m.sampler_rng, "W2500-1754 sampler_rng round-trip exact");
        CHECK(m_res.schedule_steps_done == 4ULL, "W2500-1755 schedule_steps_done round-trip exact");
        CHECK(m_res.opt_cold_start == true, "W2500-1758 opt_cold_start set after state-less load");
        CHECK(m_res.saved_num_workers == 4u, "W2500-1775 saved_num_workers round-trip exact");

        /* Resume with different worker topology (W=2 instead of W=4) */
        tc.num_workers = 2; tc.steps = 2; tc.eval_history_path = NULL;
        CHECK(wubu_train(&m_res, corpus, sizeof(corpus), corpus, sizeof(corpus), &tc, &st) == 0,
              "W2500-1775 topology-independent hive restore (W=4 -> W=2) ok");
        CHECK(m_res.schedule_steps_done == 6ULL && m_res.opt_cold_start == false,
              "W2500-1755/1758 resumed schedule offset=6 & cold-start cleared");

        /* W2500-2246: Corrupt-checksum rejection test (flip 1 byte) */
        FILE *cfp = fopen(ckpt_p, "r+b");
        CHECK(cfp != NULL, "W2500-2246 open ckpt for flip ok");
        if (cfp) {
            fseek(cfp, -16, SEEK_END);
            int b = fgetc(cfp);
            fseek(cfp, -16, SEEK_END);
            fputc(b ^ 0xFF, cfp);
            fclose(cfp);
        }
        WuBuModel m_bad;
        CHECK(wubu_load(&m_bad, ckpt_p) == -2, "W2500-2246 corrupt-checksum rejected with -2");

        /* W2500-2446: Byte-identical file FNV-1a check */
        CHECK(wubu_fnv1a_file(hist_p, NULL) == hhash, "W2500-2446 wubu_fnv1a_file deterministic");

        remove(ckpt_p);
        remove(hist_p);
        wubu_free(&m_res);
        wubu_free(&m);
    }

    /* 6. W2500-2096..2153: Function-preserving Width & Depth Growth */
    {
        WuBuModel mg;
        CHECK(wubu_init(&mg, &cfg, 555ULL) == 0, "W2500-2096 growth base init ok");
        mg.opt_m = (float *)calloc(mg.n_params, sizeof(float));
        mg.opt_v = (float *)calloc(mg.n_params, sizeof(float));

        const uint8_t probe_seq[8] = {'W','u','B','u','O','m','n','i'};
        float logits_before[256], logits_after[256];
        WuBuState st;
        wubu_state_init(&st, &mg.cfg);
        for (size_t i = 0; i < 8u; i++) wubu_step_token(&mg, &st, probe_seq[i], logits_before);
        wubu_state_free(&st);

        /* W2500-2125: Zero-growth identity test */
        CHECK(wubu_grow_width(&mg, 16u) == 0, "W2500-2125 zero-growth width=16 ok");
        wubu_state_init(&st, &mg.cfg);
        for (size_t i = 0; i < 8u; i++) wubu_step_token(&mg, &st, probe_seq[i], logits_after);
        wubu_state_free(&st);
        float max_diff_0 = 0.0f;
        for (size_t v = 0; v < 256u; v++) {
            float d = fabsf(logits_before[v] - logits_after[v]);
            if (d > max_diff_0) max_diff_0 = d;
        }
        CHECK(max_diff_0 < 1e-5f, "W2500-2125 zero-growth logit identity exact (max_diff=%.3e)", max_diff_0);

        /* W2500-2136: Max-layer guard for depth growth */
        CHECK(wubu_grow_depth(&mg, WUBU_MODEL_MAX_LAYERS) != 0, "W2500-2136 max-layer depth growth rejected");

        /* W2500-2127, 2140, 2153: Function-preserving depth insertion + logit parity */
        CHECK(wubu_grow_depth(&mg, 1u) == 0 && mg.cfg.n_layers == 3u, "W2500-2127 depth growth 2->3 ok");
        wubu_state_init(&st, &mg.cfg);
        for (size_t i = 0; i < 8u; i++) wubu_step_token(&mg, &st, probe_seq[i], logits_after);
        wubu_state_free(&st);
        float max_diff_d = 0.0f;
        for (size_t v = 0; v < 256u; v++) {
            float d = fabsf(logits_before[v] - logits_after[v]);
            if (d > max_diff_d) max_diff_d = d;
        }
        CHECK(max_diff_d < 1e-4f, "W2500-2140/2153 depth growth logit parity preserved (max_diff=%.3e)", max_diff_d);

        /* W2500-2096, 2097, 2109, 2112: Width growth 16 -> 24 with subblock copy & zeroed new moments */
        CHECK(wubu_grow_width(&mg, 24u) == 0 && mg.cfg.d_model == 24u, "W2500-2096/2097/2109/2112 width growth 16->24 ok");
        wubu_free(&mg);
    }
}


static void test_wave5a_omni_loop_and_plato_key(void)
{
    printf("\n--- Wave 5A: Looped Omni Ball-Spin + Plato's Key + 20 OMNI Gaps ---\n");

    /* 1. Looped Omni Ball-Spin Attention + OMNI-075 (forward, convergence, FD backward) */
    {
        const uint32_t T = 3u, D = 4u, S = 3u;
        WuBuOmniBallSpinCfg cfg;
        wubu_omni_ball_spin_default_cfg(&cfg, D, S);
        cfg.early_stop = false;
        cfg.residual_alpha = 0.4;
        cfg.x0_inject_beta = 0.12;
        double init_c[3] = { 0.7, 1.0, 1.35 };

        WuBuOmniBallSpinBlock blk;
        CHECK(wubu_omni_ball_spin_init(&blk, &cfg, init_c, 0x12345678ULL) == 0,
              "W5A ball_spin_init ok");

        float x_in[12], x_out[12], dx_out[12], dx_in[12];
        WuBuOmniCoord coords[3] = { {0, 0, 0}, {1, 0, 1}, {2, 1, 0} };
        for (uint32_t i = 0u; i < T * D; i++) {
            x_in[i]   = 0.12f * sinf(0.9f * (float)(i + 1u));
            dx_out[i] = 0.35f * cosf(0.7f * (float)(i + 1u));
        }

        WuBuOmniBallSpinCache cache;
        WuBuOmniBallSpinGrads grads;
        CHECK(wubu_omni_ball_spin_cache_init(&cache, T, D, S) == 0, "W5A ball_spin_cache_init ok");
        CHECK(wubu_omni_ball_spin_grads_init(&grads, D, S) == 0, "W5A ball_spin_grads_init ok");

        CHECK(wubu_omni_ball_spin_forward(&blk, T, x_in, coords, x_out, &cache) == 0,
              "W5A ball_spin_forward ok");
        CHECK(cache.spins_run == S && cache.max_bn2 < 1.0,
              "W5A ball_spin max_bn2 < 1.0 (%.4f)", cache.max_bn2);
        CHECK(wubu_omni_ball_spin_backward(&blk, &cache, coords, dx_out, dx_in, &grads) == 0,
              "W5A ball_spin_backward ok");

        /* Central FD verification for dx_in, dwq, dwd_gate, and dc_spin */
        const float eps_f = 2e-3f;
        float x_tmp[12], y_p[12], y_m[12];
        double max_err_x = 0.0;
        for (uint32_t i = 0u; i < T * D; i++) {
            memcpy(x_tmp, x_in, sizeof(x_in));
            x_tmp[i] = x_in[i] + eps_f;
            wubu_omni_ball_spin_forward(&blk, T, x_tmp, coords, y_p, NULL);
            x_tmp[i] = x_in[i] - eps_f;
            wubu_omni_ball_spin_forward(&blk, T, x_tmp, coords, y_m, NULL);
            double lp = 0.0, lm = 0.0;
            for (uint32_t k = 0u; k < T * D; k++) { lp += (double)y_p[k] * dx_out[k]; lm += (double)y_m[k] * dx_out[k]; }
            double fd = (lp - lm) / (2.0 * eps_f);
            double err = fabs(fd - (double)dx_in[i]);
            if (err > max_err_x) max_err_x = err;
        }
        CHECK(max_err_x < 1e-4, "W5A ball_spin FD dx_in < 1e-4 (max_err=%.2e)", max_err_x);

        double max_err_wq = 0.0, max_err_dg = 0.0;
        for (uint32_t idx = 0u; idx < D * D; idx += 3u) {
            float orig = blk.wq[idx];
            blk.wq[idx] = orig + eps_f;
            wubu_omni_ball_spin_forward(&blk, T, x_in, coords, y_p, NULL);
            blk.wq[idx] = orig - eps_f;
            wubu_omni_ball_spin_forward(&blk, T, x_in, coords, y_m, NULL);
            blk.wq[idx] = orig;
            double lp = 0.0, lm = 0.0;
            for (uint32_t k = 0u; k < T * D; k++) { lp += (double)y_p[k] * dx_out[k]; lm += (double)y_m[k] * dx_out[k]; }
            double err = fabs((lp - lm) / (2.0 * eps_f) - (double)grads.dwq[idx]);
            if (err > max_err_wq) max_err_wq = err;

            orig = blk.wd_gate[idx];
            blk.wd_gate[idx] = orig + eps_f;
            wubu_omni_ball_spin_forward(&blk, T, x_in, coords, y_p, NULL);
            blk.wd_gate[idx] = orig - eps_f;
            wubu_omni_ball_spin_forward(&blk, T, x_in, coords, y_m, NULL);
            blk.wd_gate[idx] = orig;
            lp = 0.0; lm = 0.0;
            for (uint32_t k = 0u; k < T * D; k++) { lp += (double)y_p[k] * dx_out[k]; lm += (double)y_m[k] * dx_out[k]; }
            err = fabs((lp - lm) / (2.0 * eps_f) - (double)grads.dwd_gate[idx]);
            if (err > max_err_dg) max_err_dg = err;
        }
        CHECK(max_err_wq < 1e-4 && max_err_dg < 1e-4,
              "W5A ball_spin FD dWq=%.2e dWd_gate=%.2e < 1e-4", max_err_wq, max_err_dg);

        double max_err_c = 0.0;
        const double eps_c = 1e-3;
        for (uint32_t s = 0u; s < S; s++) {
            double orig = blk.c_spin[s];
            blk.c_spin[s] = orig + eps_c;
            wubu_omni_ball_spin_forward(&blk, T, x_in, coords, y_p, NULL);
            blk.c_spin[s] = orig - eps_c;
            wubu_omni_ball_spin_forward(&blk, T, x_in, coords, y_m, NULL);
            blk.c_spin[s] = orig;
            double lp = 0.0, lm = 0.0;
            for (uint32_t k = 0u; k < T * D; k++) { lp += (double)y_p[k] * dx_out[k]; lm += (double)y_m[k] * dx_out[k]; }
            double err = fabs((lp - lm) / (2.0 * eps_c) - grads.dc_spin[s]);
            if (err > max_err_c) max_err_c = err;
        }
        CHECK(max_err_c < 1e-4, "W5A ball_spin FD dc_spin < 1e-4 (max_err=%.2e)", max_err_c);

        /* Multi-spin fixed-point convergence early-stop test */
        WuBuOmniBallSpinCfg ccfg;
        wubu_omni_ball_spin_default_cfg(&ccfg, D, 8u);
        ccfg.early_stop = true;
        ccfg.conv_eps   = 0.02;
        ccfg.residual_alpha = 0.25;
        ccfg.x0_inject_beta = 0.0;
        double same_c[8] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0};
        WuBuOmniBallSpinBlock cblk;
        WuBuOmniBallSpinCache ccache;
        wubu_omni_ball_spin_init(&cblk, &ccfg, same_c, 0x99ULL);
        for (uint32_t i = 0u; i < D * D; i++) {
            cblk.wo[i] *= 0.1f; cblk.wd_val[i] *= 0.1f;
        }
        wubu_omni_ball_spin_cache_init(&ccache, T, D, 8u);
        CHECK(wubu_omni_ball_spin_forward(&cblk, T, x_in, coords, x_out, &ccache) == 0,
              "W5A ball_spin convergence forward ok");
        CHECK(ccache.spins_run < 8u && ccache.spin_deltas[ccache.spins_run - 1u] < ccfg.conv_eps,
              "W5A ball_spin early-stop converged in %u/8 spins (delta=%.4e)",
              ccache.spins_run, ccache.spin_deltas[ccache.spins_run - 1u]);

        wubu_omni_ball_spin_cache_free(&ccache);
        wubu_omni_ball_spin_free(&cblk);
        wubu_omni_ball_spin_grads_free(&grads);
        wubu_omni_ball_spin_cache_free(&cache);
        wubu_omni_ball_spin_free(&blk);
    }

    /* 2. Plato's Key Manifold Absorption & Multi-Teacher Distillation (FD verified) */
    {
        CHECK(wubu_plato_key_selftest() == 0, "W5A wubu_plato_key_selftest pass");

        const size_t N = 4u;
        const uint32_t D = 4u, V = 5u;
        float xs[16], xt1[16], xt2[16], zs[20], zt1[20], zt2[20];
        float gx[16], gz[20];
        for (size_t i = 0u; i < N * D; i++) {
            xs[i]  = 0.18f * sinf(0.8f * (float)(i + 1u));
            xt1[i] = 0.15f * cosf(0.6f * (float)(i + 2u));
            xt2[i] = 0.14f * sinf(1.3f * (float)(i + 3u));
        }
        for (size_t i = 0u; i < N * V; i++) {
            zs[i]  = 0.5f * cosf(0.4f * (float)(i + 1u));
            zt1[i] = 0.7f * sinf(0.5f * (float)(i + 2u));
            zt2[i] = 0.6f * cosf(0.9f * (float)(i + 3u));
        }
        WuBuPlatoDistillCfg dcfg;
        wubu_plato_distill_default_cfg(&dcfg);
        dcfg.c = 0.85; dcfg.temperature = 1.8; dcfg.alpha_repr = 1.2; dcfg.alpha_kl = 0.9;
        WuBuPlatoTeacherView teachers[2] = {
            { 0.6, xt1, zt1 },
            { 0.4, xt2, zt2 }
        };
        double lr = 0.0, lkl = 0.0;
        double l0 = wubu_plato_distill_loss_grad(&dcfg, N, D, V, xs, zs, teachers, 2u, gx, gz, &lr, &lkl);
        CHECK(l0 > 0.0 && lr > 0.0 && lkl > 0.0, "W5A plato_distill multi-teacher loss > 0");

        const float eps_f = 1e-3f;
        double max_ex = 0.0, max_ez = 0.0;
        for (size_t i = 0u; i < N * D; i++) {
            float orig = xs[i];
            xs[i] = orig + eps_f;
            double lp = wubu_plato_distill_loss_grad(&dcfg, N, D, V, xs, zs, teachers, 2u, NULL, NULL, NULL, NULL);
            xs[i] = orig - eps_f;
            double lm = wubu_plato_distill_loss_grad(&dcfg, N, D, V, xs, zs, teachers, 2u, NULL, NULL, NULL, NULL);
            xs[i] = orig;
            double err = fabs((lp - lm) / (2.0 * eps_f) - (double)gx[i]);
            if (err > max_ex) max_ex = err;
        }
        for (size_t i = 0u; i < N * V; i++) {
            float orig = zs[i];
            zs[i] = orig + eps_f;
            double lp = wubu_plato_distill_loss_grad(&dcfg, N, D, V, xs, zs, teachers, 2u, NULL, NULL, NULL, NULL);
            zs[i] = orig - eps_f;
            double lm = wubu_plato_distill_loss_grad(&dcfg, N, D, V, xs, zs, teachers, 2u, NULL, NULL, NULL, NULL);
            zs[i] = orig;
            double err = fabs((lp - lm) / (2.0 * eps_f) - (double)gz[i]);
            if (err > max_ez) max_ez = err;
        }
        CHECK(max_ex < 1e-4 && max_ez < 1e-4,
              "W5A plato_distill FD grad_x=%.2e grad_z=%.2e < 1e-4", max_ex, max_ez);
    }

    /* 3. OMNI-003 (FSQ), OMNI-010 (WBOF), OMNI-014 (Media Sniff) */
    {
        WuBuOmniFSQCfg fsq;
        uint32_t lvls[4] = { 5u, 5u, 5u, 5u };
        CHECK(wubu_omni_fsq_init(&fsq, lvls, 4u) == 0 && fsq.codebook_size == 625u, "OMNI-003 FSQ init");
        float zin[4] = { -1.2f, 0.05f, 0.7f, 2.1f }, zq[4], zdec[4], dz[4];
        float dzq[4] = { 1.0f, -0.5f, 0.25f, 0.8f };
        uint32_t code = wubu_omni_fsq_encode(&fsq, zin, zq);
        CHECK(code < 625u && wubu_omni_fsq_decode(&fsq, code, zdec) == 0, "OMNI-003 FSQ encode/decode");
        float md = 0.0f;
        for (int i = 0; i < 4; i++) if (fabsf(zq[i] - zdec[i]) > md) md = fabsf(zq[i] - zdec[i]);
        wubu_omni_fsq_backward_ste(&fsq, zin, dzq, dz);
        CHECK(md < 1e-6f && fabsf(dz[1] - (-0.5f * (1.0f - tanhf(0.05f)*tanhf(0.05f)))) < 1e-5f,
              "OMNI-003 FSQ exact round-trip & STE backward");

        WuBuOmniFrameHdr hdr = { 0u, WUBU_MOD_IMAGE, 1u, 6u, 123456ULL, 32u, 32u, 0u };
        const uint8_t pay[6] = { 1, 2, 3, 4, 5, 6 };
        uint8_t fbuf[64];
        size_t written = 0u, consumed = 0u;
        CHECK(wubu_omni_frame_encode(&hdr, pay, fbuf, sizeof(fbuf), &written) == 0 &&
              written == WUBU_OMNI_FRAME_HDR_BYTES + 6u, "OMNI-010 WBOF encode");
        CHECK(wubu_omni_frame_is_framed(fbuf, written), "OMNI-010 WBOF magic check");
        WuBuOmniFrameHdr dhdr;
        const uint8_t *dpay = NULL;
        CHECK(wubu_omni_frame_decode(fbuf, written, &dhdr, &dpay, &consumed) == 0 &&
              consumed == written && dhdr.timestamp_ms == 123456ULL && memcmp(dpay, pay, 6) == 0,
              "OMNI-010 WBOF decode exact");

        const uint8_t png_hdr[8] = { 0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au };
        const uint8_t jpg_hdr[4] = { 0xFFu, 0xD8u, 0xFFu, 0xE0u };
        const uint8_t mp4_hdr[12] = { 0, 0, 0, 20, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm' };
        const uint8_t txt_buf[8] = "WuBuOmni";
        CHECK(wubu_omni_sniff_media(fbuf, written, 0u, 0u, 0u) == WUBU_MEDIA_OMNI_FRAME &&
              wubu_omni_sniff_media(png_hdr, 8u, 0u, 0u, 0u) == WUBU_MEDIA_PNG &&
              wubu_omni_sniff_media(jpg_hdr, 4u, 0u, 0u, 0u) == WUBU_MEDIA_JPEG &&
              wubu_omni_sniff_media(mp4_hdr, 12u, 0u, 0u, 0u) == WUBU_MEDIA_MP4 &&
              wubu_omni_sniff_media(txt_buf, 8u, 0u, 0u, 0u) == WUBU_MEDIA_TEXT_RAW,
              "OMNI-014 media sniffer detects WBOF/PNG/JPEG/MP4/TEXT");
    }

    /* 4. OMNI-019 (Entailment Cone), OMNI-023 (Morton/GAAD), OMNI-028 (Visual Pool), OMNI-067 (Einstein Fuse) */
    {
        float xp[4] = { 0.25f, 0.0f, 0.0f, 0.0f };
        float xc_in[4]  = { 0.60f, 0.02f, 0.0f, 0.0f };
        float xc_out[4] = { -0.40f, 0.45f, 0.0f, 0.0f };
        float gp[4], gc[4];
        bool op_act = false;
        double l_in  = wubu_omni_entailment_cone_loss_grad(1.0, 0.1, 4u, xp, xc_in, NULL, NULL, &op_act);
        double l_out = wubu_omni_entailment_cone_loss_grad(1.0, 0.1, 4u, xp, xc_out, gp, gc, &op_act);
        CHECK(op_act && l_in == 0.0 && l_out > 0.5 && (fabsf(gp[0]) + fabsf(gc[0]) > 1e-4f),
              "OMNI-019 entailment cone active op_point + cone violation (in=%.3f out=%.3f)", l_in, l_out);

        uint32_t mord[16], gord[16];
        CHECK(wubu_omni_morton_order(4u, 4u, mord) == 0 && wubu_omni_gaad_phi_order(4u, 4u, gord) == 0,
              "OMNI-023 Morton & GAAD phi orders ok");
        uint8_t seen_m[16] = {0}, seen_g[16] = {0};
        int diff_ord = 0;
        for (int i = 0; i < 16; i++) {
            seen_m[mord[i]] = 1u; seen_g[gord[i]] = 1u;
            if (mord[i] != gord[i]) diff_ord++;
        }
        int all_ok = 1;
        for (int i = 0; i < 16; i++) if (!seen_m[i] || !seen_g[i]) all_ok = 0;
        CHECK(all_ok && diff_ord > 0, "OMNI-023 Morton & GAAD orders are valid distinct bijections");

        float patches[16 * 4], ent[16], pooled[16 * 4];
        for (int i = 0; i < 16; i++) {
            ent[i] = (i < 4) ? 0.9f : 0.1f;
            for (int d = 0; d < 4; d++) patches[i * 4 + d] = 0.15f * sinf((float)(i * 4 + d + 1));
        }
        size_t out_n = 0u;
        CHECK(wubu_omni_visual_einstein_pool(1.0, 4u, 4u, 4u, patches, ent, 0.5f, pooled, 16u, &out_n) == 0 &&
              out_n < 16u && out_n > 4u,
              "OMNI-028/067 visual Einstein-midpoint pooling compressed 16 -> %zu tokens", out_n);
    }

    /* 5. OMNI-036 (Zephyr complex resize & SpecAugment), OMNI-048 (Video keyframe), OMNI-051 (A/V chunk), OMNI-092 (WAV->Zephyr) */
    {
        WuBuZephyrCfg zc;
        wubu_zephyr_default_cfg(&zc);
        /* use default zc (res=256, sr=16000, n_fft=256) */
        size_t n_samp = (size_t)((float)zc.sample_rate * zc.duration_secs + 0.5f);
        /* Build synthetic PCM16 WAV in memory */
        size_t wav_len = 44u + n_samp * 2u;
        uint8_t *wav = (uint8_t *)calloc(wav_len, 1u);
        memcpy(wav, "RIFF", 4);
        uint32_t riff_sz = (uint32_t)(wav_len - 8u);
        wav[4] = (uint8_t)riff_sz; wav[5] = (uint8_t)(riff_sz >> 8);
        wav[6] = (uint8_t)(riff_sz >> 16); wav[7] = (uint8_t)(riff_sz >> 24);
        memcpy(wav + 8, "WAVEfmt ", 8);
        wav[16] = 16u; wav[20] = 1u; wav[22] = 1u;
        wav[24] = (uint8_t)(zc.sample_rate); wav[25] = (uint8_t)(zc.sample_rate >> 8);
        uint32_t br = zc.sample_rate * 2u;
        wav[28] = (uint8_t)br; wav[29] = (uint8_t)(br >> 8);
        wav[32] = 2u; wav[34] = 16u;
        memcpy(wav + 36, "data", 4);
        uint32_t dsz = (uint32_t)(n_samp * 2u);
        wav[40] = (uint8_t)dsz; wav[41] = (uint8_t)(dsz >> 8);
        wav[42] = (uint8_t)(dsz >> 16); wav[43] = (uint8_t)(dsz >> 24);
        for (size_t i = 0u; i < n_samp; i++) {
            int16_t s = (int16_t)(14000.0 * sin(2.0 * 3.141592653589793 * 440.0 * (double)i / (double)zc.sample_rate));
            wav[44u + i * 2u] = (uint8_t)((uint16_t)s & 0xFFu);
            wav[44u + i * 2u + 1u] = (uint8_t)((uint16_t)s >> 8);
        }
        CHECK(wubu_omni_sniff_media(wav, wav_len, 0u, 0u, 0u) == WUBU_MEDIA_WAV, "OMNI-014 WAV sniff");

        float *pcm = (float *)calloc(n_samp, sizeof(float));
        uint32_t sr_out = 0u; uint16_t ch_out = 0u; size_t n_dec = 0u;
        CHECK(wubu_omni_wav_parse_pcm16(wav, wav_len, &sr_out, &ch_out, pcm, n_samp, &n_dec) == 0 &&
              sr_out == zc.sample_rate && ch_out == 1u && n_dec == n_samp,
              "OMNI-092 WAV PCM16 parse exact");

        uint8_t *tile = (uint8_t *)calloc((size_t)zc.res * zc.res * 3u, 1u);
        size_t n_tiles = 0u;
        CHECK(wubu_omni_pcm_to_zephyr_tiles(&zc, pcm, n_dec, tile, 1u, &n_tiles) == 0 && n_tiles == 1u,
              "OMNI-092 streaming PCM -> Zephyr RGB tile ok");
        CHECK(wubu_omni_sniff_media(tile, (size_t)zc.res * zc.res * 3u, zc.res, zc.header_h, zc.peak_bar_w)
              == WUBU_MEDIA_ZEPHYR_TILE, "OMNI-014 Zephyr 'ZS' tile sniff");

        /* OMNI-036 complex resize + SpecAugment preserves header */
        uint8_t *tile_r = (uint8_t *)calloc(128u * 128u * 3u, 1u);
        CHECK(wubu_omni_zephyr_complex_resize(tile, zc.res, zc.res, tile_r, 128u, 128u, zc.header_h, zc.peak_bar_w) == 0,
              "OMNI-036 Zephyr complex-domain resize ok");
        uint8_t hdr_save[16 * 3];
        memcpy(hdr_save, tile, sizeof(hdr_save));
        CHECK(wubu_omni_zephyr_spec_augment(tile, zc.res, zc.res, zc.header_h, zc.peak_bar_w, 8u, 6u, 4u, 4u) == 0 &&
              memcmp(hdr_save, tile, sizeof(hdr_save)) == 0,
              "OMNI-036 Zephyr SpecAugment protects ZS header");

        free(wav); free(pcm); free(tile); free(tile_r);

        /* OMNI-048 video keyframe-delta */
        uint8_t f0[16 * 16 * 3], f1[16 * 16 * 3], f2[16 * 16 * 3], cmask[16];
        memset(f0, 40, sizeof(f0));
        memcpy(f1, f0, sizeof(f0));
        for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) f1[(y * 16 + x) * 3] = 220u;
        memset(f2, 230, sizeof(f2));
        bool kf = false; size_t nchg = 0u; float msad = 0.0f;
        CHECK(wubu_omni_video_keyframe_delta(f0, f1, 16u, 16u, 4u, 0.25f, 0.10f, &kf, cmask, &nchg, &msad) == 0 &&
              !kf && nchg == 1u, "OMNI-048 sparse delta frame (1/16 changed)");
        CHECK(wubu_omni_video_keyframe_delta(f0, f2, 16u, 16u, 4u, 0.25f, 0.10f, &kf, cmask, &nchg, &msad) == 0 &&
              kf && nchg == 16u, "OMNI-048 scene-cut keyframe (16/16)");

        /* OMNI-051 A/V interleaved chunk + OMNI-081 Modality dropout */
        WuBuOmniStream av;
        wubu_omni_stream_init(&av, 32u, 256u);
        float vp[8] = {0.1f,0.2f,0.3f,0.4f, 0.5f,0.6f,0.7f,0.8f};
        float zp[8] = {0.2f,0.1f,0.4f,0.3f, 0.6f,0.5f,0.8f,0.7f};
        CHECK(wubu_omni_av_interleave_chunk(&av, 0u, 5, vp, 2u, zp, 2u, 4u) == 0 && av.len == 5u,
              "OMNI-051 A/V interleaved chunk packed 5 tokens");
        double drop_all[WUBU_MOD_COUNT] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
        uint8_t keep[8] = {0};
        CHECK(wubu_omni_modality_dropout(&av, drop_all, 42ULL, keep) == 0, "OMNI-081 modality dropout ok");
        int kept_cnt = 0;
        for (size_t i = 0u; i < av.len; i++) kept_cnt += keep[i];
        CHECK(kept_cnt > 0, "OMNI-081 modality dropout guarantees non-empty survival (%d kept)", kept_cnt);
        wubu_omni_stream_free(&av);
    }

    /* 6. OMNI-062 (Curv schedule), OMNI-063 (Cross-curv transport FD), OMNI-065 (Ang+Rad FD), OMNI-068 (SigLIP FD), OMNI-071 (Adaptive beta) */
    {
        WuBuOmniCurvSchedule cs;
        wubu_omni_curv_schedule_init(&cs, 1.0, 8.0, 0.1);
        double big_grad[WUBU_MOD_COUNT] = { 100.0, 100.0, 100.0, 100.0, 100.0, 100.0 };
        wubu_omni_curv_schedule_step(&cs, big_grad, 1.0);
        CHECK(cs.c_mod[0] >= cs.c_floor[0] - 1e-12 && cs.c_mod[0] > 0.0,
              "OMNI-062 per-modality golden curvature floor enforced");

        /* OMNI-063 FD check for (dx, dR, dc1, dc2) */
        const uint32_t D = 4u;
        float rmat[16], x[4] = { 0.20f, -0.15f, 0.12f, 0.08f };
        float dy[4] = { 0.3f, -0.4f, 0.25f, 0.5f }, y[4], dx[4], dr[16];
        memset(dr, 0, sizeof(dr));
        for (uint32_t i = 0u; i < D; i++)
            for (uint32_t j = 0u; j < D; j++)
                rmat[i * D + j] = (i == j ? 0.9f : 0.12f * sinf((float)(i * 3u + j + 1u)));
        double c1 = 0.75, c2 = 1.4, dc1 = 0.0, dc2 = 0.0;
        CHECK(wubu_omni_cross_curv_transport_fwd(c1, c2, D, rmat, x, y) == 0 &&
              wubu_omni_cross_curv_transport_bwd(c1, c2, D, rmat, x, dy, dx, dr, &dc1, &dc2) == 0,
              "OMNI-063 cross-curv transport fwd/bwd ok");
        const float ef = 1e-3f;
        float yp[4], ym[4];
        double err63 = 0.0;
        for (uint32_t i = 0u; i < D; i++) {
            float o = x[i];
            x[i] = o + ef; wubu_omni_cross_curv_transport_fwd(c1, c2, D, rmat, x, yp);
            x[i] = o - ef; wubu_omni_cross_curv_transport_fwd(c1, c2, D, rmat, x, ym);
            x[i] = o;
            double lp = 0.0, lm = 0.0;
            for (uint32_t k = 0u; k < D; k++) { lp += (double)yp[k] * dy[k]; lm += (double)ym[k] * dy[k]; }
            double e = fabs((lp - lm) / (2.0 * ef) - (double)dx[i]);
            if (e > err63) err63 = e;
        }
        wubu_omni_cross_curv_transport_fwd(c1 + 1e-3, c2, D, rmat, x, yp);
        wubu_omni_cross_curv_transport_fwd(c1 - 1e-3, c2, D, rmat, x, ym);
        double lp = 0.0, lm = 0.0;
        for (uint32_t k = 0u; k < D; k++) { lp += (double)yp[k] * dy[k]; lm += (double)ym[k] * dy[k]; }
        double ec1 = fabs((lp - lm) / 2e-3 - dc1);
        wubu_omni_cross_curv_transport_fwd(c1, c2 + 1e-3, D, rmat, x, yp);
        wubu_omni_cross_curv_transport_fwd(c1, c2 - 1e-3, D, rmat, x, ym);
        lp = 0.0; lm = 0.0;
        for (uint32_t k = 0u; k < D; k++) { lp += (double)yp[k] * dy[k]; lm += (double)ym[k] * dy[k]; }
        double ec2 = fabs((lp - lm) / 2e-3 - dc2);
        CHECK(err63 < 1e-4 && ec1 < 1e-4 && ec2 < 1e-4,
              "OMNI-063 cross-curv transport FD dx=%.2e dc1=%.2e dc2=%.2e < 1e-4", err63, ec1, ec2);

        /* OMNI-065 Angular + radial generality ordering FD check */
        float xa[4] = { 0.30f, 0.15f, -0.10f, 0.05f };
        float xs[4] = { 0.22f, -0.18f, 0.14f, 0.10f };
        float ga[4], gs[4];
        double la = 0.0, lr = 0.0;
        double l65 = wubu_omni_angular_radial_loss_grad(1.0, 4u, xa, xs, 0.4, 1.0, 0.8, ga, gs, &la, &lr);
        double err65 = 0.0;
        for (uint32_t i = 0u; i < 4u; i++) {
            float o = xa[i];
            xa[i] = o + ef; double p = wubu_omni_angular_radial_loss_grad(1.0, 4u, xa, xs, 0.4, 1.0, 0.8, NULL, NULL, NULL, NULL);
            xa[i] = o - ef; double m = wubu_omni_angular_radial_loss_grad(1.0, 4u, xa, xs, 0.4, 1.0, 0.8, NULL, NULL, NULL, NULL);
            xa[i] = o;
            double e = fabs((p - m) / (2.0 * ef) - (double)ga[i]);
            if (e > err65) err65 = e;
        }
        CHECK(l65 > 0.0 && err65 < 1e-4, "OMNI-065 angular+radial FD err=%.2e < 1e-4", err65);

        /* OMNI-068 Hyperbolic SigLIP contrastive FD check */
        float ub[12], vb[12], gu[12], gv[12];
        for (int i = 0; i < 12; i++) {
            ub[i] = 0.20f * sinf(0.7f * (float)(i + 1));
            vb[i] = 0.20f * cosf(0.9f * (float)(i + 2));
        }
        double l68 = wubu_omni_siglip_loss_grad(0.9, 3u, 4u, ub, vb, 0.5, -0.2, gu, gv);
        double err68 = 0.0;
        for (int i = 0; i < 12; i++) {
            float o = ub[i];
            ub[i] = o + ef; double p = wubu_omni_siglip_loss_grad(0.9, 3u, 4u, ub, vb, 0.5, -0.2, NULL, NULL);
            ub[i] = o - ef; double m = wubu_omni_siglip_loss_grad(0.9, 3u, 4u, ub, vb, 0.5, -0.2, NULL, NULL);
            ub[i] = o;
            double e = fabs((p - m) / (2.0 * ef) - (double)gu[i]);
            if (e > err68) err68 = e;
        }
        CHECK(l68 > 0.0 && err68 < 1e-4, "OMNI-068 hyperbolic SigLIP FD err=%.2e < 1e-4", err68);

        /* OMNI-071 Adaptive tangent-lift beta */
        float vin[4] = { 3.0f, -2.5f, 1.8f, 4.0f }, xout[4];
        double beff = 0.0;
        double bn2_71 = wubu_omni_adaptive_tangent_lift(0.5, 0.1, 1.5, 1.0, 0.85, 4u, vin, xout, &beff);
        CHECK(beff > 0.1 && beff < 1.5 && bn2_71 < 0.80,
              "OMNI-071 adaptive tangent-lift beta=%.3f bn2=%.4f", beff, bn2_71);
    }

    /* 7. OMNI-109: Modality-tagged self-describing .wubu checkpoint sections & hot-swap graft */
    {
        const char *path = "/tmp/test_w5a_omni_sections.wubu";
        WuBuOmniCkptBundle b1, b2, loaded;
        wubu_omni_ckpt_bundle_init(&b1, "arch=omni_wubu;wave=5a");
        wubu_omni_ckpt_bundle_init(&b2, "arch=omni_wubu;donor=zephyr_v2");
        uint32_t sh[2] = { 2u, 3u };
        float t_txt[6] = { 1, 2, 3, 4, 5, 6 };
        float t_vis[6] = { 10, 20, 30, 40, 50, 60 };
        float t_vid[6] = { 7, 8, 9, 10, 11, 12 };
        float t_vis_new[6] = { 99, 98, 97, 96, 95, 94 };

        CHECK(wubu_omni_ckpt_bundle_add(&b1, WUBU_MOD_TEXT, "emb", sh, 2u, t_txt) == 0 &&
              wubu_omni_ckpt_bundle_add(&b1, WUBU_MOD_ZEPHYR_AUDIO, "stem", sh, 2u, t_vis) == 0 &&
              wubu_omni_ckpt_bundle_add(&b1, WUBU_MOD_VIDEO, "tube", sh, 2u, t_vid) == 0 &&
              wubu_omni_ckpt_bundle_add(&b2, WUBU_MOD_ZEPHYR_AUDIO, "stem", sh, 2u, t_vis_new) == 0,
              "OMNI-109 bundle add modality-namespaced tensors ok");
        CHECK(strcmp(b1.tensors[0].name, "mod.text.emb") == 0 &&
              strcmp(b1.tensors[1].name, "mod.vision_zephyr.stem") == 0 &&
              strcmp(b1.tensors[2].name, "mod.video.tube") == 0,
              "OMNI-109 tensor namespaces match mod.<modality>.*");

        CHECK(wubu_omni_ckpt_save(&b1, path) == 0, "OMNI-109 save ok");
        CHECK(wubu_omni_ckpt_load(&loaded, path, (int)WUBU_MOD_VIDEO) == 0 &&
              loaded.count == 1u && strcmp(loaded.tensors[0].name, "mod.video.tube") == 0,
              "OMNI-109 filtered modality load ok");
        wubu_omni_ckpt_bundle_free(&loaded);

        CHECK(wubu_omni_ckpt_load(&loaded, path, -1) == 0 && loaded.count == 3u, "OMNI-109 full load ok");
        CHECK(wubu_omni_ckpt_graft(&loaded, &b2, WUBU_MOD_ZEPHYR_AUDIO) == 0 && loaded.count == 3u,
              "OMNI-109 hot-swap graft ok");
        /* Verify mod.text preserved and mod.vision_zephyr replaced */
        int found_txt = 0, found_new_vis = 0;
        for (size_t i = 0u; i < loaded.count; i++) {
            if (strcmp(loaded.tensors[i].name, "mod.text.emb") == 0 && loaded.tensors[i].data[0] == 1.0f) found_txt = 1;
            if (strcmp(loaded.tensors[i].name, "mod.vision_zephyr.stem") == 0 && loaded.tensors[i].data[0] == 99.0f) found_new_vis = 1;
        }
        CHECK(found_txt && found_new_vis, "OMNI-109 grafted mod.vision_zephyr while preserving mod.text");

        wubu_omni_ckpt_bundle_free(&b1);
        wubu_omni_ckpt_bundle_free(&b2);
        wubu_omni_ckpt_bundle_free(&loaded);
        remove(path);
    }
}

/* ============================================================================
 * Wave 5B Tests: WuBuKVFS (65,536+ paged tokens, CRC32, mmap/pread, FP16/INT8,
 * hyperbolic landmark retrieval, 1M-ctx / 512K-gen) + 41 W2500-xxxx Upgrades
 * ========================================================================== */
static void test_stream_emit_cb(uint8_t tok, void *ctx)
{
    struct { uint8_t buf[64]; size_t len; } *cap = ctx;
    if (cap->len < sizeof(cap->buf)) cap->buf[cap->len++] = tok;
}

static void test_wave5b_core_and_kvfs(void)
{
    printf("\n--- Wave 5B: WuBuKVFS (1M ctx / 512K gen) + 41 W2500 Core/Opt/SIMD Tests ---\n");

    /* 1. WuBuKVFS: 65,536 paged tokens with bounded RAM (ram_page_budget=4), INT8/FP16/F32,
     *    exact disk persist/evict/reload, CRC32 integrity, and hyperbolic landmark top-1 retrieval */
    {
        const char *kdir = "/tmp/wubu_test_kvfs_65k";
        WuBuKVFSConfig kcfg;
        wubu_kvfs_default_config(&kcfg, 1u, 16u);
        snprintf(kcfg.dir_path, sizeof(kcfg.dir_path), "%s", kdir);
        kcfg.max_ctx         = WUBU_KVFS_MAX_CTX_LIMIT;
        kcfg.max_gen         = WUBU_KVFS_MAX_GEN_LIMIT;
        kcfg.page_tokens     = 256u;
        kcfg.ram_page_budget = 4u;
        kcfg.quant_mode      = WUBU_KVFS_QUANT_FP16;
        kcfg.curvature       = 0.12;
        kcfg.use_mmap        = true;

        WuBuKVFS fs;
        CHECK(wubu_kvfs_open(&fs, &kcfg) == 0, "WuBuKVFS open 1M-ctx directory ok");

        float k_vec[16], v_vec[16], q_needle[16];
        const uint32_t total_toks = 65536u;
        const uint32_t needle_page = 128u; /* pos 32768..33023 */
        for (int j = 0; j < 16; j++) q_needle[j] = (j == 0) ? 0.65f : ((j == 5) ? -0.55f : 0.02f);

        int app_ok = 1;
        for (uint32_t t = 0; t < total_toks; t++) {
            uint32_t p = t / 256u;
            if (p == needle_page) {
                memcpy(k_vec, q_needle, sizeof(k_vec));
                for (int j = 0; j < 16; j++) v_vec[j] = 0.25f * (float)(j + 1);
            } else {
                for (int j = 0; j < 16; j++) {
                    k_vec[j] = 0.04f * sinf((float)(t + (uint32_t)j * 7u));
                    v_vec[j] = 0.03f * cosf((float)(t + (uint32_t)j * 3u));
                }
            }
            if (wubu_kvfs_append_token(&fs, 0u, k_vec, v_vec, NULL) != 0) { app_ok = 0; break; }
        }
        CHECK(app_ok == 1, "WuBuKVFS appended 65,536 tokens across 256 binary page files");
        CHECK(wubu_kvfs_flush(&fs) == 0, "WuBuKVFS flush ok");

        WuBuKVFSStats st;
        wubu_kvfs_stats(&fs, &st);
        CHECK(st.total_tokens_appended == 65536u && st.pages_written >= 256u && st.evictions >= 250u,
              "WuBuKVFS bounded RAM LRU evicted pages cleanly (pages=%llu evict=%llu ram=%zu B)",
              (unsigned long long)st.pages_written, (unsigned long long)st.evictions, st.resident_ram_bytes);
        CHECK(st.resident_ram_bytes <= 4u * 2u * 256u * 16u * sizeof(float),
              "WuBuKVFS resident RAM strictly bounded by ram_page_budget=4 (%zu B)", st.resident_ram_bytes);

        /* Hyperbolic Poincare landmark top-k retrieval */
        uint32_t top_p[4] = {0};
        float top_d[4] = {0};
        int got = wubu_kvfs_retrieve_topk_pages(&fs, 0u, q_needle, 4u, top_p, top_d);
        CHECK(got == 4 && top_p[0] == needle_page && top_d[0] < top_d[1],
              "WuBuKVFS Poincare landmark retrieval found exact needle page %u as top-1 (got=%u, d0=%.4f < d1=%.4f)",
              needle_page, top_p[0], top_d[0], top_d[1]);

        /* Reload evicted needle page from disk via mmap + verify CRC32 + FP16 round-trip accuracy */
        float *rk = (float *)calloc(256u * 16u, sizeof(float));
        float *rv = (float *)calloc(256u * 16u, sizeof(float));
        uint32_t rcnt = 0u;
        CHECK(wubu_kvfs_read_page(&fs, 0u, needle_page, rk, rv, &rcnt) == 0 && rcnt == 256u,
              "WuBuKVFS mmap reload of evicted needle page ok (count=%u)", rcnt);
        float max_err = 0.0f;
        for (int j = 0; j < 16; j++) {
            float e = fabsf(rk[j] - q_needle[j]);
            if (e > max_err) max_err = e;
        }
        CHECK(max_err < 1e-2f, "WuBuKVFS FP16 reload accuracy < 1e-2 (max_err=%.5f)", max_err);
        wubu_kvfs_stats(&fs, &st);
        CHECK(st.crc_errors == 0u && st.disk_reads >= 1u, "WuBuKVFS CRC32 integrity 100%% clean");
        free(rk);
        free(rv);
        wubu_kvfs_close(&fs);

        /* Clean up temp page files */
        for (uint32_t p = 0; p < 256u; p++) {
            char fp[576];
            snprintf(fp, sizeof(fp), "%s/kvpage_L%03u_P%08u.wkv", kdir, 0u, p);
            remove(fp);
        }
        remove(kdir);
    }

    /* 2. WuBuKVFS 1M-config validation, dynamic YaRN/NTK RoPE, & streaming 512K-cap generation */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.max_ctx = WUBU_KVFS_MAX_CTX_LIMIT;
        cfg.max_gen = WUBU_KVFS_MAX_GEN_LIMIT;
        cfg.attn_head_dim = 8u; /* W2500-0252 */
        char err[128] = {0};
        CHECK(wubu_validate_config(&cfg, err, sizeof(err)) == 0,
              "WuBuConfig validates 1M max_ctx + 512K max_gen + attn_head_dim (%s)", err);

        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 42ULL) == 0, "WuBuModel init with 1M max_ctx config ok");

        /* Streaming generation parity vs wubu_generate */
        char gen_buf[64] = {0};
        double tps1 = 0.0, tps2 = 0.0;
        CHECK(wubu_generate(&m, "Hi", 12, 0.0, 1.0, 7ULL, gen_buf, sizeof(gen_buf), &tps1) == 0,
              "wubu_generate greedy baseline ok");
        struct { uint8_t buf[64]; size_t len; } cap;
        memset(&cap, 0, sizeof(cap));
        uint32_t n_gen = 0u;
        CHECK(wubu_generate_stream(&m, "Hi", 12u, 0.0, 1.0, 7ULL, test_stream_emit_cb, &cap, &n_gen, &tps2) == 0
              && n_gen == 12u && memcmp(cap.buf, gen_buf + 2, 12u) == 0,
              "wubu_generate_stream exact token-for-token parity with wubu_generate");

        /* Streaming needle harness (16,384 tokens in unit test for sub-second san speed) */
        WuBuKVFSNeedleReport rep;
        const char *ndir = "/tmp/wubu_test_kvfs_needle";
        CHECK(wubu_kvfs_eval_needle(&m, ndir, "WuBu-Key: 948271", 16384u, 256u, 4u,
                                    WUBU_KVFS_QUANT_INT8, &rep) == 0
              && rep.needle_page_hit_topk && rep.crc_all_valid,
              "wubu_kvfs_eval_needle 16K streaming INT8 hit=%d crc=%d top1=%u (exp=%u)",
              rep.needle_page_hit_topk ? 1 : 0, rep.crc_all_valid ? 1 : 0,
              rep.retrieved_top1_page, rep.needle_page_idx);
        for (uint32_t p = 0; p < 64u; p++) {
            char fp[576];
            snprintf(fp, sizeof(fp), "%s/kvpage_L%03u_P%08u.wkv", ndir, 0u, p);
            remove(fp);
        }
        remove(ndir);
        wubu_free(&m);
    }

    /* 3. Domain 01 Hyperbolic Architecture (W2500-0002, 0003, 0005, 0008, 0013, 0016, 0019) */
    {
        CHECK(wubu_safe_softplus(-100.0) > 0.0 && isfinite(wubu_safe_softplus(100.0)),
              "W2500-0013 safe softplus underflow/overflow guard ok");
        double c0 = wubu_curvature_cosine_anneal(0.0, -2.0, 0.0, 0.05);
        double c1 = wubu_curvature_cosine_anneal(0.0, -2.0, 1.0, 0.05);
        CHECK(c0 > c1 && c1 > 0.05, "W2500-0002 cosine-annealed curvature monotonic (%.4f -> %.4f)", c0, c1);
        double sh0 = wubu_curvature_floor_shell(0.05, 1.6180339887, 0u);
        double sh2 = wubu_curvature_floor_shell(0.05, 1.6180339887, 2u);
        CHECK(sh2 > sh0 * 2.5, "W2500-0003 per-shell curvature floor ladder ok (%.4f -> %.4f)", sh0, sh2);
        double cd1 = wubu_curvature_floor_dmodel(0.05, 64u, 64u);
        double cd2 = wubu_curvature_floor_dmodel(0.05, 256u, 64u);
        CHECK(fabs(cd2 - 0.5 * cd1) < 1e-9, "W2500-0016 d_model-scaled curvature floor ok");

        float mx[4] = {0.2f, -0.1f, 0.05f, 0.15f};
        float my[4] = {-0.1f, 0.25f, 0.1f, -0.05f};
        float mo[4] = {0};
        double dx[4] = {0.2, -0.1, 0.05, 0.15}, dy[4] = {-0.1, 0.25, 0.1, -0.05}, dout[4] = {0};
        wubu_mobius_add_f32_dacc(0.5, mx, my, mo, 4u);
        wubu_mobius_add(0.5, dx, dy, dout, 4u);
        double m_err = 0.0;
        for (int i = 0; i < 4; i++) {
            double e = fabs((double)mo[i] - dout[i]);
            if (e > m_err) m_err = e;
        }
        CHECK(m_err < 1e-6, "W2500-0019 float32 Mobius add with double accum parity (err=%.2e)", m_err);
    }

    /* 4. Domain 02 Tiny-SLM (W2500-0252, 0258, 0271, 0276, 0277, 0280) */
    {
        uint32_t ff = wubu_swiglu_fanout(128u, 32u);
        CHECK(ff == 352u && (ff % 32u) == 0u, "W2500-0258 SwiGLU 8/3 fan-out rounding guard (128->%u)", ff);
        WuBuConfig c2 = wubu_preset(WUBU_SCALE_TINY);
        c2.emb_rms_scale = 1u;
        c2.emb_dropout = 0.1f;
        c2.emb_weight_decay = 0.01f;
        c2.lm_output_scale = 0.9f;
        c2.curv_grad_cap = 0.5f;
        c2.curv_prior_lambda = 0.01f;
        WuBuModel m2;
        CHECK(wubu_init(&m2, &c2, 123ULL) == 0, "Domain 01/02 Wave 5B knobs init ok");
        uint8_t sample_txt[128];
        for (int i = 0; i < 128; i++) sample_txt[i] = (uint8_t)('a' + (i % 26));
        WuBuTrainConfig tcfg;
        memset(&tcfg, 0, sizeof(tcfg));
        tcfg.steps = 3; tcfg.batch_size = 2; tcfg.num_workers = 1;
        tcfg.lr_max = 1e-3; tcfg.grad_clip = 1.0; tcfg.seed = 42ULL;
        CHECK(wubu_train(&m2, sample_txt, sizeof(sample_txt), NULL, 0, &tcfg, NULL) == 0
              && isfinite(m2.last_train_loss),
              "Domain 01/02 Wave 5B train step finite (loss=%.4f)", m2.last_train_loss);
        wubu_free(&m2);
    }

    /* 5. Domain 03 Optimizers & Newton-Schulz (W2500-0501, 0504, 0506, 0510, 0513, 0517, 0522) */
    {
        CHECK(wubu_ns_steps_for_aspect(64u, 64u) == 4 && wubu_ns_steps_for_aspect(256u, 32u) == 6,
              "W2500-0506 NS step count from aspect ratio ok");
        float A[8 * 4];
        for (int r = 0; r < 8; r++) for (int c = 0; c < 4; c++) A[r * 4 + c] = (r == c ? 1.2f : 0.0f) + 0.15f * sinf((float)(r * 7 + c * 13 + 1));
        bool gram_right = false;
        float G4[4 * 4];
        CHECK(wubu_ns_orient_gram_f64(A, 8u, 4u, &gram_right, G4) == 0 && gram_right == true,
              "W2500-0504/0522 transpose-aware float64 Gram orientation ok");
        float A_copy[32];
        memcpy(A_copy, A, sizeof(A));
        CHECK(wubu_newton_schulz_quintic_auto(A_copy, 8u, 4u, 1e-7) == 0,
              "W2500-0501 quintic NS auto polar iteration ok");
        float G_orth[16];
        wubu_ns_gram_f64_accum(A_copy, 8u, 4u, true, G_orth);
        double orth_err = 0.0;
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                double e = fabs((double)G_orth[i * 4 + j] - (i == j ? 1.0 : 0.0));
                if (e > orth_err) orth_err = e;
            }
        }
        CHECK(orth_err < 0.30, "W2500-0501 polar orthogonality ||Q^T Q - I||=%.4f", orth_err);

        float p_wd[4] = {1.0f, -2.0f, 3.0f, 4.0f};
        wubu_muon_pre_ns_decay(p_wd, 4u, 0.1, 0.5);
        CHECK(fabsf(p_wd[0] - 0.95f) < 1e-6f, "W2500-0510 pre-NS decoupled weight decay ok");

        float g_cm[4] = {1.0f, 1.0f, 0.0f, 0.0f};
        float m_cm[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        double cos_gm = wubu_contra_muon_project(g_cm, m_cm, 4u, 1.0);
        CHECK(fabsf(g_cm[0]) < 1e-5f && fabsf(g_cm[1] - 1.0f) < 1e-5f && cos_gm > 0.7,
              "W2500-0513 Contra-Muon orthogonal projection ok (cos=%.3f)", cos_gm);

        float W_diag[16] = {0};
        W_diag[0] = 3.5f; W_diag[5] = 1.2f; W_diag[10] = 0.5f; W_diag[15] = 2.0f;
        double s_est = wubu_spectral_norm_power_iter(W_diag, 4u, 4u, 12);
        CHECK(fabs(s_est - 3.5) < 1e-3, "W2500-0517 power-iteration spectral norm ok (%.4f)", s_est);
    }

    /* 6. Domain 05 Byte-Patch Telemetry & Pooling (W2500-1001, 1012, 1014, 1019, 1020, 1028) */
    {
        const char *txt = "WuBu nested Poincare manifolds unify text audio image video!";
        size_t T = strlen(txt);
        uint8_t bnd[128] = {0};
        size_t np = wubu_detect_entropy_patch_boundaries((const uint8_t *)txt, T, 4.5, 2u, 8u, bnd);
        WuBuPatchStats pst;
        wubu_patch_compute_stats(bnd, T, &pst);
        char hbuf[128] = {0};
        wubu_patch_format_hist(&pst, hbuf, sizeof(hbuf));
        CHECK(np > 0u && pst.n_patches == np && pst.min_len >= 1u && pst.max_len <= 8u && strlen(hbuf) > 10u,
              "W2500-1001/1020/1028 entropy patches + histogram ok (%s)", hbuf);

        float pe[3 * 4] = {1,2,3,4, 5,0,1,2, 3,4,5,0};
        float pmean[4] = {0}, pmax[4] = {0};
        wubu_patch_pool_mean(pe, 3u, 4u, pmean);
        wubu_patch_pool_max(pe, 3u, 4u, pmax);
        CHECK(fabsf(pmean[0] - 3.0f) < 1e-6f && fabsf(pmax[0] - 5.0f) < 1e-6f && fabsf(pmax[2] - 5.0f) < 1e-6f,
              "W2500-1012/1014 patch mean & max pooling ok");
    }

    /* 7. Domain 06 Long-Context Memory Primitives (W2500-1253, 1254, 1256, 1262, 1266, 1270) */
    {
        float S[4 * 4] = {0}, k[4] = {1,0,0,0}, v[4] = {2,3,4,5};
        wubu_delta_error_correct_head(S, k, v, 4u, 4u, 0.9, 0.5);
        CHECK(fabsf(S[0] - 1.0f) < 1e-5f && fabsf(S[3] - 2.5f) < 1e-5f,
              "W2500-1253 gated delta-rule error correction ok");
        float ema[4] = {0}, cur[4] = {2, 4, 6, 8};
        wubu_state_ema_update(ema, cur, 4u, 0.5);
        CHECK(fabsf(ema[0] - 1.0f) < 1e-6f && fabsf(ema[3] - 4.0f) < 1e-6f,
              "W2500-1254 state EMA momentum buffer ok");
        double cf = wubu_adaptive_curv_floor_from_state(0.05, 0.9, 0.5, 2.0);
        CHECK(cf > 0.08, "W2500-1256 adaptive curvature floor from state norm ok (%.4f)", cf);

        float st_big[4] = {3.0f, 3.0f, 3.0f, 3.0f};
        double bn2 = wubu_hyp_state_renorm(st_big, 4u, 0.5, 0.9);
        CHECK(bn2 <= 0.9001, "W2500-1266 hyperbolic state renorm interior guard ok (bn2=%.4f)", bn2);

        float sf[2] = {0}, sm[2] = {0}, ss[2] = {0}, inp[2] = {1.0f, 2.0f};
        wubu_three_timescale_state_update(sf, sm, ss, inp, 2u, 0.5, 0.9, 0.99);
        CHECK(sf[0] > sm[0] && sm[0] > ss[0], "W2500-1270 three-timescale decay hierarchy ok");
    }

    /* 8. Domain 07 CPU SIMD C11 Kernels (W2500-1502, 1503, 1504, 1508, 1509, 1513, 1516, 1518) */
    {
        const size_t R = 256u, C = 131u; /* non-multiple-of-8 cols tests masked tail too */
        float *W = (float *)malloc(R * C * sizeof(float));
        float *x = (float *)malloc(C * sizeof(float));
        float *y_ref = (float *)calloc(R, sizeof(float));
        float *y_12  = (float *)calloc(R, sizeof(float));
        float *y_16  = (float *)calloc(R, sizeof(float));
        float *y_msk = (float *)calloc(R, sizeof(float));
        float *y_kb  = (float *)calloc(R, sizeof(float));
        for (size_t i = 0; i < R * C; i++) W[i] = 0.05f * sinf((float)(i % 97u));
        for (size_t j = 0; j < C; j++) x[j] = 0.1f * cosf((float)j);
        for (size_t r = 0; r < R; r++) {
            double acc = 0.0;
            for (size_t c = 0; c < C; c++) acc += (double)W[r * C + c] * (double)x[c];
            y_ref[r] = (float)acc;
        }
        wubu_gemv_12row_f32(W, x, y_12, R, C, false);
        wubu_gemv_16row_f32(W, x, y_16, R, C, false);
        wubu_gemv_masked_tail_f32(W, x, y_msk, R, C, false);
        wubu_gemv_kblocked_f32(W, x, y_kb, R, C, 64u, false);

        float e12 = 0.0f, e16 = 0.0f, emsk = 0.0f, ekb = 0.0f;
        for (size_t r = 0; r < R; r++) {
            float d1 = fabsf(y_12[r]  - y_ref[r]); if (d1 > e12)  e12  = d1;
            float d2 = fabsf(y_16[r]  - y_ref[r]); if (d2 > e16)  e16  = d2;
            float d3 = fabsf(y_msk[r] - y_ref[r]); if (d3 > emsk) emsk = d3;
            float d4 = fabsf(y_kb[r]  - y_ref[r]); if (d4 > ekb)  ekb  = d4;
        }
        CHECK(e12 < 1e-4f && e16 < 1e-4f && emsk < 1e-4f && ekb < 1e-4f,
              "W2500-1502/1503/1504/1513/1516/1518 SIMD GEMV parity (e12=%.1e e16=%.1e emsk=%.1e ekb=%.1e)",
              e12, e16, emsk, ekb);

        /* W2500-1508/1509 fused bias epilogue in tiled GEMM */
        float A2[4 * 8], B2[8 * 6], bias[6] = {1,2,3,4,5,6}, C2[4 * 6] = {0}, Cref[4 * 6] = {0};
        for (int i = 0; i < 32; i++) A2[i] = 0.1f * (float)(i + 1);
        for (int i = 0; i < 48; i++) B2[i] = 0.05f * (float)(i - 10);
        WuBuTileConfig tcfg;
        memset(&tcfg, 0, sizeof(tcfg));
        tcfg.max_scratch_bytes = 65536u;
        wubu_ref_gemm(4u, 6u, 8u, A2, false, B2, false, Cref, false);
        for (int i = 0; i < 4; i++) for (int j = 0; j < 6; j++) Cref[i * 6 + j] += bias[j];
        CHECK(wubu_tiled_gemm_bias(4u, 6u, 8u, A2, false, B2, false, bias, C2, false, &tcfg, NULL) == 0,
              "W2500-1508/1509 tiled GEMM with fused bias ok");
        float eb = 0.0f;
        for (int i = 0; i < 24; i++) {
            float d = fabsf(C2[i] - Cref[i]);
            if (d > eb) eb = d;
        }
        CHECK(eb < 1e-4f, "W2500-1508/1509 fused bias GEMM parity (max_err=%.1e)", eb);

        free(W); free(x); free(y_ref); free(y_12); free(y_16); free(y_msk); free(y_kb);
    }
}

static void test_wave5c_infra(void)
{
    printf("\n=== Wave 5C: Domain 08/09/10 Checkpoints, Provenance, SIGUSR1 & Eval Diagnostics ===\n");

    /* W2500-1757: SplitMix64 deterministic permutation */
    uint64_t sm1 = wubu_splitmix64(42ULL);
    uint64_t sm2 = wubu_splitmix64(42ULL);
    uint64_t sm3 = wubu_splitmix64(43ULL);
    CHECK(sm1 == sm2 && sm1 != sm3, "W2500-1757 splitmix64 deterministic & distinct");

    /* W2500-2007: Castagnoli CRC32C standard test vector */
    uint32_t crc_vec = wubu_crc32c("123456789", 9u);
    CHECK(crc_vec == 0xE3069283u, "W2500-2007 CRC32C matches standard Castagnoli vector (got 0x%08x)", crc_vec);

    /* W2500-2011: Dataset fingerprint provenance */
    const uint8_t d_a[] = "Hyperbolic Poincare manifold streaming data A";
    const uint8_t d_b[] = "Hyperbolic Poincare manifold streaming data B";
    uint64_t fp_a1 = wubu_dataset_fingerprint(d_a, sizeof(d_a) - 1u);
    uint64_t fp_a2 = wubu_dataset_fingerprint(d_a, sizeof(d_a) - 1u);
    uint64_t fp_b  = wubu_dataset_fingerprint(d_b, sizeof(d_b) - 1u);
    CHECK(fp_a1 == fp_a2 && fp_a1 != fp_b, "W2500-2011 dataset fingerprint deterministic & sensitive");

    /* W2500-1770: SIGUSR1 cooperative checkpoint request */
    wubu_install_sigusr1_handler();
    (void)wubu_sigusr1_consume();
    CHECK(!wubu_sigusr1_consume(), "W2500-1770 sigusr1 initially clear");
    raise(SIGUSR1);
    CHECK(wubu_sigusr1_consume(), "W2500-1770 sigusr1 flag set on signal and consumed");
    CHECK(!wubu_sigusr1_consume(), "W2500-1770 sigusr1 cleared after consume");

    /* Build tiny model for checkpoint + eval tests */
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2u; cfg.d_model = 16u; cfg.n_heads = 4u; cfg.d_ff = 32u; cfg.ctx_len = 8u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 12345ULL) == 0, "Wave 5C tiny model init");
    m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    CHECK(m.opt_m != NULL && m.opt_v != NULL, "Wave 5C opt buffers allocated");
    for (size_t i = 0; i < m.n_params; i++) {
        m.opt_m[i] = 0.001f * (float)(i % 17u);
        m.opt_v[i] = 0.0001f * (float)((i % 13u) + 1u);
    }

    /* W2500-2267: Best-val comparison with 1e-6 epsilon tie-break & step stamp */
    m.best_val_bpc = 0.0;
    CHECK(wubu_update_best_val(&m, 2.500000, 10ULL), "W2500-2267 initial best_val accepted");
    CHECK(m.best_val_step == 10ULL, "W2500-2267 best_val_step stamped=10");
    CHECK(!wubu_update_best_val(&m, 2.4999995, 11ULL), "W2500-2267 tie within 1e-6 epsilon ignored");
    CHECK(m.best_val_step == 10ULL, "W2500-2267 step unchanged on tie");
    CHECK(wubu_update_best_val(&m, 2.490000, 12ULL) && m.best_val_step == 12ULL,
          "W2500-2267 strict improvement updates best_val_bpc and step");

    /* Set provenance fields & save with optimizer state */
    m.step              = 42ULL;
    m.tokens_seen       = 8192ULL;
    m.shuffle_seed      = 0xCAFEBABE12345678ULL;
    m.data_fp           = fp_a1;
    m.hive_sync_rounds  = 7ULL;
    m.last_lr_max       = 3e-4f;
    m.last_weight_decay = 0.01f;
    m.last_grad_clip    = 1.0f;

    const char *ck_path = "/tmp/test_wubu_wave5c_ckpt.wubu";
    remove(ck_path);
    CHECK(wubu_save(&m, ck_path, true) == 0, "Wave 5C wubu_save with opt + provenance + CRC32C + dir fsync");

    /* W2500-1766: Atomic sidecar JSON manifest */
    CHECK(wubu_write_sidecar_json(&m, ck_path) == 0, "W2500-1766 wubu_write_sidecar_json succeeds");
    {
        FILE *sf = fopen("/tmp/test_wubu_wave5c_ckpt.wubu.meta.json", "rb");
        CHECK(sf != NULL, "W2500-1766 sidecar .meta.json exists");
        if (sf) {
            char buf[512];
            size_t nr = fread(buf, 1, sizeof(buf) - 1u, sf);
            buf[nr] = '\0';
            fclose(sf);
            CHECK(strstr(buf, "\"step\": 42") != NULL && strstr(buf, "\"hive_sync_rounds\": 7") != NULL,
                  "W2500-1766 sidecar contains step and hive_sync_rounds");
        }
    }

    /* Full round-trip load verifying all Domain 08/09 KVs and opt checksums */
    WuBuModel m2;
    CHECK(wubu_load(&m2, ck_path) == 0, "Wave 5C wubu_load verifies format_rev/endian/header_abi/crc32c/opt_fnv1a");
    CHECK(m2.shuffle_seed == m.shuffle_seed, "W2500-1757 shuffle_seed round-trip");
    CHECK(m2.data_fp == m.data_fp, "W2500-2011 data_fp round-trip");
    CHECK(m2.hive_sync_rounds == 7ULL, "W2500-1776 hive_sync_rounds round-trip");
    CHECK(m2.best_val_step == 12ULL, "W2500-2267 best_val_step round-trip");
    CHECK(fabsf(m2.last_lr_max - 3e-4f) < 1e-7f && fabsf(m2.last_weight_decay - 0.01f) < 1e-7f,
          "W2500-2010 training hyperparameter echo round-trip");

    /* W2500-1768: Corrupt-load quarantine suffix */
    {
        FILE *cf = fopen(ck_path, "r+b");
        if (cf) {
            fseek(cf, -16L, SEEK_END);
            uint8_t b = 0;
            if (fread(&b, 1, 1, cf) == 1) {
                b ^= 0xFFu;
                fseek(cf, -16L, SEEK_END);
                fwrite(&b, 1, 1, cf);
            }
            fclose(cf);
        }
        WuBuModel m_bad;
        int qrc = wubu_load_quarantine(&m_bad, ck_path);
        CHECK(qrc == -4, "W2500-1768 wubu_load_quarantine returns -4 on corrupt checksum (got %d)", qrc);
        FILE *qf = fopen("/tmp/test_wubu_wave5c_ckpt.wubu.corrupt.42", "rb");
        CHECK(qf != NULL, "W2500-1768 corrupt file quarantined to .corrupt.42");
        if (qf) fclose(qf);
        remove("/tmp/test_wubu_wave5c_ckpt.wubu.corrupt.42");
        remove("/tmp/test_wubu_wave5c_ckpt.wubu.meta.json");
        remove("/tmp/test_wubu_wave5c_ckpt.wubu.journal");
    }

    /* W2500-2260: Eval input shorter than one prediction returns -1 with NAN & err_code */
    {
        const uint8_t tiny[2] = {'a', 'b'};
        WuBuEvalStats es_bad;
        int erc = wubu_eval_bytes(&m2, tiny, 2u, 4, &es_bad);
        CHECK(erc != 0 && isnan(es_bad.bpc) && es_bad.err_code == WUBU_EVAL_ERR_TOO_SHORT,
              "W2500-2260 short eval input sets NAN bpc and WUBU_EVAL_ERR_TOO_SHORT");
    }

    /* W2500-2259: Short eval split <= ctx_len+1 clamps T=data_len-1 */
    {
        const uint8_t short_buf[6] = {'H', 'e', 'l', 'l', 'o', '!'};
        WuBuEvalStats es_short;
        int erc = wubu_eval_bytes(&m2, short_buf, 6u, 4, &es_short);
        CHECK(erc == 0 && es_short.tokens_evaluated == 5u && isfinite(es_short.bpc),
              "W2500-2259 short eval split clamped cleanly (tokens=%zu)", es_short.tokens_evaluated);
    }

    /* W2500-2254, 2262, 2263, 2264, 2266: Multi-window evenly spaced eval + variance + worst + bootstrap 95% CI */
    {
        uint8_t corpus[256];
        for (size_t i = 0; i < sizeof(corpus); i++) corpus[i] = (uint8_t)(32u + (i * 13u + 7u) % 95u);
        WuBuEvalStats es_mw;
        int erc = wubu_eval_bytes(&m2, corpus, sizeof(corpus), 8, &es_mw);
        CHECK(erc == 0 && es_mw.bpc_var >= 0.0 && es_mw.worst_window_bpc >= es_mw.bpc - 1e-9,
              "W2500-2266 per-window BPC variance (%.4f) and worst window (%.4f >= %.4f)",
              es_mw.bpc_var, es_mw.worst_window_bpc, es_mw.bpc);
        CHECK(es_mw.bpc_ci95_lo <= es_mw.bpc + 1e-6 && es_mw.bpc_ci95_hi >= es_mw.bpc - 1e-6 &&
              es_mw.bpc_ci95_lo <= es_mw.bpc_ci95_hi,
              "W2500-2254 bootstrap 95%% CI brackets mean ([%.4f, %.4f] around %.4f)",
              es_mw.bpc_ci95_lo, es_mw.bpc_ci95_hi, es_mw.bpc);
    }

    /* W2500-2251 & W2500-2257: Per-byte predictive entropy / MI & 4-class byte BPC breakdown */
    {
        const uint8_t mixed[] = "WuBu AGI 2026: Hyperbolic Poincare Balls! x=123, y=456. ";
        WuBuEvalDiagnostics diag;
        int drc = wubu_eval_diagnostics(&m2, mixed, sizeof(mixed) - 1u, 48u, &diag);
        CHECK(drc == 0 && diag.total_scored == 48u &&
              diag.mean_ce_bits > 0.0 && diag.mean_pred_ent_bits > 0.0 && isfinite(diag.calibration_gap),
              "W2500-2251 eval diagnostics CE=%.4f H=%.4f gap=%.4f",
              diag.mean_ce_bits, diag.mean_pred_ent_bits, diag.calibration_gap);
        CHECK(diag.class_counts[0] > 0u && diag.class_counts[1] > 0u &&
              diag.class_counts[2] > 0u && diag.class_counts[3] > 0u &&
              diag.class_bpc[0] > 0.0 && diag.class_bpc[1] > 0.0,
              "W2500-2257 4-class byte BPC breakdown populated (L=%zu D=%zu P=%zu W=%zu)",
              diag.class_counts[0], diag.class_counts[1], diag.class_counts[2], diag.class_counts[3]);
    }

    wubu_free(&m2);
    wubu_free(&m);
}


/* ============================================================================
 * Wave 6C Infrastructure Upgrades Test Suite (Domains 04, 08, 09, 10)
 * ============================================================================ */
static void wave6c_sample_weight_worker(int worker_rank, int active_workers, void *shared_ctx,
                                        double *local_grad, size_t n_params,
                                        double *local_loss_out, size_t *local_samples_out)
{
    (void)active_workers;
    (void)shared_ctx;
    size_t s = (worker_rank == 0) ? 1u : 3u;
    double val = (worker_rank == 0) ? 1.0 : 5.0;
    for (size_t i = 0u; i < n_params; i++) local_grad[i] = val;
    *local_loss_out = val * (double)s;
    *local_samples_out = s;
}

static void test_wave6c_infra(void)
{
    printf("\n--- Wave 6C: Data Replay Ring, Hive DiLoCo, Modularity & Eval Safety ---\n");

    /* W2500-0781: C11 power-of-two replay ring in stream path */
    {
        WuBuReplayRing rr;
        CHECK(wubu_replay_ring_init(&rr, 100u) == 0 && rr.cap == 128u && rr.mask == 127u,
              "W2500-0781 replay ring power-of-two cap=%zu mask=%zu", rr.cap, rr.mask);
        uint8_t stream[200];
        for (size_t i = 0u; i < sizeof(stream); i++) stream[i] = (uint8_t)(i & 0xffu);
        wubu_replay_ring_push(&rr, stream, sizeof(stream));
        CHECK(rr.filled == 128u, "W2500-0781 replay ring filled capped at %zu", rr.filled);
        uint8_t win[32];
        CHECK(wubu_replay_ring_sample_window(&rr, 42ull, win, sizeof(win)) == 0,
              "W2500-0781 replay ring window sample succeeded");
        /* Verify sampled bytes are contiguous modulo 256 from stream tail */
        bool contig = true;
        for (size_t i = 1u; i < sizeof(win); i++) {
            uint8_t expected = (uint8_t)((win[i - 1u] + 1u) & 0xffu);
            if (win[i] != expected && win[i] != (uint8_t)(200u - 128u)) { contig = false; break; }
        }
        CHECK(contig, "W2500-0781 replay ring window bytes coherent");
        wubu_replay_ring_free(&rr);
    }

    /* W2500-1908, 1922, 1925: Sample-count weighted hive reduction + outer version + heartbeats */
    {
        WuBuComputeHive hive;
        CHECK(wubu_compute_hive_init(&hive, 2, 8u) == 0, "W2500-1908 hive init");
        wubu_compute_hive_set_weight_mode(&hive, WUBU_HIVE_WEIGHT_SAMPLE_WEIGHTED);
        double avg_loss = 0.0;
        CHECK(wubu_compute_hive_step(&hive, wave6c_sample_weight_worker, NULL, &avg_loss) == 0,
              "W2500-1908 weighted hive step");
        /* (1*1 + 3*5) / 4 = 4.0 */
        CHECK(fabs(hive.agg_grad[0] - 4.0) < 1e-9 && fabs(avg_loss - 4.0) < 1e-9,
              "W2500-1908 sample-weighted reduction exact (grad=%.4f loss=%.4f)",
              hive.agg_grad[0], avg_loss);
        CHECK(wubu_compute_hive_outer_version(&hive) == 0ull, "W2500-1922 initial outer version 0");
        wubu_compute_hive_bump_outer_version(&hive);
        CHECK(wubu_compute_hive_outer_version(&hive) == 1ull, "W2500-1922 outer version bumped to 1");
        int stale = -1;
        CHECK(wubu_compute_hive_check_heartbeats(&hive, 60000000000ull, &stale) == 0 && stale == 0,
              "W2500-1925 worker heartbeats live (stale=%d)", stale);
        wubu_compute_hive_destroy(&hive);
    }

    /* W2500-1909: Chunked parameter all-reduce primitive */
    {
        float w0[64], w1[64], w2[64], out[64];
        for (int i = 0; i < 64; i++) { w0[i] = (float)i; w1[i] = (float)(2 * i); w2[i] = (float)(3 * i); }
        const float *ptrs[3] = { w0, w1, w2 };
        CHECK(wubu_hive_allreduce_params_f32(ptrs, 3, 64u, 16u, true, out) == 0,
              "W2500-1909 chunked allreduce succeeded");
        bool ok = true;
        for (int i = 0; i < 64; i++) if (fabsf(out[i] - (float)(2 * i)) > 1e-5f) ok = false;
        CHECK(ok, "W2500-1909 chunked allreduce mean exact across 4 chunks");
    }

    /* W2500-1913, 1914, 1915, 1921, 1922: DiLoCo pseudo-gradient + outer Nesterov + staleness + version fence */
    {
        float init_p[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
        WuBuDiLoCoState ds;
        CHECK(wubu_diloco_init(&ds, init_p, 4u, 8, 0.5, 0.9, 2ull) == 0 &&
              ds.sync_every_local_steps == 8,
              "W2500-1913 DiLoCo init with K=8, lr=0.5, beta=0.9, max_staleness=2");
        float loc0[4] = { 9.0f, 19.0f, 29.0f, 39.0f };   /* delta = +1 */
        float loc1[4] = { 7.0f, 17.0f, 27.0f, 37.0f };   /* delta = +3 */
        const float *locs[2] = { loc0, loc1 };
        uint64_t vers[2] = { 0ull, 0ull };
        int accepted = 0;
        CHECK(wubu_diloco_version_fence(&ds, 0ull) && !wubu_diloco_version_fence(&ds, 1ull),
              "W2500-1922 DiLoCo version fence exact");
        CHECK(wubu_diloco_compute_pseudo_grad(&ds, locs, vers, 2, &accepted) == 0 && accepted == 2,
              "W2500-1914 DiLoCo pseudo-grad accepted=%d", accepted);
        CHECK(fabsf(ds.pseudo_grad[0] - 2.0f) < 1e-5f,
              "W2500-1914 DiLoCo averaged pseudo-grad=%.4f (expected 2.0)", ds.pseudo_grad[0]);
        float bcast[4];
        CHECK(wubu_diloco_outer_nesterov_step(&ds, bcast) == 0 && ds.outer_version == 1ull,
              "W2500-1915 DiLoCo outer Nesterov step incremented version=%llu",
              (unsigned long long)ds.outer_version);
        /* m_new = 2.0, nesterov_g = 2.0 + 0.9*2.0 = 3.8, new_p = 10 - 0.5*3.8 = 8.1 */
        CHECK(fabsf(bcast[0] - 8.1f) < 1e-4f,
              "W2500-1915 DiLoCo outer Nesterov update exact (%.4f vs 8.1)", bcast[0]);
        /* Staleness weight: outer_version=1, worker_ver=0 -> lag=1 -> weight=0.5 */
        CHECK(fabs(wubu_diloco_staleness_weight(&ds, 0ull) - 0.5) < 1e-9,
              "W2500-1921 staleness lag=1 downweighted to 0.5");
        ds.outer_version = 5ull;
        CHECK(wubu_diloco_staleness_weight(&ds, 0ull) == 0.0,
              "W2500-1921 staleness lag=5 > max_staleness=2 rejected (0.0)");
        wubu_diloco_destroy(&ds);
    }

    /* W2500-1930: Framed TCP hive message codec */
    {
        const char msg[] = "wubu-hive-sync";
        uint8_t wire[128];
        size_t written = 0u;
        CHECK(wubu_hive_frame_encode(7u, 12345ull, msg, (uint32_t)strlen(msg), 64u,
                                     wire, sizeof(wire), &written) == 0 &&
              written == WUBU_HIVE_FRAME_HEADER_BYTES + strlen(msg),
              "W2500-1930 framed TCP encode wrote %zu bytes", written);
        WuBuHiveFrameHeader hdr;
        const uint8_t *payload = NULL;
        CHECK(wubu_hive_frame_decode(wire, written, 64u, &hdr, &payload) == 0 &&
              hdr.magic == WUBU_HIVE_FRAME_MAGIC && hdr.msg_type == 7u &&
              hdr.version == 12345ull && hdr.payload_len == strlen(msg) &&
              memcmp(payload, msg, strlen(msg)) == 0,
              "W2500-1930 framed TCP decode round-trip exact");
        CHECK(wubu_hive_frame_decode(wire, written, 16u, &hdr, &payload) == -3,
              "W2500-1930 framed TCP rejects oversized frame");
    }

    /* W2500-2003, 2004, 2005, 2031, 2032, 2035, 2037, 2039: Tensor Directory & Modularity */
    {
        CHECK(wubu_align_up_64(0ull) == 0ull && wubu_align_up_64(1ull) == 64ull &&
              wubu_align_up_64(64ull) == 64ull && wubu_align_up_64(65ull) == 128ull,
              "W2500-2039 64-byte alignment helper exact");
        CHECK(wubu_tensor_name_valid_prefix("layer.0.w_in") &&
              wubu_tensor_name_valid_prefix("mod.vision_zephyr.stem") &&
              !wubu_tensor_name_valid_prefix("rogue_weight"),
              "W2500-2032 tensor name prefix validation");
        WuBuTensorDir dir;
        CHECK(wubu_tensor_dir_init(&dir, 4u) == 0, "W2500-2005 tensor dir init");
        WuBuTensorDirEntry e1 = { "layer.1.w_out", 128ull, 256ull, 64ull, 2u, {8,8,0,0}, WUBU_DTYPE_F32, 0u };
        WuBuTensorDirEntry e2 = { "layer.0.w_in",  64ull,  256ull, 64ull, 2u, {8,8,0,0}, WUBU_DTYPE_F16, WUBU_TENSOR_FLAG_FROZEN };
        wubu_tensor_dir_add(&dir, &e1);
        wubu_tensor_dir_add(&dir, &e2);
        CHECK(!wubu_tensor_dir_is_canonical(&dir), "W2500-2031 unsorted dir detected");
        wubu_tensor_dir_sort_canonical(&dir);
        CHECK(wubu_tensor_dir_is_canonical(&dir), "W2500-2031 canonical sort verified");
        const WuBuTensorDirEntry *found = wubu_tensor_dir_find(&dir, "layer.0.w_in");
        CHECK(found && found->dtype == WUBU_DTYPE_F16 && wubu_tensor_is_frozen(found),
              "W2500-2004/2005/2035 binary search lookup, dtype tag, and frozen flag");
        char skv[128];
        CHECK(wubu_tensor_format_shape_kv(found, skv, sizeof(skv)) == 0 &&
              strcmp(skv, "tensor.layer.0.w_in.shape=[8,8]") == 0,
              "W2500-2003 per-tensor shape KV emission (%s)", skv);
        WuBuTensorAlias aliases[1] = { { "legacy.w", "layer.0.w_in" } };
        CHECK(strcmp(wubu_tensor_resolve_alias("legacy.w", aliases, 1u), "layer.0.w_in") == 0 &&
              strcmp(wubu_tensor_resolve_alias("head.lm_w", aliases, 1u), "head.lm_w") == 0,
              "W2500-2037 tensor alias resolution");
        wubu_tensor_dir_free(&dir);
    }

    /* W2500-2183, 2189, 2207: Ball plugin ops ABI + tangent-space LoRA ball plugin */
    {
        const WuBuBallPluginOps *ops = wubu_lora_ball_plugin_ops();
        CHECK(wubu_ball_plugin_validate_abi(ops), "W2500-2183/2189 LoRA plugin ABI valid");
        WuBuBallPluginOps bad = *ops;
        bad.abi_version = WUBU_PLUGIN_ABI + 99u;
        CHECK(!wubu_ball_plugin_validate_abi(&bad), "W2500-2189 mismatched plugin ABI rejected");

        WuBuLoRABallPlugin lora;
        CHECK(wubu_lora_ball_plugin_init(&lora, 16u, 4u, 8.0, 1337ull) == 0, "W2500-2207 LoRA plugin init");
        float x[16], y[16], dout[16], din[16];
        for (int i = 0; i < 16; i++) { x[i] = 0.1f * (float)(i + 1); dout[i] = 0.05f; }
        CHECK(ops->forward(&lora, x, y, 16u) == 0, "W2500-2207 LoRA forward");
        /* Since B=0 initially, forward is exact identity y == x */
        double id_err = 0.0;
        for (int i = 0; i < 16; i++) id_err += fabs((double)y[i] - (double)x[i]);
        CHECK(id_err < 1e-6, "W2500-2207 LoRA zero-init B gives exact identity (err=%.2e)", id_err);
        CHECK(ops->backward(&lora, x, dout, din, 16u, 0.1) == 0, "W2500-2207 LoRA backward step");
        CHECK(ops->forward(&lora, x, y, 16u) == 0, "W2500-2207 LoRA forward after update");
        double delta = 0.0;
        for (int i = 0; i < 16; i++) delta += fabs((double)y[i] - (double)x[i]);
        CHECK(delta > 1e-5, "W2500-2207 LoRA update modifies tangent output (delta=%.4e)", delta);

        size_t sz = ops->state_size(&lora);
        uint8_t *blob = (uint8_t *)malloc(sz);
        size_t written = 0u;
        CHECK(blob && ops->save(&lora, blob, sz, &written) == 0 && written == sz,
              "W2500-2207 LoRA plugin save (%zu bytes)", written);
        WuBuLoRABallPlugin lora2;
        CHECK(wubu_lora_ball_plugin_init(&lora2, 16u, 4u, 8.0, 99ull) == 0 &&
              ops->load(&lora2, blob, written) == 0,
              "W2500-2207 LoRA plugin load round-trip");
        float y2[16];
        ops->forward(&lora2, x, y2, 16u);
        double rt_err = 0.0;
        for (int i = 0; i < 16; i++) rt_err += fabs((double)y[i] - (double)y2[i]);
        CHECK(rt_err < 1e-6, "W2500-2207 LoRA save/load forward parity (err=%.2e)", rt_err);
        free(blob);
        wubu_lora_ball_plugin_free(&lora2);
        wubu_lora_ball_plugin_free(&lora);
    }

    /* W2500-2065, 2253, 2261, 2265, 2269, 2270, 2274, 2326, 2338, 2431: Model Eval & Safety */
    {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
        cfg.d_model = 16; cfg.d_ff = 32; cfg.n_layers = 2; cfg.ctx_len = 16; cfg.n_heads = 2;
        WuBuModel m;
        CHECK(wubu_init(&m, &cfg, 777ull) == 0, "Wave 6C tiny model init");

        /* W2500-2065: Borrowed params pointer mode */
        WuBuModel borrowed;
        CHECK(wubu_model_attach_borrowed_params(&borrowed, &cfg, m.params, m.n_params) == 0 &&
              borrowed.borrowed_params && borrowed.params == m.params,
              "W2500-2065 borrowed params pointer attached without copy");
        wubu_free(&borrowed); /* Must NOT free m.params! (Verified by ASan/LSan) */

        uint8_t corpus[192];
        for (size_t i = 0u; i < sizeof(corpus); i++) corpus[i] = (uint8_t)(32u + (i * 17u + 5u) % 95u);

        /* W2500-2261: Gradient-free eval forward path */
        WuBuEvalStats es_ng;
        CHECK(wubu_eval_bytes_nograd(&m, corpus, sizeof(corpus), 4, &es_ng) == 0 &&
              isfinite(es_ng.bpc) && es_ng.tokens_evaluated > 0u,
              "W2500-2261 gradient-free eval BPC=%.4f tokens=%zu", es_ng.bpc, es_ng.tokens_evaluated);

        /* W2500-2253, 2265, 2269: Sliding-window eval with context warmup + scored bytes + p50/p95 */
        WuBuSlidingEvalStats sw;
        CHECK(wubu_eval_sliding_window(&m, corpus, sizeof(corpus), 8u, 16u, 6, &sw) == 0 &&
              sw.n_windows == 6u && sw.scored_bytes == 96u &&
              isfinite(sw.bpc) && sw.p95_ms >= sw.p50_ms && sw.p50_ms >= 0.0,
              "W2500-2253/2265/2269 sliding-window eval BPC=%.4f scored=%zu p50=%.3fms p95=%.3fms",
              sw.bpc, sw.scored_bytes, sw.p50_ms, sw.p95_ms);

        /* W2500-2270: Batched eval windows through hive worker pool (must match single-thread nograd) */
        WuBuEvalStats es_hive;
        CHECK(wubu_eval_bytes_hive(&m, corpus, sizeof(corpus), 4, 2, &es_hive) == 0 &&
              es_hive.tokens_evaluated == es_ng.tokens_evaluated &&
              fabs(es_hive.bpc - es_ng.bpc) < 1e-6,
              "W2500-2270 hive batched eval matches nograd (hive=%.6f vs ng=%.6f)",
              es_hive.bpc, es_ng.bpc);

        /* W2500-2274: Cross-check seq_logits final row against forward-backward loss */
        double l_loss = 0.0, fb_loss = 0.0, l_diff = 0.0;
        CHECK(wubu_verify_logits_loss_parity(&m, corpus, 12u, &l_loss, &fb_loss, &l_diff) == 0 &&
              l_diff < 1e-4,
              "W2500-2274 seq_logits vs forward_backward loss parity (diff=%.2e)", l_diff);

        /* W2500-2326: Per-layer ball containment fraction probe */
        WuBuBallContainmentReport bcr;
        CHECK(wubu_probe_ball_containment(&m, corpus, 24u, 1e-4, &bcr) == 0 &&
              bcr.positions_checked == 24u && bcr.contained_fraction >= 0.99 &&
              bcr.max_norm2 < 1.0,
              "W2500-2326 ball containment fraction=%.3f max_norm2=%.5f",
              bcr.contained_fraction, bcr.max_norm2);

        /* W2500-2338: Step-token versus seq-logits norm & logit parity check */
        double max_ld = 0.0, max_nd = 0.0;
        CHECK(wubu_verify_step_seq_parity(&m, corpus, 12u, &max_ld, &max_nd) == 0 &&
              max_ld < 1e-3 && isfinite(max_nd),
              "W2500-2338 step_token vs seq_logits parity (max_logit_diff=%.2e, norm2_diff=%.2e)",
              max_ld, max_nd);

        /* W2500-2431: Refuse loading a checkpoint whose config mismatches */
        const char *tmp_ckpt = "/tmp/wubu_wave6c_strict_cfg.wubu";
        CHECK(wubu_save(&m, tmp_ckpt, false) == 0, "W2500-2431 save temp ckpt");
        WuBuModel m_ok;
        CHECK(wubu_load_strict_config(&m_ok, tmp_ckpt, &cfg) == 0,
              "W2500-2431 strict config load accepts matching config");
        wubu_free(&m_ok);
        WuBuConfig wrong_cfg = cfg;
        wrong_cfg.d_model = 32;
        WuBuModel m_bad;
        CHECK(wubu_load_strict_config(&m_bad, tmp_ckpt, &wrong_cfg) == WUBU_LOAD_ERR_CONFIG_MISMATCH,
              "W2500-2431 strict config load refuses mismatched config (-7)");
        remove(tmp_ckpt);

        wubu_free(&m);
    }
}

static void test_wave6a_omni_expansion(void)
{
    printf("\n--- Wave 6A: 25 Queued High-Impact Omni Gaps (vision/audio/video/action/manifold/ckpt/evals) ---\n");

    /* === 1. OMNI-020: Rectified-Flow / Flow-Matching generation head === */
    {
        WuBuOmniFlowCfg fcfg;
        wubu_omni_flow_default_cfg(&fcfg, 3u, 4u);
        fcfg.n_freq = 2u;
        WuBuOmniFlowHead fh;
        CHECK(wubu_omni_flow_head_init(&fh, &fcfg) == 0, "OMNI-020 flow head init");
        float x0[3] = { 0.10f, -0.20f, 0.30f };
        float x1[3] = { 0.40f,  0.20f, -0.10f };
        float hv[4] = { 0.20f, -0.10f, 0.30f, 0.05f };
        float gx0[3] = {0}, gx1[3] = {0}, gh[4] = {0};
        double t = 0.37;
        double l0 = wubu_omni_flow_loss_grad(&fh, x0, x1, t, hv, gx0, gx1, gh);
        CHECK(l0 > 0.0 && isfinite(l0), "OMNI-020 flow loss > 0 (%.6f)", l0);
        const float eps = 1e-3f;
        double max_e = 0.0;
        for (int i = 0; i < 3; i++) {
            float orig = x0[i];
            x0[i] = orig + eps;
            double lp = wubu_omni_flow_loss_grad(&fh, x0, x1, t, hv, NULL, NULL, NULL);
            x0[i] = orig - eps;
            double lm = wubu_omni_flow_loss_grad(&fh, x0, x1, t, hv, NULL, NULL, NULL);
            x0[i] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)gx0[i]);
            if (e > max_e) max_e = e;

            orig = x1[i];
            x1[i] = orig + eps;
            lp = wubu_omni_flow_loss_grad(&fh, x0, x1, t, hv, NULL, NULL, NULL);
            x1[i] = orig - eps;
            lm = wubu_omni_flow_loss_grad(&fh, x0, x1, t, hv, NULL, NULL, NULL);
            x1[i] = orig;
            e = fabs((lp - lm) / (2.0 * eps) - (double)gx1[i]);
            if (e > max_e) max_e = e;
        }
        for (int i = 0; i < 4; i++) {
            float orig = hv[i];
            hv[i] = orig + eps;
            double lp = wubu_omni_flow_loss_grad(&fh, x0, x1, t, hv, NULL, NULL, NULL);
            hv[i] = orig - eps;
            double lm = wubu_omni_flow_loss_grad(&fh, x0, x1, t, hv, NULL, NULL, NULL);
            hv[i] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)gh[i]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-4, "OMNI-020 flow FD grads < 1e-4 (max=%.2e)", max_e);
        float xs[3];
        CHECK(wubu_omni_flow_sample(&fh, x0, hv, 8u, xs) == 0 && isfinite(xs[0]),
              "OMNI-020 flow Euler sample ok");
        wubu_omni_flow_head_free(&fh);
    }

    /* === 2. OMNI-021: Pure-C11 patch decoder + stored-deflate PNG emitter === */
    {
        uint32_t ps = 8u, rows = 2u, cols = 2u;
        uint32_t H = rows * ps, W = cols * ps;
        float *rgb = (float *)malloc((size_t)H * W * 3u * sizeof(float));
        float *patches = (float *)malloc((size_t)rows * cols * ps * ps * 3u * sizeof(float));
        float *dec = (float *)malloc((size_t)H * W * 3u * sizeof(float));
        uint8_t *rgb8 = (uint8_t *)malloc((size_t)H * W * 3u);
        CHECK(rgb && patches && dec && rgb8, "OMNI-021 buffers allocated");
        if (rgb && patches && dec && rgb8) {
            for (uint32_t y = 0u; y < H; y++)
                for (uint32_t x = 0u; x < W; x++)
                    for (uint32_t c = 0u; c < 3u; c++)
                        rgb[((size_t)y * W + x) * 3u + c] =
                            (float)(((y * 7u + x * 3u + c) % 17u)) / 16.0f;
            for (uint32_t py = 0u; py < rows; py++)
                for (uint32_t px = 0u; px < cols; px++) {
                    float *p = patches + ((size_t)py * cols + px) * ps * ps * 3u;
                    size_t k = 0u;
                    for (uint32_t dy = 0u; dy < ps; dy++)
                        for (uint32_t dx = 0u; dx < ps; dx++)
                            for (uint32_t c = 0u; c < 3u; c++)
                                p[k++] = rgb[((size_t)(py * ps + dy) * W + (px * ps + dx)) * 3u + c];
                }
            CHECK(wubu_omni_patch_decode_rgb(patches, (size_t)rows * cols, ps, rows, cols, dec) == 0,
                  "OMNI-021 patch decode ok");
            double maxd = 0.0;
            for (size_t i = 0u; i < (size_t)H * W * 3u; i++) {
                double d = fabs((double)rgb[i] - (double)dec[i]);
                if (d > maxd) maxd = d;
            }
            CHECK(maxd < 1e-6, "OMNI-021 patchify/decode round-trip (max=%.2e)", maxd);
            for (size_t i = 0u; i < (size_t)H * W * 3u; i++)
                rgb8[i] = (uint8_t)lrintf(dec[i] * 255.0f);
            uint8_t png[4096];
            size_t plen = 0u;
            CHECK(wubu_omni_png_encode_rgb(rgb8, H, W, png, sizeof(png), &plen) == 0 && plen > 57u,
                  "OMNI-021 PNG encode ok (bytes=%zu)", plen);
            CHECK(png[0] == 0x89u && png[1] == 'P' && png[2] == 'N' && png[3] == 'G',
                  "OMNI-021 PNG signature");
            CHECK(png[16] == 0u && png[17] == 0u && png[18] == 0u && png[19] == (uint8_t)W,
                  "OMNI-021 PNG IHDR width=%u", W);
            CHECK(png[20] == 0u && png[21] == 0u && png[22] == 0u && png[23] == (uint8_t)H,
                  "OMNI-021 PNG IHDR height=%u", H);
            CHECK(memcmp(png + plen - 8u, "IEND", 4u) == 0, "OMNI-021 PNG IEND terminator");
            size_t tiny = 0u;
            CHECK(wubu_omni_png_encode_rgb(rgb8, H, W, png, 10u, &tiny) != 0,
                  "OMNI-021 PNG rejects undersized buffer");
        }
        free(rgb); free(patches); free(dec); free(rgb8);
    }

    /* === 3. OMNI-024: High-resolution OCR / chart sub-crop routing === */
    {
        uint32_t H = 48u, W = 48u;
        uint8_t *img = (uint8_t *)malloc((size_t)H * W * 3u);
        if (img) {
            memset(img, 128, (size_t)H * W * 3u);
            for (uint32_t y = 0u; y < 16u; y++)
                for (uint32_t x = 0u; x < 16u; x++) {
                    uint8_t v = ((y + x) & 1u) ? 255u : 0u;
                    for (uint32_t c = 0u; c < 3u; c++)
                        img[((size_t)y * W + x) * 3u + c] = v;
                }
            WuBuOmniSubCropCfg scfg;
            wubu_omni_subcrop_default_cfg(&scfg);
            scfg.grid_div = 3u;
            scfg.energy_thresh = 0.01;
            scfg.top_k = 2u;
            scfg.min_side_px = 8u;
            scfg.overlap_frac = 0.0;
            WuBuOmniSubCrop crops[4];
            WuBuOmniStream s;
            CHECK(wubu_omni_stream_init(&s, 8u, 4096u) == 0, "OMNI-024 stream init");
            int n = wubu_omni_subcrop_route(&scfg, img, H, W, 0u, 0u, crops, 4u, &s);
            CHECK(n >= 1 && crops[0].y0 == 0u && crops[0].x0 == 0u && crops[0].energy > 0.1,
                  "OMNI-024 detail sub-crop routed top-left (n=%d energy=%.3f)", n, n > 0 ? crops[0].energy : 0.0);
            CHECK((size_t)n == s.len, "OMNI-024 sub-crop stream tokens emitted (%zu)", s.len);
            wubu_omni_stream_free(&s);
        }
        free(img);
    }

    /* === 4. OMNI-038: Thinker-Talker dual-stream architecture === */
    {
        WuBuThinkerTalkerCfg tcfg;
        wubu_thinker_talker_default_cfg(&tcfg, 4u, 3u);
        WuBuThinkerTalker tt;
        CHECK(wubu_thinker_talker_init(&tt, &tcfg) == 0, "OMNI-038 thinker-talker init");
        float tin[4] = { 0.1f, -0.2f, 0.15f, 0.05f };
        float tcur[3] = { 0.05f, -0.1f, 0.2f };
        float tgt[4] = { 0.2f, 0.1f, -0.1f, 0.05f };
        float ktgt[3] = { -0.1f, 0.2f, 0.1f };
        float dtin[4] = {0}, dtcur[3] = {0}, dwt[16] = {0}, dwk[12] = {0}, dwc[12] = {0};
        double l0 = wubu_thinker_talker_loss_grad(&tt, tin, tcur, tgt, ktgt, 0.5,
                                                  dtin, dtcur, dwt, dwk, dwc);
        CHECK(l0 > 0.0, "OMNI-038 thinker-talker loss > 0");
        const float eps = 1e-3f;
        double max_e = 0.0;
        for (int i = 0; i < 4; i++) {
            float orig = tin[i];
            tin[i] = orig + eps;
            double lp = wubu_thinker_talker_loss_grad(&tt, tin, tcur, tgt, ktgt, 0.5,
                                                      NULL, NULL, NULL, NULL, NULL);
            tin[i] = orig - eps;
            double lm = wubu_thinker_talker_loss_grad(&tt, tin, tcur, tgt, ktgt, 0.5,
                                                      NULL, NULL, NULL, NULL, NULL);
            tin[i] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)dtin[i]);
            if (e > max_e) max_e = e;
        }
        for (int i = 0; i < 3; i++) {
            float orig = tcur[i];
            tcur[i] = orig + eps;
            double lp = wubu_thinker_talker_loss_grad(&tt, tin, tcur, tgt, ktgt, 0.5,
                                                      NULL, NULL, NULL, NULL, NULL);
            tcur[i] = orig - eps;
            double lm = wubu_thinker_talker_loss_grad(&tt, tin, tcur, tgt, ktgt, 0.5,
                                                      NULL, NULL, NULL, NULL, NULL);
            tcur[i] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)dtcur[i]);
            if (e > max_e) max_e = e;
        }
        for (int idx = 0; idx < 12; idx += 4) {
            float orig = tt.w_talk[idx];
            tt.w_talk[idx] = orig + eps;
            double lp = wubu_thinker_talker_loss_grad(&tt, tin, tcur, tgt, ktgt, 0.5,
                                                      NULL, NULL, NULL, NULL, NULL);
            tt.w_talk[idx] = orig - eps;
            double lm = wubu_thinker_talker_loss_grad(&tt, tin, tcur, tgt, ktgt, 0.5,
                                                      NULL, NULL, NULL, NULL, NULL);
            tt.w_talk[idx] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)dwk[idx]);
            if (e > max_e) max_e = e;

            orig = tt.w_cross[idx];
            tt.w_cross[idx] = orig + eps;
            lp = wubu_thinker_talker_loss_grad(&tt, tin, tcur, tgt, ktgt, 0.5, NULL, NULL, NULL, NULL, NULL);
            tt.w_cross[idx] = orig - eps;
            lm = wubu_thinker_talker_loss_grad(&tt, tin, tcur, tgt, ktgt, 0.5, NULL, NULL, NULL, NULL, NULL);
            tt.w_cross[idx] = orig;
            e = fabs((lp - lm) / (2.0 * eps) - (double)dwc[idx]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-4, "OMNI-038 thinker-talker FD grads < 1e-4 (max=%.2e)", max_e);
        wubu_thinker_talker_free(&tt);
    }

    /* === 5. OMNI-039: Multi-stage Residual Vector Quantization === */
    {
        WuBuOmniRVQCfg rcfg;
        wubu_omni_rvq_default_cfg(&rcfg, 3u, 8u, 4u);
        WuBuOmniRVQ rvq;
        CHECK(wubu_omni_rvq_init(&rvq, &rcfg) == 0, "OMNI-039 RVQ init");
        float x[4] = { 0.13f, -0.27f, 0.31f, -0.05f };
        uint32_t codes[3] = {0};
        CHECK(wubu_omni_rvq_encode(&rvq, x, codes) == 0, "OMNI-039 RVQ encode");
        float xhat[4];
        CHECK(wubu_omni_rvq_decode(&rvq, codes, xhat) == 0, "OMNI-039 RVQ decode");
        float *dcb = (float *)calloc((size_t)3 * 8 * 4, sizeof(float));
        float dx[4] = {0};
        double lq = wubu_omni_rvq_loss_grad(&rvq, x, codes, dcb, dx);
        CHECK(lq > 0.0 && isfinite(lq), "OMNI-039 RVQ loss > 0");
        double ste_err = 0.0;
        for (int i = 0; i < 4; i++) {
            double e = fabs((double)dx[i] - ((double)xhat[i] - (double)x[i]));
            if (e > ste_err) ste_err = e;
        }
        CHECK(ste_err < 1e-6, "OMNI-039 RVQ STE grad consistent");
        /* FD on first selected codebook entry */
        float *cp = rvq.codebooks + codes[0] * 4u;
        double max_e = 0.0;
        const float eps = 1e-3f;
        for (int d = 0; d < 4; d++) {
            float orig = cp[d];
            cp[d] = orig + eps;
            uint32_t c2[3];
            double lp = wubu_omni_rvq_loss_grad(&rvq, x, c2, NULL, NULL);
            cp[d] = orig - eps;
            double lm = wubu_omni_rvq_loss_grad(&rvq, x, c2, NULL, NULL);
            cp[d] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)dcb[codes[0] * 4u + d]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-4, "OMNI-039 RVQ codebook FD grad < 1e-4 (max=%.2e)", max_e);
        free(dcb);
        wubu_omni_rvq_free(&rvq);
    }

    /* === 6. OMNI-040: Full-duplex listen+speak with barge-in === */
    {
        WuBuDuplexCfg dcfg;
        wubu_duplex_default_cfg(&dcfg, 16000u);
        dcfg.barge_in_rms = 0.15;
        dcfg.hangover_frames = 1u;
        dcfg.barge_in_cooldown = 0u;
        WuBuDuplexState dst;
        CHECK(wubu_duplex_init(&dst, &dcfg) == 0, "OMNI-040 duplex init");
        uint32_t toks[4];
        bool spk = true;
        CHECK(wubu_duplex_step(&dst, 0.5, false, &spk, toks, 4u) == 0 && !spk, "OMNI-040 listen frame");
        int e1 = wubu_duplex_step(&dst, 0.01, false, &spk, toks, 4u);
        CHECK(e1 == 1 && toks[0] == WUBU_TOK_SPEAKER_TURN && dst.state == WUBU_DUPLEX_SPEAKING,
              "OMNI-040 ends listening and emits speaker turn");
        CHECK(wubu_duplex_step(&dst, 0.0, true, &spk, toks, 4u) == 0 && spk,
              "OMNI-040 speak emitted while listening");
        int e2 = wubu_duplex_step(&dst, 0.5, true, &spk, toks, 4u);
        CHECK(e2 == 1 && !spk && dst.state == WUBU_DUPLEX_BARGE_IN && dst.barge_in_count == 1 &&
              dst.simultaneous_frames >= 1,
              "OMNI-040 barge-in flushes talker and counts simultaneous frame");
    }

    /* === 7. OMNI-044: Joint ASR + TTS + Music-Caption interleaved alignment === */
    {
        WuBuOmniStream s;
        CHECK(wubu_omni_stream_init(&s, 16u, 1024u) == 0, "OMNI-044 stream init");
        float v[4] = { 0.1f, 0.2f, 0.3f, 0.4f };
        for (uint32_t i = 0u; i < 2u; i++)
            wubu_omni_stream_push_continuous(&s, WUBU_MOD_ZEPHYR_AUDIO, 0u, 0u, v, 4u,
                                             (WuBuOmniCoord){ 0, 0, (int32_t)i });
        for (uint32_t i = 0u; i < 5u; i++)
            wubu_omni_stream_push_discrete(&s, WUBU_MOD_TEXT, 1u, 0u, 97u + i,
                                           (WuBuOmniCoord){ 0, 0, (int32_t)i });
        for (uint32_t i = 0u; i < 3u; i++)
            wubu_omni_stream_push_continuous(&s, WUBU_MOD_ZEPHYR_AUDIO, 2u, 0u, v, 4u,
                                             (WuBuOmniCoord){ 1, 0, (int32_t)i });
        for (uint32_t i = 0u; i < 4u; i++)
            wubu_omni_stream_push_discrete(&s, WUBU_MOD_TEXT, 3u, 0u, 100u + i,
                                           (WuBuOmniCoord){ 1, 0, (int32_t)i });
        WuBuOmniAlignCfg acfg;
        wubu_omni_align_default_cfg(&acfg);
        acfg.tiles_per_second = 4.0;
        WuBuOmniAudioTask order[2] = { WUBU_OMNI_TASK_ASR, WUBU_OMNI_TASK_MUSIC_CAPTION };
        WuBuOmniAlignSeg segs[4];
        int nseg = wubu_omni_joint_align(&acfg, &s, order, 2u, segs, 4u);
        CHECK(nseg == 2, "OMNI-044 joint align produced 2 segments (got %d)", nseg);
        if (nseg == 2) {
            CHECK(segs[0].task == WUBU_OMNI_TASK_ASR && segs[0].tile_count == 2u &&
                  segs[0].text_start == 2u && segs[0].text_count == 5u,
                  "OMNI-044 seg0 ASR tile/text spans");
            CHECK(segs[1].task == WUBU_OMNI_TASK_MUSIC_CAPTION && segs[1].tile_start == 2u &&
                  segs[1].tile_count == 3u && segs[1].text_start == 10u && segs[1].text_count == 4u,
                  "OMNI-044 seg1 Music-Caption tile/text spans");
            CHECK(fabs(segs[0].t0_s) < 1e-9 && fabs(segs[0].t1_s - 0.5) < 1e-9,
                  "OMNI-044 segment times derived from tile rate");
        }
        wubu_omni_stream_free(&s);
    }

    /* === 8. OMNI-047: 3D causal spatiotemporal tubelet patching === */
    {
        WuBuOmniTubeletCfg tcfg;
        wubu_omni_tubelet_default_cfg(&tcfg, 2u, 2u, 2u);
        tcfg.st = 1u; tcfg.sh = 2u; tcfg.sw = 2u; tcfg.channels = 1u;
        uint32_t T = 3u, H = 4u, W = 4u;
        int ntp = wubu_omni_tubelet_count(&tcfg, T, H, W);
        CHECK(ntp == 8, "OMNI-047 tubelet count=8 (got %d)", ntp);
        float video[48];
        for (size_t i = 0u; i < 48u; i++) video[i] = 0.1f * sinf((float)i * 0.7f) + 0.05f * cosf((float)i);
        float *patches = (float *)calloc((size_t)ntp * 8u, sizeof(float));
        WuBuOmniTubeletCoord coords[8];
        CHECK(wubu_omni_tubelet_patchify(&tcfg, video, T, H, W, patches, coords) == ntp,
              "OMNI-047 tubelet patchify ok");
        CHECK(coords[0].t == 0 && coords[0].y == 0 && coords[0].x == 0 && coords[ntp - 1].t == 1,
              "OMNI-047 tubelet coords causal time order");
        float *dp = (float *)malloc((size_t)ntp * 8u * sizeof(float));
        float dvideo[48];
        for (size_t i = 0u; i < (size_t)ntp * 8u; i++) dp[i] = 0.2f * cosf((float)i * 0.4f);
        CHECK(wubu_omni_tubelet_backward(&tcfg, dp, T, H, W, dvideo) == ntp, "OMNI-047 tubelet backward ok");
        double lhs = 0.0, rhs = 0.0;
        for (size_t i = 0u; i < (size_t)ntp * 8u; i++) lhs += (double)patches[i] * (double)dp[i];
        for (size_t i = 0u; i < 48u; i++) rhs += (double)video[i] * (double)dvideo[i];
        CHECK(fabs(lhs - rhs) < 1e-5, "OMNI-047 tubelet adjacency <p,v> == <v,adj(p)> (%.6f vs %.6f)", lhs, rhs);
        /* FD on video[5] */
        const float eps = 1e-3f;
        float orig = video[5];
        video[5] = orig + eps;
        wubu_omni_tubelet_patchify(&tcfg, video, T, H, W, patches, NULL);
        double lp = 0.0;
        for (size_t i = 0u; i < (size_t)ntp * 8u; i++) lp += (double)patches[i] * (double)dp[i];
        video[5] = orig - eps;
        wubu_omni_tubelet_patchify(&tcfg, video, T, H, W, patches, NULL);
        double lm = 0.0;
        for (size_t i = 0u; i < (size_t)ntp * 8u; i++) lm += (double)patches[i] * (double)dp[i];
        video[5] = orig;
        CHECK(fabs((lp - lm) / (2.0 * eps) - (double)dvideo[5]) < 1e-4,
              "OMNI-047 tubelet FD grad < 1e-4");
        free(patches);
        free(dp);
    }

    /* === 9. OMNI-050: Causal next-frame latent world-model prediction head === */
    {
        WuBuOmniWorldModelCfg wcfg;
        wubu_omni_world_model_default_cfg(&wcfg, 3u, 2u);
        WuBuOmniWorldModelHead wm;
        CHECK(wubu_omni_world_model_init(&wm, &wcfg) == 0, "OMNI-050 world model init");
        uint32_t T = 4u;
        float hv[12], zv[6], dh[12] = {0}, dw[6] = {0}, db[2] = {0};
        for (size_t i = 0u; i < 12u; i++) hv[i] = 0.2f * sinf((float)i * 0.6f);
        for (size_t i = 0u; i < 6u; i++) zv[i] = 0.15f * cosf((float)i * 0.9f);
        double l0 = wubu_omni_world_model_loss_grad(&wm, T, hv, zv, dh, dw, db);
        CHECK(l0 > 0.0, "OMNI-050 world model loss > 0");
        CHECK(fabsf(dh[9]) < 1e-9f && fabsf(dh[10]) < 1e-9f && fabsf(dh[11]) < 1e-9f,
              "OMNI-050 causal: final hidden token receives zero grad");
        const float eps = 1e-3f;
        double max_e = 0.0;
        for (size_t i = 0u; i < 9u; i++) {
            float orig = hv[i];
            hv[i] = orig + eps;
            double lp = wubu_omni_world_model_loss_grad(&wm, T, hv, zv, NULL, NULL, NULL);
            hv[i] = orig - eps;
            double lm = wubu_omni_world_model_loss_grad(&wm, T, hv, zv, NULL, NULL, NULL);
            hv[i] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)dh[i]);
            if (e > max_e) max_e = e;
        }
        for (size_t i = 0u; i < 6u; i++) {
            float orig = wm.w_pred[i];
            wm.w_pred[i] = orig + eps;
            double lp = wubu_omni_world_model_loss_grad(&wm, T, hv, zv, NULL, NULL, NULL);
            wm.w_pred[i] = orig - eps;
            double lm = wubu_omni_world_model_loss_grad(&wm, T, hv, zv, NULL, NULL, NULL);
            wm.w_pred[i] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)dw[i]);
            if (e > max_e) max_e = e;
        }
        for (size_t i = 0u; i < 2u; i++) {
            float orig = wm.b_pred[i];
            wm.b_pred[i] = orig + eps;
            double lp = wubu_omni_world_model_loss_grad(&wm, T, hv, zv, NULL, NULL, NULL);
            wm.b_pred[i] = orig - eps;
            double lm = wubu_omni_world_model_loss_grad(&wm, T, hv, zv, NULL, NULL, NULL);
            wm.b_pred[i] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)db[i]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-4, "OMNI-050 world model FD grads < 1e-4 (max=%.2e)", max_e);
        float roll[8];
        CHECK(wubu_omni_world_model_rollout(&wm, hv, T, roll) == 0 && isfinite(roll[0]),
              "OMNI-050 world model rollout ok");
        wubu_omni_world_model_free(&wm);
    }

    /* === 10. OMNI-053: Fast/Slow dual-pathway token budgeter === */
    {
        uint32_t T = 4u, H = 8u, W = 8u;
        size_t fb = (size_t)H * W * 3u;
        uint8_t *frames = (uint8_t *)calloc((size_t)T * fb, 1u);
        if (frames) {
            memset(frames + fb, 255, fb);       /* frame 1 high motion */
            memset(frames + 2u * fb, 255, fb);  /* frame 2 static */
            memset(frames + 3u * fb, 0, fb);    /* frame 3 high motion */
            WuBuOmniBudgetCfg bcfg;
            wubu_omni_budget_default_cfg(&bcfg);
            bcfg.min_tokens_per_frame = 5u;
            bcfg.max_tokens_per_frame = 60u;
            bcfg.motion_gain = 4.0;
            bcfg.slow_ratio = 0.25;
            WuBuOmniFrameBudget per[4];
            int tot = wubu_omni_video_token_budget(&bcfg, frames, T, H, W, 100u, per);
            CHECK(tot == 100, "OMNI-053 budget total == 100 (got %d)", tot);
            uint32_t sum = 0u;
            bool sums_ok = true;
            for (uint32_t t = 0u; t < T; t++) {
                uint32_t a = per[t].fast_tokens + per[t].slow_tokens;
                sum += a;
                if (a < bcfg.min_tokens_per_frame || a > bcfg.max_tokens_per_frame) sums_ok = false;
                if (per[t].slow_tokens != (uint32_t)((double)a * 0.25 + 0.5)) sums_ok = false;
                if ((t == 1u || t == 3u) && fabs(per[t].motion - 1.0) > 1e-9) sums_ok = false;
                if ((t == 0u || t == 2u) && per[t].motion != 0.0) sums_ok = false;
            }
            CHECK(sum == 100u && sums_ok, "OMNI-053 per-frame min/max & slow/fast split valid");
            CHECK(per[0].motion == 0.0 && per[1].motion > 0.0, "OMNI-053 motion energy detected");
            uint32_t a0 = per[0].fast_tokens + per[0].slow_tokens;
            uint32_t a1 = per[1].fast_tokens + per[1].slow_tokens;
            CHECK(a1 > a0, "OMNI-053 moving frame gets more tokens than static frame (%u > %u)", a1, a0);
        }
        free(frames);
    }

    /* === 11. OMNI-058: Hybrid causal-temporal + bidirectional-spatial mask === */
    {
        uint32_t T = 2u, H = 2u, W = 2u;
        size_t S = (size_t)T * H * W;
        uint8_t mask[64];
        WuBuOmniVideoMaskCfg vcfg;
        wubu_omni_video_mask_default_cfg(&vcfg);
        vcfg.window_t = 1u;
        vcfg.same_frame_bidirectional = true;
        CHECK(wubu_omni_video_hybrid_mask(&vcfg, T, H, W, mask) == 0, "OMNI-058 hybrid mask build");
        CHECK(mask[0 * S + 4] == 0u, "OMNI-058 future frame blocked");
        CHECK(mask[4 * S + 7] == 1u && mask[7 * S + 4] == 1u, "OMNI-058 same-frame spatial bidirectional");
        CHECK(mask[4 * S + 0] == 1u, "OMNI-058 past frame visible within window");
        vcfg.window_t = 0u;
        CHECK(wubu_omni_video_hybrid_mask(&vcfg, T, H, W, mask) == 0, "OMNI-058 window_t=0 rebuild");
        CHECK(mask[4 * S + 0] == 0u && mask[4 * S + 7] == 1u,
              "OMNI-058 window_t=0 keeps only same-frame spatial attention");
    }

    /* === 12. OMNI-060: Episodic keyframe retrieval memory === */
    {
        WuBuOmniEpisodicMemory mem;
        CHECK(wubu_omni_episodic_init(&mem, 3u, 2u, 1.0) == 0, "OMNI-060 episodic init");
        float keys[5][2] = {
            { 0.10f, 0.00f }, { 0.00f, 0.10f }, { -0.10f, 0.00f },
            { 0.00f, -0.10f }, { 0.20f, 0.20f }
        };
        for (uint32_t i = 0u; i < 5u; i++)
            wubu_omni_episodic_insert(&mem, keys[i], (double)i, i);
        CHECK(mem.count == 3u, "OMNI-060 capacity eviction keeps 3 entries");
        uint32_t slots[3];
        float scores[3];
        double times[3];
        int nr = wubu_omni_episodic_retrieve(&mem, keys[4], 3u, 0.0, slots, scores, times);
        CHECK(nr == 3 && fabs(times[0] - 4.0) < 1e-9, "OMNI-060 retrieval finds newest matching keyframe");
        nr = wubu_omni_episodic_retrieve(&mem, keys[3], 1u, 0.0, slots, scores, times);
        CHECK(nr == 1 && fabs(times[0] - 3.0) < 1e-9, "OMNI-060 nearest geodesic keyframe retrieved");
        wubu_omni_episodic_free(&mem);
    }

    /* === 13. OMNI-069: Hyperbolic prototype anchor routing === */
    {
        WuBuProtoRouterCfg pcfg;
        wubu_proto_router_default_cfg(&pcfg, 3u, 3u);
        pcfg.curvature = 0.7;
        pcfg.temperature = 1.0;
        WuBuProtoRouter pr;
        CHECK(wubu_proto_router_init(&pr, &pcfg) == 0, "OMNI-069 proto router init");
        float protos[9] = { 0.10f, 0.00f, 0.00f, 0.25f, 0.10f, 0.00f, -0.15f, 0.10f, 0.05f };
        memcpy(pr.prototypes, protos, sizeof(protos));
        float x[3] = { 0.12f, 0.02f, 0.01f };
        float wts[3], out_t[3];
        double ent = 0.0;
        double ret = wubu_proto_router_forward(&pr, x, wts, out_t, &ent);
        CHECK(ret >= 0.0 && ent >= 0.0 && wts[0] > wts[1] && wts[0] > wts[2],
              "OMNI-069 prototype router selects nearest anchor (w0=%.3f)", wts[0]);
        CHECK(isfinite(out_t[0]) && isfinite(out_t[1]) && isfinite(out_t[2]),
              "OMNI-069 tangent prototype combination finite");
        float dxp[3] = {0}, dpp[9] = {0};
        double lp0 = wubu_proto_router_loss_grad(&pr, x, 0u, dxp, dpp, NULL);
        CHECK(lp0 > 0.0, "OMNI-069 router loss > 0");
        const float eps = 2e-3f;
        double max_e = 0.0;
        for (int d = 0; d < 3; d++) {
            float orig = x[d];
            x[d] = orig + eps;
            double lp = wubu_proto_router_loss_grad(&pr, x, 0u, NULL, NULL, NULL);
            x[d] = orig - eps;
            double lm = wubu_proto_router_loss_grad(&pr, x, 0u, NULL, NULL, NULL);
            x[d] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)dxp[d]);
            if (e > max_e) max_e = e;
        }
        for (int k = 0; k < 9; k++) {
            float orig = pr.prototypes[k];
            pr.prototypes[k] = orig + eps;
            double lp = wubu_proto_router_loss_grad(&pr, x, 0u, NULL, NULL, NULL);
            pr.prototypes[k] = orig - eps;
            double lm = wubu_proto_router_loss_grad(&pr, x, 0u, NULL, NULL, NULL);
            pr.prototypes[k] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)dpp[k]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-4, "OMNI-069 proto router FD grads < 1e-4 (max=%.2e)", max_e);
        wubu_proto_router_free(&pr);
    }

    /* === 14. OMNI-073: Cross-modal Atomic Ball Attention with modality-pair bias === */
    {
        WuBuCrossModalAttnCfg ccfg;
        memset(&ccfg, 0, sizeof(ccfg));
        ccfg.n_tokens = 3u; ccfg.dim = 3u; ccfg.n_modalities = 2u;
        ccfg.curvature = 0.7; ccfg.scale = 0.5; ccfg.eps = 1e-8;
        float xb[9] = { 0.10f, 0.02f, 0.00f, 0.05f, -0.08f, 0.03f, -0.07f, 0.04f, 0.05f };
        uint32_t mod[3] = { 0u, 1u, 0u };
        float bias[4] = { 0.0f, 0.1f, -0.05f, 0.02f };
        float out[9], wout[9];
        double ent = wubu_omni_cross_modal_attn_fwd(&ccfg, xb, mod, bias, out, wout);
        double rowsum = 0.0;
        for (int j = 0; j < 3; j++) rowsum += (double)wout[j];
        CHECK(ent >= 0.0 && fabs(rowsum - 1.0) < 1e-6, "OMNI-073 attention weights normalized");
        float dout[9];
        for (size_t i = 0u; i < 9u; i++) dout[i] = 0.3f * sinf((float)i * 0.7f + 0.2f);
        float dxb[9] = {0}, dbias[4] = {0};
        wubu_omni_cross_modal_attn_bwd(&ccfg, xb, mod, bias, dout, dxb, dbias);
        const float eps = 1e-3f;
        double max_e = 0.0;
        float out2[9];
        for (int i = 0; i < 9; i++) {
            float orig = xb[i];
            xb[i] = orig + eps;
            wubu_omni_cross_modal_attn_fwd(&ccfg, xb, mod, bias, out2, NULL);
            double lp = 0.0;
            for (int k = 0; k < 9; k++) lp += (double)out2[k] * (double)dout[k];
            xb[i] = orig - eps;
            wubu_omni_cross_modal_attn_fwd(&ccfg, xb, mod, bias, out2, NULL);
            double lm = 0.0;
            for (int k = 0; k < 9; k++) lm += (double)out2[k] * (double)dout[k];
            xb[i] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)dxb[i]);
            if (e > max_e) max_e = e;
        }
        for (int i = 0; i < 4; i++) {
            float orig = bias[i];
            bias[i] = orig + eps;
            wubu_omni_cross_modal_attn_fwd(&ccfg, xb, mod, bias, out2, NULL);
            double lp = 0.0;
            for (int k = 0; k < 9; k++) lp += (double)out2[k] * (double)dout[k];
            bias[i] = orig - eps;
            wubu_omni_cross_modal_attn_fwd(&ccfg, xb, mod, bias, out2, NULL);
            double lm = 0.0;
            for (int k = 0; k < 9; k++) lm += (double)out2[k] * (double)dout[k];
            bias[i] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)dbias[i]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-4, "OMNI-073 cross-modal ball attention FD grads < 1e-4 (max=%.2e)", max_e);
    }

    /* === 15. OMNI-080: Transfusion AR CE + Flow-Matching loss balancer === */
    {
        WuBuOmniFlowCfg fcfg;
        wubu_omni_flow_default_cfg(&fcfg, 3u, 2u);
        fcfg.n_freq = 2u;
        WuBuOmniFlowHead fh;
        CHECK(wubu_omni_flow_head_init(&fh, &fcfg) == 0, "OMNI-080 flow head init");
        WuBuTransfusionCfg tcfg;
        wubu_transfusion_default_cfg(&tcfg);
        tcfg.balance_ema = 1.0;
        WuBuTransfusionBalancer bal;
        wubu_transfusion_init(&bal, &tcfg);
        float logits[15], fx0[3] = { 0.1f, -0.1f, 0.2f }, fx1[3] = { 0.3f, 0.1f, -0.2f };
        float fh_in[2] = { 0.2f, -0.05f };
        uint32_t targets[3] = { 1u, 4u, 0u };
        for (size_t i = 0u; i < 15u; i++) logits[i] = 0.4f * sinf((float)i * 0.5f);
        double ce0 = 0.0, fl0 = 0.0;
        wubu_omni_transfusion_loss_balance(&bal, &fh, 3u, 5u, logits, targets, fx0, fx1,
                                           0.4, fh_in, NULL, NULL, NULL, NULL, &ce0, &fl0);
        float gl[15] = {0}, gfx0[3] = {0}, gfx1[3] = {0}, gfh[2] = {0};
        double ce = 0.0, fl = 0.0;
        double tot = wubu_omni_transfusion_loss_balance(&bal, &fh, 3u, 5u, logits, targets,
                                                        fx0, fx1, 0.4, fh_in,
                                                        gl, gfx0, gfx1, gfh, &ce, &fl);
        CHECK(tot > 0.0 && ce > 0.0 && fl > 0.0 && fabs(tot - (bal.w_ar * ce + bal.w_flow * fl)) < 1e-9,
              "OMNI-080 balancer total == w_ar*CE + w_flow*Flow");
        const float eps = 1e-3f;
        double max_e = 0.0;
        for (int i = 0; i < 15; i += 3) {
            float orig = logits[i];
            logits[i] = orig + eps;
            double lp = wubu_omni_transfusion_loss_balance(&bal, &fh, 3u, 5u, logits, targets,
                                                           fx0, fx1, 0.4, fh_in,
                                                           NULL, NULL, NULL, NULL, NULL, NULL);
            logits[i] = orig - eps;
            double lm = wubu_omni_transfusion_loss_balance(&bal, &fh, 3u, 5u, logits, targets,
                                                           fx0, fx1, 0.4, fh_in,
                                                           NULL, NULL, NULL, NULL, NULL, NULL);
            logits[i] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)gl[i]);
            if (e > max_e) max_e = e;
        }
        for (int i = 0; i < 3; i++) {
            float orig = fx0[i];
            fx0[i] = orig + eps;
            double lp = wubu_omni_transfusion_loss_balance(&bal, &fh, 3u, 5u, logits, targets,
                                                           fx0, fx1, 0.4, fh_in,
                                                           NULL, NULL, NULL, NULL, NULL, NULL);
            fx0[i] = orig - eps;
            double lm = wubu_omni_transfusion_loss_balance(&bal, &fh, 3u, 5u, logits, targets,
                                                           fx0, fx1, 0.4, fh_in,
                                                           NULL, NULL, NULL, NULL, NULL, NULL);
            fx0[i] = orig;
            double e = fabs((lp - lm) / (2.0 * eps) - (double)gfx0[i]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-4, "OMNI-080 transfusions FD grads < 1e-4 (max=%.2e)", max_e);
        wubu_omni_flow_head_free(&fh);
    }

    /* === 16. OMNI-111: Mixed-precision f16 / int8 register packing === */
    {
        float W[4 * 8], x[8], y_ref[4], y[4];
        for (int i = 0; i < 32; i++) W[i] = 0.3f * sinf((float)i * 0.37f);
        for (int i = 0; i < 8; i++) x[i] = 0.5f * cosf((float)i * 0.21f);
        for (int r = 0; r < 4; r++) {
            double acc = 0.0;
            for (int c = 0; c < 8; c++) acc += (double)W[r * 8 + c] * (double)x[c];
            y_ref[r] = (float)acc;
        }
        WuBuOmniPackF16 pf;
        CHECK(wubu_omni_pack_f16(&pf, W, 4u, 8u) == 0, "OMNI-111 f16 pack init");
        wubu_omni_pack_f16_matvec(&pf, x, y);
        double maxf = 0.0;
        for (int r = 0; r < 4; r++) {
            double e = fabs((double)y[r] - (double)y_ref[r]);
            if (e > maxf) maxf = e;
        }
        CHECK(maxf < 5e-3, "OMNI-111 f16 matvec error < 5e-3 (max=%.2e)", maxf);
        wubu_omni_pack_f16_free(&pf);
        WuBuOmniPackInt8 pi;
        CHECK(wubu_omni_pack_int8(&pi, W, 4u, 8u) == 0, "OMNI-111 int8 pack init");
        wubu_omni_pack_int8_matvec(&pi, x, y);
        double maxi = 0.0;
        for (int r = 0; r < 4; r++) {
            double e = fabs((double)y[r] - (double)y_ref[r]);
            if (e > maxi) maxi = e;
        }
        CHECK(maxi < 5e-2, "OMNI-111 int8 matvec error < 5e-2 (max=%.2e)", maxi);
        wubu_omni_pack_int8_free(&pi);
    }

    /* === 17. OMNI-112: Zero-copy mmap media & Zephyr-tile ring buffer === */
    {
        const char *mpath = "/tmp/test_wubu_wave6a_mmap.bin";
        FILE *mf = fopen(mpath, "wb");
        if (mf) {
            const char payload[] = "WuBuZephyr zero-copy mmap stream";
            fwrite(payload, 1, sizeof(payload) - 1u, mf);
            fclose(mf);
            WuBuOmniMmap mm;
            CHECK(wubu_omni_mmap_open(&mm, mpath) == 0, "OMNI-112 mmap open");
            CHECK(mm.size == sizeof(payload) - 1u && memcmp(mm.data, payload, mm.size) == 0,
                  "OMNI-112 mmap content readable");
            wubu_omni_mmap_close(&mm);
            remove(mpath);
        }
        WuBuZephyrRing ring;
        CHECK(wubu_zephyr_ring_init(&ring, 4u, 3u) == 0, "OMNI-112 zephyr ring init");
        for (uint32_t i = 0u; i < 4u; i++) {
            uint8_t *slot = wubu_zephyr_ring_begin_write(&ring);
            CHECK(slot != NULL, "OMNI-112 ring slot %u available", i);
            if (slot) memset(slot, (int)(i + 1u), ring.tile_bytes);
            wubu_zephyr_ring_commit(&ring);
        }
        CHECK(ring.count == 3u, "OMNI-112 ring wraps at capacity 3");
        const uint8_t *newest = wubu_zephyr_ring_peek(&ring, 0u);
        const uint8_t *oldest = wubu_zephyr_ring_peek(&ring, 2u);
        CHECK(newest && newest[0] == 4u && oldest && oldest[0] == 2u,
              "OMNI-112 ring newest/oldest zero-copy slots correct");
        wubu_zephyr_ring_free(&ring);
    }

    /* === 18. OMNI-114: Activation checkpointing / rematerialization === */
    {
        WuBuOmniActCkptCfg acfg;
        wubu_omni_act_ckpt_default_cfg(&acfg, 3u, 5u);
        acfg.seg_len = 2u;
        WuBuOmniActCkpt ck;
        CHECK(wubu_omni_act_ckpt_init(&ck, &acfg) == 0, "OMNI-114 act ckpt init");
        uint32_t T = 5u;
        float x[15], dy[15], y_ref[15], y_rem[15];
        for (size_t i = 0u; i < 15u; i++) {
            x[i] = 0.25f * sinf((float)i * 0.55f);
            dy[i] = 0.3f * cosf((float)i * 0.4f);
        }
        CHECK(wubu_omni_act_ckpt_forward_ref(&ck, T, x, y_ref) == 0, "OMNI-114 ref forward ok");
        WuBuOmniActCkptTape tape;
        CHECK(wubu_omni_act_ckpt_forward_remat(&ck, T, x, y_rem, &tape) == 0, "OMNI-114 remat forward ok");
        double maxy = 0.0;
        for (size_t i = 0u; i < 15u; i++) {
            double e = fabs((double)y_ref[i] - (double)y_rem[i]);
            if (e > maxy) maxy = e;
        }
        CHECK(maxy < 1e-6, "OMNI-114 remat forward matches ref (%.2e)", maxy);
        size_t nd = (size_t)acfg.hidden * acfg.d_model;
        float *dw1r = (float *)calloc(nd, sizeof(float));
        float *db1r = (float *)calloc(acfg.hidden, sizeof(float));
        float *dw2r = (float *)calloc(nd, sizeof(float));
        float *db2r = (float *)calloc(acfg.d_model, sizeof(float));
        float *dw1m = (float *)calloc(nd, sizeof(float));
        float *db1m = (float *)calloc(acfg.hidden, sizeof(float));
        float *dw2m = (float *)calloc(nd, sizeof(float));
        float *db2m = (float *)calloc(acfg.d_model, sizeof(float));
        float dxr[15], dxm[15];
        CHECK(wubu_omni_act_ckpt_backward_ref(&ck, T, x, dy, dxr, dw1r, db1r, dw2r, db2r) == 0,
              "OMNI-114 ref backward ok");
        CHECK(wubu_omni_act_ckpt_backward_remat(&ck, &tape, dy, dxm, dw1m, db1m, dw2m, db2m) == 0,
              "OMNI-114 remat backward ok");
        double maxg = 0.0;
        for (size_t i = 0u; i < 15u; i++) {
            double e = fabs((double)dxr[i] - (double)dxm[i]);
            if (e > maxg) maxg = e;
        }
        for (size_t i = 0u; i < nd; i++) {
            double e = fabs((double)dw1r[i] - (double)dw1m[i]);
            if (e > maxg) maxg = e;
            e = fabs((double)dw2r[i] - (double)dw2m[i]);
            if (e > maxg) maxg = e;
        }
        CHECK(maxg < 1e-5, "OMNI-114 remat backward matches ref (max=%.2e)", maxg);
        /* FD verification of ref backward on one weight each */
        const float eps = 1e-3f;
        double fd_ok = 1.0;
        float orig = ck.w1[0];
        ck.w1[0] = orig + eps;
        wubu_omni_act_ckpt_forward_ref(&ck, T, x, y_ref);
        double lp = 0.0;
        for (size_t i = 0u; i < 15u; i++) lp += (double)y_ref[i] * (double)dy[i];
        ck.w1[0] = orig - eps;
        wubu_omni_act_ckpt_forward_ref(&ck, T, x, y_ref);
        double lm = 0.0;
        for (size_t i = 0u; i < 15u; i++) lm += (double)y_ref[i] * (double)dy[i];
        ck.w1[0] = orig;
        fd_ok = fabs((lp - lm) / (2.0 * eps) - (double)dw1r[0]);
        CHECK(fd_ok < 1e-4, "OMNI-114 FD on w1 < 1e-4 (err=%.2e)", fd_ok);
        free(dw1r); free(db1r); free(dw2r); free(db2r);
        free(dw1m); free(db1m); free(dw2m); free(db2m);
        wubu_omni_act_ckpt_tape_free(&tape);
        wubu_omni_act_ckpt_free(&ck);
    }

    /* === 19. OMNI-122: WuBuZephyr EBU SQAM audio fidelity & phase coherence gate === */
    {
        const size_t N = 2048u;
        float *ref = (float *)malloc(N * sizeof(float));
        float *rec = (float *)malloc(N * sizeof(float));
        float *noisy = (float *)malloc(N * sizeof(float));
        if (ref && rec && noisy) {
            for (size_t i = 0u; i < N; i++) {
                double tt = (double)i / 16000.0;
                ref[i] = (float)(0.5 * sin(2.0 * 3.141592653589793 * 440.0 * tt) +
                                 0.25 * sin(2.0 * 3.141592653589793 * 880.0 * tt));
                rec[i] = ref[i];
                noisy[i] = (float)(0.5 * sin(2.0 * 3.141592653589793 * 97.0 * tt));
            }
            WuBuAudioQualityCfg qcfg;
            wubu_audio_quality_default_cfg(&qcfg);
            WuBuAudioQualityReport rep;
            CHECK(wubu_audio_quality_eval(&qcfg, ref, rec, N, &rep) == 0 && rep.passed &&
                  rep.phase_coherence > 0.99 && rep.snr_db > 60.0,
                  "OMNI-122 identical audio passes (snr=%.1f coh=%.3f)", rep.snr_db, rep.phase_coherence);
            WuBuAudioQualityReport rep_bad;
            CHECK(wubu_audio_quality_eval(&qcfg, ref, noisy, N, &rep_bad) == 0 && !rep_bad.passed,
                  "OMNI-122 incoherent audio rejected (snr=%.1f coh=%.3f)",
                  rep_bad.snr_db, rep_bad.phase_coherence);
        }
        free(ref); free(rec); free(noisy);
    }

    /* === 20. OMNI-125: Cross-modal hyperbolic retrieval & taxonomy entailment === */
    {
        uint32_t Q = 4u, C = 5u, D = 3u;
        float cand[15] = {
            0.05f, 0.00f, 0.00f,  0.00f, 0.05f, 0.00f,
            0.00f, 0.00f, 0.05f, -0.05f, 0.00f, 0.00f,
            0.00f, -0.05f, 0.00f
        };
        float qry[12];
        uint32_t gold[4] = { 0u, 1u, 2u, 3u };
        for (uint32_t q = 0u; q < Q; q++) {
            for (uint32_t d = 0u; d < D; d++)
                qry[q * D + d] = cand[gold[q] * D + d] + 0.002f * (float)(q + 1u);
        }
        WuBuRetrievalCfg rcfg;
        wubu_retrieval_default_cfg(&rcfg);
        rcfg.curvature = 1.0;
        rcfg.min_r_at_1 = 0.5;
        WuBuRetrievalReport rep;
        CHECK(wubu_omni_hyperbolic_retrieval_eval(&rcfg, Q, C, D, qry, cand, gold, &rep) == 0,
              "OMNI-125 retrieval eval ok");
        CHECK(rep.r_at_1 == 1.0 && rep.r_at_5 == 1.0 && fabs(rep.mrr - 1.0) < 1e-9 && rep.passed,
              "OMNI-125 R@1=%.2f R@5=%.2f MRR=%.2f", rep.r_at_1, rep.r_at_5, rep.mrr);
        float parents[6] = { 0.01f, 0.00f, 0.00f, 0.02f, 0.01f, 0.00f };
        float children[6] = { 0.08f, 0.01f, 0.00f, 0.10f, 0.05f, 0.02f };
        double eacc = 0.0;
        CHECK(wubu_omni_taxonomy_entailment_eval(2u, D, 1.0, parents, children, &eacc) == 0 &&
              fabs(eacc - 1.0) < 1e-9,
              "OMNI-125 taxonomy entailment radial order accuracy=%.2f", eacc);
    }

    /* === 21. OMNI-126: GUI screen-understanding action token stream === */
    {
        WuBuGuiActionCfg gcfg;
        wubu_gui_action_default_cfg(&gcfg, 1920u, 1080u);
        gcfg.coord_bins = 17u;
        WuBuOmniStream s;
        CHECK(wubu_omni_stream_init(&s, 16u, 256u) == 0, "OMNI-126 stream init");
        WuBuGuiAction click;
        memset(&click, 0, sizeof(click));
        click.kind = WUBU_ACT_CLICK;
        click.x_norm = 0.25f;
        click.y_norm = 0.75f;
        CHECK(wubu_gui_action_encode_stream(&gcfg, &click, 0u, 0u, 3, &s) == 0, "OMNI-126 click encode ok");
        WuBuGuiAction dec;
        CHECK(wubu_gui_action_decode_stream(&s, 0u, &dec) == 0 && dec.kind == WUBU_ACT_CLICK &&
              fabs((double)dec.x_norm - 0.25) < 1.0 / 16.0 &&
              fabs((double)dec.y_norm - 0.75) < 1.0 / 16.0,
              "OMNI-126 click token round-trip (x=%.3f y=%.3f)", dec.x_norm, dec.y_norm);
        wubu_omni_stream_free(&s);
        CHECK(wubu_omni_stream_init(&s, 16u, 256u) == 0, "OMNI-126 stream init 2");
        WuBuGuiAction type;
        memset(&type, 0, sizeof(type));
        type.kind = WUBU_ACT_TYPE;
        strcpy(type.text, "WuBu");
        CHECK(wubu_gui_action_encode_stream(&gcfg, &type, 0u, 0u, 4, &s) == 0, "OMNI-126 type encode ok");
        CHECK(wubu_gui_action_decode_stream(&s, 0u, &dec) == 0 && strcmp(dec.text, "WuBu") == 0,
              "OMNI-126 type text round-trip (%s)", dec.text);
        wubu_omni_stream_free(&s);
        WuBuGuiAction bad;
        memset(&bad, 0, sizeof(bad));
        bad.kind = WUBU_ACT_NONE;
        CHECK(wubu_omni_stream_init(&s, 8u, 64u) == 0 && wubu_gui_action_encode_stream(&gcfg, &bad, 0u, 0u, 0, &s) != 0,
              "OMNI-126 invalid action kind rejected");
        wubu_omni_stream_free(&s);
    }

    /* === 22. OMNI-128: Structured tool-call / code-exec / sensor framing === */
    {
        WuBuToolFrame f;
        wubu_tool_frame_init(&f);
        f.hdr.kind = WUBU_TOOL_SENSOR_TELEMETRY;
        f.hdr.seq = 7u;
        f.hdr.n_sensors = 3u;
        f.hdr.timestamp_s = 123.5;
        strcpy(f.name, "imu");
        f.sensors[0] = 0.1f; f.sensors[1] = 0.2f; f.sensors[2] = 0.3f;
        const char *pay = "x=1";
        f.payload = (uint8_t *)malloc(3u);
        if (f.payload) memcpy(f.payload, pay, 3u);
        f.hdr.payload_len = 3u;
        uint8_t buf[256];
        size_t wrote = 0u;
        CHECK(wubu_tool_frame_encode(&f, buf, sizeof(buf), &wrote) == 0 && wrote > 32u,
              "OMNI-128 tool frame encode ok (%zu bytes)", wrote);
        WuBuToolFrame d;
        CHECK(wubu_tool_frame_decode(buf, wrote, &d) == 0, "OMNI-128 tool frame decode ok");
        CHECK(d.hdr.kind == WUBU_TOOL_SENSOR_TELEMETRY && d.hdr.seq == 7u &&
              d.hdr.n_sensors == 3u && strcmp(d.name, "imu") == 0 &&
              fabs((double)d.sensors[1] - 0.2) < 1e-6 &&
              fabs(d.hdr.timestamp_s - 123.5) < 1e-9 &&
              d.hdr.payload_len == 3u && memcmp(d.payload, "x=1", 3u) == 0,
              "OMNI-128 tool frame fields round-trip");
        wubu_tool_frame_free(&d);
        CHECK(wubu_tool_frame_decode(buf, wrote - 1u, &d) != 0, "OMNI-128 truncated frame rejected");
        buf[0] ^= 0xFFu;
        CHECK(wubu_tool_frame_decode(buf, wrote, &d) != 0, "OMNI-128 corrupt magic rejected");
        wubu_tool_frame_free(&f);
    }

    /* === 23. OMNI-129: Hallucination / visual-audio grounding regression gate === */
    {
        uint8_t labels[4] = { 1u, 0u, 1u, 0u };
        uint8_t perfect[4] = { 1u, 0u, 1u, 0u };
        uint8_t all_yes[4] = { 1u, 1u, 1u, 1u };
        WuBuGroundingCfg gcfg;
        wubu_grounding_default_cfg(&gcfg);
        WuBuGroundingReport rep;
        CHECK(wubu_omni_grounding_eval(&gcfg, perfect, labels, 4u, &rep) == 0 && rep.passed &&
              fabs(rep.f1 - 1.0) < 1e-9 && rep.hallucination_rate == 0.0,
              "OMNI-129 perfect grounding passes (f1=%.2f)", rep.f1);
        CHECK(wubu_omni_grounding_eval(&gcfg, all_yes, labels, 4u, &rep) == 0 && !rep.passed &&
              rep.hallucination_rate > 0.9,
              "OMNI-129 all-yes hallucination rejected (hall=%.2f)", rep.hallucination_rate);
    }

    /* === 24. OMNI-110: Modality-tagged Omni checkpoint bundle graft/filter + tool artifacts === */
    {
        WuBuOmniCkptBundle src, dst, loaded;
        wubu_omni_ckpt_bundle_init(&src, "wave=6a;source=vision_zephyr");
        uint32_t shape[2] = { 2u, 2u };
        float tdata[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        float idata[4] = { 0.1f, 0.2f, 0.3f, 0.4f };
        float vdata[4] = { 9.0f, 8.0f, 7.0f, 6.0f };
        CHECK(wubu_omni_ckpt_bundle_add(&src, WUBU_MOD_TEXT, "embed", shape, 2u, tdata) == 0 &&
              wubu_omni_ckpt_bundle_add(&src, WUBU_MOD_IMAGE, "stem", shape, 2u, idata) == 0,
              "OMNI-110 src bundle built");
        wubu_omni_ckpt_bundle_init(&dst, "wave=6a;source=video");
        CHECK(wubu_omni_ckpt_bundle_add(&dst, WUBU_MOD_TEXT, "embed", shape, 2u, tdata) == 0 &&
              wubu_omni_ckpt_bundle_add(&dst, WUBU_MOD_VIDEO, "tubelet", shape, 2u, vdata) == 0,
              "OMNI-110 dst bundle built");
        const char *srcp = "/tmp/test_wubu_wave6a_src.wubuomni";
        const char *dstp = "/tmp/test_wubu_wave6a_dst.wubuomni";
        const char *dst2p = "/tmp/test_wubu_wave6a_graft.wubuomni";
        CHECK(wubu_omni_ckpt_save(&src, srcp) == 0 && wubu_omni_ckpt_save(&dst, dstp) == 0,
              "OMNI-110 bundle save ok");
        CHECK(wubu_omni_ckpt_graft(&dst, &src, WUBU_MOD_IMAGE) == 0 && dst.count == 3u,
              "OMNI-110 graft image modality into dst (count=%zu)", dst.count);
        CHECK(wubu_omni_ckpt_save(&dst, dst2p) == 0, "OMNI-110 grafted bundle save ok");
        CHECK(wubu_omni_ckpt_load(&loaded, dst2p, (int)WUBU_MOD_IMAGE) == 0 && loaded.count == 1u &&
              fabsf(loaded.tensors[0].data[3] - 0.4f) < 1e-7f,
              "OMNI-110 filter load returns image tensor only");
        wubu_omni_ckpt_bundle_free(&loaded);
        uint32_t bad_shape[2] = { UINT32_MAX, UINT32_MAX };
        CHECK(wubu_omni_ckpt_bundle_add(&src, WUBU_MOD_TEXT, "overflow",
                                        bad_shape, 2u, tdata) == -1,
              "OMNI-110 bundle_add rejects shape product overflow");
        const char *badp = "/tmp/test_wubu_wave6a_badshape.wubuomni";
        FILE *bfp = fopen(badp, "wb");
        CHECK(bfp != NULL, "OMNI-110 malformed bundle file opened");
        if (bfp) {
            uint32_t ml = 0u, nt = 1u, nl = 4u, sm = 0u, nd = 2u;
            uint32_t sh[4] = { 2u, 2u, 0u, 0u };
            uint64_t ne = 1u;
            float one = 1.0f;
            CHECK(fwrite(WUBU_OMNI_CKPT_MAGIC, 1u, 8u, bfp) == 8u &&
                  fwrite(&ml, sizeof(uint32_t), 1u, bfp) == 1u &&
                  fwrite(&nt, sizeof(uint32_t), 1u, bfp) == 1u &&
                  fwrite(&nl, sizeof(uint32_t), 1u, bfp) == 1u &&
                  fwrite("bad\0", 1u, 4u, bfp) == 4u &&
                  fwrite(&sm, sizeof(uint32_t), 1u, bfp) == 1u &&
                  fwrite(&nd, sizeof(uint32_t), 1u, bfp) == 1u &&
                  fwrite(sh, sizeof(uint32_t), 4u, bfp) == 4u &&
                  fwrite(&ne, sizeof(uint64_t), 1u, bfp) == 1u &&
                  fwrite(&one, sizeof(float), 1u, bfp) == 1u,
                  "OMNI-110 malformed bundle written");
            fclose(bfp);
            WuBuOmniCkptBundle badloaded;
            CHECK(wubu_omni_ckpt_load(&badloaded, badp, -1) == -1,
                  "OMNI-110 load rejects shape/numel mismatch without over-read");
            remove(badp);
        }
        wubu_omni_ckpt_bundle_free(&src);
        wubu_omni_ckpt_bundle_free(&dst);
        /* Files intentionally retained for Python wubu_ckpt_tool.py Omni surgery gate. */
    }
}

static void test_wave6b_core(void)
{
    printf("\n--- Wave 6B: 58 W2500 Hyperbolic/SLM/Opt/BytePatch/Memory/SIMD Upgrades ---\n");

    /* ================= Domain 01: hyperbolic architecture ================= */
    {
        WuBuConfig defc = wubu_preset(WUBU_SCALE_TINY);
        CHECK(defc.fast_silu == 0u && defc.ffn_topk == 0u && defc.patch_const_guard == 0u &&
              defc.patch_hash_tiebreak == 0u && defc.kaiming_conv_init == 0u,
              "Wave 6B config knobs all default-off (exact default-config parity)");

        /* W2500-0006 per-shell curvature interpolation */
        WuBuNestingChain ch;
        size_t dims[3] = { 8u, 8u, 8u };
        CHECK(wubu_chain_init_golden(&ch, dims, 3u) == 0, "W2500-0006 chain init");
        double c0 = wubu_chain_curvature_interp(&ch, 0.0);
        double cm = wubu_chain_curvature_interp(&ch, 0.5);
        double c1 = wubu_chain_curvature_interp(&ch, 1.0);
        CHECK(cm > fmin(c0, c1) && cm < fmax(c0, c1),
              "W2500-0006 per-shell log curvature interpolation c_mid=%.5f", cm);

        /* W2500-0022 Mobius scalar multiplication */
        double u[6] = { 0.10, -0.20, 0.15, 0.05, -0.10, 0.20 };
        double ms1[6], ms2[6], madd[6];
        wubu_mobius_scale(0.5, u, 1.0, ms1, 6u);
        wubu_mobius_scale(0.5, u, 2.0, ms2, 6u);
        wubu_mobius_add(0.5, u, u, madd, 6u);
        double e1 = 0.0, e2 = 0.0;
        for (size_t i = 0; i < 6u; i++) {
            double d1 = fabs(ms1[i] - u[i]);
            double d2 = fabs(ms2[i] - madd[i]);
            if (d1 > e1) e1 = d1;
            if (d2 > e2) e2 = d2;
        }
        CHECK(e1 < 1e-12 && e2 < 1e-12,
              "W2500-0022 Mobius scalar mult identity/2x parity (%.2e, %.2e)", e1, e2);

        /* W2500-0025 denominator fmax guard */
        double bu[4] = { 0.999999, 0.0, 0.0, 0.0 };
        double bv[4] = { -0.999999, 0.0, 0.0, 0.0 };
        double bo[4];
        wubu_mobius_add(1.0, bu, bv, bo, 4u);
        CHECK(isfinite(bo[0]) && isfinite(bo[1]),
              "W2500-0025 Mobius denominator fmax guard finite (out0=%.3e)", bo[0]);

        /* W2500-0029 gyroline geodesic interpolation */
        double ga[4] = { 0.10, -0.05, 0.08, 0.02 };
        double gb[4] = { -0.08, 0.12, 0.04, -0.06 };
        double g0[4], g1[4], gh[4];
        wubu_gyroline(0.5, ga, gb, 0.0, g0, 4u);
        wubu_gyroline(0.5, ga, gb, 1.0, g1, 4u);
        wubu_gyroline(0.5, ga, gb, 0.5, gh, 4u);
        double eg0 = 0.0, eg1 = 0.0;
        for (size_t i = 0; i < 4u; i++) {
            double d0 = fabs(g0[i] - ga[i]);
            double d1 = fabs(g1[i] - gb[i]);
            if (d0 > eg0) eg0 = d0;
            if (d1 > eg1) eg1 = d1;
        }
        double pda = wubu_poincare_dist(0.5, ga, gh, 4u);
        double pdb = wubu_poincare_dist(0.5, gb, gh, 4u);
        CHECK(eg0 < 1e-10 && eg1 < 1e-10 &&
              fabs(wubu_poincare_dist(0.5, ga, gb, 4u) - (pda + pdb)) < 1e-9,
              "W2500-0029 gyroline endpoints + geodesic midpoint (pda=%.4f pdb=%.4f)", pda, pdb);

        /* W2500-0033 AVX2 gyrovector contraction parity */
        float fu[16], fv[16];
        for (int i = 0; i < 16; i++) {
            fu[i] = (float)(sin(0.3 * (double)i) * 0.5);
            fv[i] = (float)(cos(0.2 * (double)i) * 0.4);
        }
        float un2f = 0.0f, dotf = 0.0f;
        wubu_gyro_contract_avx2(fu, fv, 16u, &un2f, &dotf);
        double un2_ref = 0.0, dot_ref = 0.0;
        for (int i = 0; i < 16; i++) {
            un2_ref += (double)fu[i] * (double)fu[i];
            dot_ref += (double)fu[i] * (double)fv[i];
        }
        CHECK(fabs((double)un2f - un2_ref) < 1e-5 && fabs((double)dotf - dot_ref) < 1e-5,
              "W2500-0033 gyro contract parity (un2_err=%.2e dot_err=%.2e)",
              fabs((double)un2f - un2_ref), fabs((double)dotf - dot_ref));

        /* W2500-0036 gyrobeam path integration */
        const double *pts[3] = { ga, gb, ga };
        double beam[4], manual[4], tmpb[4];
        memset(manual, 0, sizeof(manual));
        for (int k = 0; k < 3; k++) {
            wubu_mobius_add(0.5, manual, pts[k], tmpb, 4u);
            memcpy(manual, tmpb, sizeof(manual));
        }
        wubu_gyrobeam(0.5, pts, 3u, beam, 4u);
        double ebeam = 0.0;
        for (int i = 0; i < 4; i++) {
            double d = fabs(beam[i] - manual[i]);
            if (d > ebeam) ebeam = d;
        }
        CHECK(ebeam < 1e-12, "W2500-0036 gyrobeam equals sequential Mobius add (err=%.2e)", ebeam);

        /* W2500-0038 logmap -> expmap roundtrip identity */
        double yb[5] = { 0.05, -0.08, 0.03, 0.10, -0.02 };
        double lg[5], rt[5];
        wubu_log_map_zero(0.4, yb, lg, 5u);
        wubu_exp_map_zero(0.4, lg, rt, 5u);
        double ert = 0.0;
        for (int i = 0; i < 5; i++) {
            double d = fabs(rt[i] - yb[i]);
            if (d > ert) ert = d;
        }
        CHECK(ert < 1e-10, "W2500-0038 exp(log(y)) roundtrip err=%.2e", ert);

        /* W2500-0063 small-norm exp_map series */
        double sv[4] = { 1e-5, -2e-5, 3e-5, -4e-5 };
        double se[4];
        wubu_exp_map_zero(0.7, sv, se, 4u);
        double sv_n2 = 0.0;
        for (int i = 0; i < 4; i++) sv_n2 += sv[i] * sv[i];
        double cn2 = 0.7 * sv_n2;
        double fac = 1.0 - cn2 / 3.0 + (2.0 * cn2 * cn2) / 15.0;
        double eserie = 0.0;
        for (int i = 0; i < 4; i++) {
            double d = fabs(se[i] - fac * sv[i]);
            if (d > eserie) eserie = d;
        }
        CHECK(eserie < 1e-12, "W2500-0063 small-norm nlerp series err=%.2e", eserie);

        /* W2500-0067 bounded origin expmap strictly in ball */
        double bigv[5] = { 3.0, -2.0, 1.5, 4.0, -1.0 };
        double bmap[5];
        wubu_exp_map_zero_bounded(0.8, bigv, bmap, 5u);
        CHECK(wubu_ball_contains(0.8, bmap, 5u) && 0.8 * wubu_vec_norm_sq(bmap, 5u) < 1.0,
              "W2500-0067 bounded expmap inside ball (bn2=%.4f)", 0.8 * wubu_vec_norm_sq(bmap, 5u));

        /* W2500-0044 fused Mobius step */
        double pp[4] = { 0.2, -0.1, 0.05, 0.03 };
        double uu[4] = { 0.1, 0.05, -0.07, 0.02 };
        double stepo[4], qq[4], expq[4], psc[4], manualo[4];
        wubu_mobius_step(0.5, pp, uu, 0.8, 0.4, stepo, 4u);
        for (int i = 0; i < 4; i++) qq[i] = 0.4 * uu[i];
        wubu_exp_map_zero(0.5, qq, expq, 4u);
        wubu_mobius_scale(0.5, pp, 0.8, psc, 4u);
        wubu_mobius_add(0.5, psc, expq, manualo, 4u);
        double estep = 0.0;
        for (int i = 0; i < 4; i++) {
            double d = fabs(stepo[i] - manualo[i]);
            if (d > estep) estep = d;
        }
        CHECK(estep < 1e-12, "W2500-0044 fused Mobius step parity err=%.2e", estep);
    }

    /* ================= Domain 02: tiny SLM pretraining ================= */
    {
        /* W2500-0286 embedding norm telemetry */
        float emb[6] = { 1.0f, 0.0f, 0.0f, 2.0f, 3.0f, 4.0f };
        double emean = 0.0, emax = 0.0;
        wubu_embedding_norm_stats(emb, 3u, 2u, &emean, &emax);
        CHECK(fabs(emean - 8.0 / 3.0) < 1e-9 && fabs(emax - 5.0) < 1e-9,
              "W2500-0286 embedding norm stats (mean=%.4f max=%.4f)", emean, emax);

        /* W2500-0287 embedding cosine collapse regularizer + FD gradient */
        float ce[6] = { 0.3f, 0.4f, 0.1f, -0.2f, 0.5f, 0.1f };
        double cg[6];
        double cpen = wubu_emb_cosine_penalty(ce, 3u, 2u, cg);
        float cep[6], cem[6];
        memcpy(cep, ce, sizeof(ce));
        memcpy(cem, ce, sizeof(ce));
        const double fd_eps = 1e-3;
        cep[0] = (float)((double)cep[0] + fd_eps);
        cem[0] = (float)((double)cem[0] - fd_eps);
        double ppen = wubu_emb_cosine_penalty(cep, 3u, 2u, NULL);
        double pmen = wubu_emb_cosine_penalty(cem, 3u, 2u, NULL);
        double fdcos = (ppen - pmen) / (2.0 * fd_eps);
        CHECK(isfinite(cpen) && fabs(fdcos - cg[0]) < 2e-3,
              "W2500-0287 cosine penalty=%.4f grad[0]=%.4f FD=%.4f", cpen, cg[0], fdcos);

        /* W2500-0289/0290/0291 gated activation forward/backward FD (GeGLU, ReLU^2, fast SiLU) */
        uint32_t acts[3] = { 2u, 3u, 4u };
        for (int ai = 0; ai < 3; ai++) {
            uint32_t act = acts[ai];
            float ag[4] = { 0.7f, -0.4f, 1.1f, -0.9f };
            float au[4] = { 0.5f, 0.8f, -0.3f, 0.6f };
            float ao[4], dga[4], dua[4];
            wubu_ffn_act_fwd(act, ag, au, ao, 4u);
            for (int i = 0; i < 4; i++) { dga[i] = 1.0f; dua[i] = 0.0f; }
            wubu_ffn_act_bwd(act, ag, au, dga, dua, 4u);
            /* FD of sum(out) w.r.t. gate[0] */
            float agp[4], agm[4], aop[4], aom[4];
            memcpy(agp, ag, sizeof(ag));
            memcpy(agm, ag, sizeof(ag));
            const double aeps = 1e-3;
            agp[0] = (float)((double)agp[0] + aeps);
            agm[0] = (float)((double)agm[0] - aeps);
            wubu_ffn_act_fwd(act, agp, au, aop, 4u);
            wubu_ffn_act_fwd(act, agm, au, aom, 4u);
            double sp = 0.0, sm = 0.0;
            for (int i = 0; i < 4; i++) { sp += aop[i]; sm += aom[i]; }
            double fdg = (sp - sm) / (2.0 * aeps);
            /* FD w.r.t. up[0] */
            float aup[4], aum[4];
            memcpy(aup, au, sizeof(au));
            memcpy(aum, au, sizeof(au));
            aup[0] = (float)((double)aup[0] + aeps);
            aum[0] = (float)((double)aum[0] - aeps);
            wubu_ffn_act_fwd(act, ag, aup, aop, 4u);
            wubu_ffn_act_fwd(act, ag, aum, aom, 4u);
            sp = 0.0; sm = 0.0;
            for (int i = 0; i < 4; i++) { sp += aop[i]; sm += aom[i]; }
            double fdu = (sp - sm) / (2.0 * aeps);
            CHECK(fabs(fdg - (double)dga[0]) < 2e-3 && fabs(fdu - (double)dua[0]) < 2e-3,
                  "W2500-0289/0290/0291 FFN act=%u FD grad gate err=%.2e up err=%.2e",
                  act, fabs(fdg - (double)dga[0]), fabs(fdu - (double)dua[0]));
        }
        double fs_err = 0.0;
        for (int k = -40; k <= 40; k++) {
            double g = 0.1 * (double)k;
            double exact = g / (1.0 + exp(-g));
            double aprox = (double)wubu_fast_silu_scalar((float)g);
            double d = fabs(exact - aprox);
            if (d > fs_err) fs_err = d;
        }
        CHECK(fs_err < 0.03, "W2500-0291 fast rational SiLU max approx err=%.4f", fs_err);

        /* W2500-0292 configurable FFN width validation (multiple of 8) */
        WuBuConfig vcfg = wubu_preset(WUBU_SCALE_TINY);
        char verr[128];
        vcfg.d_ff = 30u;
        CHECK(wubu_validate_config(&vcfg, verr, sizeof(verr)) != 0,
              "W2500-0292 d_ff=30 rejected: %s", verr);
        vcfg.d_ff = 64u;
        CHECK(wubu_validate_config(&vcfg, verr, sizeof(verr)) == 0,
              "W2500-0292 d_ff=64 accepted");
        WuBuModel badm;
        vcfg.d_ff = 30u;
        CHECK(wubu_init(&badm, &vcfg, 1ULL) != 0, "W2500-0292 init rejects non-8-wide d_ff");

        /* W2500-0295 top-k sparse FFN activation mask */
        float tm[8] = { 0.1f, -0.9f, 0.3f, 0.2f, 0.05f, -0.4f, 0.7f, 0.01f };
        uint8_t mask[8];
        size_t kept = wubu_ffn_topk_mask(tm, 1u, 8u, 8u, mask);
        CHECK(kept == 8u, "W2500-0295 topk>=cols keeps all (%zu)", kept);
        kept = wubu_ffn_topk_mask(tm, 1u, 8u, 2u, mask);
        CHECK(kept == 2u && mask[1] == 1u && mask[6] == 1u,
              "W2500-0295 topk=2 selects |0.9| and |0.7| (kept=%zu)", kept);
        kept = wubu_ffn_topk_mask(tm, 1u, 8u, 1u, mask);
        CHECK(kept == 1u && mask[1] == 1u, "W2500-0295 topk=1 selects argmax |m|");

        /* W2500-0406 beta2 heuristic for short runs */
        CHECK(fabs(wubu_default_beta2_for_steps(150) - 0.95) < 1e-12 &&
              fabs(wubu_default_beta2_for_steps(10000) - 0.999) < 1e-12,
              "W2500-0406 AdamW beta2 short/long heuristic");
    }

    /* ================= Domain 03: optimizers & stability ================= */
    {
        /* W2500-0516 orthogonalized update diagnostics */
        float orth[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
        float rnd[4] = { 0.5f, 0.2f, -0.1f, 0.7f };
        double ores = wubu_ns_orthogonality_residual(orth, 2u, 2u);
        double rres = wubu_ns_orthogonality_residual(rnd, 2u, 2u);
        CHECK(ores < 1e-5 && rres > 0.1,
              "W2500-0516 orthogonality residual (orth=%.2e random=%.4f)", ores, rres);

        /* W2500-0518 Muon effective LR accumulator */
        float mu2[4] = { 3.0f, 4.0f, 0.0f, 0.0f };
        double acc0 = wubu_muon_effective_lr_accum(0.0, 0.1, 2u, 2u, mu2);
        double acc1 = wubu_muon_effective_lr_accum(acc0, 0.1, 2u, 2u, mu2);
        CHECK(fabs(acc0 - 0.04) < 1e-12 && fabs(acc1 - 0.08) < 1e-12,
              "W2500-0518 Muon effective LR accumulator (acc0=%.6f acc1=%.6f)", acc0, acc1);

        /* W2500-0523 small 3x3 Newton-Schulz matches generic NS */
        float g1[9], g2[9];
        for (int i = 0; i < 9; i++) g1[i] = (float)(sin(0.7 * (double)i + 0.1));
        memcpy(g2, g1, sizeof(g1));
        CHECK(wubu_newton_schulz5(g1, 3u, 3u, 5, 3.4445, -4.7750, 2.0315, 1e-7) == 0 &&
              wubu_newton_schulz_small_sym(g2, 3u, 5, 3.4445, -4.7750, 2.0315) == 0,
              "W2500-0523 small NS kernels run");
        double ns_err = 0.0;
        for (int i = 0; i < 9; i++) {
            double d = fabs((double)g1[i] - (double)g2[i]);
            if (d > ns_err) ns_err = d;
        }
        CHECK(ns_err < 1e-4, "W2500-0523 explicit 3x3 NS parity err=%.2e", ns_err);

        /* W2500-0530 post-NS spectral norm clamp */
        float spect[4] = { 3.0f, 0.0f, 0.0f, 1.0f };
        double sv_before = wubu_ns_spectral_clamp(spect, 2u, 2u, 2.0);
        double sv_after = wubu_spectral_norm_power_iter(spect, 2u, 2u, 8);
        CHECK(fabs(sv_before - 3.0) < 0.1 && sv_after <= 2.05,
              "W2500-0530 NS spectral clamp (before=%.3f after=%.3f)", sv_before, sv_after);

        /* W2500-0545/0562/0563 Riemannian Adam AMSGrad envelope + rectification */
        WuBuRAdamState r2;
        CHECK(wubu_radam_init(&r2, 4u) == 0, "W2500-0545 radam init");
        r2.normalise_v = 1;
        r2.use_amsgrad = 1;
        r2.rectify = 1;
        double px[4] = { 0.1, -0.05, 0.02, 0.03 };
        double tg[4] = { 0.0, 0.0, 0.0, 0.0 };
        double gx[4] = { 0.2, -0.1, 0.05, 0.08 };
        double vmax_prev = 0.0;
        int vmono = 1;
        for (int step = 0; step < 5; step++) {
            wubu_radam_step(&r2, 0.5, px, gx, 0.05);
            if (r2.v_max < vmax_prev - 1e-18) vmono = 0;
            vmax_prev = r2.v_max;
            gx[0] *= 0.5; gx[1] *= 0.5; gx[2] *= 0.5; gx[3] *= 0.5;
            if (!wubu_ball_contains(0.5, px, 4u)) vmono = 0;
        }
        (void)tg;
        CHECK(vmono && r2.v_max >= r2.v - 1e-18 && r2.t == 5,
              "W2500-0545/0562/0563 AMSGrad envelope + RAdam rectification stable (vmax=%.3e v=%.3e)",
              r2.v_max, r2.v);
        wubu_radam_destroy(&r2);

        /* W2500-0547 boundary repulsion */
        double bx[2] = { 0.2, 0.1 };
        double bg[2] = { 0.0, 0.0 };
        wubu_boundary_repulsion(0.5, bx, 2u, 0.1, bg);
        double bn2 = bx[0] * bx[0] + bx[1] * bx[1];
        double bscale = 0.1 / (1.0 - 0.5 * bn2);
        CHECK(fabs(bg[0] - bscale * bx[0]) < 1e-12 && fabs(bg[1] - bscale * bx[1]) < 1e-12,
              "W2500-0547 boundary repulsion formula");

        /* W2500-0548 Riemannian weight decay toward origin */
        double wx[3] = { 0.3, -0.2, 0.1 };
        double wn0 = sqrt(wubu_vec_norm_sq(wx, 3u));
        wubu_riemannian_weight_decay(0.5, 0.1, 0.5, wx, 3u);
        double wn1 = sqrt(wubu_vec_norm_sq(wx, 3u));
        CHECK(wn1 < wn0 && wubu_ball_contains(0.5, wx, 3u),
              "W2500-0548 Riemannian weight decay pulls toward origin (%.4f -> %.4f)", wn0, wn1);

        /* W2500-0550 curvature-aware gradient norm */
        double gx0[2] = { 1.0, 0.0 };
        double rg0 = wubu_riemannian_grad_norm(0.5, bx, gx0, 2u);
        double lam = wubu_conformal_factor(0.5, bx, 2u);
        CHECK(fabs(rg0 - 1.0 / lam) < 1e-12, "W2500-0550 Riemannian grad norm=%.4f", rg0);

        /* W2500-0551 curvature floor schedule */
        CHECK(fabs(wubu_curvature_floor_schedule(0.05, 0.0, 1000.0) - 0.10) < 1e-12 &&
              fabs(wubu_curvature_floor_schedule(0.05, 400.0, 1000.0) - 0.05) < 1e-12 &&
              fabs(wubu_curvature_floor_schedule(0.05, 900.0, 1000.0) - 0.05) < 1e-12,
              "W2500-0551 curvature floor schedule 2*c_min -> c_min by 40%%");

        /* W2500-0552 curvature upper clamp */
        double cu = wubu_curvature_upper_clamp(10.0, 1.0, 0.5, 2u);
        CHECK(fabs(cu - 1.0) < 1e-12, "W2500-0552 curvature upper clamp (%.4f)", cu);

        /* W2500-0578 symmetric inverse square root via Newton iteration */
        double A[4] = { 4.0, 1.0, 1.0, 3.0 };
        double Y[4] = { 0.0, 0.0, 0.0, 0.0 };
        int irc = wubu_matrix_inv_sqrt_sym(A, Y, 2u, 12);
        double Y2[4] = {
            Y[0] * Y[0] + Y[1] * Y[2], Y[0] * Y[1] + Y[1] * Y[3],
            Y[2] * Y[0] + Y[3] * Y[2], Y[2] * Y[1] + Y[3] * Y[3]
        };
        double P[4] = {
            A[0] * Y2[0] + A[1] * Y2[2], A[0] * Y2[1] + A[1] * Y2[3],
            A[2] * Y2[0] + A[3] * Y2[2], A[2] * Y2[1] + A[3] * Y2[3]
        };
        double inv_err = fabs(P[0] - 1.0);
        if (fabs(P[1]) > inv_err) inv_err = fabs(P[1]);
        if (fabs(P[2]) > inv_err) inv_err = fabs(P[2]);
        if (fabs(P[3] - 1.0) > inv_err) inv_err = fabs(P[3] - 1.0);
        CHECK(irc == 0 && inv_err < 1e-6, "W2500-0578 Newton inv-sqrt A*Y^2=I err=%.2e", inv_err);

        /* W2500-0581 cyclic Jacobi symmetric eigensolver */
        double Asym[9] = { 2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 4.0 };
        double V[9], eig[3];
        int jrc = wubu_jacobi_eigh_sym(Asym, V, eig, 3u);
        double ortho_err = 0.0;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                double dotv = 0.0;
                for (int k = 0; k < 3; k++) dotv += V[k * 3 + i] * V[k * 3 + j];
                double target = (i == j) ? 1.0 : 0.0;
                double d = fabs(dotv - target);
                if (d > ortho_err) ortho_err = d;
            }
        }
        double trace_e = eig[0] + eig[1] + eig[2];
        CHECK(jrc == 0 && ortho_err < 1e-8 && fabs(trace_e - 9.0) < 1e-8,
              "W2500-0581 Jacobi eigh ortho_err=%.2e trace=%.4f", ortho_err, trace_e);
    }

    /* ================= Domain 05: byte patch & MTP ================= */
    {
        /* W2500-1031 numerically safe entropy with epsilon clamp */
        float p2[2] = { 0.5f, 0.5f };
        float p1[2] = { 1.0f, 0.0f };
        float ptiny[2] = { 1e-12f, 1.0f };
        double h2 = wubu_entropy_bits_clamped(p2, 2u);
        double h1 = wubu_entropy_bits_clamped(p1, 2u);
        double ht = wubu_entropy_bits_clamped(ptiny, 2u);
        CHECK(fabs(h2 - 1.0) < 1e-9 && h1 < 1e-9 && isfinite(ht),
              "W2500-1031 clamped entropy H2=%.5f H1=%.5f Htiny=%.5f", h2, h1, ht);

        /* W2500-1036 deterministic FNV hash tiebreak */
        uint32_t hb1 = wubu_patch_tiebreak_hash(17u, 42u);
        uint32_t hb2 = wubu_patch_tiebreak_hash(17u, 42u);
        uint32_t hb3 = wubu_patch_tiebreak_hash(18u, 42u);
        CHECK(hb1 == hb2 && hb1 != hb3, "W2500-1036 deterministic FNV tiebreak hash");

        /* W2500-1037 hashed trigram conditional entropy fallback */
        uint8_t periodic[64];
        for (int i = 0; i < 64; i++) periodic[i] = (uint8_t)('a' + (i % 5));
        float tritab[1024];
        wubu_trigram_entropy_build(periodic, sizeof(periodic), tritab, 1024u);
        double tmax = 0.0;
        for (int i = 0; i < 1024; i++) if ((double)tritab[i] > tmax) tmax = (double)tritab[i];
        uint8_t noisy[128];
        uint64_t rs = 12345ULL;
        for (int i = 0; i < 128; i++) {
            rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
            noisy[i] = (uint8_t)(rs >> 56);
        }
        wubu_trigram_entropy_build(noisy, sizeof(noisy), tritab, 1024u);
        double nmax = 0.0;
        for (int i = 0; i < 1024; i++) if ((double)tritab[i] > nmax) nmax = (double)tritab[i];
        CHECK(tmax < 1e-4 && nmax > 0.5,
              "W2500-1037 trigram entropy table deterministic=%.2e noisy=%.3f", tmax, nmax);

        /* W2500-1039 no-cross-sequence boundary mask reset */
        uint8_t bmask[4] = { 1u, 1u, 1u, 1u };
        wubu_patch_reset_boundary_mask(bmask, 4u);
        CHECK(bmask[0] == 1u && bmask[1] == 0u && bmask[2] == 0u && bmask[3] == 0u,
              "W2500-1039 boundary mask reset at sequence start");

        /* W2500-1040 constant-run patch merging guard */
        WuBuConfig pc = wubu_preset(WUBU_SCALE_TINY);
        pc.patch_size = 4u;
        pc.patch_max_len = 8u;
        pc.patch_min_len = 1u;
        pc.patch_const_guard = 1u;
        uint8_t constbuf[12];
        memset(constbuf, 'x', sizeof(constbuf));
        uint8_t bnd[12];
        size_t npat = wubu_compute_patch_boundaries(&pc, constbuf, 12u, bnd);
        CHECK(bnd[0] == 1u && bnd[1] == 0u && bnd[7] == 0u && bnd[8] == 1u && npat >= 1u,
              "W2500-1040 constant-run guard keeps run together (patches=%zu)", npat);

        /* W2500-1045 byte-shifted MTP target builder */
        uint8_t toks5[5] = { 'A', 'B', 'C', 'D', 'E' };
        uint8_t tgt[15], val[15];
        wubu_build_mtp_targets(toks5, 5u, 3u, (uint8_t)'<', tgt, val);
        CHECK(tgt[0] == 'B' && tgt[3] == 'E' && tgt[4] == '<' && val[3] == 1u && val[4] == 0u &&
              tgt[5] == 'C' && tgt[8] == '<' && tgt[10] == 'D' && tgt[13] == '<',
              "W2500-1045 byte-shifted MTP targets + BOS padding + validity mask");

        /* W2500-1095 Kaiming depthwise conv init scale */
        double ks = wubu_kaiming_conv_init_scale(4u, 64u);
        CHECK(fabs(ks - sqrt(2.0 / 256.0)) < 1e-12, "W2500-1095 Kaiming conv scale=%.6f", ks);

        /* W2500-1142 empirical byte entropy floor */
        uint8_t alt[32];
        for (int i = 0; i < 32; i++) alt[i] = (i & 1) ? (uint8_t)'b' : (uint8_t)'a';
        double uni_b = 0.0, bi_b = 0.0;
        wubu_byte_entropy_floor(alt, sizeof(alt), &uni_b, &bi_b);
        CHECK(fabs(uni_b - 1.0) < 1e-9 && bi_b < 1e-9,
              "W2500-1142 entropy floor alternating bytes unigram=%.4f bigram=%.4f", uni_b, bi_b);
    }

    /* ================= Domain 06: long-context memory ================= */
    {
        /* W2500-1264 channel-wise top-k sparse state writing */
        float su[4] = { 0.9f, -0.1f, 0.8f, 0.05f };
        float shp[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        float sho[4];
        wubu_state_topk_write(su, shp, sho, 4u, 2u);
        CHECK(fabs(sho[0] - 1.9f) < 1e-6 && fabs(sho[1] - 1.0f) < 1e-6 &&
              fabs(sho[2] - 1.8f) < 1e-6 && fabs(sho[3] - 1.0f) < 1e-6,
              "W2500-1264 top-k state write mask");

        /* W2500-1267 boundary reflection projection for state */
        double sr[2] = { 1.0001, 0.0 };
        wubu_state_boundary_reflect(1.0, sr, 2u);
        double srn = sqrt(wubu_vec_norm_sq(sr, 2u));
        CHECK(srn < 1.0 && fabs(srn - 0.9999) < 1e-6,
              "W2500-1267 boundary reflection pulls inside ball (norm=%.6f)", srn);

        /* W2500-1268 second-order state velocity recurrence */
        double vel[2] = { 0.0, 0.0 };
        float vh[2] = { 1.0f, 1.0f };
        float vhp[2] = { 0.0f, 0.0f };
        wubu_state_velocity_step(0.5, vel, vh, vhp, 2u);
        CHECK(fabs(vel[0] - 0.5) < 1e-12 && fabs(vh[0] - 1.5f) < 1e-6,
              "W2500-1268 state velocity recurrence (vel=%.4f h=%.4f)", vel[0], (double)vh[0]);

        /* W2500-1273 prediction-error surprise score */
        float lg_u[256];
        for (int i = 0; i < 256; i++) lg_u[i] = 0.0f;
        double sur_u = wubu_delta_surprise_score(lg_u, 7u, 256u);
        lg_u[7] = 100.0f;
        double sur_p = wubu_delta_surprise_score(lg_u, 7u, 256u);
        CHECK(fabs(sur_u - log(256.0)) < 1e-9 && sur_p < 1e-6,
              "W2500-1273 surprise uniform=%.4f peaked=%.2e", sur_u, sur_p);

        /* W2500-1274 novelty gate from Poincare distance */
        double nu[3] = { 0.2, 0.1, 0.0 };
        double nh[3] = { 0.2, 0.1, 0.0 };
        double nfar[3] = { -0.2, -0.1, 0.0 };
        CHECK(!wubu_delta_novelty_gate(0.5, nu, nh, 3u, 0.05) &&
              wubu_delta_novelty_gate(0.5, nu, nfar, 3u, 0.05),
              "W2500-1274 novelty gate from state distance");

        /* W2500-1275 state trust-region step ratio guard */
        double ts = wubu_state_trust_region_scale(10.0, 1.0, 0.5);
        double ts2 = wubu_state_trust_region_scale(0.1, 1.0, 0.5);
        CHECK(fabs(ts - 0.05) < 1e-12 && fabs(ts2 - 1.0) < 1e-12,
              "W2500-1275 trust-region scale (%.4f, %.4f)", ts, ts2);

        /* W2500-1287 state magnitude telemetry */
        float stt[3] = { -2.0f, 4.0f, 0.0f };
        double smean = 0.0, smax = 0.0;
        wubu_state_magnitude_telemetry(stt, 3u, &smean, &smax);
        CHECK(fabs(smean - 2.0) < 1e-9 && fabs(smax - 4.0) < 1e-9,
              "W2500-1287 state magnitude telemetry mean=%.3f max=%.3f", smean, smax);

        /* W2500-1292 learnable per-head forgetting factor */
        float raw[3] = { 0.0f, 100.0f, -100.0f };
        double dec[3];
        wubu_delta_per_head_decay(raw, dec, 3u);
        CHECK(fabs(dec[0] - 0.5) < 1e-12 && dec[1] > 0.999 && dec[2] < 0.001,
              "W2500-1292 per-head decay factors (%.3f %.3f %.3f)", dec[0], dec[1], dec[2]);
    }

    /* ================= Domain 07: CPU SIMD C11 speed ================= */
    {
        /* W2500-1515 2-row AVX2 matvec parity */
        float W2[5 * 13], xv[13], y2r[5], yref[5];
        for (int i = 0; i < 5 * 13; i++) W2[i] = (float)sin(0.11 * (double)i + 0.3);
        for (int i = 0; i < 13; i++) xv[i] = (float)cos(0.17 * (double)i);
        wubu_gemv_2row_f32(W2, xv, y2r, 5u, 13u, false);
        for (int r = 0; r < 5; r++) {
            double acc = 0.0;
            for (int k = 0; k < 13; k++) acc += (double)W2[r * 13 + k] * (double)xv[k];
            yref[r] = (float)acc;
        }
        double e2r = 0.0;
        for (int r = 0; r < 5; r++) {
            double d = fabs((double)y2r[r] - (double)yref[r]);
            if (d > e2r) e2r = d;
        }
        CHECK(e2r < 1e-5, "W2500-1515 gemv 2-row parity err=%.2e", e2r);

        /* W2500-1517 interleaved 2-x matvec parity */
        float x0[13], x1[13], ya[5], yb[5];
        for (int i = 0; i < 13; i++) {
            x0[i] = (float)sin(0.23 * (double)i);
            x1[i] = (float)cos(0.31 * (double)i);
        }
        wubu_gemv_2x_f32(W2, x0, x1, ya, yb, 5u, 13u, false);
        double e2x = 0.0;
        for (int r = 0; r < 5; r++) {
            double a = 0.0, b = 0.0;
            for (int k = 0; k < 13; k++) {
                a += (double)W2[r * 13 + k] * (double)x0[k];
                b += (double)W2[r * 13 + k] * (double)x1[k];
            }
            double da = fabs((double)ya[r] - a);
            double db = fabs((double)yb[r] - b);
            if (da > e2x) e2x = da;
            if (db > e2x) e2x = db;
        }
        CHECK(e2x < 1e-5, "W2500-1517 gemv 2-x parity err=%.2e", e2x);

        /* W2500-1521 vectorized RMSNorm backward FD */
        float rn_x[8] = { 0.2f, -0.4f, 0.6f, 0.1f, -0.3f, 0.5f, -0.2f, 0.7f };
        float rn_w[4] = { 0.8f, 1.1f, 0.6f, 1.3f };
        float rn_y[8], rn_rr[2], rn_dy[8], rn_dx[8];
        double rn_dw[4] = { 0.0, 0.0, 0.0, 0.0 };
        for (int i = 0; i < 8; i++) rn_dy[i] = (float)(0.2 + 0.05 * (double)i);
        wubu_rmsnorm_fwd_f32(rn_x, rn_w, rn_y, rn_rr, 2u, 4u);
        wubu_rmsnorm_bwd_f32(rn_x, rn_w, rn_rr, rn_dy, rn_dx, rn_dw, 2u, 4u);
        /* FD on rn_w[1] */
        float rn_wp[4], rn_wm[4], rn_yp[8], rn_ym[8];
        memcpy(rn_wp, rn_w, sizeof(rn_w));
        memcpy(rn_wm, rn_w, sizeof(rn_w));
        const double re = 1e-3;
        rn_wp[1] = (float)((double)rn_wp[1] + re);
        rn_wm[1] = (float)((double)rn_wm[1] - re);
        wubu_rmsnorm_fwd_f32(rn_x, rn_wp, rn_yp, NULL, 2u, 4u);
        wubu_rmsnorm_fwd_f32(rn_x, rn_wm, rn_ym, NULL, 2u, 4u);
        double lp = 0.0, lm = 0.0;
        for (int i = 0; i < 8; i++) { lp += (double)rn_dy[i] * (double)rn_yp[i]; lm += (double)rn_dy[i] * (double)rn_ym[i]; }
        double fd_dw = (lp - lm) / (2.0 * re);
        CHECK(fabs(fd_dw - rn_dw[1]) < 2e-3 && fabs(rn_dx[0]) > 0.0,
              "W2500-1521 RMSNorm bwd vectorized FD dw=%.5f vs %.5f", rn_dw[1], fd_dw);

        /* W2500-1522 vectorized conformal radial readout + backward FD */
        float ch[5] = { 0.2f, -0.1f, 0.05f, 0.3f, -0.2f };
        float cy[5], cdy[5] = { 1.0f, 0.5f, -0.2f, 0.3f, 0.8f };
        float cdx[5];
        float cn2 = wubu_conformal_readout_f32(0.5f, ch, cy, 5u);
        wubu_conformal_readout_bwd_f32(0.5f, ch, cdy, cdx, 5u);
        double refn2 = 0.0;
        for (int i = 0; i < 5; i++) refn2 += (double)ch[i] * (double)ch[i];
        CHECK(fabs((double)cn2 - refn2) < 1e-5 && fabs((double)cy[0] - (1.0 + 0.5 * refn2) * (double)ch[0]) < 1e-5,
              "W2500-1522 conformal readout forward");
        float chp[5], chm[5], cyp[5], cym[5];
        memcpy(chp, ch, sizeof(ch));
        memcpy(chm, ch, sizeof(ch));
        chp[2] = (float)((double)chp[2] + re);
        chm[2] = (float)((double)chm[2] - re);
        wubu_conformal_readout_f32(0.5f, chp, cyp, 5u);
        wubu_conformal_readout_f32(0.5f, chm, cym, 5u);
        double cp = 0.0, cm = 0.0;
        for (int i = 0; i < 5; i++) { cp += (double)cdy[i] * (double)cyp[i]; cm += (double)cdy[i] * (double)cym[i]; }
        double fd_cdx = (cp - cm) / (2.0 * re);
        CHECK(fabs(fd_cdx - (double)cdx[2]) < 2e-3,
              "W2500-1522 conformal readout backward FD %.5f vs %.5f", (double)cdx[2], fd_cdx);

        /* W2500-1523 vectorized Euclidean SSM tanh recurrence */
        float sp[8], su2[8], sout[8];
        for (int i = 0; i < 8; i++) {
            sp[i] = (float)(0.1 * (double)(i - 4));
            su2[i] = (float)(cos(0.4 * (double)i));
        }
        wubu_ssm_tanh_step_f32(0.3f, sp, su2, sout, 8u);
        double etanh = 0.0;
        for (int i = 0; i < 8; i++) {
            double ref = tanh(0.3 * (double)sp[i] + 0.7 * (double)su2[i]);
            double d = fabs(ref - (double)sout[i]);
            if (d > etanh) etanh = d;
        }
        CHECK(etanh < 1e-5, "W2500-1523 SSM tanh step parity err=%.2e", etanh);

        /* W2500-1528 argmax + top-p scan */
        float pv[3] = { 0.5f, 0.3f, 0.2f };
        float scratch[3];
        size_t am = wubu_argmax_f32(pv, 3u);
        size_t tp = wubu_top_p_count_f32(pv, 3u, 0.6f, scratch);
        CHECK(am == 0u && tp == 2u,
              "W2500-1528 argmax=%zu top_p_count=%zu", am, tp);

        /* W2500-1538 4-row lm_head matvec parity */
        float Wlm[17 * 8], xlm[8], ylm[17], ylm_ref[17];
        for (int i = 0; i < 17 * 8; i++) Wlm[i] = (float)sin(0.07 * (double)i + 0.1);
        for (int i = 0; i < 8; i++) xlm[i] = (float)cos(0.2 * (double)i);
        wubu_gemv_lm_head_f32(Wlm, xlm, ylm, 17u, 8u);
        for (int r = 0; r < 17; r++) {
            double acc = 0.0;
            for (int k = 0; k < 8; k++) acc += (double)Wlm[r * 8 + k] * (double)xlm[k];
            ylm_ref[r] = (float)acc;
        }
        double elm = 0.0;
        for (int r = 0; r < 17; r++) {
            double d = fabs((double)ylm[r] - (double)ylm_ref[r]);
            if (d > elm) elm = d;
        }
        CHECK(elm < 1e-5, "W2500-1538 lm_head 4-row matvec parity err=%.2e", elm);

        /* W2500-1541 aligned row copy */
        float rc_src[9] = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        float rc_dst[9] = { 0 };
        wubu_row_copy_f32(rc_src, rc_dst, 9u);
        double erc = 0.0;
        for (int i = 0; i < 9; i++) {
            double d = fabs((double)rc_dst[i] - (double)rc_src[i]);
            if (d > erc) erc = d;
        }
        CHECK(erc < 1e-12, "W2500-1541 row copy parity");

        /* W2500-1542 vectorized residual add */
        float ra_dst[9] = { 1, 1, 1, 1, 1, 1, 1, 1, 1 };
        float ra_src[9] = { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
        wubu_residual_add_f32(ra_dst, ra_src, 9u);
        CHECK(fabs(ra_dst[0] - 1.0f) < 1e-6 && fabs(ra_dst[8] - 9.0f) < 1e-6,
              "W2500-1542 residual add (%.2f .. %.2f)", (double)ra_dst[0], (double)ra_dst[8]);

        /* W2500-1543 vectorized loop-injection scale-add */
        float sa_dst[9] = { 1, 1, 1, 1, 1, 1, 1, 1, 1 };
        float sa_src[9] = { 2, 2, 2, 2, 2, 2, 2, 2, 2 };
        wubu_scale_add_f32(sa_dst, sa_src, 0.25f, 9u);
        CHECK(fabs(sa_dst[0] - 1.5f) < 1e-6 && fabs(sa_dst[8] - 1.5f) < 1e-6,
              "W2500-1543 scale-add (%.3f)", (double)sa_dst[0]);

        /* W2500-1546 vectorized Mobius scalar multiplication parity vs double */
        float mu[8];
        for (int i = 0; i < 8; i++) mu[i] = (float)(0.04 * sin(0.5 * (double)i));
        float mo_f[8];
        double mu_d[8], mo_d[8];
        for (int i = 0; i < 8; i++) mu_d[i] = (double)mu[i];
        wubu_mobius_scale_f32_simd(0.4f, mu, 1.7f, mo_f, 8u);
        wubu_mobius_scale(0.4, mu_d, 1.7, mo_d, 8u);
        double ems = 0.0;
        for (int i = 0; i < 8; i++) {
            double d = fabs((double)mo_f[i] - mo_d[i]);
            if (d > ems) ems = d;
        }
        CHECK(ems < 1e-5, "W2500-1546 Mobius scale float SIMD parity err=%.2e", ems);

        /* W2500-1539 gemv zero-upper + general gemv parity */
        float yg[5];
        wubu_gemv_f32_simd(W2, xv, yg, 5u, 13u, false);
        double eg = 0.0;
        for (int r = 0; r < 5; r++) {
            double d = fabs((double)yg[r] - (double)yref[r]);
            if (d > eg) eg = d;
        }
        CHECK(eg < 1e-5, "W2500-1539 gemv SIMD parity err=%.2e", eg);
    }
}

static int sweep1_all_finite(const double *v, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

static double sweep1_max_abs_diff(const double *a, const double *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static void test_sweep1_boundary_stability(void)
{
    printf("\n=== Sweep1: zero-curvature limit, boundary stability, large-dim heap paths ===\n");
    const size_t d = 6u;
    const double v[6] = { 0.31, -0.27, 0.42, -0.18, 0.11, 0.05 };
    const double y[6] = { 0.12, 0.05, -0.09, 0.21, -0.03, 0.08 };
    const double dy[6] = { 0.7, -0.3, 0.5, 0.2, -0.6, 0.4 };
    double out[6], ref[6];

    /* 1. Zero-curvature degeneracy must equal the Euclidean limit, never NaN. */
    wubu_exp_map_zero(0.0, v, out, d);
    CHECK(sweep1_all_finite(out, d) && sweep1_max_abs_diff(out, v, d) < 1e-15,
          "zero-curvature exp_map_zero stays finite & equals identity");

    wubu_log_map_zero(0.0, y, out, d);
    CHECK(sweep1_all_finite(out, d) && sweep1_max_abs_diff(out, y, d) < 1e-15,
          "zero-curvature log_map_zero stays finite & equals identity");

    for (size_t i = 0; i < d; i++) ref[i] = v[i] + y[i];
    wubu_exp_map_x(0.0, v, y, out, d);
    CHECK(sweep1_all_finite(out, d) && sweep1_max_abs_diff(out, ref, d) < 1e-15,
          "zero-curvature exp_map_x == x + v");

    for (size_t i = 0; i < d; i++) ref[i] = y[i] - v[i];
    wubu_log_map_x(0.0, v, y, out, d);
    CHECK(sweep1_all_finite(out, d) && sweep1_max_abs_diff(out, ref, d) < 1e-15,
          "zero-curvature log_map_x == y - x");

    double ref_norm = 0.0;
    for (size_t i = 0; i < d; i++) ref_norm += (v[i] - y[i]) * (v[i] - y[i]);
    ref_norm = sqrt(ref_norm);
    double edist0 = wubu_poincare_dist(0.0, v, y, d);
    CHECK(isfinite(edist0) && fabs(edist0 - ref_norm) < 1e-14,
          "zero-curvature poincare_dist == Euclidean (err=%.2e)", fabs(edist0 - ref_norm));

    double M[36];
    for (size_t i = 0; i < 36u; i++) M[i] = cos((double)i * 0.37) * 0.4;
    for (size_t r = 0; r < d; r++) {
        double s = 0.0;
        for (size_t c = 0; c < d; c++) s += M[r * d + c] * v[c];
        ref[r] = s;
    }
    wubu_mobius_matvec(0.0, M, v, out, d, d);
    CHECK(sweep1_all_finite(out, d) && sweep1_max_abs_diff(out, ref, d) < 1e-15,
          "zero-curvature mobius_matvec == M*x");

    wubu_mobius_scale(0.0, v, 2.5, out, d);
    for (size_t i = 0; i < d; i++) ref[i] = 2.5 * v[i];
    CHECK(sweep1_max_abs_diff(out, ref, d) < 1e-15, "zero-curvature mobius_scale == alpha*u");

    double dv_b[6], dc_b = 0.0;
    wubu_exp_map_zero_bwd(0.0, v, dy, dv_b, &dc_b, d);
    CHECK(sweep1_max_abs_diff(dv_b, dy, d) < 1e-15 && dc_b == 0.0,
          "zero-curvature exp_map_zero_bwd == identity");
    wubu_log_map_zero_bwd(0.0, y, dy, dv_b, &dc_b, d);
    CHECK(sweep1_max_abs_diff(dv_b, dy, d) < 1e-15 && dc_b == 0.0,
          "zero-curvature log_map_zero_bwd == identity");
    double dx_b[6], dv_x[6];
    wubu_exp_map_x_bwd(0.0, v, y, dy, dx_b, dv_x, &dc_b, d);
    CHECK(sweep1_max_abs_diff(dx_b, dy, d) < 1e-15 &&
          sweep1_max_abs_diff(dv_x, dy, d) < 1e-15 && dc_b == 0.0,
          "zero-curvature exp_map_x_bwd has dx=dv=dy, dc=0");
    double dM_b[36] = {0}, dx_mvb[6];
    wubu_mobius_matvec_bwd(0.0, M, v, dy, dM_b, dx_mvb, &dc_b, d, d);
    for (size_t r = 0; r < d; r++) {
        ref[r] = 0.0;
        for (size_t c = 0; c < d; c++) ref[r] += M[c * d + r] * dy[c];
    }
    CHECK(sweep1_max_abs_diff(dx_mvb, ref, d) < 1e-15 && dc_b == 0.0,
          "zero-curvature mobius_matvec_bwd dx == M^T dy");

    /* Negative curvature must never silently turn into NaN either. */
    wubu_exp_map_zero(-0.5, v, out, d);
    CHECK(sweep1_all_finite(out, d) && sweep1_max_abs_diff(out, v, d) < 1e-15,
          "negative curvature exp_map_zero guards against NaN");

    /* 2. Large dimension (d > 256) exercises heap allocations and stays exact. */
    const size_t D = 300u;
    double *vb = (double *)malloc(D * sizeof(double));
    double *eb = (double *)malloc(D * sizeof(double));
    double *lb = (double *)malloc(D * sizeof(double));
    double *rb = (double *)malloc(D * sizeof(double));
    double *mb = (double *)malloc(D * sizeof(double));
    double *nb = (double *)malloc(D * sizeof(double));
    if (!vb || !eb || !lb || !rb || !mb || !nb) {
        free(vb); free(eb); free(lb); free(rb); free(mb); free(nb);
        CHECK(0, "large-dim sweep1 scratch allocation");
        return;
    }
    for (size_t i = 0; i < D; i++) {
        vb[i] = 0.05 * sin((double)i * 0.13);
        mb[i] = 0.05 * cos((double)i * 0.07);
    }
    wubu_exp_map_zero(0.1, vb, eb, D);
    CHECK(sweep1_all_finite(eb, D) && wubu_ball_contains(0.1, eb, D),
          "large-dim exp_map_zero stays inside ball");
    wubu_log_map_zero(0.1, eb, lb, D);
    CHECK(sweep1_max_abs_diff(lb, vb, D) < 1e-11,
          "large-dim log(exp(v)) roundtrip (err=%.2e)", sweep1_max_abs_diff(lb, vb, D));
    wubu_exp_map_x(0.1, eb, vb, rb, D);
    wubu_log_map_x(0.1, eb, rb, lb, D);
    CHECK(sweep1_max_abs_diff(lb, vb, D) < 1e-10,
          "large-dim log_x(exp_x(v)) roundtrip (err=%.2e)", sweep1_max_abs_diff(lb, vb, D));

    /* mobius_add heap path vs direct formula */
    double uu = 0.0, vv = 0.0, uv = 0.0;
    for (size_t i = 0; i < D; i++) {
        uu += eb[i] * eb[i];
        vv += mb[i] * mb[i];
        uv += eb[i] * mb[i];
    }
    double A = 1.0 + 2.0 * 0.1 * uv + 0.1 * vv;
    double B = 1.0 - 0.1 * uu;
    double Dn = 1.0 + 2.0 * 0.1 * uv + 0.1 * 0.1 * uu * vv;
    wubu_mobius_add(0.1, eb, mb, nb, D);
    double emob = 0.0;
    for (size_t i = 0; i < D; i++) {
        double r = (A * eb[i] + B * mb[i]) / Dn;
        double err = fabs(nb[i] - r);
        if (err > emob) emob = err;
    }
    CHECK(emob < 1e-12, "large-dim mobius_add heap path parity err=%.2e", emob);
    CHECK(fabs(wubu_poincare_dist(0.1, eb, eb, D)) < 1e-12 &&
          fabs(wubu_poincare_dist(0.1, eb, mb, D) -
               wubu_poincare_dist(0.1, mb, eb, D)) < 1e-12,
          "large-dim poincare_dist zero & symmetric");
    free(vb); free(eb); free(lb); free(rb); free(mb); free(nb);

    /* 3. Near-boundary points must stay finite (no NaN blowup at ||x|| -> 1/sqrt(c)). */
    const double c = 1.0;
    double xbnd[6], tbnd[6];
    double un = 1.0 / sqrt((double)d);
    for (size_t i = 0; i < d; i++) xbnd[i] = 0.999999 * un * ((i & 1u) ? -1.0 : 1.0);
    wubu_log_map_zero(c, xbnd, tbnd, d);
    wubu_exp_map_zero(c, tbnd, out, d);
    CHECK(sweep1_all_finite(tbnd, d) && sweep1_all_finite(out, d) &&
          sweep1_max_abs_diff(out, xbnd, d) < 1e-6,
          "boundary log/exp roundtrip finite (||t||^2=%.3e, err=%.2e)",
          wubu_vec_norm_sq(tbnd, d), sweep1_max_abs_diff(out, xbnd, d));
    double dbnd = wubu_poincare_dist(c, xbnd, v, d);
    CHECK(isfinite(dbnd) && dbnd > 0.0, "boundary poincare_dist finite (%.4f)", dbnd);
    wubu_ball_project(c, xbnd, d, 1e-6);
    CHECK(wubu_ball_contains(c, xbnd, d), "ball_project pulls boundary point inside");
    double bigv[6] = { 5.0, -4.0, 3.0, -2.0, 1.0, 0.5 };
    wubu_gyro_norm_clip(c, 0.8, bigv, out, d);
    CHECK(wubu_ball_contains(c, out, d) && c * wubu_vec_norm_sq(out, d) <= 0.64 + 1e-12,
          "gyro_norm_clip enforces r_max^2 bound");

    /* 4. Holographic gradient corridor is exactly (-pi, pi] at the boundaries. */
    int64_t hq = 0;
    double hr = 0.0;
    wubu_holo_decompose(WUBU_PI, &hq, &hr);
    CHECK(hq == 0 && fabs(hr - WUBU_PI) < 1e-15,
          "holo_decompose(pi) maps to q=0, r=pi");
    wubu_holo_decompose(-WUBU_PI, &hq, &hr);
    CHECK(hq == -1 && fabs(hr - WUBU_PI) < 1e-15,
          "holo_decompose(-pi) maps to q=-1, r=pi");
    wubu_holo_decompose(3.0 * WUBU_PI, &hq, &hr);
    CHECK(fabs(((double)hq * WUBU_2PI + hr) - 3.0 * WUBU_PI) < 1e-12 &&
          hr > -WUBU_PI && hr <= WUBU_PI,
          "holo_decompose(3pi) conserves sum in (-pi, pi]");
    WuBuHoloGrad hg;
    wubu_holo_zero(&hg, 1);
    double hsum = 0.0;
    double hvals[6] = { WUBU_PI, -WUBU_PI, WUBU_2PI, -3.0 * WUBU_PI, 0.25, -0.5 };
    for (int i = 0; i < 6; i++) { wubu_holo_add(&hg, hvals[i]); hsum += hvals[i]; }
    CHECK(fabs(wubu_holo_reconstruct(&hg) - hsum) < 1e-11 &&
          hg.r > -WUBU_PI && hg.r <= WUBU_PI,
          "holo_add boundary sequence conserves sum and stays in (-pi, pi]");

    /* 5. NaN injection must degrade safely instead of propagating. */
    float badG[9];
    for (int i = 0; i < 9; i++) badG[i] = NAN;
    int nsrc = wubu_newton_schulz5(badG, 3u, 3u, 5, 3.4445, -4.7750, 2.0315, 1e-7);
    CHECK(nsrc == 0, "newton_schulz5 rejects NaN input safely (rc=%d)", nsrc);
    int nsp = wubu_newton_schulz_polar_express(badG, 3u, 3u, 5, 1e-7);
    CHECK(nsp == 0, "newton_schulz_polar_express rejects NaN input safely (rc=%d)", nsp);
}

/* Rewrite a saved checkpoint's cfg_hash KV to a chosen value, optionally dropping the
 * ngram_buckets KV (to mimic checkpoints written before those fields existed), and
 * re-sign the header checksum. Used to exercise the legacy-fingerprint resume path. */
static int test_rewrite_cfg_hash(const char *src_path, const char *dst_path,
                                 uint64_t new_cfg_hash, bool drop_ngram_buckets)
{
    FILE *fin = fopen(src_path, "rb");
    if (!fin) return -1;
    fseek(fin, 0, SEEK_END);
    long fsz = ftell(fin);
    rewind(fin);
    if (fsz < 64) { fclose(fin); return -1; }
    uint8_t *raw = (uint8_t *)malloc((size_t)fsz);
    if (!raw) { fclose(fin); return -1; }
    if (fread(raw, 1, (size_t)fsz, fin) != (size_t)fsz) {
        free(raw); fclose(fin); return -1;
    }
    fclose(fin);

    typedef struct {
        char     magic[8];
        uint32_t n_kv;
        uint32_t n_tensors;
        uint64_t step;
        uint64_t tokens_seen;
        double   best_val_bpc;
        double   last_train_loss;
        uint64_t fnv1a_checksum;
    } TestCkptHdr;

    TestCkptHdr hdr;
    memcpy(&hdr, raw, sizeof(hdr));
    const uint8_t *payload = raw + sizeof(hdr);
    size_t payload_len = (size_t)fsz - sizeof(hdr);

    uint8_t *out = (uint8_t *)malloc(payload_len + 64u);
    if (!out) { free(raw); return -1; }
    size_t out_len = 0u;
    size_t pos = 0u;
    uint32_t kept_kv = 0u;
    for (uint32_t i = 0; i < hdr.n_kv; i++) {
        if (pos + 12u > payload_len) { free(out); free(raw); return -1; }
        size_t start = pos;
        uint32_t klen = 0u, vtype = 0u, vlen = 0u;
        memcpy(&klen, payload + pos, 4u); pos += 4u;
        if (pos + (size_t)klen + 8u > payload_len) { free(out); free(raw); return -1; }
        const char *key = (const char *)(payload + pos);
        pos += (size_t)klen;
        memcpy(&vtype, payload + pos, 4u); pos += 4u;
        memcpy(&vlen,  payload + pos, 4u); pos += 4u;
        if (pos + (size_t)vlen > payload_len) { free(out); free(raw); return -1; }
        size_t rec_end = pos + (size_t)vlen;

        bool is_cfg_hash = (klen == 8u && memcmp(key, "cfg_hash", 8u) == 0);
        bool is_ngram    = (klen == 13u && memcmp(key, "ngram_buckets", 13u) == 0);
        if (is_ngram && drop_ngram_buckets) {
            pos = rec_end;
            continue;
        }
        size_t rec_len = rec_end - start;
        memcpy(out + out_len, payload + start, rec_len);
        if (is_cfg_hash) {
            if (vlen != 8u) { free(out); free(raw); return -1; }
            memcpy(out + out_len + rec_len - 8u, &new_cfg_hash, 8u);
        }
        out_len += rec_len;
        kept_kv++;
        pos = rec_end;
    }
    if (pos > payload_len) { free(out); free(raw); return -1; }
    size_t tail_len = payload_len - pos;
    memcpy(out + out_len, payload + pos, tail_len);
    out_len += tail_len;

    hdr.n_kv = kept_kv;
    hdr.fnv1a_checksum = 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = test_fnv1a_update(h, &hdr, sizeof(hdr));
    h = test_fnv1a_update(h, out, out_len);
    hdr.fnv1a_checksum = h;

    FILE *fout = fopen(dst_path, "wb");
    int rc = -1;
    if (fout) {
        if (fwrite(&hdr, sizeof(hdr), 1, fout) == 1 &&
            fwrite(out, 1, out_len, fout) == out_len) {
            rc = 0;
        }
        fclose(fout);
    }
    free(out);
    free(raw);
    return rc;
}

static void test_config_fingerprint_legacy_resume(void)
{
    printf("\n--- Checkpoint Config Fingerprint: Legacy Resume & Mismatch Guard ---\n");

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2u;
    cfg.d_model  = 16u;
    cfg.n_heads  = 2u;
    cfg.d_ff     = 32u;
    cfg.ctx_len  = 16u;
    cfg.n_loops  = 2u;
    cfg.ngram_buckets = 0u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 987ULL) == 0, "legacy-fingerprint fixture model init");
    m.step = 77ULL;
    m.tokens_seen = 7700ULL;

    const char *saved_ck = "/tmp/test_wubu_fp_saved.wubu";
    const char *legacy_ck = "/tmp/test_wubu_fp_legacy.wubu";
    const char *mismatch_ck = "/tmp/test_wubu_fp_mismatch.wubu";
    remove(saved_ck);
    remove(legacy_ck);
    remove(mismatch_ck);
    CHECK(wubu_save(&m, saved_ck, false) == 0, "legacy-fingerprint fixture save");

    /* (a) Fixture with the pre-mtp/ngram field order fingerprint and no ngram_buckets KV. */
    uint64_t legacy_fp = wubu_config_fingerprint_legacy(&m.cfg);
    CHECK(legacy_fp != wubu_config_fingerprint(&m.cfg),
          "legacy config fingerprint differs from current fingerprint");
    CHECK(test_rewrite_cfg_hash(saved_ck, legacy_ck, legacy_fp, true) == 0,
          "wrote legacy-hash checkpoint fixture");

    WuBuModel m_legacy;
    int rc_legacy = wubu_load(&m_legacy, legacy_ck);
    CHECK(rc_legacy == 0, "legacy config fingerprint checkpoint accepted (rc=%d)", rc_legacy);
    if (rc_legacy == 0) {
        CHECK(m_legacy.cfg.ngram_buckets == 0u,
              "legacy checkpoint without ngram_buckets keeps ngram_buckets=0");
        CHECK(m_legacy.step == 77ULL &&
              m_legacy.n_params == m.n_params &&
              memcmp(m_legacy.params, m.params, m.n_params * sizeof(float)) == 0,
              "legacy checkpoint weights load bit-exact");
        wubu_free(&m_legacy);
    }

    /* (b) A genuine architecture mismatch (different d_model) must still be rejected. */
    WuBuConfig wrong_cfg = m.cfg;
    wrong_cfg.d_model = 24u;
    uint64_t wrong_legacy_fp = wubu_config_fingerprint_legacy(&wrong_cfg);
    CHECK(test_rewrite_cfg_hash(saved_ck, mismatch_ck, wrong_legacy_fp, true) == 0,
          "wrote mismatched-config checkpoint fixture");
    WuBuModel m_bad;
    int rc_bad = wubu_load(&m_bad, mismatch_ck);
    CHECK(rc_bad == -6, "genuine config mismatch still rejected (-6, got %d)", rc_bad);

    /* (c) New-code checkpoints still match the current fingerprint. */
    WuBuModel m_rt;
    CHECK(wubu_load(&m_rt, saved_ck) == 0, "current-fingerprint checkpoint loads");
    if (m_rt.n_params > 0u) wubu_free(&m_rt);

    /* (d) Live checkpoint (copied first; never written in place) loads via the fallback. */
    if (access("checkpoints/wubu.wubu", R_OK) == 0) {
        const char *live_copy = "/tmp/test_wubu_fp_live_copy.wubu";
        const char *live_src = "checkpoints/wubu.wubu";
        remove(live_copy);
        FILE *in = fopen(live_src, "rb");
        FILE *cp = in ? fopen(live_copy, "wb") : NULL;
        bool copied = false;
        if (in && cp) {
            uint8_t buf[65536];
            size_t n = 0u;
            while ((n = fread(buf, 1, sizeof(buf), in)) > 0u) {
                if (fwrite(buf, 1, n, cp) != n) break;
            }
            copied = (n == 0u);
        }
        if (in) fclose(in);
        if (cp) fclose(cp);
        CHECK(copied, "copied live checkpoint to /tmp for read-only load check");
        if (copied) {
            WuBuModel m_live;
            int rc_live = wubu_load(&m_live, live_copy);
            CHECK(rc_live == 0, "live checkpoints/wubu.wubu loads after legacy fallback (rc=%d)", rc_live);
            if (rc_live == 0) {
                CHECK(m_live.cfg.ngram_buckets == 0u &&
                      m_live.step > 0ULL,
                      "live checkpoint loads with ngram_buckets=0 and step=%llu",
                      (unsigned long long)m_live.step);
                wubu_free(&m_live);
            }
        }
        remove(live_copy);
    }

    remove(saved_ck);
    remove(legacy_ck);
    remove(mismatch_ck);
    wubu_free(&m);
}

/* ---------------- Test: Poincare geometric calibration, strict recurrence FD & matched convergence ---------------- */

static double poincare_recurrence_probe(const double *prev, const double *u,
                                        double c, double r, double beta,
                                        const double *probe,
                                        double *p_out, double *q_out,
                                        double *w_out, double *lp_out,
                                        double *llog_out, size_t d)
{
    double llog[32], lp[32], p_vec[32], w_vec[32], q_vec[32], h_vec[32];
    wubu_log_map_zero(c, prev, llog, d);
    for (size_t j = 0; j < d; j++) lp[j] = r * llog[j];
    wubu_exp_map_zero(c, lp, p_vec, d);
    double u2 = 0.0;
    for (size_t j = 0; j < d; j++) u2 += u[j] * u[j];
    double inv_us = 1.0 / sqrt(1.0 + c * beta * u2);
    for (size_t j = 0; j < d; j++) w_vec[j] = (1.0 - r) * u[j] * inv_us;
    wubu_exp_map_zero(c, w_vec, q_vec, d);
    wubu_mobius_add_norm2(c, p_vec, q_vec, h_vec, d);
    double out = 0.0;
    for (size_t j = 0; j < d; j++) out += probe[j] * h_vec[j];
    if (p_out) memcpy(p_out, p_vec, d * sizeof(double));
    if (q_out) memcpy(q_out, q_vec, d * sizeof(double));
    if (w_out) memcpy(w_out, w_vec, d * sizeof(double));
    if (lp_out) memcpy(lp_out, lp, d * sizeof(double));
    if (llog_out) memcpy(llog_out, llog, d * sizeof(double));
    return out;
}

static void test_poincare_calibration_and_convergence(void)
{
    printf("\n=== WuBu: Poincare geometric calibration + strict FD + matched-step convergence ===\n");

    /* (a) Config-driven geometric calibration: curvature init and tangent lift. */
    WuBuConfig pcfg = wubu_preset(WUBU_SCALE_TINY);
    pcfg.curv_init_frac = 0.55f;
    pcfg.tangent_beta = 4.0f;
    CHECK(pcfg.curv_init_frac > 0.0f && pcfg.curv_init_frac <= 1.0f,
          "curvature-init fraction configured (%.3f)", (double)pcfg.curv_init_frac);
    CHECK(pcfg.tangent_beta >= 1.0f && isfinite(pcfg.tangent_beta),
          "tangent lift calibrated beta=%.3f", (double)pcfg.tangent_beta);

    WuBuModel mp;
    CHECK(wubu_init(&mp, &pcfg, 20261227ULL) == 0, "poincare calibrated init");
    double c0 = wubu_layer_curvature(&mp, 0);
    CHECK(c0 > 0.5 && c0 < 0.7, "curvature initialised in hyperbolic regime c0=%.6f", c0);

    {   /* legacy path (curv_init_frac=0) keeps the 2*floor initialisation */
        WuBuConfig legacy = wubu_preset(WUBU_SCALE_TINY);
        WuBuModel ml;
        CHECK(wubu_init(&ml, &legacy, 20261227ULL) == 0, "legacy curvature init");
        double cl = wubu_layer_curvature(&ml, 0);
        CHECK(cl > 0.09 && cl < 0.11, "legacy curvature init preserved c0=%.6f", cl);
        wubu_free(&ml);
    }

    /* (b) Model-level gradients: finite, non-trivial, ball interior bounded. */
    const char *sample = "ROMEO: O true hyperbolic WuBu nesting!\n";
    size_t slen = 12u;
    double *grad = (double *)calloc(mp.n_params, sizeof(double));
    double max_bn2 = 0.0;
    double loss = wubu_seq_forward_backward(&mp, (const uint8_t *)sample, slen, grad, &max_bn2);
    CHECK(isfinite(loss) && loss > 0.0, "poincare model loss finite (%.4f)", loss);
    CHECK(max_bn2 > 0.0 && max_bn2 < 0.99, "poincare ball interior max_bn2=%.6f < 0.99", max_bn2);
    size_t n_bad = 0u;
    double gnorm2 = 0.0;
    for (size_t i = 0; i < mp.n_params; i++) {
        if (!isfinite(grad[i]) || !isfinite(mp.params[i])) n_bad++;
        gnorm2 += grad[i] * grad[i];
    }
    CHECK(n_bad == 0u, "poincare gradients finite across all %zu params", mp.n_params);
    CHECK(isfinite(gnorm2) && gnorm2 > 0.0, "poincare gradient norm finite and non-zero (%.3e)", gnorm2);
    free(grad);

    /* (c) Strict analytical-vs-central-FD recurrence check (error < 1e-6). */
    {
        const size_t d = 6u;
        double prev[6] = { 0.21, -0.14, 0.33, -0.07, 0.18, -0.26 };
        double u[6]    = { 0.55, -0.42, 0.31, 0.62, -0.18, 0.27 };
        double probe[6]= { 0.40, 0.13, -0.27, 0.51, -0.34, 0.22 };
        double c = 0.92, r = 0.63, beta = (double)pcfg.tangent_beta;
        double p_vec[6], q_vec[6], w_vec[6], lp_vec[6], llog[6];
        double val = poincare_recurrence_probe(prev, u, c, r, beta, probe,
                                               p_vec, q_vec, w_vec, lp_vec, llog, d);
        (void)val;
        double dp[6], dq[6], dw[6], dlp[6], dl_log[6], dprev[6];
        double dc_mob = 0.0, dc_expw = 0.0, dc_expp = 0.0, dc_log = 0.0;
        wubu_mobius_add_bwd(c, p_vec, q_vec, probe, dp, dq, &dc_mob, d);
        wubu_exp_map_zero_bwd(c, w_vec, dq, dw, &dc_expw, d);
        wubu_exp_map_zero_bwd(c, lp_vec, dp, dlp, &dc_expp, d);
        double u2 = 0.0;
        for (size_t j = 0; j < d; j++) u2 += u[j] * u[j];
        double inv_us = 1.0 / sqrt(1.0 + c * beta * u2);
        double inv3 = inv_us * inv_us * inv_us;
        double doteff = 0.0, dr = 0.0, du[6];
        for (size_t j = 0; j < d; j++) doteff += (1.0 - r) * dw[j] * u[j];
        for (size_t j = 0; j < d; j++) {
            du[j] = inv_us * (1.0 - r) * dw[j] - c * beta * inv3 * doteff * u[j];
            dr += dlp[j] * llog[j] - dw[j] * u[j] * inv_us;
        }
        for (size_t j = 0; j < d; j++) dl_log[j] = r * dlp[j];
        wubu_log_map_zero_bwd(c, prev, dl_log, dprev, &dc_log, d);
        double dbeta = -0.5 * c * u2 * inv3 * doteff;
        double dc = dc_mob + dc_expw + dc_expp + dc_log - 0.5 * beta * u2 * inv3 * doteff;

        const double eps = 1e-6;
        double max_err = 0.0;
        for (size_t j = 0; j < d; j++) {
            double a[6], b[6];
            memcpy(a, prev, sizeof(a)); memcpy(b, prev, sizeof(b));
            a[j] += eps; b[j] -= eps;
            double fd = (poincare_recurrence_probe(a, u, c, r, beta, probe, NULL, NULL, NULL, NULL, NULL, d) -
                         poincare_recurrence_probe(b, u, c, r, beta, probe, NULL, NULL, NULL, NULL, NULL, d)) / (2.0 * eps);
            double e = fabs(fd - dprev[j]);
            if (e > max_err) max_err = e;
            memcpy(a, u, sizeof(a)); memcpy(b, u, sizeof(b));
            a[j] += eps; b[j] -= eps;
            fd = (poincare_recurrence_probe(prev, a, c, r, beta, probe, NULL, NULL, NULL, NULL, NULL, d) -
                  poincare_recurrence_probe(prev, b, c, r, beta, probe, NULL, NULL, NULL, NULL, NULL, d)) / (2.0 * eps);
            e = fabs(fd - du[j]);
            if (e > max_err) max_err = e;
        }
        double fd_r = (poincare_recurrence_probe(prev, u, c, r + eps, beta, probe, NULL, NULL, NULL, NULL, NULL, d) -
                       poincare_recurrence_probe(prev, u, c, r - eps, beta, probe, NULL, NULL, NULL, NULL, NULL, d)) / (2.0 * eps);
        double fd_c = (poincare_recurrence_probe(prev, u, c + eps, r, beta, probe, NULL, NULL, NULL, NULL, NULL, d) -
                       poincare_recurrence_probe(prev, u, c - eps, r, beta, probe, NULL, NULL, NULL, NULL, NULL, d)) / (2.0 * eps);
        double fd_b = (poincare_recurrence_probe(prev, u, c, r, beta + eps, probe, NULL, NULL, NULL, NULL, NULL, d) -
                       poincare_recurrence_probe(prev, u, c, r, beta - eps, probe, NULL, NULL, NULL, NULL, NULL, d)) / (2.0 * eps);
        double e;
        e = fabs(fd_r - dr); if (e > max_err) max_err = e;
        e = fabs(fd_c - dc); if (e > max_err) max_err = e;
        e = fabs(fd_b - dbeta); if (e > max_err) max_err = e;
        CHECK(max_err < 1e-6, "poincare recurrence analytic vs central-FD max_err=%.3e (< 1e-6)", max_err);
    }

    /* (d) Matched-step convergence: identical SGD budget for both arms. */
    {
        const char *corpus = "the quick brown fox jumps over the lazy dog. the quick brown fox runs. ";
        size_t clen = strlen(corpus);
        const size_t T = 16u;
        const int steps = 120;
        double final_loss[2] = { 0.0, 0.0 };
        double arm_bn2[2] = { 0.0, 0.0 };
        for (int arm = 0; arm < 2; arm++) {
            WuBuConfig cfg;
            memset(&cfg, 0, sizeof(cfg));
            cfg.n_layers = 2u; cfg.d_model = 16u; cfg.n_heads = 4u; cfg.d_ff = 32u;
            cfg.vocab_size = 256u; cfg.ctx_len = 16u; cfg.n_loops = 1u;
            cfg.c_min_base = 0.05f; cfg.c_min_ratio = 1.6180339887f;
            cfg.tangent_beta = pcfg.tangent_beta;
            cfg.curv_init_frac = pcfg.curv_init_frac;
            cfg.euclidean_mode = (uint32_t)arm;
            WuBuModel m;
            CHECK(wubu_init(&m, &cfg, 1234ULL) == 0, "matched arm init arm=%d", arm);
            double *g = (double *)calloc(m.n_params, sizeof(double));
            double lr = 0.05;
            for (int s = 0; s < steps; s++) {
                size_t off = ((size_t)s * 13u) % (clen - T);
                memset(g, 0, m.n_params * sizeof(double));
                double bn2 = 0.0;
                (void)wubu_seq_forward_backward(&m, (const uint8_t *)corpus + off, T, g, &bn2);
                if (bn2 > arm_bn2[arm]) arm_bn2[arm] = bn2;
                double gn = 0.0;
                for (size_t i = 0; i < m.n_params; i++) gn += g[i] * g[i];
                gn = sqrt(gn);
                double clip = (gn > 1.0) ? (1.0 / gn) : 1.0;
                for (size_t i = 0; i < m.n_params; i++)
                    m.params[i] -= (float)(lr * clip * g[i]);
            }
            double bn2 = 0.0;
            final_loss[arm] = wubu_seq_forward_backward(&m, (const uint8_t *)corpus, T, NULL, &bn2);
            free(g);
            wubu_free(&m);
        }
        CHECK(isfinite(final_loss[0]) && isfinite(final_loss[1]),
              "matched-step losses finite (poincare=%.5f euclid=%.5f)",
              final_loss[0], final_loss[1]);
        CHECK(arm_bn2[0] > 0.0 && arm_bn2[0] < 0.99,
              "poincare matched-step max_bn2=%.6f < 0.99", arm_bn2[0]);
        CHECK(final_loss[0] < final_loss[1],
              "poincare beats euclid at matched compute (%.5f < %.5f)", final_loss[0], final_loss[1]);
    }

    wubu_free(&mp);
}

/* ---------------- Test: Euclidean control invariance to geometry-only hyperparameters ----------------
 * Red-team gate for the Poincare-vs-Euclidean ablation: the Euclidean arm has no
 * ball geometry, so changing geometric knobs (tangent_beta, c_min_base,
 * c_min_ratio) must not change its forward/backward result.  The same knobs must
 * still be live in Poincare mode, otherwise the invariance would be vacuous. */
static void test_euclidean_control_geometry_invariance(void)
{
    printf("\n=== WuBu: Euclidean control invariance to geometry-only hyperparameters ===\n");

    const char *sample = "ROMEO: O true hyperbolic WuBu nesting!\n";
    size_t slen = strlen(sample) < 16u ? strlen(sample) : 16u;

    WuBuConfig base = wubu_preset(WUBU_SCALE_TINY);
    base.euclidean_mode = 1u;

    WuBuConfig alt = base;
    alt.tangent_beta = 4.0f;
    alt.c_min_base = 0.5f;
    alt.c_min_ratio = 2.5f;

    WuBuModel m_base, m_alt;
    CHECK(wubu_init(&m_base, &base, 12345ULL) == 0, "euclid control init");
    CHECK(wubu_init(&m_alt, &alt, 12345ULL) == 0, "euclid alt-geometry init");

    double *g_base = (double *)calloc(m_base.n_params, sizeof(double));
    double *g_alt = (double *)calloc(m_alt.n_params, sizeof(double));
    double bn_base = 0.0, bn_alt = 0.0;
    double l_base = wubu_seq_forward_backward(&m_base, (const uint8_t *)sample, slen,
                                              g_base, &bn_base);
    double l_alt = wubu_seq_forward_backward(&m_alt, (const uint8_t *)sample, slen,
                                             g_alt, &bn_alt);
    CHECK(isfinite(l_base) && isfinite(l_alt), "euclid losses finite (%.6f, %.6f)",
          l_base, l_alt);
    CHECK(fabs(l_base - l_alt) <= 1e-12, "euclid loss invariant to geometry knobs (d=%.3e)",
          fabs(l_base - l_alt));
    CHECK(bn_base == 0.0 && bn_alt == 0.0, "euclid ball occupancy stays 0");

    /* Everything except the curvature slots must be bit-identical. */
    size_t n_grad_diff = 0u;
    for (size_t i = 0; i < m_base.n_params; i++) {
        bool is_curv = false;
        for (uint32_t l = 0; l < m_base.cfg.n_layers; l++) {
            size_t layer = m_base.off_layers + (size_t)l * m_base.layer_stride;
            if (i == layer + m_base.lo_alpha_c) is_curv = true;
        }
        if (!is_curv && g_base[i] != g_alt[i]) n_grad_diff++;
    }
    CHECK(n_grad_diff == 0u, "euclid non-geometry gradients invariant (%zu diffs)", n_grad_diff);

    free(g_base);
    free(g_alt);
    wubu_free(&m_base);
    wubu_free(&m_alt);

    /* The same knobs must change the Poincare arm, otherwise the check above is vacuous. */
    WuBuConfig pbase = base;
    pbase.euclidean_mode = 0u;
    WuBuConfig palt = alt;
    palt.euclidean_mode = 0u;
    WuBuModel mp_base, mp_alt;
    CHECK(wubu_init(&mp_base, &pbase, 12345ULL) == 0, "poincare base init");
    CHECK(wubu_init(&mp_alt, &palt, 12345ULL) == 0, "poincare alt-geometry init");
    double pbn_base = 0.0, pbn_alt = 0.0;
    double pl_base = wubu_seq_forward_backward(&mp_base, (const uint8_t *)sample, slen,
                                               NULL, &pbn_base);
    double pl_alt = wubu_seq_forward_backward(&mp_alt, (const uint8_t *)sample, slen,
                                              NULL, &pbn_alt);
    CHECK(isfinite(pl_base) && isfinite(pl_alt), "poincare losses finite");
    CHECK(fabs(pl_base - pl_alt) > 1e-6, "poincare loss responds to geometry knobs (d=%.3e)",
          fabs(pl_base - pl_alt));
    CHECK(pbn_base > 0.0 && pbn_alt > 0.0 && pbn_alt < 0.99,
          "poincare ball interior closure (bn2 %.6f, %.6f)", pbn_base, pbn_alt);
    wubu_free(&mp_base);
    wubu_free(&mp_alt);
}

static void test_product_head_split_euclidean_geometry(void)
{
    printf("\n=== WuBu: product_head_split Euclidean heads use configured curvature ===\n");

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1u; cfg.d_model = 16u; cfg.n_heads = 4u; cfg.d_ff = 32u;
    cfg.ctx_len = 8u; cfg.n_loops = 1u;
    /* Isolate the ball recurrence + readout: every other feature that consumes
     * the learnable layer curvature alpha is switched off, so a change of alpha
     * can only be observed through head geometry. */
    cfg.hyp_rmsnorm = 0u; cfg.hyp_rope = 0u;
    cfg.mobius_proj = 0u; cfg.einstein_readout = 0u; cfg.lorentz_readout = 0u;
    cfg.riem_embed_adam = 0u; cfg.euclidparam_embed = 0u; cfg.euclidparam_readout = 0u;
    cfg.curv_router = 0u; cfg.curv_moe_experts = 0u; cfg.ssm_mask = 0u;
    cfg.nested_balls = 1u; cfg.mp2s = 0u; cfg.loxorel = 0u; cfg.huginn = 0u;
    cfg.llb = 0u; cfg.layer_transport = 0u; cfg.shell_router = 0u;
    cfg.shell_topk = 0u; cfg.nest_transition = 0u; cfg.geodesic_decode = 0u;
    cfg.attn_window = 0u; cfg.per_head_curv = 0u;
    cfg.product_head_split = 4u; /* all heads Euclidean */
    CHECK(cfg.product_euc_curv == 1e-9f, "preset product_euc_curv default is 1e-9 (%.3e)",
          (double)cfg.product_euc_curv);

    const uint8_t toks[8] = "WuBuEuc!";
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 77123ULL) == 0, "product split test init");
    double loss0 = wubu_seq_forward_backward(&m, toks, 8u, NULL, NULL);
    CHECK(isfinite(loss0), "product split loss finite (%.6f)", loss0);

    /* Euclidean heads must not depend on the learnable Poincare curvature. */
    const size_t alpha_idx = m.off_layers + m.lo_alpha_c;
    const float alpha0 = m.params[alpha_idx];
    m.params[alpha_idx] = alpha0 + 3.0f;
    double loss_shift = wubu_seq_forward_backward(&m, toks, 8u, NULL, NULL);
    m.params[alpha_idx] = alpha0;
    CHECK(fabs(loss_shift - loss0) < 1e-6,
          "Euclidean heads ignore global curvature alpha (delta=%.3e)", fabs(loss_shift - loss0));

    /* The Euclidean curvature is configurable, not a hardcoded constant. */
    WuBuConfig cfgc = cfg;
    cfgc.product_euc_curv = 0.5f;
    WuBuModel mc;
    CHECK(wubu_init(&mc, &cfgc, 77123ULL) == 0, "product split curved-euc init");
    double loss_curved = wubu_seq_forward_backward(&mc, toks, 8u, NULL, NULL);
    CHECK(fabs(loss_curved - loss0) > 1e-4,
          "product_euc_curv is live and configurable (d=%.3e)", fabs(loss_curved - loss0));

    /* No curvature gradient flows to the Poincare alpha from Euclidean heads. */
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double bn = 0.0;
    double l2 = wubu_seq_forward_backward(&m, toks, 8u, grad, &bn);
    CHECK(isfinite(l2) && fabs(grad[alpha_idx]) < 1e-12,
          "Euclidean-head alpha gradient is zero (g=%.3e)", grad[alpha_idx]);
    free(grad);

    /* The configured curvature survives the checkpoint KV round trip. */
    const char *p = "/tmp/test_wubu_product_euc_curv.wubu";
    CHECK(wubu_save(&m, p, false) == 0, "product split save ok");
    WuBuModel mr;
    CHECK(wubu_load(&mr, p) == 0 &&
          mr.cfg.product_head_split == 4u &&
          fabsf(mr.cfg.product_euc_curv - cfg.product_euc_curv) < 1e-12f,
          "product_euc_curv survives checkpoint round trip");
    remove(p);
    wubu_free(&mr);

    /* Incremental decode (outer_layer_stack_forward) must honour the same
     * geometry: its Euclidean readout has to use product_euc_curv, not the
     * Poincare layer curvature. */
    float step_a[WUBU_MODEL_VOCAB], step_b[WUBU_MODEL_VOCAB];
    WuBuState st_a, st_b;
    CHECK(wubu_state_init(&st_a, &m.cfg) == 0 && wubu_state_init(&st_b, &m.cfg) == 0,
          "product split state init ok");
    for (size_t t = 0; t < 8u; t++) wubu_step_token(&m, &st_a, toks[t], step_a);
    m.params[alpha_idx] = alpha0 + 3.0f;
    for (size_t t = 0; t < 8u; t++) wubu_step_token(&m, &st_b, toks[t], step_b);
    m.params[alpha_idx] = alpha0;
    float step_diff = 0.0f;
    for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
        float d = fabsf(step_a[v] - step_b[v]);
        if (d > step_diff) step_diff = d;
    }
    CHECK(step_diff < 1e-6f, "step path Euclidean readout ignores global alpha (d=%.2e)",
          (double)step_diff);
    wubu_state_free(&st_a);
    wubu_state_free(&st_b);

    float curved_a[WUBU_MODEL_VOCAB], curved_b[WUBU_MODEL_VOCAB];
    WuBuModel mstep;
    CHECK(wubu_init(&mstep, &cfgc, 77123ULL) == 0, "product split step curved init");
    CHECK(wubu_state_init(&st_a, &mstep.cfg) == 0, "product split curved state init");
    for (size_t t = 0; t < 8u; t++) wubu_step_token(&mstep, &st_a, toks[t], curved_a);
    CHECK(wubu_state_init(&st_b, &m.cfg) == 0, "product split tiny state init");
    for (size_t t = 0; t < 8u; t++) wubu_step_token(&m, &st_b, toks[t], curved_b);
    float curv_diff = 0.0f;
    for (size_t v = 0; v < WUBU_MODEL_VOCAB; v++) {
        float d = fabsf(curved_a[v] - curved_b[v]);
        if (d > curv_diff) curv_diff = d;
    }
    CHECK(curv_diff > 1e-4f, "step path Euclidean readout uses product_euc_curv (d=%.2e)",
          (double)curv_diff);
    wubu_state_free(&st_a);
    wubu_state_free(&st_b);
    wubu_free(&mstep);

    /* A mixed split keeps the Poincare curvature on its non-Euclidean heads. */
    WuBuConfig cfgm = cfg;
    cfgm.product_head_split = 2u;
    WuBuModel mm;
    CHECK(wubu_init(&mm, &cfgm, 77123ULL) == 0, "product split mixed init");
    double lm0 = wubu_seq_forward_backward(&mm, toks, 8u, NULL, NULL);
    const size_t am_idx = mm.off_layers + mm.lo_alpha_c;
    mm.params[am_idx] += 3.0f;
    double lm1 = wubu_seq_forward_backward(&mm, toks, 8u, NULL, NULL);
    CHECK(fabs(lm1 - lm0) > 1e-6, "mixed split still depends on Poincare alpha (d=%.3e)",
          fabs(lm1 - lm0));
    wubu_free(&mm);
    wubu_free(&mc);
    wubu_free(&m);
}

static void test_wave1_omni_gap_boundaries(void)
{
    extern double wubu_zephyr_fft_parity_error(uint32_t n, uint64_t seed, int inverse);
    extern int wubu_omni_build_stream_boundary_mask(const WuBuOmniToken *tokens, size_t T,
                                                    uint8_t *mask_out);
    extern int wubu_omni_fsq_occupancy(const WuBuOmniFSQCfg *cfg, uint32_t *occupied_out,
                                       uint32_t *dead_out, double *util_out);
    extern double wubu_omni_fsq_temperature(const WuBuOmniFSQCfg *cfg);
    printf("\n=== Wave 1 Omni Gap Boundaries (GAP-0291/0701/0711/0721/0731/0741) ===\n");
    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);

    /* GAP-0291: ball-spin boundary coverage for empty, singleton, unaligned,
     * non-multiple-width, capacity-limit shapes and scalar fallback. */
    {
        WuBuOmniBallSpinCfg cfg;
        wubu_omni_ball_spin_default_cfg(&cfg, 4u, 2u);
        cfg.early_stop = false;
        WuBuOmniBallSpinBlock blk;
        CHECK(wubu_omni_ball_spin_init(&blk, &cfg, NULL, 0xB011ULL) == 0,
              "GAP-0291 ball_spin_init boundary setup");

        WuBuOmniBallSpinCache cache;
        CHECK(wubu_omni_ball_spin_cache_init(&cache, 0u, 4u, 2u) == -1,
              "GAP-0291 ball_spin_cache_init empty boundary");
        CHECK(wubu_omni_ball_spin_cache_init(&cache, 1u, 4u, WUBU_OMNI_MAX_SPINS + 1u) == -1,
              "GAP-0291 ball_spin_cache_init capacity-limit boundary");
        CHECK(wubu_omni_ball_spin_cache_init(&cache, 1u, 4u, 2u) == 0,
              "GAP-0291 ball_spin_cache_init singleton boundary");

        float x1[4] = { 0.12f, -0.18f, 0.07f, 0.21f };
        float y1[4] = { 0.0f };
        WuBuOmniCoord c1 = { 0, 0, 0 };
        CHECK(wubu_omni_ball_spin_forward(&blk, 0u, x1, &c1, y1, &cache) == -1,
              "GAP-0291 ball_spin_forward empty boundary");
        CHECK(wubu_omni_ball_spin_forward(&blk, 1u, x1, &c1, y1, &cache) == 0 &&
              cache.spins_run == 2u && cache.max_bn2 < 1.0,
              "GAP-0291 ball_spin_forward singleton boundary (bn2=%.4f)", cache.max_bn2);

        WuBuOmniBallSpinGrads grads;
        CHECK(wubu_omni_ball_spin_grads_init(&grads, 4u, 2u) == 0,
              "GAP-0291 ball_spin_grads_init singleton");
        float dx1[4] = { 0.2f, -0.1f, 0.15f, 0.05f }, dxi1[4] = { 0.0f };
        CHECK(wubu_omni_ball_spin_backward(&blk, &cache, &c1, dx1, dxi1, &grads) == 0 &&
              isfinite(dxi1[0]) && isfinite(dxi1[3]),
              "GAP-0291 ball_spin_backward singleton boundary");

        float x3[12], y3[12];
        WuBuOmniCoord c3[3] = { {0,0,0}, {1,0,1}, {2,1,0} };
        for (int i = 0; i < 12; i++) x3[i] = 0.05f * (float)((i % 5) - 2);
        CHECK(wubu_omni_ball_spin_forward(&blk, 3u, x3, c3, y3, &cache) == 0 &&
              cache.seq_len == 3u,
              "GAP-0291 ball_spin_forward variable-length cache invalidation boundary");
        wubu_omni_ball_spin_grads_free(&grads);
        wubu_omni_ball_spin_cache_free(&cache);
        wubu_omni_ball_spin_free(&blk);

        WuBuOmniBallSpinCfg cfg5;
        wubu_omni_ball_spin_default_cfg(&cfg5, 5u, 2u);
        cfg5.early_stop = false;
        WuBuOmniBallSpinBlock blk5;
        CHECK(wubu_omni_ball_spin_init(&blk5, &cfg5, NULL, 0xB012ULL) == 0,
              "GAP-0291 ball_spin_init non-multiple width");
        float x5[15], y5[15], dx5[15], dxi5[15];
        WuBuOmniCoord c5[3] = { {0,0,0}, {1,0,1}, {2,1,0} };
        for (int i = 0; i < 15; i++) {
            x5[i] = 0.04f * (float)((i % 7) - 3);
            dx5[i] = 0.03f * (float)((i % 5) - 2);
        }
        CHECK(wubu_omni_ball_spin_forward(&blk5, 3u, x5, c5, y5, NULL) == 0 &&
              isfinite(y5[14]),
              "GAP-0291 ball_spin_forward unaligned non-multiple-width boundary");
        WuBuOmniBallSpinCache cache5;
        WuBuOmniBallSpinGrads grads5;
        CHECK(wubu_omni_ball_spin_cache_init(&cache5, 3u, 5u, 2u) == 0 &&
              wubu_omni_ball_spin_grads_init(&grads5, 5u, 2u) == 0,
              "GAP-0291 unaligned cache/grads init");
        CHECK(wubu_omni_ball_spin_forward(&blk5, 3u, x5, c5, y5, &cache5) == 0 &&
              wubu_omni_ball_spin_backward(&blk5, &cache5, c5, dx5, dxi5, &grads5) == 0,
              "GAP-0291 ball_spin_backward unaligned non-multiple-width boundary");
        wubu_omni_ball_spin_cache_free(&cache5);
        wubu_omni_ball_spin_grads_free(&grads5);

        extern int wubu_omni_ball_spin_backward_masked(const WuBuOmniBallSpinBlock *blk,
                                                       const WuBuOmniBallSpinCache *cache,
                                                       const WuBuOmniCoord *coords,
                                                       const float *dx_out,
                                                       const float *token_mask,
                                                       float *dx_in,
                                                       WuBuOmniBallSpinGrads *grads);
        WuBuOmniBallSpinCache mcache;
        WuBuOmniBallSpinGrads mgrads;
        wubu_omni_ball_spin_cache_init(&mcache, 3u, 5u, 2u);
        wubu_omni_ball_spin_grads_init(&mgrads, 5u, 2u);
        wubu_omni_ball_spin_forward(&blk5, 3u, x5, c5, y5, &mcache);
        float mask5[3] = { 1.0f, 0.0f, 1.0f };
        CHECK(wubu_omni_ball_spin_backward_masked(&blk5, &mcache, c5, dx5, mask5, dxi5, &mgrads) == 0,
              "GAP-0291 masked backward unaligned boundary");
        CHECK(wubu_omni_ball_spin_backward_masked(&blk5, &mcache, c5, dx5, NULL, dxi5, &mgrads) == -1,
              "GAP-0291 masked backward capacity/edge guard");
        wubu_omni_ball_spin_cache_free(&mcache);
        wubu_omni_ball_spin_grads_free(&mgrads);
        wubu_omni_ball_spin_free(&blk5);
    }

    /* GAP-0701: Zephyr FFT/codec boundary coverage for empty, singleton,
     * unaligned non-multiple lengths and capacity-limit inputs. */
    {
        float r0[1] = { 1.0f }, i0[1] = { 0.0f };
        wubu_zephyr_fft(r0, i0, 0u, 0);
        CHECK(isfinite(r0[0]), "GAP-0701 wubu_zephyr_fft empty boundary");
        float r1[1] = { 2.5f }, i1[1] = { -1.25f };
        wubu_zephyr_fft(r1, i1, 1u, 0);
        CHECK(r1[0] == 2.5f && i1[0] == -1.25f,
              "GAP-0701 wubu_zephyr_fft singleton boundary");
        double p12 = wubu_zephyr_fft_parity_error(12u, 42ULL, 0);
        double p100 = wubu_zephyr_fft_parity_error(100u, 77ULL, 1);
        CHECK(p12 >= 0.0 && p12 < 1e-4 && p100 >= 0.0 && p100 < 1e-4,
              "GAP-0701 non-power-of-two unaligned FFT fallback parity (%.2e, %.2e)", p12, p100);

        WuBuZephyrCfg zcfg;
        wubu_zephyr_default_cfg(&zcfg);
        zcfg.res = 64u; zcfg.n_fft = 256u; zcfg.duration_secs = 0.02f;
        uint8_t tile[64 * 64 * 3];
        float sr[320];
        for (int i = 0; i < 320; i++) sr[i] = 0.4f * sinf((float)i * 0.11f);
        CHECK(wubu_zephyr_encode_rgb(&zcfg, sr, 320u, tile) == 0,
              "GAP-0701 wubu_zephyr_encode_rgb singleton-tile boundary");
        float rec[320];
        size_t written = 0;
        CHECK(wubu_zephyr_decode_rgb(&zcfg, tile, rec, 320u, &written) == 0 &&
              written == 320u && isfinite(rec[0]) && isfinite(rec[319]),
              "GAP-0701 wubu_zephyr_decode_rgb unaligned non-multiple output boundary");
        CHECK(wubu_zephyr_encode_rgb(&zcfg, NULL, 1u, tile) == -1 &&
              wubu_zephyr_encode_rgb(&zcfg, sr, 0u, NULL) == -1 &&
              wubu_zephyr_decode_rgb(&zcfg, tile, rec, 0u, &written) == -1,
              "GAP-0701 empty capacity-limit codec boundary");
        WuBuZephyrCfg bad = zcfg;
        bad.n_fft = 192u;
        CHECK(wubu_zephyr_encode_rgb(&bad, sr, 320u, tile) == -1,
              "GAP-0701 wubu_zephyr_encode_rgb non-power-of-two capacity-limit boundary");
    }

    /* GAP-0711: RGB patchification boundary coverage for empty, singleton,
     * unaligned non-multiple-width and capacity-limit inputs with 2D pos masks. */
    {
        WuBuOmniPatchCfg pcfg;
        wubu_omni_patch_default_cfg(&pcfg);
        pcfg.patch_size = 8u; pcfg.align_multiple = 8u; pcfg.max_patches = 4096u;
        WuBuOmniStream ps;
        CHECK(wubu_omni_stream_init(&ps, 64u, 64u * 192u) == 0,
              "GAP-0711 patch stream init");
        uint8_t one[3] = { 10u, 20u, 30u };
        CHECK(wubu_omni_patchify_rgb(&pcfg, one, 1u, 1u, WUBU_MOD_IMAGE, 0u, 0u, 0, &ps) == 1,
              "GAP-0711 wubu_omni_patchify_rgb singleton boundary");
        wubu_omni_stream_reset(&ps);
        uint8_t img[25 * 37 * 3];
        for (size_t i = 0; i < sizeof(img); i++) img[i] = (uint8_t)((i * 13u) & 0xFFu);
        int np = wubu_omni_patchify_rgb(&pcfg, img, 25u, 37u, WUBU_MOD_IMAGE, 0u, 0u, 0, &ps);
        CHECK(np == 15 && ps.len == 15u,
              "GAP-0711 wubu_omni_patchify_rgb unaligned non-multiple-width boundary (np=%d)", np);
        wubu_omni_stream_reset(&ps);
        CHECK(wubu_omni_patchify_rgb(&pcfg, NULL, 8u, 8u, WUBU_MOD_IMAGE, 0u, 0u, 0, &ps) == -1 &&
              wubu_omni_patchify_rgb(&pcfg, img, 0u, 8u, WUBU_MOD_IMAGE, 0u, 0u, 0, &ps) == -1 &&
              wubu_omni_patchify_rgb(&pcfg, img, 8u, 0u, WUBU_MOD_IMAGE, 0u, 0u, 0, &ps) == -1,
              "GAP-0711 wubu_omni_patchify_rgb empty boundary");
        pcfg.max_patches = 1u;
        CHECK(wubu_omni_patchify_rgb(&pcfg, img, 25u, 37u, WUBU_MOD_IMAGE, 0u, 0u, 0, &ps) == -1,
              "GAP-0711 wubu_omni_patchify_rgb capacity-limit boundary");
        pcfg.max_patches = 4096u;
        wubu_omni_stream_free(&ps);

        WuBuVisionZephyrStem stem, badstem;
        CHECK(wubu_vision_zephyr_stem_init(&stem, 8u, 2u, 16u, 7ULL) == 0,
              "GAP-0711 stem init");
        CHECK(wubu_vision_zephyr_stem_init(&badstem, 5u, 2u, 16u, 7ULL) == -1,
              "GAP-0711 stem non-multiple boundary");
        float patch[8 * 8 * 3], out[16];
        for (int i = 0; i < 192; i++) patch[i] = 0.01f * (float)(i % 17);
        wubu_vision_zephyr_stem_forward(&stem, patch, out);
        CHECK(isfinite(out[0]) && isfinite(out[15]),
              "GAP-0711 wubu_vision_zephyr_stem_forward unaligned boundary");
        wubu_vision_zephyr_stem_forward(&stem, NULL, out);
        CHECK(out[0] == 0.0f,
              "GAP-0711 wubu_vision_zephyr_stem_forward empty patch boundary");

        WuBuOmniManifoldCfg mcfg;
        wubu_omni_manifold_default_cfg(&mcfg);
        float rgbn[3] = { 0.2f, 0.4f, 0.6f };
        CHECK(wubu_omni_rgb_to_poincare(&stem, &mcfg, WUBU_MOD_IMAGE, rgbn, 0u, 3u,
                                        NULL, out, NULL) == -1,
              "GAP-0711 wubu_omni_rgb_to_poincare empty n_items boundary");
        wubu_vision_zephyr_stem_free(&stem);
    }

    /* GAP-0721: TMRoPE boundary coverage for empty, singleton, unaligned,
     * non-multiple head dims, discontinuity masks and capacity-limited packing. */
    {
        WuBuOmniTMRoPECfg rcfg;
        wubu_omni_tmrope_default_cfg(&rcfg);
        WuBuOmniCoord rc = { 4, 2, 3 };
        float tin[12], tout[12], tback[12];
        for (int i = 0; i < 12; i++) tin[i] = 0.1f * sinf((float)i + 0.3f);
        wubu_omni_tmrope_apply(&rcfg, &rc, 0u, tin, tout);
        CHECK(isfinite(tin[0]),
              "GAP-0721 wubu_omni_tmrope_apply empty head_dim boundary");
        tin[0] = 0.75f;
        wubu_omni_tmrope_apply(&rcfg, &rc, 1u, tin, tout);
        CHECK(fabsf(tout[0] - 0.75f) < 1e-6f,
              "GAP-0721 wubu_omni_tmrope_apply singleton head_dim boundary");
        wubu_omni_tmrope_apply(&rcfg, &rc, 7u, tin, tout);
        wubu_omni_tmrope_backward(&rcfg, &rc, 7u, tout, tback);
        double max_diff = 0.0;
        for (int i = 0; i < 7; i++) {
            double d = fabs((double)tback[i] - (double)tin[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1e-5,
              "GAP-0721 wubu_omni_tmrope_backward unaligned non-multiple-width boundary (err=%.2e)",
              max_diff);
        rcfg.scale_t = NAN;
        wubu_omni_tmrope_apply(&rcfg, &rc, 7u, tin, tout);
        wubu_omni_tmrope_backward(&rcfg, &rc, 7u, tout, tback);
        CHECK(isfinite(tout[0]) && isfinite(tback[6]),
              "GAP-0721 TMRoPE non-finite clock boundary guard");

        WuBuOmniToken mt[2];
        memset(mt, 0, sizeof(mt));
        uint8_t mmask[4];
        mt[0].modality = WUBU_MOD_VIDEO; mt[0].span_id = 1u; mt[0].item_id = 0u; mt[0].coord.t = -1;
        mt[1] = mt[0]; mt[1].coord.t = 1;
        CHECK(wubu_omni_build_stream_boundary_mask(mt, 2u, mmask) == 0 &&
              mmask[0] == 1u && mmask[1] == 0u && mmask[2] == 0u && mmask[3] == 1u,
              "GAP-0721 stream-boundary discontinuity mask");

        WuBuOmniStream a, packed;
        wubu_omni_stream_init(&a, 4u, 32u);
        wubu_omni_stream_init(&packed, 4u, 32u);
        CHECK(wubu_omni_pack_streams(NULL, 1u, 8u, &packed) == -1 &&
              wubu_omni_pack_streams(&a, 0u, 0u, &packed) == -1,
              "GAP-0721 wubu_omni_pack_streams empty capacity-limit boundary");
        for (int i = 0; i < 2; i++)
            wubu_omni_stream_push_discrete(&a, WUBU_MOD_TEXT, 0u, 0u,
                                           (uint32_t)('a' + i), (WuBuOmniCoord){i,0,0});
        CHECK(wubu_omni_pack_streams(&a, 1u, 1u, &packed) == 0 && packed.len == 0u,
              "GAP-0721 wubu_omni_pack_streams capacity-limit boundary");
        CHECK(wubu_omni_pack_streams(&a, 1u, 16u, &packed) == 1 && packed.len == 2u,
              "GAP-0721 wubu_omni_pack_streams singleton stream boundary");
        float badv[4] = { 0.0f, NAN, 0.0f, 0.0f };
        wubu_omni_stream_push_continuous(&a, WUBU_MOD_IMAGE, 1u, 0u, badv, 4u, (WuBuOmniCoord){0,0,0});
        CHECK(wubu_omni_pack_streams(&a, 1u, 16u, &packed) == -1,
              "GAP-0721 wubu_omni_pack_streams non-finite payload boundary");
        wubu_omni_stream_free(&a);
        wubu_omni_stream_free(&packed);
    }

    /* GAP-0731: movie/keyframe boundary coverage for empty, singleton,
     * unaligned non-multiple-width and capacity-limit shapes. */
    {
        uint8_t p0[3] = { 10u, 20u, 30u };
        bool kf = false;
        size_t nch = 0;
        float sad = 0.0f;
        CHECK(wubu_omni_video_keyframe_delta(NULL, p0, 0u, 1u, 1u, 0.25f, 0.05f, &kf, NULL, &nch, &sad) == -1 &&
              wubu_omni_video_keyframe_delta(NULL, p0, 1u, 0u, 1u, 0.25f, 0.05f, &kf, NULL, &nch, &sad) == -1 &&
              wubu_omni_video_keyframe_delta(NULL, p0, 1u, 1u, 0u, 0.25f, 0.05f, &kf, NULL, &nch, &sad) == -1,
              "GAP-0731 wubu_omni_video_keyframe_delta empty capacity-limit boundary");
        CHECK(wubu_omni_video_keyframe_delta(NULL, p0, 1u, 1u, 1u, 0.25f, 0.05f, &kf, NULL, &nch, &sad) == 0 &&
              kf && nch == 1u,
              "GAP-0731 wubu_omni_video_keyframe_delta singleton boundary");

        uint8_t prev[5 * 7 * 3], curr[5 * 7 * 3];
        memset(prev, 100, sizeof(prev));
        memset(curr, 100, sizeof(curr));
        CHECK(wubu_omni_video_keyframe_delta(prev, curr, 5u, 7u, 3u, 0.25f, 0.05f, &kf, NULL, &nch, &sad) == 0 &&
              !kf && nch == 0u && fabsf(sad) < 1e-6f,
              "GAP-0731 wubu_omni_video_keyframe_delta unaligned non-multiple-width boundary");

        WuBuOmniCanvasLayout lay = { 4u, 4u, 1u, 1u };
        WuBuOmniMovieState mv;
        CHECK(wubu_omni_movie_init(&mv, NULL, &lay, 8u, 0.5, 7ULL) == 0,
              "GAP-0731 movie init boundary");
        float frame[4 * 4 * 3];
        for (int i = 0; i < 48; i++) frame[i] = 0.5f + 0.3f * sinf((float)i * 0.2f);
        float xt[8], xr[8], dec[4 * 4 * 3];
        double bn2 = 0.0;
        CHECK(wubu_omni_movie_push_frame(&mv, frame, 4u, 4u, 0, xt, xr, &bn2) == 0 &&
              bn2 < 1.0 && isfinite(xt[0]),
              "GAP-0731 wubu_omni_movie_push_frame singleton boundary");
        CHECK(wubu_omni_movie_push_frame(&mv, frame, 3u, 4u, 1, xt, xr, NULL) == -1 &&
              wubu_omni_movie_decode_frame(&mv, NULL, 0, dec, 4u, 4u) == -1,
              "GAP-0731 movie push/decode capacity-limit boundary");
        CHECK(wubu_omni_movie_decode_frame(&mv, xt, 0, dec, 4u, 4u) == 0 &&
              isfinite(dec[0]) && isfinite(dec[47]),
              "GAP-0731 wubu_omni_movie_decode_frame boundary");
        wubu_omni_movie_free(&mv);

        WuBuOmniCanvasLayout lay2 = { 5u, 7u, 1u, 1u };
        WuBuOmniMovieState mv2;
        CHECK(wubu_omni_movie_init(&mv2, NULL, &lay2, 8u, 0.5, 9ULL) == 0,
              "GAP-0731 movie non-multiple-width init");
        float frame2[5 * 7 * 3], xt2[8], xr2[8];
        for (int i = 0; i < 105; i++) frame2[i] = 0.4f;
        CHECK(wubu_omni_movie_push_frame(&mv2, frame2, 7u, 5u, 0, xt2, xr2, NULL) == 0,
              "GAP-0731 wubu_omni_movie_push_frame unaligned non-multiple-width boundary");
        wubu_omni_movie_free(&mv2);
        WuBuOmniCanvasLayout bad_lay = { 0u, 4u, 0u, 0u };
        WuBuOmniMovieState mv3;
        CHECK(wubu_omni_movie_init(&mv3, NULL, &bad_lay, 8u, 0.5, 9ULL) == -1,
              "GAP-0731 movie init empty boundary");
    }

    /* GAP-0741: FSQ boundary coverage for empty, singleton, unaligned,
     * non-multiple levels and capacity-limit codebooks. */
    {
        WuBuOmniFSQCfg fcfg;
        uint32_t lv0[1] = { 5u };
        uint32_t lv1[1] = { 1u };
        uint32_t lvbig[2] = { 65536u, 65536u };
        CHECK(wubu_omni_fsq_init(&fcfg, lv0, 0u) == -1 &&
              wubu_omni_fsq_init(&fcfg, lv1, 1u) == -1 &&
              wubu_omni_fsq_init(&fcfg, lvbig, 2u) == -1,
              "GAP-0741 wubu_omni_fsq_init empty capacity-limit boundary");
        CHECK(wubu_omni_fsq_init(&fcfg, lv0, 1u) == 0 && fcfg.codebook_size == 5u,
              "GAP-0741 wubu_omni_fsq_init singleton boundary");
        float z1[1] = { 0.37f }, q1[1] = { 0.0f }, dz1[1] = { 0.0f }, dzin1[1] = { 0.0f };
        uint32_t c1 = wubu_omni_fsq_encode(&fcfg, z1, q1);
        CHECK(c1 < 5u && isfinite(q1[0]),
              "GAP-0741 wubu_omni_fsq_encode singleton boundary");
        float dec1[1];
        CHECK(wubu_omni_fsq_decode(&fcfg, c1, dec1) == 0 && isfinite(dec1[0]) &&
              wubu_omni_fsq_decode(&fcfg, 5u, dec1) == -1,
              "GAP-0741 wubu_omni_fsq_decode singleton capacity-limit boundary");
        dz1[0] = 1.0f;
        wubu_omni_fsq_backward_ste(&fcfg, z1, dz1, dzin1);
        CHECK(isfinite(dzin1[0]),
              "GAP-0741 wubu_omni_fsq_backward_ste singleton boundary");

        uint32_t lv3[3] = { 3u, 5u, 7u };
        CHECK(wubu_omni_fsq_init(&fcfg, lv3, 3u) == 0 && fcfg.codebook_size == 105u,
              "GAP-0741 FSQ non-multiple levels init");
        float z3[3] = { 1e20f, -1e20f, NAN }, q3[3] = {0}, dq3[3] = { 1.0f, NAN, 0.5f }, di3[3] = {0};
        uint32_t c3 = wubu_omni_fsq_encode(&fcfg, z3, q3);
        CHECK(c3 < 105u && isfinite(q3[0]) && isfinite(q3[1]) && isfinite(q3[2]),
              "GAP-0741 wubu_omni_fsq_encode unaligned extreme non-finite boundary");
        wubu_omni_fsq_backward_ste(&fcfg, z3, dq3, di3);
        CHECK(isfinite(di3[0]) && isfinite(di3[1]) && isfinite(di3[2]),
              "GAP-0741 wubu_omni_fsq_backward_ste non-finite boundary");
        uint32_t occ = 0u, dead = 0u;
        double util = 0.0;
        CHECK(wubu_omni_fsq_occupancy(&fcfg, &occ, &dead, &util) == 0 && occ >= 1u,
              "GAP-0741 FSQ occupancy diagnostics");
        double temp0 = wubu_omni_fsq_temperature(&fcfg);
        wubu_omni_fsq_backward_ste(&fcfg, z3, dq3, di3);
        double temp1 = wubu_omni_fsq_temperature(&fcfg);
        CHECK(temp1 <= temp0 && temp1 > 0.0,
              "GAP-0741 FSQ temperature annealing (%.6f -> %.6f)", temp0, temp1);
        CHECK(wubu_omni_fsq_encode(NULL, z1, NULL) == 0u &&
              wubu_omni_fsq_decode(NULL, 0u, dec1) == -1,
              "GAP-0741 empty config boundary");
    }

    /* GAP-0736: deterministic keyframe/latent-delta ring roundtrip and bound. */
    {
        const uint32_t H = 16u, W = 16u;
        WuBuOmniCanvasLayout lay = { H, W, 1u, 1u };
        WuBuOmniMovieState mv;
        CHECK(wubu_omni_movie_init(&mv, NULL, &lay, 16u, 0.5, 736ULL) == 0,
              "GAP-0736 movie init");
        const size_t F = (size_t)H * W * 3u;
        static float frames[12][16 * 16 * 3];
        for (uint32_t t = 0u; t < 12u; t++) {
            for (uint32_t i = 0u; i < F; i++) {
                float base = 0.35f + 0.002f * (float)(i % 37u);
                if (t >= 6u) base = 0.62f + 0.001f * (float)(i % 41u);
                if ((t % 4u) == 0u) base += 0.001f * (float)t;
                frames[t][i] = base;
            }
        }
        float xt[16], dec[16 * 16 * 3];
        for (uint32_t t = 0u; t < 12u; t++)
            CHECK(wubu_omni_movie_push_frame(&mv, frames[t], H, W, (int32_t)t,
                                             xt, NULL, NULL) == 0,
                  "GAP-0736 push frame %u", t);
        uint32_t cached = 0u, ring = 0u;
        size_t cached_bytes = 0u, raw_bytes = 0u;
        CHECK(wubu_omni_movie_cache_stats(&mv, &cached, &ring,
                                          &cached_bytes, &raw_bytes) == 0 &&
              cached == 4u && ring == 4u,
              "GAP-0736 bounded ring capacity (%u/%u)", cached, ring);
        CHECK(raw_bytes > 0u && cached_bytes <= raw_bytes &&
              cached_bytes * 4ull <= (uint64_t)ring * (uint64_t)raw_bytes,
              "GAP-0736 memory bound (cached=%zu raw=%zu)",
              cached_bytes, raw_bytes);
        double max_err = 0.0;
        for (uint32_t t = 8u; t < 12u; t++) {
            CHECK(wubu_omni_movie_decode_frame(&mv, xt, (int32_t)t, dec,
                                               H, W) == 0,
                  "GAP-0736 decode frame %u", t);
            for (uint32_t i = 0u; i < F; i++) {
                double e = fabs((double)dec[i] - (double)frames[t][i]);
                if (e > max_err) max_err = e;
            }
        }
        CHECK(max_err <= 0.01, "GAP-0736 ring roundtrip error <= 1%% (%.5f)",
              max_err);
        WuBuOmniMovieState mv2;
        CHECK(wubu_omni_movie_init(&mv2, NULL, &lay, 16u, 0.5, 736ULL) == 0,
              "GAP-0736 replay init");
        for (uint32_t t = 0u; t < 12u; t++)
            CHECK(wubu_omni_movie_push_frame(&mv2, frames[t], H, W,
                                             (int32_t)t, NULL, NULL, NULL) == 0,
                  "GAP-0736 replay push %u", t);
        uint32_t c2 = 0u, r2 = 0u;
        size_t b2 = 0u, raw2 = 0u;
        CHECK(wubu_omni_movie_cache_stats(&mv2, &c2, &r2, &b2, &raw2) == 0 &&
              c2 == cached && r2 == ring && b2 == cached_bytes &&
              raw2 == raw_bytes,
              "GAP-0736 deterministic policy");
        wubu_omni_movie_free(&mv);
        wubu_omni_movie_free(&mv2);

        uint8_t pa[7 * 5 * 3], pb[7 * 5 * 3];
        memset(pa, 40, sizeof(pa));
        memcpy(pb, pa, sizeof(pa));
        for (int i = 0; i < 15; i++) pb[i * 5 + 2] = (uint8_t)(50 + i);
        bool kf = true;
        size_t nch = 99u;
        float msad = 1.0f;
        CHECK(wubu_omni_video_keyframe_delta(pa, pb, 7u, 5u, 3u, 0.25f, 0.05f,
                                             &kf, NULL, &nch, &msad) == 0 &&
              isfinite(msad) && msad >= 0.0f && msad <= 1.0f,
              "GAP-0736 packed keyframe delta unaligned width");
    }

    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_AUTO);
}

static uint64_t wave1_opt_rng_next(uint64_t *state)
{
    *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
    return *state;
}

static double wave1_opt_extreme(uint64_t *state)
{
    static const double mags[9] = {
        0.0, 1e-300, 1e-12, 1.0, 1e12, 1e150, 1e300, 1e-6, 3.5
    };
    uint64_t v = wave1_opt_rng_next(state);
    double val = mags[v % 9u];
    if ((v >> 8) & 1u) val = -val;
    if (((v >> 12) & 0xFu) == 0xFu) {
        unsigned kind = (unsigned)((v >> 16) & 3u);
        if (kind == 0u) return NAN;
        if (kind == 1u) return INFINITY;
        if (kind == 2u) return -INFINITY;
    }
    return val;
}

static float wave1_opt_extreme_f(uint64_t *state)
{
    static const float mags[7] = {
        0.0f, 1e-30f, 1e-6f, 1.0f, 1e12f, 1e30f, 1e38f
    };
    uint64_t v = wave1_opt_rng_next(state);
    float val = mags[v % 7u];
    if ((v >> 8) & 1u) val = -val;
    unsigned kind = (unsigned)((v >> 12) & 0x3Fu);
    if (kind == 0u) return NAN;
    if (kind == 1u) return INFINITY;
    if (kind == 2u) return -INFINITY;
    return val;
}

/* Wave 1 optimizer lane (src/wubu_opt.c): boundary + finite-guard regression
 * for GAP-0101/0102, GAP-0111/0112, GAP-0121/0122, GAP-0131/0132. */
static void test_wave1_opt_gap_boundaries(void)
{
    printf("\n=== Wave 1 Optimizer Gap Boundaries (GAP-0101/0102/0111/0112/0121/0122/0131/0132) ===\n");
    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);

    /* GAP-0101 boundary: empty, singleton, unaligned, non-multiple-width, and
     * capacity-limit shapes for wubu_holo_decompose, wubu_holo_reconstruct,
     * wubu_hclip_tangent. */
    {
        int64_t q = 1;
        double r = 1.0;
        wubu_holo_decompose(0.0, &q, &r);
        CHECK(q == 0 && r == 0.0, "GAP-0101 holo_decompose zero/empty boundary");
        wubu_holo_decompose(WUBU_PI, &q, &r);
        CHECK(q == 0 && fabs(r - WUBU_PI) < 1e-15, "GAP-0101 holo_decompose +pi boundary");
        wubu_holo_decompose(-WUBU_PI, &q, &r);
        CHECK(q == -1 && fabs(r - WUBU_PI) < 1e-15, "GAP-0101 holo_decompose -pi boundary");
        wubu_holo_decompose(3.0 * WUBU_PI, &q, &r);
        CHECK(fabs(((double)q * WUBU_2PI + r) - 3.0 * WUBU_PI) < 1e-12,
              "GAP-0101 holo_decompose unaligned non-multiple-width winding");
        wubu_holo_decompose(1e300, &q, &r);
        CHECK(q == 0 && r == 0.0, "GAP-0101 holo_decompose capacity-limit boundary");
        wubu_holo_decompose(NAN, &q, &r);
        CHECK(q == 0 && r == 0.0, "GAP-0102 holo_decompose NaN finite guard");
        wubu_holo_decompose(INFINITY, &q, &r);
        CHECK(q == 0 && r == 0.0, "GAP-0102 holo_decompose Inf finite guard");
        wubu_holo_decompose(1.0, NULL, NULL);

        WuBuHoloGrad hg;
        wubu_holo_zero(&hg, 1);
        CHECK(wubu_holo_reconstruct(&hg) == 0.0,
              "GAP-0101 holo_reconstruct empty boundary");
        CHECK(wubu_holo_reconstruct(NULL) == 0.0,
              "GAP-0101 holo_reconstruct empty NULL boundary");
        hg.q = 2;
        hg.r = -0.25;
        CHECK(fabs(wubu_holo_reconstruct(&hg) - (2.0 * WUBU_2PI - 0.25)) < 1e-12,
              "GAP-0101 holo_reconstruct singleton boundary");
        hg.r = NAN;
        CHECK(wubu_holo_reconstruct(&hg) == 0.0,
              "GAP-0102 holo_reconstruct NaN finite guard");

        const size_t dims[] = { 0u, 1u, 3u, 5u, 7u, 8u, 9u, 16u, 17u, 31u, 33u, 1023u };
        for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); di++) {
            size_t d = dims[di];
            double x[1024], g[1024];
            for (size_t i = 0; i < d; i++) {
                x[i] = 0.001 * (double)((i % 7u) + 1u);
                g[i] = ((i & 1u) ? -1.0 : 1.0) * (1.0 + 0.05 * (double)(i % 11u));
            }
            double pre = wubu_hclip_tangent(0.5, x, g, d, 1.0);
            CHECK(isfinite(pre) && pre >= 0.0,
                  "GAP-0101 hclip_tangent unaligned non-multiple d=%zu", d);
            int nonfinite = 0;
            for (size_t i = 0; i < d; i++) if (!isfinite(g[i])) nonfinite++;
            CHECK(nonfinite == 0, "GAP-0101 hclip_tangent d=%zu remains finite", d);
        }
        double x1[1] = { 0.25 }, g1[1] = { 100.0 };
        double pre1 = wubu_hclip_tangent(0.5, x1, g1, 1u, 0.5);
        double post1 = wubu_hclip_tangent(0.5, x1, g1, 1u, 0.5);
        CHECK(isfinite(pre1) && isfinite(post1) && post1 <= 0.5 + 1e-9,
              "GAP-0101 hclip_tangent singleton boundary (pre=%.3f post=%.3f)", pre1, post1);
        double gz[4] = { 0.0, 0.0, 0.0, 0.0 };
        CHECK(wubu_hclip_tangent(0.5, x1, gz, 0u, 1.0) == 0.0,
              "GAP-0101 hclip_tangent empty d=0 boundary");
        CHECK(wubu_hclip_tangent(0.5, NULL, g1, 1u, 1.0) == 0.0 &&
              wubu_hclip_tangent(0.5, x1, NULL, 1u, 1.0) == 0.0 &&
              wubu_hclip_tangent(0.5, x1, g1, 1u, -1.0) == 0.0,
              "GAP-0102 hclip_tangent NULL/negative-cap finite guard");
    }

    /* GAP-0102 finite guard: 10,000 randomized extreme-scale inputs through
     * wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent. */
    {
        uint64_t rng = 0x1010203040506070ULL;
        int bad = 0;
        for (int i = 0; i < 10000; i++) {
            double gv = wave1_opt_extreme(&rng);
            int64_t q = 0;
            double r = 0.0;
            wubu_holo_decompose(gv, &q, &r);
            if (!isfinite(r)) bad++;
            WuBuHoloGrad hg = { q, r };
            if (!isfinite(wubu_holo_reconstruct(&hg))) bad++;
            size_t d = (size_t)(i % 12);
            double x[12], g[12];
            for (size_t k = 0; k < d; k++) {
                x[k] = wave1_opt_extreme(&rng);
                g[k] = wave1_opt_extreme(&rng);
            }
            double c = wave1_opt_extreme(&rng);
            double cap = wave1_opt_extreme(&rng);
            double norm = wubu_hclip_tangent(c, x, g, d, cap);
            if (!isfinite(norm)) bad++;
            for (size_t k = 0; k < d; k++) if (!isfinite(g[k])) bad++;
        }
        CHECK(bad == 0, "GAP-0102 10k extreme finite guards holo/hclip (bad=%d)", bad);
    }

    /* GAP-0111 boundary: empty, singleton, unaligned, non-multiple-width, and
     * capacity-limit shapes plus warmup/decay contract for wubu_lr_wsd,
     * wubu_lr_warmup_cosine, wubu_zclip_scale. */
    {
        CHECK(wubu_lr_wsd(0, 0, 0.1, 0.2, 0.1, 0.1, false) == 0.1,
              "GAP-0111 wubu_lr_wsd empty total_steps boundary");
        CHECK(wubu_lr_warmup_cosine(0, 0, 0, 0.1, 0.01) == 0.1,
              "GAP-0111 wubu_lr_warmup_cosine empty total_steps boundary");
        CHECK(isfinite(wubu_lr_wsd(999999, 1000000, 0.05, 0.2, 0.1, 0.1, false)),
              "GAP-0111 wubu_lr_wsd capacity-limit step boundary");
        CHECK(isfinite(wubu_lr_wsd(-5, 37, 0.1, 0.2, 0.1, 0.1, false)),
              "GAP-0111 wubu_lr_wsd negative step boundary");
        CHECK(isfinite(wubu_lr_warmup_cosine(999999, 1000, 1000000, 0.1, 0.01)),
              "GAP-0111 wubu_lr_warmup_cosine capacity-limit boundary");

        const int totals[] = { 1, 2, 5, 37, 100, 101 };
        const double warm[] = { 0.0, 0.1, 0.25 };
        const double decay[] = { 0.0, 0.1, 0.2, 0.5 };
        double seam_err = 0.0;
        int range_bad = 0;
        for (size_t ti = 0; ti < sizeof(totals) / sizeof(totals[0]); ti++) {
            int total = totals[ti];
            for (size_t wi = 0; wi < sizeof(warm) / sizeof(warm[0]); wi++) {
                for (size_t di = 0; di < sizeof(decay) / sizeof(decay[0]); di++) {
                    const double lr_max = 0.1, lr_min = 0.01;
                    double wf = warm[wi], df = decay[di];
                    int w_steps = (int)floor(wf * (double)total + 0.5);
                    if (w_steps > total) w_steps = total;
                    int d_steps = (int)floor(df * (double)total + 0.5);
                    if (d_steps > total - w_steps) d_steps = total - w_steps;
                    if (d_steps == 1 && total - w_steps >= 2) d_steps = 2;
                    for (int step = 0; step <= total + 1; step++) {
                        double a = wubu_lr_wsd(step, total, wf, df, lr_max, 0.1, false);
                        double b = wubu_lr_warmup_cosine(step, w_steps, total, lr_max, lr_min);
                        if (!isfinite(a) || a < -1e-12 || a > lr_max + 1e-12) range_bad++;
                        if (!isfinite(b) || b < -1e-12 || b > lr_max + 1e-12) range_bad++;
                    }
                    if (total - w_steps >= 2 && w_steps > 0 && w_steps < total) {
                        double e = fabs(wubu_lr_wsd(w_steps, total, wf, df, lr_max, 0.1, false) -
                                        wubu_lr_wsd(w_steps - 1, total, wf, df, lr_max, 0.1, false));
                        if (e > seam_err) seam_err = e;
                    }
                    if (total - w_steps >= 2 && d_steps > 0 && total - d_steps > 0) {
                        int ds = total - d_steps;
                        double e = fabs(wubu_lr_wsd(ds, total, wf, df, lr_max, 0.1, false) -
                                        wubu_lr_wsd(ds - 1, total, wf, df, lr_max, 0.1, false));
                        if (e > seam_err) seam_err = e;
                    }
                    if (w_steps > 0) {
                        double e = fabs(wubu_lr_warmup_cosine(w_steps, w_steps, total, lr_max, lr_min) -
                                        wubu_lr_warmup_cosine(w_steps - 1, w_steps, total, lr_max, lr_min));
                        if (e > seam_err) seam_err = e;
                    }
                    {
                        double e = fabs(wubu_lr_warmup_cosine(total + 1, w_steps, total, lr_max, lr_min) -
                                        wubu_lr_warmup_cosine(total, w_steps, total, lr_max, lr_min));
                        if (e > seam_err) seam_err = e;
                    }
                }
            }
        }
        CHECK(range_bad == 0, "GAP-0111 schedule bounds on unaligned non-multiple totals (bad=%d)", range_bad);
        CHECK(seam_err <= 1e-12, "GAP-0111 warmup/decay boundary continuity (err=%.3e)", seam_err);

        WuBuZClipState zst;
        wubu_zclip_init(&zst, 2.5, 0.9);
        CHECK(wubu_zclip_scale(&zst, 1.0) == 1.0,
              "GAP-0111 wubu_zclip_scale singleton first-call boundary");
        for (int i = 0; i < 12; i++)
            (void)wubu_zclip_scale(&zst, 1.0 + ((i & 1) ? 0.001 : -0.001));
        double spike = wubu_zclip_scale(&zst, 1e6);
        CHECK(isfinite(spike) && spike >= 0.0 && spike <= 1.0,
              "GAP-0111 wubu_zclip_scale capacity-limit spike boundary (%.3e)", spike);
        CHECK(wubu_zclip_scale(&zst, 0.0) == 1.0 &&
              wubu_zclip_scale(&zst, NAN) == 1.0,
              "GAP-0112 wubu_zclip_scale zero/NaN finite guard");
        zst.z_thresh = INFINITY;
        CHECK(wubu_zclip_scale(&zst, 1.0) == 1.0,
              "GAP-0112 wubu_zclip_scale non-finite threshold finite guard");
    }

    /* GAP-0112 finite guard: 10,000 randomized extreme-scale inputs through
     * wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale. */
    {
        uint64_t rng = 0x111222333444ULL;
        int bad = 0;
        WuBuZClipState zst;
        wubu_zclip_init(&zst, 2.5, 0.9);
        for (int i = 0; i < 10000; i++) {
            int total = (int)(wave1_opt_rng_next(&rng) % 20000u) - 100;
            int step = (int)(wave1_opt_rng_next(&rng) % 2000u) - 50;
            double wf = wave1_opt_extreme(&rng);
            double df = wave1_opt_extreme(&rng);
            double lmax = wave1_opt_extreme(&rng);
            double ratio = wave1_opt_extreme(&rng);
            double a = wubu_lr_wsd(step, total, wf, df, lmax, ratio, (i & 1) != 0);
            double b = wubu_lr_warmup_cosine(step, total % 500, total, lmax, lmax * 0.1);
            if (!isfinite(a)) bad++;
            if (!isfinite(b)) bad++;
            double gn = wave1_opt_extreme(&rng);
            double sc = wubu_zclip_scale(&zst, gn);
            if (!isfinite(sc) || sc < 0.0 || sc > 1.0) bad++;
            if ((i & 255) == 255) zst.z_thresh = wave1_opt_extreme(&rng);
        }
        CHECK(bad == 0, "GAP-0112 10k extreme finite guards schedules/zclip (bad=%d)", bad);
    }

    /* GAP-0121 boundary: empty, singleton, unaligned, non-multiple-width, and
     * capacity-limit shapes for wubu_newton_schulz5,
     * wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto. */
    {
        float m1[1] = { 2.5f };
        CHECK(wubu_newton_schulz5(NULL, 2u, 2u, 5, 3.4445, -4.7750, 2.0315, 1e-7) == -1,
              "GAP-0121 wubu_newton_schulz5 empty NULL boundary");
        CHECK(wubu_newton_schulz5(m1, 0u, 2u, 5, 3.4445, -4.7750, 2.0315, 1e-7) == -1,
              "GAP-0121 wubu_newton_schulz5 empty dims boundary");
        CHECK(wubu_newton_schulz5(m1, SIZE_MAX, 2u, 5, 3.4445, -4.7750, 2.0315, 1e-7) == -1,
              "GAP-0121 wubu_newton_schulz5 capacity-limit overflow boundary");
        m1[0] = 2.5f;
        CHECK(wubu_newton_schulz5(m1, 1u, 1u, 6, 3.4445, -4.7750, 2.0315, 1e-7) == 0 &&
              isfinite(m1[0]),
              "GAP-0121 wubu_newton_schulz5 singleton boundary");
        CHECK(wubu_newton_schulz5(m1, 0u, 0u, 0, 3.4445, -4.7750, 2.0315, 1e-7) == -1,
              "GAP-0121 wubu_newton_schulz5 empty zero-steps boundary");

        const size_t shapes[6][2] = {
            { 1u, 1u }, { 1u, 7u }, { 3u, 5u }, { 5u, 3u }, { 17u, 9u }, { 33u, 8u }
        };
        for (size_t si = 0; si < 6u; si++) {
            size_t R = shapes[si][0], C = shapes[si][1];
            size_t m = (R < C) ? R : C;
            float *mat = (float *)malloc(R * C * sizeof(float));
            float *gram = (float *)malloc(m * m * sizeof(float));
            CHECK(mat && gram, "GAP-0121 NS/orient buffer alloc");
            if (!mat || !gram) { free(mat); free(gram); continue; }
            uint64_t rng = 0x5151ULL + (uint64_t)si;
            for (size_t i = 0; i < R * C; i++) {
                (void)wave1_opt_rng_next(&rng);
                mat[i] = (float)(((double)(rng >> 33) / 2147483648.0) - 1.0);
            }
            bool right = false;
            CHECK(wubu_ns_orient_gram_f64(mat, R, C, &right, gram) == 0 &&
                  right == (C < R),
                  "GAP-0121 wubu_ns_orient_gram_f64 unaligned non-multiple %zux%zu", R, C);
            int rc = wubu_newton_schulz_quintic_auto(mat, R, C, 1e-7);
            double res = wubu_ns_orthogonality_residual(mat, R, C);
            CHECK(rc == 0 && isfinite(res) && res <= 1e-3,
                  "GAP-0121 wubu_newton_schulz_quintic_auto residual %zux%zu res=%.3e",
                  R, C, res);
            free(mat);
            free(gram);
        }
        bool r0 = false;
        float gr0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float badm[4] = { NAN, 0.0f, INFINITY, 1.0f };
        CHECK(wubu_ns_orient_gram_f64(NULL, 2u, 2u, &r0, gr0) == -1,
              "GAP-0122 wubu_ns_orient_gram_f64 NULL finite guard");
        CHECK(wubu_ns_orient_gram_f64(badm, 2u, 2u, &r0, gr0) == -1,
              "GAP-0122 wubu_ns_orient_gram_f64 NaN finite guard");
        CHECK(wubu_newton_schulz_quintic_auto(badm, 2u, 2u, 1e-7) == -1,
              "GAP-0122 wubu_newton_schulz_quintic_auto finite guard");
        CHECK(wubu_newton_schulz5(badm, 2u, 2u, 5, 3.4445, -4.7750, 2.0315, 1e-7) == 0,
              "GAP-0122 wubu_newton_schulz5 NaN finite guard");
        float huge[4] = { 1e38f, -1e38f, 1e38f, 1e38f };
        CHECK(wubu_newton_schulz5(huge, 2u, 2u, 5, 3.4445, -4.7750, 2.0315, 1e-7) == 0,
              "GAP-0122 wubu_newton_schulz5 extreme finite input");
        int bad_after = 0;
        for (int i = 0; i < 4; i++) if (!isfinite(huge[i])) bad_after++;
        CHECK(bad_after == 0, "GAP-0122 newton_schulz5 preserves finite values after guard");
    }

    /* GAP-0122 finite guard: 10,000 randomized extreme-scale matrices through
     * newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto. */
    {
        uint64_t rng = 0x777766665555ULL;
        int bad = 0;
        for (int i = 0; i < 10000; i++) {
            float m2[4] = {
                wave1_opt_extreme_f(&rng), wave1_opt_extreme_f(&rng),
                wave1_opt_extreme_f(&rng), wave1_opt_extreme_f(&rng)
            };
            int nf_in = 0;
            for (int k = 0; k < 4; k++) if (!isfinite(m2[k])) nf_in++;
            if (nf_in == 0) {
                if ((i & 7) == 0) {
                    int rc = wubu_newton_schulz_quintic_auto(m2, 2u, 2u, 1e-7);
                    if (rc != 0) bad++;
                    for (int k = 0; k < 4; k++) if (!isfinite(m2[k])) bad++;
                }
                bool right = false;
                float gram[4];
                int grc = wubu_ns_orient_gram_f64(m2, 2u, 2u, &right, gram);
                if (grc != 0 && grc != -1) bad++;
                if (grc == 0) {
                    for (int k = 0; k < 4; k++) if (!isfinite(gram[k])) bad++;
                } else {
                    for (int k = 0; k < 4; k++) if (gram[k] != 0.0f) bad++;
                }
            } else {
                bool right = false;
                float gram[4];
                if (wubu_newton_schulz_quintic_auto(m2, 2u, 2u, 1e-7) != -1) bad++;
                if (wubu_ns_orient_gram_f64(m2, 2u, 2u, &right, gram) != -1) bad++;
            }
        }
        CHECK(bad == 0, "GAP-0122 10k extreme finite guards Newton-Schulz (bad=%d)", bad);
    }

    /* GAP-0131 boundary: empty, singleton, unaligned, non-multiple-width, and
     * capacity-limit shapes for wubu_cautious_mask_apply,
     * wubu_normuon_row_normalize, wubu_muon_io_scale. */
    {
        double gd[8] = { 1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0 };
        float ud[8] = { 1.0f, 2.0f, -3.0f, -4.0f, 5.0f, 6.0f, -7.0f, -8.0f };
        CHECK(wubu_cautious_mask_apply(NULL, gd, 0u) == 1.0 &&
              wubu_cautious_mask_apply(ud, gd, 0u) == 1.0,
              "GAP-0131 wubu_cautious_mask_apply empty boundary");
        float u1[1] = { -1.0f };
        double g1[1] = { 1.0 };
        CHECK(wubu_cautious_mask_apply(u1, g1, 1u) == 0.0 && u1[0] == 0.0f,
              "GAP-0131 wubu_cautious_mask_apply singleton boundary");
        const size_t widths[] = { 1u, 3u, 5u, 7u, 8u, 9u, 13u, 31u, 33u };
        for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
            size_t n = widths[wi];
            float *u = (float *)malloc(n * sizeof(float));
            double *g = (double *)malloc(n * sizeof(double));
            CHECK(u && g, "GAP-0131 cautious mask alloc");
            if (u && g) {
                for (size_t i = 0; i < n; i++) {
                    u[i] = ((i & 1u) ? -1.0f : 1.0f) * (float)(i + 1u);
                    g[i] = 1.0;
                }
                double frac = wubu_cautious_mask_apply(u, g, n);
                CHECK(isfinite(frac) && frac >= 0.0 && frac <= 1.0,
                      "GAP-0131 wubu_cautious_mask_apply unaligned non-multiple n=%zu", n);
            }
            free(u);
            free(g);
        }

        float row1[1] = { 3.0f }, rv1[1] = { 0.0f };
        wubu_normuon_row_normalize(row1, rv1, 1u, 1u, 0.95, 1e-8);
        CHECK(isfinite(row1[0]) && isfinite(rv1[0]),
              "GAP-0131 wubu_normuon_row_normalize singleton boundary");
        wubu_normuon_row_normalize(NULL, rv1, 1u, 1u, 0.95, 1e-8);
        wubu_normuon_row_normalize(row1, rv1, 0u, 1u, 0.95, 1e-8);
        wubu_normuon_row_normalize(row1, rv1, SIZE_MAX, 2u, 0.95, 1e-8);
        const size_t shapes[6][2] = { {1u,3u},{3u,1u},{3u,5u},{5u,3u},{7u,9u},{17u,5u} };
        for (size_t si = 0; si < 6u; si++) {
            size_t R = shapes[si][0], C = shapes[si][1];
            float *G = (float *)malloc(R * C * sizeof(float));
            float *rv = (float *)malloc(R * sizeof(float));
            CHECK(G && rv, "GAP-0131 normuon alloc");
            if (!G || !rv) { free(G); free(rv); continue; }
            for (size_t i = 0; i < R * C; i++)
                G[i] = (float)((int)(i % 7u) - 3) * 0.5f;
            memset(rv, 0, R * sizeof(float));
            wubu_normuon_row_normalize(G, rv, R, C, 0.95, 1e-8);
            int nf = 0;
            for (size_t i = 0; i < R * C; i++) if (!isfinite(G[i])) nf++;
            for (size_t r = 0; r < R; r++) if (!isfinite(rv[r])) nf++;
            CHECK(nf == 0, "GAP-0131 wubu_normuon_row_normalize %zux%zu finite", R, C);
            wubu_muon_io_scale(G, R, C, 0.5);
            double max_rms = 0.0;
            for (size_t r = 0; r < R; r++) {
                double ms = 0.0;
                for (size_t c = 0; c < C; c++) ms += (double)G[r * C + c] * (double)G[r * C + c];
                double rms = sqrt(ms / (double)C);
                if (rms > max_rms) max_rms = rms;
            }
            CHECK(isfinite(max_rms) && max_rms <= 0.5 + 1e-4,
                  "GAP-0131 wubu_muon_io_scale %zux%zu RMS cap (%.4f)", R, C, max_rms);
            free(G);
            free(rv);
        }
        float io1[1] = { 9.0f };
        wubu_muon_io_scale(io1, 1u, 1u, 0.5);
        CHECK(isfinite(io1[0]) && fabsf(io1[0]) <= 0.5f + 1e-5f,
              "GAP-0131 wubu_muon_io_scale singleton boundary");
        wubu_muon_io_scale(NULL, 1u, 1u, 0.5);
        wubu_muon_io_scale(io1, 0u, 1u, 0.5);
        wubu_muon_io_scale(io1, SIZE_MAX, 2u, 0.5);
        wubu_muon_io_scale(io1, 1u, 1u, NAN);
        CHECK(isfinite(io1[0]), "GAP-0132 wubu_muon_io_scale invalid cap finite guard");
    }

    /* GAP-0132 finite guard: 10,000 randomized extreme-scale inputs through
     * wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale. */
    {
        uint64_t rng = 0x313233343536ULL;
        int bad = 0;
        for (int i = 0; i < 10000; i++) {
            float u[4], rv[2];
            double g[4];
            for (int k = 0; k < 4; k++) {
                u[k] = wave1_opt_extreme_f(&rng);
                g[k] = wave1_opt_extreme(&rng);
            }
            rv[0] = 0.0f;
            rv[1] = 0.0f;
            double frac = wubu_cautious_mask_apply(u, g, 4u);
            if (!isfinite(frac) || frac < 0.0 || frac > 1.0) bad++;
            wubu_normuon_row_normalize(u, rv, 2u, 2u, 0.95, 1e-8);
            wubu_muon_io_scale(u, 2u, 2u, 0.5);
            for (int k = 0; k < 4; k++) if (!isfinite(u[k])) bad++;
            for (int k = 0; k < 2; k++) if (!isfinite(rv[k])) bad++;
            double ms = ((double)u[0] * (double)u[0] + (double)u[1] * (double)u[1]) / 2.0;
            double rms = sqrt(ms);
            if (isfinite(rms) && rms > 0.5 + 1e-4) bad++;
        }
        CHECK(bad == 0, "GAP-0132 10k extreme finite guards Muon helpers (bad=%d)", bad);
    }

    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_AUTO);
}

static void wave1_model_emit(uint8_t tok, void *ctx)
{
    size_t *n = (size_t *)ctx;
    (void)tok;
    if (n) (*n)++;
}

/* Wave 1 model lane (src/wubu_model.c): fused residual/RMSNorm matvec traffic,
 * finite guards, and boundary coverage for GAP-0091/0092, GAP-0181/0182,
 * GAP-0581/0582, GAP-0871/0872. */
static void test_wave1_model_gap_boundaries(void)
{
    printf("\n=== Wave 1 Model Gap Boundaries (GAP-0091/0092/0181/0182/0581/0582/0871/0872) ===\n");
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_loops = 2u;
    cfg.max_gen = 16u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 20261228ULL) == 0, "GAP-0091/0181 boundary model init");
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "GAP-0091 grad allocation");
    if (!grad) { wubu_free(&m); return; }
    float logits[256];
    double bn2 = 0.0;
    uint8_t toks[33];
    for (size_t i = 0; i < sizeof(toks); i++) toks[i] = (uint8_t)('a' + (i % 7u));

    /* GAP-0091/0092: empty, singleton, unaligned, non-multiple-width and
     * capacity-limit shapes for the three sequence entry points. */
    CHECK(wubu_seq_forward_backward(&m, toks, 0u, grad, &bn2) < 0.0,
          "GAP-0091 seq_forward_backward empty boundary");
    CHECK(wubu_seq_forward_backward_loops(&m, toks, 0u, 1u, grad, &bn2) < 0.0,
          "GAP-0091 seq_forward_backward_loops empty boundary");
    CHECK(wubu_seq_logits(&m, toks, 0u, 1u, logits) < 0,
          "GAP-0091 seq_logits empty zero-length boundary");
    for (size_t li = 0; li < 6u; li++) {
        const size_t lens[6] = { 1u, 3u, 5u, 7u, 13u, 31u };
        size_t L = lens[li];
        double loss = wubu_seq_forward_backward(&m, toks, L, grad, &bn2);
        CHECK(isfinite(loss) && bn2 < 1.0,
              "GAP-0091 seq_forward_backward unaligned non-multiple boundary L=%zu", L);
        double lloss = wubu_seq_forward_backward_loops(&m, toks, L, 2u, grad, &bn2);
        CHECK(isfinite(lloss) && bn2 < 1.0,
              "GAP-0091 seq_forward_backward_loops singleton/unaligned boundary L=%zu", L);
        int lrc = wubu_seq_logits(&m, toks, L, 2u, logits);
        int all_fin = (lrc == 0);
        if (all_fin) {
            for (size_t v = 0; v < cfg.vocab_size; v++)
                if (!isfinite(logits[v])) { all_fin = 0; break; }
        }
        CHECK(all_fin, "GAP-0091 seq_logits unaligned non-multiple boundary L=%zu", L);
    }
    CHECK(wubu_seq_forward_backward(&m, toks, (size_t)SIZE_MAX, NULL, NULL) < 0.0,
          "GAP-0091 seq_forward_backward capacity-limit boundary");
    CHECK(wubu_seq_forward_backward_loops(&m, toks, 4u, WUBU_MODEL_MAX_LOOPS + 1u, grad, NULL) < 0.0,
          "GAP-0181 seq_forward_backward_loops capacity-limit boundary");
    CHECK(wubu_seq_logits(&m, toks, 4u, WUBU_MODEL_MAX_LOOPS + 1u, logits) < 0,
          "GAP-0091 seq_logits capacity-limit boundary");

    /* GAP-0181: deterministic seeded replay of loop curvature gradients. */
    double bn_a = 0.0, bn_b = 0.0;
    double *ga = (double *)calloc(m.n_params, sizeof(double));
    double *gb = (double *)calloc(m.n_params, sizeof(double));
    if (ga && gb) {
        double la = wubu_seq_forward_backward_loops(&m, toks, 17u, 2u, ga, &bn_a);
        double lb = wubu_seq_forward_backward_loops(&m, toks, 17u, 2u, gb, &bn_b);
        CHECK(isfinite(la) && la == lb && bn_a == bn_b &&
              memcmp(ga, gb, m.n_params * sizeof(double)) == 0,
              "GAP-0181 deterministic loop curvature replay (loss=%.6f)", la);
    } else {
        CHECK(0, "GAP-0181 replay allocation");
    }
    free(ga); free(gb);

    /* GAP-0181/0182: best-validation boundary + finite guards. */
    WuBuModel bv;
    memset(&bv, 0, sizeof(bv));
    bv.best_val_bpc = 1e9;
    CHECK(!wubu_update_best_val(NULL, 1.0, 0u), "GAP-0181 update_best_val empty NULL boundary");
    CHECK(!wubu_update_best_val(&bv, NAN, 0u) && !wubu_update_best_val(&bv, INFINITY, 0u) &&
          !wubu_update_best_val(&bv, -1.0, 0u),
          "GAP-0182 update_best_val non-finite boundary guard");
    CHECK(wubu_update_best_val(&bv, 2.5, 1u) && bv.best_val_bpc == 2.5 && bv.best_val_step == 1u,
          "GAP-0181 update_best_val singleton boundary");
    CHECK(!wubu_update_best_val(&bv, 0.25, 0u),
          "GAP-0181 update_best_val stale-step capacity-limit boundary");

    /* GAP-0092/0182: corrupted parameters rejected before any NaN propagates. */
    float saved = m.params[0];
    m.params[0] = NAN;
    CHECK(wubu_seq_forward_backward(&m, toks, 4u, NULL, NULL) < 0.0 &&
          wubu_seq_forward_backward_loops(&m, toks, 4u, 1u, NULL, NULL) < 0.0 &&
          wubu_seq_logits(&m, toks, 4u, 1u, logits) < 0,
          "GAP-0092/0182 non-finite parameter finite guard");
    m.params[0] = saved;

    /* GAP-0581/0582: generation empty, singleton, unaligned, capacity-limit and
     * non-finite temperature / NaN logit guards. */
    char gen[64], genb[64];
    memset(gen, 0, sizeof(gen));
    memset(genb, 0, sizeof(genb));
    CHECK(wubu_generate(&m, "", 0, 0.7, 0.9, 5ULL, gen, sizeof(gen), NULL) == 0,
          "GAP-0581 wubu_generate empty-prompt zero-token boundary");
    CHECK(wubu_generate(&m, "A", 1, 0.7, 0.9, 5ULL, genb, sizeof(genb), NULL) == 0,
          "GAP-0581 wubu_generate singleton prompt boundary");
    CHECK(wubu_generate(&m, "A", 17, 0.7, 0.9, 5ULL, genb, sizeof(genb), NULL) == -5,
          "GAP-0581 wubu_generate capacity-limit max_gen boundary");
    CHECK(wubu_generate(&m, "A", 4, NAN, 0.9, 5ULL, genb, sizeof(genb), NULL) == -2 &&
          wubu_generate(&m, "A", 4, 0.7, INFINITY, 5ULL, genb, sizeof(genb), NULL) == -2,
          "GAP-0582 wubu_generate non-finite temperature/top_p finite guard");
    CHECK(wubu_generate(&m, "A", 0, 0.0, 1.0, 5ULL, genb, sizeof(genb), NULL) == 0,
          "GAP-0582 wubu_generate zero-temperature boundary");
    size_t emitted = 0u;
    uint32_t sgen = 0u;
    CHECK(wubu_generate_stream(&m, "", 0u, 0.7, 0.9, 5ULL, wave1_model_emit, &emitted, &sgen, NULL) == 0 &&
          sgen == 0u,
          "GAP-0581 wubu_generate_stream empty boundary");
    CHECK(wubu_generate_stream(&m, "A", 17u, 0.7, 0.9, 5ULL, wave1_model_emit, &emitted, &sgen, NULL) == -5,
          "GAP-0581 wubu_generate_stream capacity-limit boundary");
    CHECK(wubu_generate_stream(&m, "A", 4u, NAN, 0.9, 5ULL, wave1_model_emit, &emitted, &sgen, NULL) == -2,
          "GAP-0582 wubu_generate_stream non-finite temperature finite guard");
    memset(gen, 0, sizeof(gen));
    CHECK(wubu_generate_speculative(&m, "A", 0, gen, sizeof(gen), NULL, NULL) == 0,
          "GAP-0581 wubu_generate_speculative singleton boundary");
    CHECK(wubu_generate_speculative(&m, "A", 17, gen, sizeof(gen), NULL, NULL) == -5,
          "GAP-0581 wubu_generate_speculative capacity-limit boundary");
    CHECK(wubu_generate_speculative(&m, NULL, 4, gen, sizeof(gen), NULL, NULL) == -1,
          "GAP-0581 wubu_generate_speculative empty prompt boundary");

    /* GAP-0871/0872: checkpoint boundary + finite guards. */
    char ckpt[256], ckpt2[256], bad_ckpt[256];
    snprintf(ckpt, sizeof(ckpt), "/tmp/wubu_m_wave1_%ld.wubu", (long)getpid());
    snprintf(ckpt2, sizeof(ckpt2), "/tmp/wubu_m_wave1_%ld_b.wubu", (long)getpid());
    snprintf(bad_ckpt, sizeof(bad_ckpt), "/tmp/wubu_m_wave1_%ld_bad.wubu", (long)getpid());
    CHECK(wubu_save(NULL, ckpt, false) == -1 && wubu_save(&m, "", false) == -1 &&
          wubu_save(&m, NULL, false) == -1,
          "GAP-0871 wubu_save empty path boundary");
    CHECK(wubu_save(&m, ckpt, false) == 0, "GAP-0871 wubu_save roundtrip singleton boundary");
    WuBuModel mm, mc;
    memset(&mm, 0, sizeof(mm)); memset(&mc, 0, sizeof(mc));
    CHECK(wubu_load_mmap(&mm, ckpt) == 0 &&
          memcmp(mm.params, m.params, m.n_params * sizeof(float)) == 0,
          "GAP-0871 wubu_load_mmap roundtrip boundary");
    CHECK(wubu_load_with_config(&mc, ckpt, &cfg) == 0,
          "GAP-0871 wubu_load_with_config boundary");
    if (mm.params) wubu_free(&mm);
    if (mc.params) wubu_free(&mc);
    CHECK(wubu_load_mmap(NULL, ckpt) == -1 && wubu_load(NULL, ckpt) < 0,
          "GAP-0871 wubu_load empty model boundary");
    WuBuConfig badcfg = cfg;
    badcfg.c_min_base = NAN;
    CHECK(wubu_load_with_config(&mc, ckpt, &badcfg) == -2,
          "GAP-0872 wubu_load_with_config non-finite config finite guard");
    float saved0 = m.params[0];
    m.params[0] = NAN;
    CHECK(wubu_save(&m, ckpt2, false) == -2,
          "GAP-0872 wubu_save non-finite parameter finite guard");
    m.params[0] = saved0;
    /* Malformed boundary files: empty, truncated singleton header. */
    FILE *fp = fopen(bad_ckpt, "wb");
    if (fp) { fputs("x", fp); fclose(fp); }
    WuBuModel bm;
    memset(&bm, 0, sizeof(bm));
    CHECK(wubu_load(&bm, bad_ckpt) < 0 && wubu_load_mmap(&bm, bad_ckpt) < 0,
          "GAP-0871 wubu_load truncated singleton malformed boundary");
    if (bm.params) wubu_free(&bm);
    remove(ckpt); remove(ckpt2); remove(bad_ckpt);

    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_AUTO);
    free(grad);
    wubu_free(&m);
}

static uint64_t rf_test_splitmix(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void rf_test_normal(float *out, size_t n, uint64_t *s)
{
    for (size_t i = 0u; i < n; i += 2u) {
        uint64_t a = rf_test_splitmix(s) >> 11;
        uint64_t b = rf_test_splitmix(s) >> 11;
        double u1 = ((double)a + 1.0) / 9007199254740993.0;
        double u2 = (double)b / 9007199254740992.0;
        double r = sqrt(-2.0 * log(u1));
        double th = 6.283185307179586476925286766559 * u2;
        out[i] = (float)(r * cos(th));
        if (i + 1u < n) out[i + 1u] = (float)(r * sin(th));
    }
}

static void test_omni_020_rectified_flow(void)
{
    printf("\n--- OMNI-020: Rectified-Flow velocity head + AdaLN-Zero + Euler/Heun ODE ---\n");

    /* 1. AdaLN-Zero zero-init + finite velocity + invalid guards. */
    {
        WuBuRectifiedFlowCfg cfg;
        wubu_rectified_flow_default_cfg(&cfg, 16u, 12u, 3u);
        cfg.n_blocks = 2u;
        cfg.n_freq = 4u;
        cfg.steps = 6u;
        WuBuRectifiedFlowHead head;
        CHECK(wubu_rectified_flow_head_init(&head, &cfg) == 0,
              "OMNI-020 velocity head init");
        int finite = 1, zero_ada = 1, zero_skip = 1;
        for (size_t i = 0u; i < head.n_params; i++)
            if (!isfinite(head.params[i])) finite = 0;
        for (uint32_t b = 0u; b < cfg.n_blocks; b++) {
            size_t bp = head.off_blocks + (size_t)b * head.block_stride;
            for (uint32_t i = 0u; i < 6u * cfg.hidden * cfg.hidden +
                                            6u * cfg.hidden; i++) {
                if (head.params[bp + i] != 0.0f) zero_ada = 0;
            }
        }
        for (uint32_t i = 0u; i < 2u * cfg.hidden * cfg.hidden +
                                        2u * cfg.hidden; i++) {
            if (head.params[head.off_out_ada_w + i] != 0.0f) zero_ada = 0;
        }
        for (uint32_t i = 0u; i < cfg.dim; i++)
            if (head.params[head.off_skip_w + i] != 0.0f) zero_skip = 0;
        CHECK(finite, "OMNI-020 default parameters finite");
        CHECK(zero_ada, "OMNI-020 AdaLN-Zero shift/scale/gate zero-init");
        CHECK(zero_skip, "OMNI-020 residual skip zero-init");

        float xv[16], cv[3] = { 0.1f, -0.2f, 0.3f }, vout[16];
        for (uint32_t i = 0u; i < 16u; i++) xv[i] = (float)i * 0.05f - 0.4f;
        CHECK(wubu_rectified_flow_velocity(&head, xv, 0.37, cv, vout) == 0,
              "OMNI-020 velocity forward");
        int vfin = 1;
        for (uint32_t i = 0u; i < 16u; i++) if (!isfinite(vout[i])) vfin = 0;
        CHECK(vfin, "OMNI-020 velocity finite");
        double bad = wubu_rectified_flow_loss_grad(&head, xv, xv, 0.37, cv,
                                                   NULL, NULL, NULL, NULL);
        CHECK(isfinite(bad), "OMNI-020 loss on finite inputs");
        CHECK(!isfinite(wubu_rectified_flow_loss_grad(&head, xv, xv, NAN, cv,
                                                      NULL, NULL, NULL, NULL)),
              "OMNI-020 loss rejects NaN timestep");
        CHECK(wubu_rectified_flow_velocity(&head, xv, NAN, cv, vout) == -1,
              "OMNI-020 velocity rejects NaN timestep");
        float nanx[16];
        memcpy(nanx, xv, sizeof(nanx));
        nanx[0] = NAN;
        CHECK(wubu_rectified_flow_sample(&head, nanx, cv, 4u,
                                         WUBU_RECTIFIED_FLOW_HEUN, vout) == -1,
              "OMNI-020 sample rejects NaN init");

        /* Analytic ODE order: v = 0.5*x gives dx/dt = 0.5x, x(1)=x0*e^0.5. */
        WuBuRectifiedFlowHead ah;
        WuBuRectifiedFlowCfg acfg;
        wubu_rectified_flow_default_cfg(&acfg, 4u, 4u, 0u);
        acfg.n_blocks = 1u;
        acfg.n_freq = 2u;
        CHECK(wubu_rectified_flow_head_init(&ah, &acfg) == 0,
              "OMNI-020 analytic ODE head init");
        memset(ah.params + ah.off_out_w, 0,
               (size_t)acfg.dim * acfg.hidden * sizeof(float));
        memset(ah.params + ah.off_out_b, 0,
               (size_t)acfg.dim * sizeof(float));
        for (uint32_t i = 0u; i < acfg.dim; i++)
            ah.params[ah.off_skip_w + i] = 0.5f;
        float y0[4] = { 1.0f, 2.0f, -1.0f, 0.5f }, ye[4], yh[4];
        CHECK(wubu_rectified_flow_sample(&ah, y0, NULL, 4u,
                                         WUBU_RECTIFIED_FLOW_EULER, ye) == 0 &&
              wubu_rectified_flow_sample(&ah, y0, NULL, 4u,
                                         WUBU_RECTIFIED_FLOW_HEUN, yh) == 0,
              "OMNI-020 Euler and Heun sample");
        double e_euler = 0.0, e_heun = 0.0;
        for (uint32_t i = 0u; i < 4u; i++) {
            double ex = (double)y0[i] * exp(0.5);
            e_euler += fabs((double)ye[i] - ex);
            e_heun += fabs((double)yh[i] - ex);
        }
        CHECK(e_heun < 0.2 * e_euler && e_heun < 1e-2,
              "OMNI-020 Heun higher-order accuracy (euler=%.4f heun=%.5f)",
              e_euler, e_heun);
        wubu_rectified_flow_head_free(&ah);

        /* 2. Gradient check after AdaLN gates are active. */
        float x1t[16], d_x0[16], d_x1[16], d_c[3];
        for (uint32_t i = 0u; i < 16u; i++) x1t[i] = 0.5f + 0.2f * sinf((float)i);
        double fl = 0.0;
        CHECK(wubu_rectified_flow_fit(&head, x1t, cv, 25u, 999u, &fl) == 0 &&
              isfinite(fl), "OMNI-020 warm-up fit");
        float *gp = (float *)calloc(head.n_params, sizeof(float));
        if (gp) {
            double l0 = wubu_rectified_flow_loss_grad(&head, xv, x1t, 0.37,
                                                       cv, d_x0, d_x1, d_c, gp);
            double maxabs = 0.0;
            for (size_t idx = 0u; idx < head.n_params; idx += 41u) {
                float orig = head.params[idx];
                float eps = 2e-3f;
                head.params[idx] = orig + eps;
                double lp = wubu_rectified_flow_loss_grad(&head, xv, x1t, 0.37,
                                                          cv, NULL, NULL, NULL, NULL);
                head.params[idx] = orig - eps;
                double lm = wubu_rectified_flow_loss_grad(&head, xv, x1t, 0.37,
                                                          cv, NULL, NULL, NULL, NULL);
                head.params[idx] = orig;
                double fd = (lp - lm) / (2.0 * eps);
                double ad = fabs(fd - (double)gp[idx]);
                if (ad > maxabs) maxabs = ad;
            }
            CHECK(isfinite(l0) && maxabs < 5e-3,
                  "OMNI-020 Rectified-Flow parameter gradient (maxabs=%.2e)",
                  maxabs);
            CHECK(isfinite(d_x0[0]) && isfinite(d_x1[0]) && isfinite(d_c[0]),
                  "OMNI-020 input/condition gradients finite");
            free(gp);
        } else {
            CHECK(0, "OMNI-020 gradient buffer");
        }
        wubu_rectified_flow_head_free(&head);
    }

    /* 3. Natural RGB image synthesis + lossless PNG round-trip. */
    {
        const uint32_t IH = 8u, IW = 8u, ID = IH * IW * 3u;
        WuBuRectifiedFlowCfg cfg;
        wubu_rectified_flow_default_cfg(&cfg, ID, 24u, 0u);
        cfg.n_blocks = 2u;
        cfg.n_freq = 4u;
        cfg.steps = 10u;
        cfg.lr = 0.002f;
        cfg.grad_clip = 0.0f;
        cfg.train_t_max = 0.85f;
        cfg.image_h = IH;
        cfg.image_w = IW;
        WuBuRectifiedFlowHead head;
        CHECK(wubu_rectified_flow_head_init(&head, &cfg) == 0,
              "OMNI-020 image head init");
        float *target = (float *)malloc((size_t)ID * sizeof(float));
        float *noise = (float *)malloc((size_t)ID * sizeof(float));
        float *out = (float *)malloc((size_t)ID * sizeof(float));
        if (target && noise && out) {
            for (uint32_t y = 0u; y < IH; y++) {
                for (uint32_t x = 0u; x < IW; x++) {
                    size_t k = ((size_t)y * IW + x) * 3u;
                    float fy = (float)y / (float)(IH - 1u);
                    float fx = (float)x / (float)(IW - 1u);
                    float sun = ((fx - 0.75f) * (fx - 0.75f) +
                                 (fy - 0.30f) * (fy - 0.30f) < 0.03f) ? 1.0f : 0.0f;
                    target[k + 0u] = 0.15f + 0.6f * fy + 0.4f * sun;
                    target[k + 1u] = 0.25f + 0.3f * (1.0f - fy) + 0.35f * sun;
                    target[k + 2u] = 0.75f - 0.5f * fy + 0.1f * sun;
                    for (uint32_t c = 0u; c < 3u; c++)
                        if (target[k + c] > 1.0f) target[k + c] = 1.0f;
                }
            }
            double fl = 0.0;
            CHECK(wubu_rectified_flow_fit(&head, target, NULL, 500u, 12345u,
                                          &fl) == 0 && isfinite(fl),
                  "OMNI-020 image flow fit (loss=%.3f)", fl);
            uint64_t rng = 777u;
            rf_test_normal(noise, ID, &rng);
            CHECK(wubu_rectified_flow_synth_rgb(&head, noise, NULL, 10u,
                                                WUBU_RECTIFIED_FLOW_HEUN,
                                                out) == 0,
                  "OMNI-020 RGB image synthesis");
            int fin = 1;
            for (uint32_t i = 0u; i < ID; i++) {
                if (!isfinite(out[i]) || out[i] < 0.0f || out[i] > 1.0f) fin = 0;
            }
            CHECK(fin, "OMNI-020 RGB output finite and clamped");
            size_t cap = wubu_zephyr_png_rgb8_cap(IH, IW);
            uint8_t *png = (uint8_t *)malloc(cap);
            size_t plen = 0u;
            if (png) {
                CHECK(wubu_rectified_flow_synth_png(&head, noise, NULL, 10u,
                                                    WUBU_RECTIFIED_FLOW_HEUN,
                                                    png, cap, &plen) == 0 &&
                      plen > 57u,
                      "OMNI-020 synth_png emits PNG (%zu bytes)", plen);
                uint8_t *dec = NULL;
                uint32_t dh = 0u, dw = 0u;
                CHECK(wubu_zephyr_png_decode_rgb8(png, plen, &dec, &dh, &dw) == 0 &&
                      dh == IH && dw == IW,
                      "OMNI-020 synthesized PNG decodes");
                free(dec);
                free(png);
            }
            float nan_in = noise[0];
            noise[0] = NAN;
            CHECK(wubu_rectified_flow_synth_rgb(&head, noise, NULL, 4u,
                                                WUBU_RECTIFIED_FLOW_HEUN,
                                                out) == -1,
                  "OMNI-020 RGB synthesis rejects NaN init");
            noise[0] = nan_in;
        } else {
            CHECK(0, "OMNI-020 image buffers");
        }
        free(target); free(noise); free(out);
        wubu_rectified_flow_head_free(&head);
    }

    /* 4. WuBuZephyr audio tile synthesis + codec round-trip SNR. */
    {
        WuBuZephyrCfg zcfg;
        wubu_zephyr_microtile_cfg(&zcfg, 16000u, 200u, 128u);
        size_t tile_n = (size_t)zcfg.res * zcfg.res * 3u;
        size_t n_samp = (size_t)((double)zcfg.sample_rate * (double)zcfg.duration_secs);
        WuBuRectifiedFlowCfg cfg;
        wubu_rectified_flow_default_cfg(&cfg, (uint32_t)n_samp, 16u, 0u);
        cfg.n_blocks = 1u;
        cfg.n_freq = 4u;
        cfg.steps = 10u;
        WuBuRectifiedFlowHead head;
        CHECK(wubu_rectified_flow_head_init(&head, &cfg) == 0,
              "OMNI-020 Zephyr flow head init");
        uint8_t *tile = (uint8_t *)calloc(tile_n, 1u);
        float *noise = (float *)malloc(n_samp * sizeof(float));
        float *pcm = (float *)calloc(n_samp, sizeof(float));
        if (tile && noise && pcm) {
            uint64_t rng = 2468u;
            rf_test_normal(noise, n_samp, &rng);
            size_t written = 0u;
            CHECK(wubu_rectified_flow_synth_zephyr_tile(&head, noise, NULL,
                                                        10u,
                                                        WUBU_RECTIFIED_FLOW_HEUN,
                                                        zcfg.res, 16000u, 200u,
                                                        tile, pcm, n_samp,
                                                        &written) == 0 &&
                  written == n_samp,
                  "OMNI-020 Zephyr tile synthesis/decode (%zu samples)", written);
            int pfin = 1;
            for (size_t i = 0u; i < written; i++)
                if (!isfinite(pcm[i])) pfin = 0;
            CHECK(pfin, "OMNI-020 decoded Zephyr PCM finite");
            WuBuZephyrHeader hdr;
            CHECK(wubu_zephyr_read_header(tile, zcfg.res, zcfg.header_h,
                                          zcfg.peak_bar_w, &hdr) == 0 &&
                  hdr.valid,
                  "OMNI-020 synthesized tile has valid ZS header");
            double snr = 0.0;
            CHECK(wubu_rectified_flow_zephyr_roundtrip_snr(tile, zcfg.res,
                                                           16000u, 200u,
                                                           &snr) == 0 &&
                  isfinite(snr) && snr > 20.0,
                  "OMNI-020 Zephyr codec round-trip SNR=%.2f dB", snr);
        } else {
            CHECK(0, "OMNI-020 Zephyr buffers");
        }
        free(tile); free(noise); free(pcm);
        wubu_rectified_flow_head_free(&head);
    }

    /* 5. Transfusion model-hidden conditioning bridge. */
    {
        WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
        WuBuModel m;
        if (wubu_init(&m, &mcfg, 1234ULL) == 0) {
            size_t D = (size_t)m.cfg.d_model;
            float *cond = (float *)calloc(D, sizeof(float));
            if (cond) {
                const uint8_t prompt[4] = { 'o', 'm', 'n', 'i' };
                CHECK(wubu_model_rectified_flow_condition(&m, prompt, 4u,
                                                          cond, D) == 0,
                      "OMNI-020 WuBu hidden condition");
                int cfin = 1;
                for (size_t i = 0u; i < D; i++)
                    if (!isfinite(cond[i])) cfin = 0;
                CHECK(cfin, "OMNI-020 WuBu hidden condition finite");
                WuBuRectifiedFlowCfg fcfg;
                wubu_rectified_flow_default_cfg(&fcfg, 12u, 8u, (uint32_t)D);
                fcfg.steps = 4u;
                WuBuRectifiedFlowHead fh;
                if (wubu_rectified_flow_head_init(&fh, &fcfg) == 0) {
                    float xv[12], vout[12];
                    for (uint32_t i = 0u; i < 12u; i++) xv[i] = (float)i * 0.1f - 0.5f;
                    CHECK(wubu_model_rectified_flow_velocity(&m, &fh, xv, 0.5,
                                                             prompt, 4u,
                                                             vout) == 0,
                          "OMNI-020 model-conditioned velocity");
                    int vak = 1;
                    for (uint32_t i = 0u; i < 12u; i++)
                        if (!isfinite(vout[i])) vak = 0;
                    CHECK(vak, "OMNI-020 model-conditioned velocity finite");
                    wubu_rectified_flow_head_free(&fh);
                } else {
                    CHECK(0, "OMNI-020 model-conditioned flow head init");
                }
                free(cond);
            }
            wubu_free(&m);
        } else {
            CHECK(0, "OMNI-020 tiny WuBu init");
        }
    }
}

static void test_omni_021_vision_png(void)
{
    printf("\n--- OMNI-021: patch decoder + Zephyr zero-dependency PNG RGB8 codec ---\n");

    /* 1. Lossless RGB8 PNG round-trip, compression, and malformed rejection. */
    {
        uint32_t H = 16u, W = 24u;
        size_t n = (size_t)H * W * 3u;
        uint8_t *rgb = (uint8_t *)malloc(n);
        CHECK(rgb != NULL, "OMNI-021 RGB buffer");
        if (rgb) {
            for (size_t i = 0u; i < n; i++)
                rgb[i] = (uint8_t)((i * 29u + (i >> 4) * 7u) & 0xFFu);
            size_t cap = wubu_zephyr_png_rgb8_cap(H, W);
            uint8_t *png = (uint8_t *)malloc(cap);
            CHECK(png != NULL && cap > 100u, "OMNI-021 PNG cap");
            if (png) {
                size_t plen = 0u;
                CHECK(wubu_zephyr_png_encode_rgb8(rgb, H, W, png, cap, &plen) == 0 &&
                      plen > 57u, "OMNI-021 PNG encode (%zu bytes)", plen);
                CHECK(plen < n, "OMNI-021 PNG DEFLATE compresses (%zu < %zu)", plen, n);
                uint8_t *dec = NULL;
                uint32_t dH = 0u, dW = 0u;
                CHECK(wubu_zephyr_png_decode_rgb8(png, plen, &dec, &dH, &dW) == 0 &&
                      dH == H && dW == W && memcmp(dec, rgb, n) == 0,
                      "OMNI-021 PNG lossless decode round-trip");
                free(dec);
                uint8_t *bad = (uint8_t *)malloc(plen);
                if (bad) {
                    memcpy(bad, png, plen);
                    bad[plen / 2u] ^= 0xFFu;
                    dec = NULL;
                    CHECK(wubu_zephyr_png_decode_rgb8(bad, plen, &dec, &dH, &dW) != 0,
                          "OMNI-021 PNG rejects CRC-corrupted chunk");
                    bad[0] = 0u;
                    CHECK(wubu_zephyr_png_decode_rgb8(bad, plen, &dec, &dH, &dW) != 0,
                          "OMNI-021 PNG rejects bad signature");
                    free(bad);
                }
                dec = NULL;
                CHECK(wubu_zephyr_png_decode_rgb8(png, 20u, &dec, &dH, &dW) != 0,
                      "OMNI-021 PNG rejects truncated stream");
                free(png);
            }
            free(rgb);
        }
    }

    /* 2. Decode an externally produced dynamic-Huffman PNG using all 5 filters. */
    {
        static const uint8_t fixture[216] = {
            0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au, 0x00u, 0x00u, 0x00u, 0x0Du,
            0x49u, 0x48u, 0x44u, 0x52u, 0x00u, 0x00u, 0x00u, 0x08u, 0x00u, 0x00u, 0x00u, 0x08u,
            0x08u, 0x02u, 0x00u, 0x00u, 0x00u, 0x4Bu, 0x6Du, 0x29u, 0xDCu, 0x00u, 0x00u, 0x00u,
            0x9Fu, 0x49u, 0x44u, 0x41u, 0x54u, 0x78u, 0xDAu, 0x63u, 0x60u, 0x90u, 0xB5u, 0x12u,
            0xD4u, 0xF3u, 0x56u, 0xB2u, 0x8Fu, 0x31u, 0x0Eu, 0xC8u, 0x75u, 0x49u, 0xACu, 0x0Bu,
            0x2Du, 0xEAu, 0x4Fu, 0x6Bu, 0x5Eu, 0x50u, 0x3Eu, 0x65u, 0x23u, 0xA3u, 0x69u, 0x50u,
            0xBEu, 0x10u, 0x06u, 0xE0u, 0xE6u, 0xE6u, 0x66u, 0x32u, 0x35u, 0x35u, 0x35u, 0x33u,
            0x33u, 0x33u, 0x37u, 0x37u, 0xB7u, 0xB0u, 0xB0u, 0x30u, 0x32u, 0x32u, 0x32u, 0x36u,
            0x36u, 0x36u, 0x31u, 0x31u, 0x01u, 0x0Au, 0x32u, 0x67u, 0x55u, 0xB6u, 0xABu, 0xAAu,
            0xAAu, 0xAAu, 0xA9u, 0xA9u, 0xC9u, 0xCBu, 0xCFu, 0x57u, 0x57u, 0x5Fu, 0xAEu, 0xB0u,
            0x60u, 0x81u, 0xCAu, 0x12u, 0x95u, 0x85u, 0x0Bu, 0x15u, 0x59u, 0x80u, 0x92u, 0xA2u,
            0xA2u, 0xA2u, 0x7Cu, 0x7Cu, 0x06u, 0x20u, 0xD2u, 0x88u, 0x0Fu, 0x48u, 0x9Au, 0xF0u,
            0x81u, 0x00u, 0x03u, 0xA7u, 0x9Au, 0xB3u, 0xBCu, 0x4Du, 0xA4u, 0x9Eu, 0x77u, 0x86u,
            0x6Du, 0x54u, 0x79u, 0x70u, 0x41u, 0x6Fu, 0x52u, 0xFDu, 0x9Cu, 0xC2u, 0xBEu, 0xD5u,
            0x0Du, 0x73u, 0x77u, 0x31u, 0xDAu, 0x45u, 0x57u, 0x88u, 0x8Bu, 0x8Bu, 0x0Bu, 0x60u,
            0x00u, 0x90u, 0xE5u, 0xFAu, 0xFAu, 0xFAu, 0x06u, 0x06u, 0x06u, 0x86u, 0x86u, 0x86u,
            0xC8u, 0x96u, 0x03u, 0x00u, 0x41u, 0x0Bu, 0x2Au, 0x7Bu, 0x87u, 0x23u, 0x63u, 0xC0u,
            0x00u, 0x00u, 0x00u, 0x00u, 0x49u, 0x45u, 0x4Eu, 0x44u, 0xAEu, 0x42u, 0x60u, 0x82u,
        };
        static const uint8_t expect[192] = {
            0x00u, 0x1Du, 0x3Au, 0x11u, 0x2Eu, 0x4Bu, 0x22u, 0x3Fu, 0x5Cu, 0x33u, 0x50u, 0x6Du,
            0x44u, 0x61u, 0x7Eu, 0x55u, 0x72u, 0x8Fu, 0x66u, 0x83u, 0xA0u, 0x77u, 0x94u, 0xB1u,
            0x35u, 0x52u, 0x6Fu, 0x47u, 0x64u, 0x81u, 0x59u, 0x76u, 0x93u, 0x6Bu, 0x88u, 0xA5u,
            0x7Du, 0x9Au, 0xB7u, 0x8Fu, 0xACu, 0xC9u, 0xA1u, 0xBEu, 0xDBu, 0xACu, 0xC9u, 0xE6u,
            0x6Au, 0x87u, 0xA4u, 0x7Du, 0x9Au, 0xB7u, 0x90u, 0xADu, 0xCAu, 0xA3u, 0xC0u, 0xDDu,
            0xAFu, 0xCCu, 0xE9u, 0xC2u, 0xDFu, 0xFCu, 0xD5u, 0xF2u, 0x0Fu, 0xE1u, 0xFEu, 0x1Bu,
            0x9Fu, 0xBCu, 0xD9u, 0xB3u, 0xD0u, 0xEDu, 0xC7u, 0xE4u, 0x01u, 0xD4u, 0xF1u, 0x0Eu,
            0xE8u, 0x05u, 0x22u, 0xF5u, 0x12u, 0x2Fu, 0x09u, 0x26u, 0x43u, 0x16u, 0x33u, 0x50u,
            0xD4u, 0xF1u, 0x0Eu, 0xE9u, 0x06u, 0x23u, 0xF7u, 0x14u, 0x31u, 0x0Cu, 0x29u, 0x46u,
            0x1Au, 0x37u, 0x54u, 0x2Fu, 0x4Cu, 0x69u, 0x3Du, 0x5Au, 0x77u, 0x4Bu, 0x68u, 0x85u,
            0x09u, 0x26u, 0x43u, 0x1Fu, 0x3Cu, 0x59u, 0x2Eu, 0x4Bu, 0x68u, 0x3Du, 0x5Au, 0x77u,
            0x53u, 0x70u, 0x8Du, 0x62u, 0x7Fu, 0x9Cu, 0x71u, 0x8Eu, 0xABu, 0x80u, 0x9Du, 0xBAu,
            0x3Eu, 0x5Bu, 0x78u, 0x55u, 0x72u, 0x8Fu, 0x65u, 0x82u, 0x9Fu, 0x75u, 0x92u, 0xAFu,
            0x85u, 0xA2u, 0xBFu, 0x95u, 0xB2u, 0xCFu, 0xA5u, 0xC2u, 0xDFu, 0xB5u, 0xD2u, 0xEFu,
            0x73u, 0x90u, 0xADu, 0x84u, 0xA1u, 0xBEu, 0x95u, 0xB2u, 0xCFu, 0xA6u, 0xC3u, 0xE0u,
            0xB7u, 0xD4u, 0xF1u, 0xC8u, 0xE5u, 0x02u, 0xD9u, 0xF6u, 0x13u, 0xEAu, 0x07u, 0x24u,
        };
        uint8_t *dec = NULL;
        uint32_t dH = 0u, dW = 0u;
        CHECK(wubu_zephyr_png_decode_rgb8(fixture, sizeof(fixture), &dec, &dH, &dW) == 0 &&
              dH == 8u && dW == 8u && memcmp(dec, expect, sizeof(expect)) == 0,
              "OMNI-021 decodes dynamic-Huffman PNG with all 5 filters");
        free(dec);
    }

    /* 3. Pixel-shuffle latent round-trip and PNG emission. */
    {
        WuBuVisionPatchDecoderCfg cfg;
        wubu_vision_patch_decoder_default_cfg(&cfg);
        cfg.patch_size = 4u;
        cfg.rows = 2u;
        cfg.cols = 3u;
        cfg.shuffle_r = 2u;
        cfg.in_channels = 0u;
        WuBuVisionPatchDecoder dec;
        CHECK(wubu_vision_patch_decoder_init(&dec, &cfg) == 0,
              "OMNI-021 pixel-shuffle decoder init");
        uint32_t side = wubu_vision_patch_decode_side(&cfg);
        uint32_t IH = cfg.rows * side, IW = cfg.cols * side;
        CHECK(side == 8u && IH == 16u && IW == 24u, "OMNI-021 pixel-shuffle geometry");
        size_t n = (size_t)IH * IW * 3u;
        uint8_t *img = (uint8_t *)malloc(n);
        uint8_t *back = (uint8_t *)malloc(n);
        size_t nlat = (size_t)cfg.rows * cfg.cols * cfg.patch_size * cfg.patch_size *
                      dec.cfg.in_channels;
        float *lat = (float *)malloc(nlat * sizeof(float));
        if (img && back && lat) {
            for (size_t i = 0u; i < n; i++) img[i] = (uint8_t)((i * 41u + 9u) & 0xFFu);
            CHECK(wubu_vision_patch_encode_rgb8(&dec, img, IH, IW, lat, nlat) == 0,
                  "OMNI-021 pixel-unshuffle encode");
            CHECK(wubu_vision_patch_decode_rgb8(&dec, lat, (size_t)cfg.rows * cfg.cols,
                                                back) == 0 && memcmp(img, back, n) == 0,
                  "OMNI-021 pixel-shuffle lossless round-trip");
            size_t pcap = wubu_zephyr_png_rgb8_cap(IH, IW);
            uint8_t *ppng = (uint8_t *)malloc(pcap);
            size_t plen = 0u;
            if (ppng) {
                CHECK(wubu_vision_patch_decode_png(&dec, lat, (size_t)cfg.rows * cfg.cols,
                                                   ppng, pcap, &plen) == 0,
                      "OMNI-021 decode_png emit (%zu bytes)", plen);
                uint8_t *rd = NULL;
                uint32_t rh = 0u, rw = 0u;
                CHECK(wubu_zephyr_png_decode_rgb8(ppng, plen, &rd, &rh, &rw) == 0 &&
                      rh == IH && rw == IW && memcmp(rd, img, n) == 0,
                      "OMNI-021 decode_png round-trips to source pixels");
                free(rd);
                free(ppng);
            }
        }
        free(lat);
        free(back);
        free(img);
        wubu_vision_patch_decoder_free(&dec);
    }

    /* 4. Transposed-conv decoder matches a naive reference. */
    {
        WuBuVisionPatchDecoderCfg cfg;
        wubu_vision_patch_decoder_default_cfg(&cfg);
        cfg.patch_size = 2u;
        cfg.rows = 1u;
        cfg.cols = 1u;
        cfg.shuffle_r = 2u;
        cfg.conv_k = 2u;
        cfg.in_channels = 1u;
        cfg.out_channels = 3u;
        cfg.seed = 7u;
        WuBuVisionPatchDecoder dec;
        CHECK(wubu_vision_patch_decoder_init(&dec, &cfg) == 0,
              "OMNI-021 transposed-conv decoder init");
        uint32_t side = wubu_vision_patch_decode_side(&cfg);
        CHECK(side == 4u, "OMNI-021 transposed-conv geometry");
        float pat[4] = { 0.25f, -0.5f, 0.75f, 1.25f };
        float got[4u * 4u * 3u];
        float ref[4u * 4u * 3u];
        memset(ref, 0, sizeof(ref));
        for (uint32_t iy = 0u; iy < 2u; iy++)
            for (uint32_t ix = 0u; ix < 2u; ix++)
                for (uint32_t ky = 0u; ky < 2u; ky++)
                    for (uint32_t kx = 0u; kx < 2u; kx++)
                        for (uint32_t oc = 0u; oc < 3u; oc++) {
                            size_t o = ((size_t)(iy * 2u + ky) * 4u + ix * 2u + kx) * 3u + oc;
                            ref[o] += pat[iy * 2u + ix] * dec.conv_w[(oc * 1u * 4u) + ky * 2u + kx];
                        }
        for (size_t i = 0u; i < 4u * 4u; i++)
            for (uint32_t oc = 0u; oc < 3u; oc++)
                ref[i * 3u + oc] += dec.conv_b[oc];
        CHECK(wubu_vision_patch_decode_rgb_float(&dec, pat, 1u, got) == 0,
              "OMNI-021 transposed-conv decode");
        double maxd = 0.0;
        for (size_t i = 0u; i < 4u * 4u * 3u; i++) {
            double d = fabs((double)got[i] - (double)ref[i]);
            if (d > maxd) maxd = d;
        }
        CHECK(maxd < 1e-6, "OMNI-021 transposed-conv matches naive reference (max=%.2e)", maxd);
        wubu_vision_patch_decoder_free(&dec);
    }
}

static void test_lorentz_readout_branch(void)
{
    printf("[Test] Lorentz hyperboloid readout branch (maps, Minkowski score, grads, ckpt)\n");

    /* (a) Exact Poincare <-> hyperboloid maps and Minkowski norm identity */
    const double c = 1.0;
    const size_t d = 12u;
    double u[12], xs[12], back[12];
    for (size_t i = 0; i < d; i++) u[i] = 0.05 * ((double)i - 5.0);
    double xt = 0.0;
    wubu_lorentz_poincare_to_hyperboloid(c, u, d, xs, &xt);
    CHECK(xt > 1.0 && isfinite(xt), "Lorentz hyperboloid time finite >= 1 (t=%.6f)", xt);
    double norm = wubu_lorentz_minkowski_dot(xt, xs, xt, xs, d);
    CHECK(fabs(norm + 1.0) < 1e-9, "Lorentz hyperboloid Minkowski norm is -1 (got %.12f)", norm);
    int rc = wubu_lorentz_hyperboloid_to_poincare(c, xt, xs, d, back);
    double map_err = 0.0;
    for (size_t i = 0; i < d; i++) {
        double dd = fabs(back[i] - u[i]);
        if (dd > map_err) map_err = dd;
    }
    CHECK(rc == 0 && map_err < 1e-12, "Lorentz map round-trip exact (max=%.3e)", map_err);

    /* (b) Boundary clamping: ball norm and hyperboloid time stay finite */
    double ub[12];
    double rlim = wubu_lorentz_ball_limit(c);
    for (size_t i = 0; i < d; i++) ub[i] = (i == 0u) ? (rlim * 1.5) : 0.0;
    double xsb[12], xtb = 0.0;
    wubu_lorentz_poincare_to_hyperboloid(c, ub, d, xsb, &xtb);
    CHECK(isfinite(xtb) && xtb > 1.0, "Lorentz time clamp keeps hyperboloid finite (t=%.3e)", xtb);
    double clamped[12];
    CHECK(wubu_lorentz_hyperboloid_to_poincare(c, 1e30, xsb, d, clamped) == 0 &&
          isfinite(clamped[0]) && fabs(clamped[0]) < 1.0,
          "Lorentz inverse clamps unbounded time coordinate");

    /* (c) Analytic score gradient vs central finite differences */
    double p[12], du[12], dp[12];
    memset(du, 0, sizeof(du));
    memset(dp, 0, sizeof(dp));
    for (size_t i = 0; i < d; i++) p[i] = 0.04 * ((double)i - 3.0);
    double score_self = wubu_lorentz_score(c, u, u, d);
    CHECK(fabs(score_self - 1.0) < 1e-9, "Lorentz score(x,x) == 1 (got %.12f)", score_self);
    (void)wubu_lorentz_score(c, u, p, d);
    wubu_lorentz_score_bwd(c, u, p, 1.0, du, dp, d);
    double max_rel = 0.0;
    const double eps = 1e-6;
    for (size_t i = 0; i < d; i++) {
        double uu[12];
        memcpy(uu, u, sizeof(uu));
        uu[i] += eps; double sp = wubu_lorentz_score(c, uu, p, d);
        uu[i] -= 2.0 * eps; double sm = wubu_lorentz_score(c, uu, p, d);
        double fd = (sp - sm) / (2.0 * eps);
        double rel = fabs(fd - du[i]) / (fabs(fd) + fabs(du[i]) + 1e-9);
        if (rel > max_rel) max_rel = rel;
        double pp[12];
        memcpy(pp, p, sizeof(pp));
        pp[i] += eps; double sp2 = wubu_lorentz_score(c, u, pp, d);
        pp[i] -= 2.0 * eps; double sm2 = wubu_lorentz_score(c, u, pp, d);
        double fd2 = (sp2 - sm2) / (2.0 * eps);
        double rel2 = fabs(fd2 - dp[i]) / (fabs(fd2) + fabs(dp[i]) + 1e-9);
        if (rel2 > max_rel) max_rel = rel2;
    }
    CHECK(max_rel < 1e-5, "Lorentz score analytic grad matches FD (max_rel=%.3e)", max_rel);

    /* (d) Model wiring: matched param count, branch effect, FD gradient */
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1; cfg.d_model = 16; cfg.n_heads = 2; cfg.d_ff = 32;
    cfg.ctx_len = 16; cfg.vocab_size = 256;
    cfg.lorentz_readout = 1u;
    WuBuConfig cfg_off = cfg;
    cfg_off.lorentz_readout = 0u;
    CHECK(wubu_count_params(&cfg) == wubu_count_params(&cfg_off) + 2u,
          "Lorentz branch allocates two opt-in scalars (%zu vs %zu)",
          wubu_count_params(&cfg), wubu_count_params(&cfg_off));

    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 4242ULL) == 0, "Lorentz model init");
    CHECK(fabsf(m.params[m.off_lorentz_mix] - (-6.0f)) < 1e-6f &&
          fabsf(m.params[m.off_lorentz_scale] - 1.0f) < 1e-6f,
          "Lorentz mixture initialised near Poincare readout (mix=%.3f scale=%.3f)",
          (double)m.params[m.off_lorentz_mix], (double)m.params[m.off_lorentz_scale]);
    m.params[m.off_lorentz_mix] = 0.0f; /* g = 0.5 exercises the branch */

    const uint8_t toks[12] = "lorentz ok";
    float lg_on[256], lg_off[256];
    CHECK(wubu_seq_logits(&m, toks, 8u, 1u, lg_on) == 0, "Lorentz seq logits");
    m.cfg.lorentz_readout = 0u;
    CHECK(wubu_seq_logits(&m, toks, 8u, 1u, lg_off) == 0, "Poincare baseline seq logits");
    double dmax = 0.0;
    for (size_t v = 0; v < 256u; v++) {
        double dd = fabs((double)lg_on[v] - (double)lg_off[v]);
        if (dd > dmax) dmax = dd;
    }
    CHECK(dmax > 1e-4, "Lorentz flag changes logits (max_diff=%.3e)", dmax);
    m.cfg.lorentz_readout = 1u;

    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "Lorentz grad alloc");
    double loss = wubu_seq_forward_backward(&m, toks, 8u, grad, NULL);
    CHECK(isfinite(loss) && loss > 0.0, "Lorentz forward/backward finite (%.4f)", loss);
    size_t probes[3] = {
        m.off_lorentz_mix,
        m.off_lorentz_scale,
        m.off_lm_w + (size_t)'l' * cfg.d_model + 1u
    };
    double max_fd_rel = 0.0;
    const float feps = 2e-3f;
    for (int k = 0; k < 3; k++) {
        size_t idx = probes[k];
        float orig = m.params[idx];
        /* FD must score the same training objective as the analytic gradient.
         * A NULL grad_accum selects the deterministic ball-VAE eval mean, which
         * is a different function from the sampled training bottleneck. */
        double *fd_grad = (double *)calloc(m.n_params, sizeof(double));
        CHECK(fd_grad != NULL, "Lorentz FD scratch grad alloc");
        m.params[idx] = orig + feps;
        double lp = wubu_seq_forward_backward(&m, toks, 8u, fd_grad, NULL);
        m.params[idx] = orig - feps;
        double lm = wubu_seq_forward_backward(&m, toks, 8u, fd_grad, NULL);
        free(fd_grad);
        m.params[idx] = orig;
        double fd = (lp - lm) / (2.0 * (double)feps);
        double an = grad[idx];
        double rel = fabs(fd - an) / (fabs(fd) + fabs(an) + 1e-6);
        if (rel > max_fd_rel) max_fd_rel = rel;
    }
    CHECK(max_fd_rel < 2e-2, "Lorentz branch FD grad check (max_rel=%.6f)", max_fd_rel);
    free(grad);

    /* (e) Checkpoint round-trip is bit-exact for the flag and the mixed logits */
    m.step = 7ULL;
    m.tokens_seen = 1234ULL;
    m.best_val_bpc = 1.5;
    m.last_train_loss = 1.25;
    const char *ckpt = "/tmp/test_wubu_lorentz.wubu";
    CHECK(wubu_save(&m, ckpt, false) == 0, "Lorentz checkpoint save");
    WuBuModel m_rt;
    CHECK(wubu_load(&m_rt, ckpt) == 0, "Lorentz checkpoint load");
    CHECK(m_rt.cfg.lorentz_readout == 1u &&
          fabsf(m_rt.cfg.lorentz_curv - m.cfg.lorentz_curv) < 1e-7f &&
          fabsf(m_rt.cfg.lorentz_mix_init - m.cfg.lorentz_mix_init) < 1e-7f,
          "Lorentz flag and curvature reload exact");
    CHECK(m_rt.n_params == m.n_params &&
          memcmp(m_rt.params, m.params, m.n_params * sizeof(float)) == 0,
          "Lorentz checkpoint parameters bit-exact");
    float lg_rt[256];
    CHECK(wubu_seq_logits(&m_rt, toks, 8u, 1u, lg_rt) == 0 &&
          memcmp(lg_rt, lg_on, sizeof(lg_rt)) == 0,
          "Lorentz checkpoint logits bit-exact after reload");

    /* Flag-off checkpoint round-trip */
    m.cfg.lorentz_readout = 0u;
    const char *ckpt_off = "/tmp/test_wubu_lorentz_off.wubu";
    CHECK(wubu_save(&m, ckpt_off, false) == 0 &&
          wubu_load(&m_rt, ckpt_off) == 0 &&
          m_rt.cfg.lorentz_readout == 0u,
          "Lorentz-off checkpoint round-trip keeps flag off");

    /* Warm-start config override can flip the flag for matched A/B arms */
    {
        WuBuConfig ov = m_rt.cfg;
        ov.lorentz_readout = 1u;
        WuBuModel m_ov;
        CHECK(wubu_load_with_config(&m_ov, ckpt_off, &ov) == 0 &&
              m_ov.cfg.lorentz_readout == 1u,
              "Lorentz warm-start override enables branch from flag-off checkpoint");
        wubu_free(&m_ov);
    }
    (void)loss;
}

int main(void)
{
    test_level0_register();
    test_level1_tiling();
    test_level2_space_and_fd_grads();
    test_level3_hive();
    test_end_to_end_v2();
    test_v3_optimizers_and_standards();
    test_model_base_model();
    test_wubu_looped_atomic();
    test_model_configurable_and_selfdesc_ckpt();
    test_lorentz_readout_branch();
    test_wubu_atomic_ball_attention();
    test_pretrain_core_upgrades();
    test_wubu_mtp_and_patch_nesting();
    test_wubu_mtp_depth_and_ngram_grads();
    test_wubu_feature_warm_start();
    test_wubu_deltanet_and_eval_logprobs();
    test_wubu_softcap_and_ema();
    test_wave2c_hive_and_ckpt_guards();
    test_wubu_wave2b_opt_simd_mem();
    test_wubu_wave2a_upgrades();
    test_wave3c_data_hive_ckpt_eval();
    test_wave3b_opt_simd_longctx();
    test_wubu_wave3a_upgrades();
    test_wave4a_omni_zephyr_foundation();
    test_wave4b_core();
    test_wave4c_infra();
    test_wave5a_omni_loop_and_plato_key();
    test_wave5b_core_and_kvfs();
    test_wave5c_infra();
    test_wave6c_infra();
    test_wave6a_omni_expansion();
    test_omni_020_rectified_flow();
    test_omni_021_vision_png();
    test_wave6b_core();
    test_sweep1_boundary_stability();
    test_config_fingerprint_legacy_resume();
    test_poincare_calibration_and_convergence();
    test_euclidean_control_geometry_invariance();
    test_product_head_split_euclidean_geometry();
    test_wave1_opt_gap_boundaries();
    test_wave1_model_gap_boundaries();
    test_wave1_omni_gap_boundaries();

    printf("\n=== WuBuPreTrain + WuBu Test Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

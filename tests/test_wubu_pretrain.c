#include "wubu_plato_key.h"
#include "wubu_register.h"
#include "wubu_tiling.h"
#include "wubu_space.h"
#include "wubu_hive.h"
#include "wubu_pretrain.h"
#include "wubu_opt.h"
#include "wubu_bench.h"
#include "wubu_v001.h"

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
            /* CRITICAL v1 BUG FIX CHECK: interior radii must NOT slam into 0.998 clamp wall! */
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


/* ---------------- Test 7: WuBu v0.01 Base Model (FD Grads, Atomic Ckpt, Stream, Live Adapt) ---------------- */
static void test_v001_base_model(void)
{
    printf("[v0.01] WuBu v0.01 base model (Mobius SSM FD grads, atomic .wubu ckpt, streaming, --live adapt)...\n");

    WuBuV001Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_layers       = 2;
    cfg.d_model        = 16;
    cfg.n_heads        = 4;
    cfg.d_ff           = 32;
    cfg.vocab_size     = 256;
    cfg.ctx_len        = 16;
    cfg.euclidean_mode = 0;

    WuBuV001Model m;
    CHECK(wubu_v001_init(&m, &cfg, 12345ULL) == 0, "v0.01 init");

    const char *sample = "ROMEO: O true hyperbolic WuBu nesting!\n";
    size_t slen = 12;
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double max_bn2 = 0.0;
    double base_loss = wubu_v001_seq_forward_backward(&m, (const uint8_t *)sample, slen, grad, &max_bn2);
    CHECK(base_loss > 0.0 && isfinite(base_loss), "v0.01 forward loss finite: %.4f", base_loss);
    CHECK(max_bn2 >= 0.0 && max_bn2 < 0.80, "v0.02 Poincare ball interior closure bn2=%.6f < 0.80", max_bn2);
    CHECK(wubu_v001_layer_curvature(&m, 1) > wubu_v001_layer_curvature(&m, 0) * 1.5,
          "v0.02 golden-ratio per-shell curvature floors (c0=%.4f < c1=%.4f)",
          wubu_v001_layer_curvature(&m, 0), wubu_v001_layer_curvature(&m, 1));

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
        double lp = wubu_v001_seq_forward_backward(&m, (const uint8_t *)sample, slen, NULL, NULL);
        m.params[idx] = orig - eps;
        double lm = wubu_v001_seq_forward_backward(&m, (const uint8_t *)sample, slen, NULL, NULL);
        m.params[idx] = orig;
        double fd = (lp - lm) / (2.0 * (double)eps);
        double an = grad[idx];
        double denom = fabs(fd) + fabs(an) + 1e-4;
        double rel = fabs(fd - an) / denom;
        if (rel > max_rel_err) max_rel_err = rel;
    }
    CHECK(max_rel_err < 5e-2, "v0.01 analytical vs central FD grad max_rel_err=%.4e", max_rel_err);
    free(grad);

    /* Atomic checkpoint save/load round-trip + corruption rejection */
    const char *ck = "test_v001_tmp.wubu";
    m.step = 7;
    m.tokens_seen = 1024;
    m.best_val_bpc = 2.5;
    m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    m.opt_m[0] = 0.125f;
    m.opt_v[0] = 0.25f;
    CHECK(wubu_v001_save(&m, ck, true) == 0, "v0.01 atomic save");

    WuBuV001Model m2;
    CHECK(wubu_v001_load(&m2, ck) == 0, "v0.01 load round-trip");
    CHECK(m2.step == 7 && m2.tokens_seen == 1024 && m2.n_params == m.n_params &&
          fabsf(m2.params[0] - m.params[0]) < 1e-7f && fabsf(m2.opt_m[0] - 0.125f) < 1e-7f,
          "v0.01 checkpoint metadata & opt state exact");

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
    WuBuV001Model m_bad;
    CHECK(wubu_v001_load(&m_bad, ck) == -2, "v0.01 corrupted checkpoint rejected");
    remove(ck);

    /* Deterministic O(1) recurrent generation */
    char out1[128], out2[128];
    double tps1 = 0.0;
    CHECK(wubu_v001_generate(&m2, "ROMEO: ", 32, 0.75, 0.90, 99ULL, out1, sizeof(out1), &tps1) == 0, "v0.01 generate 1");
    CHECK(wubu_v001_generate(&m2, "ROMEO: ", 32, 0.75, 0.90, 99ULL, out2, sizeof(out2), NULL) == 0, "v0.01 generate 2");
    CHECK(strcmp(out1, out2) == 0 && tps1 > 0.0, "v0.01 generation deterministic (%.0f tok/s)", tps1);

    /* Live online adaptation (--live): must strictly lower BPC & preserve ball closure */
    const char *live_txt = "Plato's Key unifies WuBuRegister, WuBuTiling, WuBuSpace, and WuBuHive into one nested manifold.";
    double bpc0 = 0.0, bpc1 = 0.0, adapt_bn2 = 0.0;
    CHECK(wubu_v001_adapt_online(&m2, (const uint8_t *)live_txt, strlen(live_txt), 6, 5e-3,
                                 &bpc0, &bpc1, &adapt_bn2) == 0, "v0.01 live adapt ran");
    CHECK(bpc1 < bpc0 && adapt_bn2 < 1.0,
          "v0.01 live adapt lowered BPC (%.4f -> %.4f) & kept ball closure (bn2=%.5f)", bpc0, bpc1, adapt_bn2);

    /* Bounded-RAM streaming trainer from tmpfile() pipe */
    FILE *tf = tmpfile();
    CHECK(tf != NULL, "tmpfile for streaming test");
    if (tf) {
        for (int i = 0; i < 64; i++) fputs(live_txt, tf);
        rewind(tf);
        WuBuV001TrainConfig tc;
        memset(&tc, 0, sizeof(tc));
        tc.steps = 4; tc.batch_size = 2; tc.num_workers = 2;
        tc.lr_max = 3e-3; tc.lr_min = 3e-4; tc.warmup_steps = 1;
        tc.grad_clip = 1.0; tc.hclip_riem = 2.0; tc.seed = 7ULL;
        WuBuV001TrainStats st;
        CHECK(wubu_v001_train_stream(&m2, tf, 4096u, NULL, 0, &tc, &st) == 0, "v0.01 bounded-RAM stream ran");
        CHECK(st.steps_done == 4 && st.stream_bytes_read > 0 && st.max_ball_norm2 < 1.0,
              "v0.01 stream steps=%llu bytes=%llu bn2=%.5f",
              (unsigned long long)st.steps_done, (unsigned long long)st.stream_bytes_read, st.max_ball_norm2);
        fclose(tf);
    }

    wubu_v001_free(&m);
    wubu_v001_free(&m2);
}

int main(void)
{
    test_level0_register();
    test_level1_tiling();
    test_level2_space_and_fd_grads();
    test_level3_hive();
    test_end_to_end_v2();
    test_v3_optimizers_and_standards();
    test_v001_base_model();

    printf("\n=== WuBuPreTrain + WuBu v0.01 Test Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

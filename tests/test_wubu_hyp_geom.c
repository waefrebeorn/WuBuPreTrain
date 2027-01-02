#include "wubu_model.h"
#include "../src/wubu_gpu_kernel_math.h"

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

static double rand_signed(unsigned *state)
{
    *state = (*state) * 1664525u + 1013904223u;
    return ((double)((*state >> 8) & 0xFFFFu) / 32768.0) - 1.0;
}

static double norm_loss(const float *x, const float *w, const float *dy,
                        size_t T, size_t D, double c, double qmax)
{
    float *y = (float *)malloc(T * D * sizeof(float));
    double L = 0.0;
    wubu_hyp_rmsnorm_fwd_f32(x, w, y, NULL, T, D, c, qmax);
    for (size_t i = 0; i < T * D; i++) L += (double)y[i] * (double)dy[i];
    free(y);
    return L;
}

static void test_hyp_rmsnorm_grad(void)
{
    enum { T = 3, D = 8 };
    unsigned st = 12345u;
    float x[T * D], w[D], dy[T * D], dx[T * D], y[T * D], y_euc[T * D];
    double dw[D], dc_acc = 0.0, dc_ref = 0.0;
    for (size_t i = 0; i < (size_t)(T * D); i++) {
        x[i] = (float)(0.7 * rand_signed(&st));
        dy[i] = (float)rand_signed(&st);
    }
    for (size_t j = 0; j < (size_t)D; j++) w[j] = (float)(0.8 + 0.2 * rand_signed(&st));
    memset(dx, 0, sizeof(dx));
    memset(dw, 0, sizeof(dw));

    const double c = 0.35, qmax = 0.95;
    wubu_hyp_rmsnorm_bwd_f32(x, w, dy, dx, dw, T, D, c, qmax, &dc_acc);

    const double h = 1e-3;
    double max_dx_err = 0.0;
    for (size_t i = 0; i < (size_t)(T * D); i++) {
        float xp[T * D], xm[T * D];
        memcpy(xp, x, sizeof(x)); memcpy(xm, x, sizeof(x));
        xp[i] += (float)h; xm[i] -= (float)h;
        double g = (norm_loss(xp, w, dy, T, D, c, qmax) -
                    norm_loss(xm, w, dy, T, D, c, qmax)) / (2.0 * h);
        double err = fabs(g - (double)dx[i]);
        if (err > max_dx_err) max_dx_err = err;
    }
    CHECK(max_dx_err < 4e-4, "hyp rmsnorm dx fd err %.3e", max_dx_err);

    double max_dw_err = 0.0;
    for (size_t j = 0; j < (size_t)D; j++) {
        float wp[D], wm[D];
        memcpy(wp, w, sizeof(w)); memcpy(wm, w, sizeof(w));
        wp[j] += (float)h; wm[j] -= (float)h;
        float yp[T * D], ym[T * D];
        wubu_hyp_rmsnorm_fwd_f32(x, wp, yp, NULL, T, D, c, qmax);
        wubu_hyp_rmsnorm_fwd_f32(x, wm, ym, NULL, T, D, c, qmax);
        double g = 0.0;
        for (size_t i = 0; i < (size_t)(T * D); i++) g += (double)(yp[i] - ym[i]) * (double)dy[i];
        g /= (2.0 * h);
        double err = fabs(g - dw[j]);
        if (err > max_dw_err) max_dw_err = err;
    }
    CHECK(max_dw_err < 4e-4, "hyp rmsnorm dw fd err %.3e", max_dw_err);

    dc_ref = (norm_loss(x, w, dy, T, D, c + h, qmax) -
              norm_loss(x, w, dy, T, D, c - h, qmax)) / (2.0 * h);
    CHECK(fabs(dc_acc - dc_ref) < 4e-4, "hyp rmsnorm dc fd err %.3e (acc=%.6f ref=%.6f)",
          fabs(dc_acc - dc_ref), dc_acc, dc_ref);

    /* c = 0 must collapse to exact Euclidean RMSNorm. */
    wubu_rmsnorm_fwd_f32(x, w, y_euc, NULL, T, D);
    wubu_hyp_rmsnorm_fwd_f32(x, w, y, NULL, T, D, 0.0, qmax);
    double max_euc = 0.0;
    for (size_t i = 0; i < (size_t)(T * D); i++) {
        double d = fabs((double)y[i] - (double)y_euc[i]);
        if (d > max_euc) max_euc = d;
    }
    CHECK(max_euc < 1e-5, "hyp rmsnorm c=0 != euclidean rmsnorm (%.3e)", max_euc);

    /* Conformal scale must be bounded for extremes of c and x. */
    for (size_t i = 0; i < (size_t)(T * D); i++) x[i] = (i & 1u) ? 50.0f : -50.0f;
    wubu_hyp_rmsnorm_fwd_f32(x, w, y, NULL, T, D, 5.0, qmax);
    int finite = 1;
    for (size_t i = 0; i < (size_t)(T * D); i++) if (!isfinite(y[i])) finite = 0;
    CHECK(finite, "hyp rmsnorm produced non-finite output at large radius");

    free(NULL);
}

static double rope_loss_ex(const float *u_in, const float *dy,
                           size_t T, size_t H, size_t DH,
                           float yarn_scale, uint32_t yarn_orig_ctx,
                           uint32_t fallback_ctx, uint32_t max_ctx,
                           double c, double qmax)
{
    float *u = (float *)malloc(T * H * DH * sizeof(float));
    memcpy(u, u_in, T * H * DH * sizeof(float));
    wubu_hyp_rope_fwd_f32(u, T, H, DH, 0u, 10000.0f, 1.0f, yarn_scale,
                          yarn_orig_ctx, fallback_ctx, max_ctx, c, qmax, 0);
    double L = 0.0;
    for (size_t i = 0; i < T * H * DH; i++) L += (double)u[i] * (double)dy[i];
    free(u);
    return L;
}

static double rope_loss(const float *u_in, const float *dy,
                        size_t T, size_t H, size_t DH, double c, double qmax)
{
    return rope_loss_ex(u_in, dy, T, H, DH, 1.0f, 0u, 0u, 0u, c, qmax);
}

static void test_hyp_rope_grad(void)
{
    enum { T = 3, H = 2, DH = 4 };
    const size_t n = (size_t)T * H * DH;
    unsigned st = 9876u;
    float u0[3 * 2 * 4], u_inv[3 * 2 * 4], du[3 * 2 * 4], dy[3 * 2 * 4];
    for (size_t i = 0; i < n; i++) {
        u0[i] = (float)(0.6 * rand_signed(&st));
        dy[i] = (float)rand_signed(&st);
    }
    const double c = 0.4, qmax = 0.95;

    memcpy(u_inv, u0, n * sizeof(float));
    wubu_hyp_rope_fwd_f32(u_inv, T, H, DH, 0u, 10000.0f, 1.0f, 1.0f, 0u, 0u, 0u, c, qmax, 0);
    wubu_hyp_rope_fwd_f32(u_inv, T, H, DH, 0u, 10000.0f, 1.0f, 1.0f, 0u, 0u, 0u, c, qmax, 1);
    double max_inv = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)u_inv[i] - (double)u0[i]);
        if (d > max_inv) max_inv = d;
    }
    CHECK(max_inv < 1e-5, "hyp rope inverse round-trip err %.3e", max_inv);

    float u_rot[3 * 2 * 4];
    memcpy(u_rot, u0, n * sizeof(float));
    wubu_hyp_rope_fwd_f32(u_rot, T, H, DH, 0u, 10000.0f, 1.0f, 1.0f, 0u, 0u, 0u, c, qmax, 0);
    memcpy(du, dy, n * sizeof(float));
    wubu_hyp_rope_bwd_f32(u_rot, du, T, H, DH, 0u, 10000.0f, 1.0f, 1.0f, 0u, 0u, 0u,
                          c, qmax, NULL);

    const double h = 1e-3;
    double max_err = 0.0;
    for (size_t i = 0; i < n; i++) {
        float up[3 * 2 * 4], um[3 * 2 * 4];
        memcpy(up, u0, n * sizeof(float)); memcpy(um, u0, n * sizeof(float));
        up[i] += (float)h; um[i] -= (float)h;
        double g = (rope_loss(up, dy, T, H, DH, c, qmax) -
                    rope_loss(um, dy, T, H, DH, c, qmax)) / (2.0 * h);
        double err = fabs(g - (double)du[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 4e-4, "hyp rope du fd err %.3e", max_err);

    /* c = 0 -> unit-frequency rotation of the first pair at pos 0 is identity. */
    float z[2] = {1.0f, 0.5f};
    wubu_hyp_rope_fwd_f32(z, 1u, 1u, 2u, 0u, 10000.0f, 1.0f, 1.0f, 0u, 0u, 0u, 0.0, qmax, 0);
    CHECK(fabs(z[0] - 1.0f) < 1e-6f && fabs(z[1] - 0.5f) < 1e-6f,
          "hyp rope c=0 pos0 not identity (%.6f, %.6f)", z[0], z[1]);
}

/* The curvature gradient dL/dc must be produced by the CPU backward pass and
 * match a central difference of the loss; a zero/absent value fails. */
static void test_hyp_rope_curvature_grad(void)
{
    enum { T = 4, H = 2, DH = 4 };
    const size_t n = (size_t)T * H * DH;
    unsigned st = 4321u;
    float u0[4 * 2 * 4], u_rot[4 * 2 * 4], du[4 * 2 * 4], dy[4 * 2 * 4];
    for (size_t i = 0; i < n; i++) {
        u0[i] = (float)(0.6 * rand_signed(&st));
        dy[i] = (float)rand_signed(&st);
    }
    const double c = 0.4, qmax = 0.95;

    memcpy(u_rot, u0, n * sizeof(float));
    wubu_hyp_rope_fwd_f32(u_rot, T, H, DH, 0u, 10000.0f, 1.0f, 1.0f, 0u, 0u, 0u, c, qmax, 0);
    memcpy(du, dy, n * sizeof(float));
    double dc_acc = 0.0;
    wubu_hyp_rope_bwd_f32(u_rot, du, T, H, DH, 0u, 10000.0f, 1.0f, 1.0f, 0u, 0u, 0u,
                          c, qmax, &dc_acc);

    const double h = 1e-3;
    double dc_ref = (rope_loss(u0, dy, T, H, DH, c + h, qmax) -
                     rope_loss(u0, dy, T, H, DH, c - h, qmax)) / (2.0 * h);
    CHECK(fabs(dc_acc) > 1e-8, "hyp rope dc gradient is zero (%.3e)", dc_acc);
    CHECK(fabs(dc_acc - dc_ref) < 5e-4,
          "hyp rope dc fd err %.3e (acc=%.6f ref=%.6f)", fabs(dc_acc - dc_ref), dc_acc, dc_ref);
    CHECK(isfinite(dc_acc), "hyp rope dc not finite");
}

/* CPU RoPE with an active YaRN config must match the rotation built from the
 * shared host/device effective-frequency helper (which the CUDA hyp-rope
 * kernels call), and must differ from the un-scaled rotation. */
static void test_hyp_rope_yarn_parity(void)
{
    enum { T = 8, H = 2, DH = 8 };
    const size_t n = (size_t)T * H * DH;
    unsigned st = 24680u;
    float u0[8 * 2 * 8], u_yarn[8 * 2 * 8], u_plain[8 * 2 * 8];
    for (size_t i = 0; i < n; i++) u0[i] = (float)(0.7 * rand_signed(&st));
    const float rope_base = 10000.0f, ctx_scale = 1.0f, yarn_scale = 4.0f;
    const uint32_t yarn_orig = 2048u, fallback = 128u, max_ctx = 8192u;
    const double c = 0.3, qmax = 0.95;

    memcpy(u_yarn, u0, n * sizeof(float));
    wubu_hyp_rope_fwd_f32(u_yarn, T, H, DH, 0u, rope_base, ctx_scale, yarn_scale,
                          yarn_orig, fallback, max_ctx, c, qmax, 0);
    memcpy(u_plain, u0, n * sizeof(float));
    wubu_hyp_rope_fwd_f32(u_plain, T, H, DH, 0u, rope_base, ctx_scale, 1.0f,
                          0u, 0u, 0u, c, qmax, 0);

    /* Reference rotation driven by the shared host/device frequency helper. */
    long double max_ref_err = 0.0L;
    long double max_yarn_delta = 0.0L;
    for (size_t t = 0; t < (size_t)T; t++) {
        for (size_t h = 0; h < (size_t)H; h++) {
            const size_t base = (t * H + h) * DH;
            double hn2 = 0.0;
            for (size_t j = 0; j < (size_t)DH; j++) hn2 += (double)u0[base + (size_t)j] * (double)u0[base + (size_t)j];
            double rq = c * hn2 / (double)DH / qmax;
            if (rq > 40.0) rq = 40.0;
            if (rq < 0.0) rq = 0.0;
            double g = 1.0 / (1.0 - qmax * tanh(rq));
            for (size_t j = 0; j < (size_t)(DH / 2); j++) {
                double amp = 1.0;
                double freq = wubu_kmath_hyp_rope_eff_freq(rope_base, ctx_scale, yarn_scale,
                                                            yarn_orig, fallback, max_ctx,
                                                            DH, j, &amp);
                double theta = (double)t * freq * g;
                double cs = cos(theta) * amp, sn = sin(theta) * amp;
                double x0 = (double)u0[base + 2u * j], x1 = (double)u0[base + 2u * j + 1u];
                double r0 = x0 * cs - x1 * sn, r1 = x0 * sn + x1 * cs;
                long double e0 = fabsl((long double)u_yarn[base + 2u * j] - (long double)r0);
                long double e1 = fabsl((long double)u_yarn[base + 2u * j + 1u] - (long double)r1);
                if (e0 > max_ref_err) max_ref_err = e0;
                if (e1 > max_ref_err) max_ref_err = e1;
                long double d0 = fabsl((long double)u_yarn[base + 2u * j] -
                                       (long double)u_plain[base + 2u * j]);
                long double d1 = fabsl((long double)u_yarn[base + 2u * j + 1u] -
                                       (long double)u_plain[base + 2u * j + 1u]);
                if (d0 > max_yarn_delta) max_yarn_delta = d0;
                if (d1 > max_yarn_delta) max_yarn_delta = d1;
            }
        }
    }
    CHECK(max_ref_err < 1e-5L, "hyp rope YaRN vs shared-helper reference err %.3Le", max_ref_err);
    CHECK(max_yarn_delta > 1e-4L, "YaRN config produced no rotation change (%.3Le)", max_yarn_delta);

    /* The shared helper must scale frequencies down under YaRN. */
    double amp = 0.0;
    double f_yarn = wubu_kmath_hyp_rope_eff_freq(rope_base, ctx_scale, yarn_scale,
                                                 yarn_orig, fallback, max_ctx, DH,
                                                 (double)(DH / 2 - 1), &amp);
    double f_plain = wubu_kmath_hyp_rope_eff_freq(rope_base, ctx_scale, 1.0,
                                                  0.0, 0.0, 0.0, DH,
                                                  (double)(DH / 2 - 1), NULL);
    CHECK(f_yarn < f_plain * 0.5, "YaRN helper did not scale frequency (%.6f vs %.6f)",
          f_yarn, f_plain);
    CHECK(fabs(amp - (0.1 * log(4.0) + 1.0)) < 1e-9, "YaRN amplitude %.6f", amp);
}

static double run_model_loss(const WuBuConfig *cfg, double **grad_out, size_t *n_out)
{
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, cfg, 42u) != 0) return NAN;
    const size_t T = 16;
    uint8_t toks[16];
    for (size_t i = 0; i < T; i++) toks[i] = (uint8_t)(i * 7u + 3u);
    double *grad = (double *)calloc(m.n_params ? m.n_params : 1u, sizeof(double));
    double max_bn2 = 0.0;
    double loss = wubu_seq_forward_backward(&m, toks, T, grad, &max_bn2);
    if (grad_out) *grad_out = grad; else free(grad);
    if (n_out) *n_out = m.n_params;
    wubu_free(&m);
    return loss;
}

/* Each flag must actually change the live forward/backward graph; a model that
 * ignores the flag would produce identical loss and identical gradients. */
static void test_model_flag_wiring(void)
{
    WuBuConfig base = wubu_preset(WUBU_SCALE_TINY);
    base.ctx_len = 16u;
    /* Isolate the rotary branch: LoxoRel currently replaces RoPE when enabled. */
    base.loxorel = 0u;
    base.hyp_rmsnorm = 0u;
    base.hyp_rope = 0u;
    WuBuConfig norm_only = base;
    norm_only.hyp_rmsnorm = 1u;
    WuBuConfig rope_only = base;
    rope_only.hyp_rope = 1u;

    size_t n_base = 0u, n_norm = 0u, n_rope = 0u;
    double *gb = NULL, *gn = NULL, *gr = NULL;
    double lb = run_model_loss(&base, &gb, &n_base);
    double ln = run_model_loss(&norm_only, &gn, &n_norm);
    double lr = run_model_loss(&rope_only, &gr, &n_rope);
    CHECK(isfinite(lb) && isfinite(ln) && isfinite(lr), "model losses not finite");

    if (n_base != n_norm || n_base != n_rope) {
        CHECK(0, "param counts differ across flag configs (%zu/%zu/%zu)", n_base, n_norm, n_rope);
    } else {
        double max_diff_norm = 0.0, max_diff_rope = 0.0;
        for (size_t i = 0; i < n_base; i++) {
            double dn = fabs(gn[i] - gb[i]);
            double dr = fabs(gr[i] - gb[i]);
            if (dn > max_diff_norm) max_diff_norm = dn;
            if (dr > max_diff_rope) max_diff_rope = dr;
        }
        double loss_diff_norm = fabs(ln - lb);
        double loss_diff_rope = fabs(lr - lb);
        CHECK(loss_diff_norm > 1e-7 || max_diff_norm > 1e-7,
              "hyp_rmsnorm flag ignored (loss diff %.3e grad diff %.3e)",
              loss_diff_norm, max_diff_norm);
        CHECK(loss_diff_rope > 1e-7 || max_diff_rope > 1e-7,
              "hyp_rope flag ignored (loss diff %.3e grad diff %.3e)",
              loss_diff_rope, max_diff_rope);
    }
    free(gb); free(gn); free(gr);
}

/* ---- checkpoint wire helpers for failure-injection tests ---- */
typedef struct {
    char     magic[8];
    uint32_t n_kv;
    uint32_t n_tensors;
    uint64_t step;
    uint64_t tokens_seen;
    double   best_val_bpc;
    double   last_train_loss;
    uint64_t fnv1a_checksum;
} TestSelfDescHeader;
_Static_assert(sizeof(TestSelfDescHeader) == 56u, "checkpoint header wire size");

static uint64_t test_fnv1a_update(uint64_t h, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int patched_ckpt_u32(const char *src, const char *dst, const char *key,
                            uint32_t new_val, int *out_type, uint32_t *out_old)
{
    FILE *fp = fopen(src, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    rewind(fp);
    if (fsz < (long)sizeof(TestSelfDescHeader)) { fclose(fp); return -1; }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) { fclose(fp); return -1; }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) { free(buf); fclose(fp); return -1; }
    fclose(fp);

    const size_t klen = strlen(key);
    size_t found = (size_t)-1;
    for (size_t i = 0; i + 4u + klen + 8u <= (size_t)fsz; i++) {
        uint32_t kl = 0u;
        memcpy(&kl, buf + i, 4u);
        if (kl == (uint32_t)klen && memcmp(buf + i + 4u, key, klen) == 0) {
            found = i;
            break;
        }
    }
    if (found == (size_t)-1) { free(buf); return -2; }
    uint32_t type = 0u, vlen = 0u, old = 0u;
    memcpy(&type, buf + found + 4u + klen, 4u);
    memcpy(&vlen, buf + found + 4u + klen + 4u, 4u);
    if (type != 1u || vlen != 4u) { free(buf); return -3; }
    memcpy(&old, buf + found + 4u + klen + 8u, 4u);
    memcpy(buf + found + 4u + klen + 8u, &new_val, 4u);
    if (out_type) *out_type = (int)type;
    if (out_old) *out_old = old;

    TestSelfDescHeader hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    hdr.fnv1a_checksum = 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = test_fnv1a_update(h, &hdr, sizeof(hdr));
    h = test_fnv1a_update(h, buf + sizeof(hdr), (size_t)fsz - sizeof(hdr));
    memcpy(buf + offsetof(TestSelfDescHeader, fnv1a_checksum), &h, 8u);

    FILE *out = fopen(dst, "wb");
    if (!out) { free(buf); return -1; }
    int wr = (fwrite(buf, 1, (size_t)fsz, out) == (size_t)fsz) ? 0 : -1;
    fclose(out);
    free(buf);
    return wr;
}

static void test_checkpoint_rejects_unsupported_fields(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 16u;
    cfg.hyp_rmsnorm = 1u;
    cfg.hyp_rope = 1u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 42u) != 0) { CHECK(0, "wubu_init failed"); return; }

    const char *path = "/tmp/wubu_hyp_geom_ckpt.wubu";
    const char *bad  = "/tmp/wubu_hyp_geom_ckpt_bad.wubu";
    remove(path); remove(bad);
    if (wubu_save(&m, path, false) != 0) { CHECK(0, "wubu_save failed"); wubu_free(&m); return; }

    /* Baseline round trip preserves the flags. */
    WuBuModel loaded;
    memset(&loaded, 0, sizeof(loaded));
    CHECK(wubu_load(&loaded, path) == 0, "wubu_load failed");
    CHECK(loaded.cfg.hyp_rmsnorm == 1u && loaded.cfg.hyp_rope == 1u,
          "checkpoint did not preserve hyp flags (%u,%u)",
          loaded.cfg.hyp_rmsnorm, loaded.cfg.hyp_rope);
    wubu_free(&loaded);

    /* Unsupported values in the checkpoint metadata must fail closed and must
     * not touch the destination model. */
    const char *keys[2] = {"hyp_rope", "hyp_rmsnorm"};
    for (int k = 0; k < 2; k++) {
        int type = 0;
        uint32_t old = 0u;
        int prc = patched_ckpt_u32(path, bad, keys[k], 2u, &type, &old);
        CHECK(prc == 0 && type == 1 && old == 1u,
              "checkpoint patch helper failed for %s (rc=%d type=%d old=%u)",
              keys[k], prc, type, old);
        if (prc != 0) continue;
        WuBuModel dest;
        memset(&dest, 0xAB, sizeof(dest));
        dest.params = NULL;
        dest.n_params = 0u;
        int lrc = wubu_load(&dest, bad);
        CHECK(lrc != 0, "wubu_load accepted unsupported %s=2 (rc=%d)", keys[k], lrc);
        CHECK(dest.params == NULL && dest.n_params == 0u,
              "rejected %s=2 checkpoint mutated destination model", keys[k]);
    }
    remove(path); remove(bad);

    wubu_free(&m);
}

int main(void)
{
    test_hyp_rmsnorm_grad();
    test_hyp_rope_grad();
    test_hyp_rope_curvature_grad();
    test_hyp_rope_yarn_parity();
    test_model_flag_wiring();
    test_checkpoint_rejects_unsupported_fields();
    printf("hyp_geom tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

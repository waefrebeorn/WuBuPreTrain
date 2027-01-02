/* Model-level and kernel-math tests for the per-level low-rank tangent flow field. */
#include "wubu_tangent_flow.h"
#include "wubu_model.h"
#include "../src/wubu_gpu_kernel_math.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double frand(unsigned *s)
{
    *s = (*s) * 1664525u + 1013904223u;
    return ((double)(*s & 0xFFFFFFu) / (double)0x1000000u) * 2.0 - 1.0;
}

static int check_dims(int d, int rank)
{
    const size_t P = wubu_tangent_flow_param_count(d, rank);
    const int rc_eff = (rank > d) ? d : rank;
    const size_t want = 2u * (size_t)d * (size_t)rc_eff + (size_t)rc_eff + (size_t)d;
    if (P != want) {
        printf("FAIL param_count d=%d r=%d (%zu vs %zu)\n", d, rank, P, want);
        return 1;
    }
    float *raw = (float *)calloc(P, sizeof(float));
    float *x = (float *)calloc((size_t)d, sizeof(float));
    float *y = (float *)calloc((size_t)d, sizeof(float));
    float *dy = (float *)calloc((size_t)d, sizeof(float));
    float *dx = (float *)calloc((size_t)d, sizeof(float));
    float *g = (float *)calloc(P, sizeof(float));
    float *rp = (float *)calloc(P, sizeof(float));
    float *yi = (float *)calloc((size_t)d, sizeof(float));
    if (!raw || !x || !y || !dy || !dx || !g || !rp || !yi) return 1;
    wubu_tangent_flow_init(d, rank, raw);
    unsigned seed = 7919u + (unsigned)d * 13u + (unsigned)rank;
    for (int i = 0; i < d; i++) x[i] = (float)frand(&seed);
    /* init must be the exact identity map (W_up = b_up = 0) */
    wubu_tangent_flow_forward(d, rank, raw, x, y, 1.0f, 0);
    for (int i = 0; i < d; i++) {
        if (fabs((double)y[i] - (double)x[i]) > 1e-7) {
            printf("FAIL init identity d=%d r=%d i=%d\n", d, rank, i);
            return 1;
        }
    }
    /* zero gain is the identity as well */
    for (size_t i = 0; i < P; i++) raw[i] += (float)(0.4 * frand(&seed));
    wubu_tangent_flow_forward(d, rank, raw, x, y, 0.0f, 0);
    for (int i = 0; i < d; i++) {
        if (fabs((double)y[i] - (double)x[i]) > 1e-7) {
            printf("FAIL gain0 identity d=%d r=%d\n", d, rank);
            return 1;
        }
    }
    /* finite flow: output must be finite and non-identical to input */
    wubu_tangent_flow_forward(d, rank, raw, x, y, 1.0f, 0);
    double diff = 0.0, ny2 = 0.0;
    for (int i = 0; i < d; i++) {
        if (!isfinite(y[i])) { printf("FAIL nonfinite d=%d\n", d); return 1; }
        diff += fabs((double)y[i] - (double)x[i]);
        ny2 += (double)y[i] * y[i];
    }
    if (!(diff > 1e-7) || !(ny2 > 0.0)) {
        printf("FAIL identity-collapse d=%d r=%d\n", d, rank);
        return 1;
    }
    /* in-place forward must match out-of-place */
    memcpy(yi, x, (size_t)d * sizeof(float));
    wubu_tangent_flow_forward(d, rank, raw, yi, yi, 1.0f, 0);
    for (int i = 0; i < d; i++) {
        if (fabs((double)yi[i] - (double)y[i]) > 1e-6) {
            printf("FAIL in-place forward d=%d\n", d);
            return 1;
        }
    }
    for (int i = 0; i < d; i++) dy[i] = (float)frand(&seed);
    if (wubu_tangent_flow_backward(d, rank, raw, x, dy, dx, g, 1.0f, 0) != 0)
        return 1;
    /* finite-difference check of dv = dL/dv */
    for (int i = 0; i < d; i++) {
        float xp[64], xm[64], yp[64], ym[64];
        if (d > 64) { printf("FAIL test width\n"); return 1; }
        for (int j = 0; j < d; j++) { xp[j] = x[j]; xm[j] = x[j]; }
        xp[i] += 1e-3f;
        xm[i] -= 1e-3f;
        wubu_tangent_flow_forward(d, rank, raw, xp, yp, 1.0f, 0);
        wubu_tangent_flow_forward(d, rank, raw, xm, ym, 1.0f, 0);
        double lp = 0.0, lm = 0.0;
        for (int j = 0; j < d; j++) { lp += (double)yp[j] * dy[j]; lm += (double)ym[j] * dy[j]; }
        const double fd = (lp - lm) / 2e-3;
        if (fabs(fd - (double)dx[i]) > 2e-2 * (1.0 + fabs(fd))) {
            printf("FAIL dv d=%d r=%d i=%d fd=%.6f analytic=%.6f\n",
                   d, rank, i, fd, dx[i]);
            return 1;
        }
    }
    /* adjoint identity <J(x) a, dy> == <a, J(x)^T dy> for a random direction a
     * (J(x)^T dy is the dv output of the backward pass). */
    {
        float a[64], xp[64], xm[64], fp[64], fm[64];
        if (d > 64) { printf("FAIL test width\n"); return 1; }
        for (int i = 0; i < d; i++) a[i] = (float)frand(&seed);
        const double eps = 1e-3;
        for (int i = 0; i < d; i++) {
            xp[i] = (float)((double)x[i] + eps * (double)a[i]);
            xm[i] = (float)((double)x[i] - eps * (double)a[i]);
        }
        wubu_tangent_flow_forward(d, rank, raw, xp, fp, 1.0f, 0);
        wubu_tangent_flow_forward(d, rank, raw, xm, fm, 1.0f, 0);
        double lhs = 0.0, rhs = 0.0;
        for (int i = 0; i < d; i++) {
            lhs += ((double)fp[i] - (double)fm[i]) / (2.0 * eps) * (double)dy[i];
            rhs += (double)a[i] * (double)dx[i];
        }
        if (fabs(lhs - rhs) > 2e-2 * (1.0 + fabs(lhs))) {
            printf("FAIL adjoint d=%d r=%d lhs=%.6f rhs=%.6f\n", d, rank, lhs, rhs);
            return 1;
        }
    }
    /* in-place backward: dv may alias dy and must match the out-of-place dv */
    {
        float dya[64];
        if (d > 64) { printf("FAIL test width\n"); return 1; }
        memcpy(dya, dy, (size_t)d * sizeof(float));
        if (wubu_tangent_flow_backward(d, rank, raw, x, dya, dya, NULL,
                                       1.0f, 0) != 0) {
            printf("FAIL in-place backward call d=%d\n", d);
            return 1;
        }
        for (int i = 0; i < d; i++) {
            if (fabs((double)dya[i] - (double)dx[i]) > 1e-6) {
                printf("FAIL in-place backward d=%d r=%d i=%d alias=%.6f out=%.6f\n",
                       d, rank, i, dya[i], dx[i]);
                return 1;
            }
        }
    }
    /* finite-difference check of every parameter gradient */
    for (size_t p = 0; p < P; p++) {
        const float orig = raw[p];
        const double eps = 1e-3;
        memcpy(rp, raw, P * sizeof(float));
        rp[p] = (float)(orig + eps);
        wubu_tangent_flow_forward(d, rank, rp, x, yi, 1.0f, 0);
        double lp = 0.0;
        for (int i = 0; i < d; i++) lp += (double)dy[i] * yi[i];
        rp[p] = (float)(orig - eps);
        wubu_tangent_flow_forward(d, rank, rp, x, yi, 1.0f, 0);
        double lm = 0.0;
        for (int i = 0; i < d; i++) lm += (double)dy[i] * yi[i];
        const double fd = (lp - lm) / (2.0 * eps);
        if (fabs(fd - (double)g[p]) > 2e-2 * (1.0 + fabs(fd))) {
            printf("FAIL grad d=%d r=%d p=%zu fd=%.6f analytic=%.6f\n",
                   d, rank, p, fd, g[p]);
            return 1;
        }
    }
    /* identity-flow matched control: same parameter count, exact identity */
    memset(g, 0, P * sizeof(float));
    wubu_tangent_flow_forward(d, rank, raw, x, y, 1.0f, 1);
    if (wubu_tangent_flow_backward(d, rank, raw, x, dy, dx, g, 1.0f, 1) != 0)
        return 1;
    for (int i = 0; i < d; i++) {
        if (fabs((double)y[i] - (double)x[i]) > 1e-7 ||
            fabs((double)dx[i] - (double)dy[i]) > 1e-7) {
            printf("FAIL identity control d=%d r=%d\n", d, rank);
            return 1;
        }
    }
    for (size_t p = 0; p < P; p++) {
        if (g[p] != 0.0f) {
            printf("FAIL identity control leaves params untouched p=%zu\n", p);
            return 1;
        }
    }
    printf("PASS tangent_flow d=%d rank=%d params=%zu\n", d, rank, P);
    free(raw); free(x); free(y); free(dy); free(dx); free(g); free(rp); free(yi);
    return 0;
}

/* ---- Model-level wiring: the CPU forward/backward hooks must match the
 * analytic gradient of the live loss wrt the per-layer tangent flow params.
 * This exercises the slot boundary, pre-transport ordering, p_prev mapping and
 * tf_pre index used by seq_forward_backward_impl. */
/* Score the training objective (grad != NULL) so the probe matches the
 * analytic gradient: with the all-on ball-VAE bottleneck the training loss
 * uses the sampled latent while grad == NULL is the deterministic eval mean. */
static double tf_loss(const WuBuModel *m, const uint8_t *tokens, size_t T)
{
    double *scratch = (double *)calloc(m->n_params ? m->n_params : 1u,
                                       sizeof(double));
    if (!scratch) return -1.0;
    const double loss = wubu_seq_forward_backward(m, tokens, T, scratch, NULL);
    free(scratch);
    return loss;
}

static int test_model_wiring(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 3u;
    cfg.d_model = 8u;
    cfg.n_heads = 2u;
    cfg.d_ff = 16u;
    cfg.ctx_len = 16u;
    cfg.n_loops = 1u;
    cfg.layer_transport = 1u;
    cfg.nest_transition = 1u;
    cfg.tangent_flow = 1u;
    cfg.tangent_flow_rank = 2u;
    cfg.tangent_flow_gain = 1.0f;
    const size_t T = 8u;
    uint8_t tok[16];
    for (size_t i = 0u; i < T; i++)
        tok[i] = (uint8_t)(32u + (i * 37u + 11u) % 90u);

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 123u) != 0 || m.params == NULL) {
        printf("FAIL model_wiring init\n");
        return 1;
    }
    const size_t D = (size_t)m.cfg.d_model;
    const size_t R = (size_t)m.cfg.tangent_flow_rank;
    const size_t np = wubu_tangent_flow_param_count((int)D, (int)R);
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    if (!grad) { wubu_free(&m); return 1; }
    double bn2 = 0.0;
    const double loss = wubu_seq_forward_backward(&m, tok, T, grad, &bn2);
    /* The FD probe below scores the training objective with a fresh scratch
     * gradient, so it must be deterministic across repeated probes: the
     * sampled ball-VAE noise is seeded from m->step. Validate that directly;
     * comparing one training-objective call against another call form is
     * tautological and proves nothing. */
    const double probe_a = tf_loss(&m, tok, T);
    const double probe_b = tf_loss(&m, tok, T);
    if (!isfinite(loss) || !isfinite(probe_a) || !isfinite(probe_b) ||
        fabs(loss - probe_a) > 1e-4 * (1.0 + fabs(loss)) ||
        fabs(probe_a - probe_b) > 1e-6 * (1.0 + fabs(probe_a))) {
        printf("FAIL model_wiring probe determinism %.6f %.6f %.6f\n",
               loss, probe_a, probe_b);
        free(grad); wubu_free(&m); return 1;
    }
    for (size_t p = 0u; p + 1u < (size_t)m.cfg.n_layers; p++) {
        const size_t base = m.off_layers + p * m.layer_stride + m.lo_tangent_flow;
        double gmax = 0.0;
        for (size_t k = 0u; k < np; k++) {
            const double g = fabs(grad[base + k]);
            if (g > gmax) gmax = g;
        }
        if (!(gmax > 1e-6)) {
            printf("FAIL model_wiring layer %zu has zero tangent_flow grad\n", p);
            free(grad); wubu_free(&m); return 1;
        }
        /* Probe representative w1/b1/w2/b2 entries in each layer's block. */
        const size_t probe[6] = {
            0u, (R * D) / 2u, R * D,
            R * D + R, R * D + R + (D * R) / 2u, np - 1u
        };
        for (size_t pi = 0u; pi < 6u; pi++) {
            const size_t k = probe[pi];
            const float orig = m.params[base + k];
            const double eps = 1e-3;
            m.params[base + k] = (float)((double)orig + eps);
            const double lp = tf_loss(&m, tok, T);
            m.params[base + k] = (float)((double)orig - eps);
            const double lm = tf_loss(&m, tok, T);
            m.params[base + k] = orig;
            const double fd = (lp - lm) / (2.0 * eps);
            if (!isfinite(fd) ||
                fabs(fd - grad[base + k]) > 2e-2 * (1.0 + fabs(fd))) {
                printf("FAIL model_wiring layer %zu p %zu fd=%.6f analytic=%.6f\n",
                       p, k, fd, grad[base + k]);
                free(grad); wubu_free(&m); return 1;
            }
        }
    }
    {
        /* The flow at the final slot boundary is never applied: s+1 < S. */
        const size_t p_last = (size_t)m.cfg.n_layers - 1u;
        const size_t base = m.off_layers + p_last * m.layer_stride + m.lo_tangent_flow;
        for (size_t k = 0u; k < np; k++) {
            if (grad[base + k] != 0.0) {
                printf("FAIL model_wiring final-slot flow grad non-zero p=%zu\n", k);
                free(grad); wubu_free(&m); return 1;
            }
        }
    }
    {
        /* Independent objective alignment: with the sampled ball-VAE
         * bottleneck disabled the gradient path (grad != NULL) and the
         * forward-only eval path (grad == NULL) must return the same loss.
         * These are two distinct code paths in wubu_seq_forward_backward, so
         * this is a real cross-path check, not a self-comparison. */
        WuBuConfig cfg_novae = cfg;
        cfg_novae.ball_vae_weight = 0.0f;
        WuBuModel mv;
        memset(&mv, 0, sizeof(mv));
        if (wubu_init(&mv, &cfg_novae, 123u) != 0 || mv.params == NULL) {
            printf("FAIL model_wiring no-vae init\n");
            free(grad); wubu_free(&m); return 1;
        }
        double *gv = (double *)calloc(mv.n_params, sizeof(double));
        if (!gv) {
            wubu_free(&mv); free(grad); wubu_free(&m); return 1;
        }
        const double l_grad = wubu_seq_forward_backward(&mv, tok, T, gv, NULL);
        const double l_eval = wubu_seq_forward_backward(&mv, tok, T, NULL, NULL);
        if (!isfinite(l_grad) || !isfinite(l_eval) ||
            fabs(l_grad - l_eval) > 1e-4 * (1.0 + fabs(l_grad))) {
            printf("FAIL model_wiring objective alignment %.6f vs %.6f\n",
                   l_grad, l_eval);
            free(gv); wubu_free(&mv); free(grad); wubu_free(&m); return 1;
        }
        free(gv);
        wubu_free(&mv);
    }
    {
        /* With the sampled bottleneck on, the training objective is not the
         * deterministic eval mean; the FD probe must keep scoring the
         * training objective (reverting it to grad == NULL breaks the gate). */
        const double l_eval = wubu_seq_forward_backward(&m, tok, T, NULL, NULL);
        if (!isfinite(l_eval) || fabs(loss - l_eval) <= 1e-3) {
            printf("FAIL model_wiring sampled objective matches eval mean "
                   "(train=%.6f eval=%.6f)\n", loss, l_eval);
            free(grad); wubu_free(&m); return 1;
        }
    }
    free(grad);
    wubu_free(&m);

    /* Identity-flow matched control at model level: same parameter count, no
     * effect on the loss and exactly zero tangent flow gradients. */
    cfg.tangent_flow = 2u;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 123u) != 0 || m.params == NULL) {
        printf("FAIL model_wiring identity init\n");
        return 1;
    }
    grad = (double *)calloc(m.n_params, sizeof(double));
    if (!grad) { wubu_free(&m); return 1; }
    const double loss_id0 = tf_loss(&m, tok, T);
    for (size_t p = 0u; p < (size_t)m.cfg.n_layers; p++) {
        const size_t base = m.off_layers + p * m.layer_stride + m.lo_tangent_flow;
        for (size_t k = 0u; k < np; k++) m.params[base + k] += 0.25f;
    }
    const double loss_id1 = tf_loss(&m, tok, T);
    if (!isfinite(loss_id0) || fabs(loss_id0 - loss_id1) > 1e-6) {
        printf("FAIL model_wiring identity loss %.6f vs %.6f\n", loss_id0, loss_id1);
        free(grad); wubu_free(&m); return 1;
    }
    (void)wubu_seq_forward_backward(&m, tok, T, grad, &bn2);
    for (size_t p = 0u; p < (size_t)m.cfg.n_layers; p++) {
        const size_t base = m.off_layers + p * m.layer_stride + m.lo_tangent_flow;
        for (size_t k = 0u; k < np; k++) {
            if (grad[base + k] != 0.0) {
                printf("FAIL model_wiring identity grad layer %zu p %zu = %.6g\n",
                       p, k, grad[base + k]);
                free(grad); wubu_free(&m); return 1;
            }
        }
    }
    free(grad);
    wubu_free(&m);
    printf("PASS model_wiring\n");
    return 0;
}

/* ---- CPU/CUDA kernel math parity: replay the CUDA kernel loop bodies on the
 * host over the shared wubu_kmath_tf_* helpers the device kernels call and
 * compare outputs and gradients against the C11 reference. */
static void tf_gpu_emulate_fwd(const float *x, float *y, const float *raw,
                               size_t rows, size_t D, size_t R, float gain,
                               int identity)
{
    for (size_t r = 0u; r < rows; r++) {
        const float *xp = x + r * D;
        float *yp = y + r * D;
        if (identity || gain == 0.0f || !raw || R == 0u) {
            for (size_t i = 0u; i < D; i++) yp[i] = xp[i];
            continue;
        }
        const float *w1 = raw;
        const float *b1 = w1 + R * D;
        const float *w2 = b1 + R;
        const float *b2 = w2 + D * R;
        float h[256];
        for (size_t tid = 0u; tid < 128u; tid++)
            for (size_t a = tid; a < R; a += 128u) {
                const double z = wubu_kmath_tf_z(w1 + a * D, xp,
                                                 (double)b1[a], D);
                h[a] = (float)wubu_kmath_tf_act(z);
            }
        for (size_t tid = 0u; tid < 128u; tid++)
            for (size_t j = tid; j < D; j += 128u)
                yp[j] = (float)wubu_kmath_tf_y((double)xp[j], w2 + j * R, h,
                                               (double)b2[j], R, gain);
    }
}

static void tf_gpu_emulate_bwd(const float *x, float *dy, const float *raw,
                               float *grad_raw, size_t rows, size_t D,
                               size_t R, float gain, int identity)
{
    for (size_t r = 0u; r < rows; r++) {
        if (identity || gain == 0.0f || !raw || R == 0u) continue;
        float *dp = dy + r * D;
        const float *xp = x + r * D;
        const float *w1 = raw;
        const float *b1 = w1 + R * D;
        const float *w2 = b1 + R;
        float h[256], gz[256];
        for (size_t tid = 0u; tid < 128u; tid++)
            for (size_t a = tid; a < R; a += 128u) {
                const double z = wubu_kmath_tf_z(w1 + a * D, xp,
                                                 (double)b1[a], D);
                h[a] = (float)wubu_kmath_tf_act(z);
                const double dhd = wubu_kmath_tf_dhd(w2, R, a, dp, D);
                gz[a] = (float)wubu_kmath_tf_gz((double)gain,
                                                wubu_kmath_tf_act_grad(z), dhd);
            }
        if (grad_raw) {
            float *gw1 = grad_raw;
            float *gb1 = gw1 + R * D;
            float *gw2 = gb1 + R;
            float *gb2 = gw2 + D * R;
            for (size_t tid = 0u; tid < 128u; tid++)
                for (size_t j = tid; j < D; j += 128u) {
                    const double dyg = (double)gain * (double)dp[j];
                    gb2[j] += (float)dyg;
                    for (size_t a = 0u; a < R; a++)
                        gw2[j * R + a] += (float)(dyg * (double)h[a]);
                }
            for (size_t tid = 0u; tid < 128u; tid++)
                for (size_t a = tid; a < R; a += 128u) {
                    gb1[a] += gz[a];
                    float *gw = gw1 + a * D;
                    for (size_t k = 0u; k < D; k++)
                        gw[k] += gz[a] * xp[k];
                }
        }
        for (size_t tid = 0u; tid < 128u; tid++)
            for (size_t k = tid; k < D; k += 128u)
                dp[k] = (float)wubu_kmath_tf_dv((double)dp[k], w1, gz, R, D, k);
    }
}

static int test_kernel_math_parity(void)
{
    const size_t rows = 3u;
    const int dims[][2] = { {16, 4}, {8, 1}, {5, 9} };
    for (size_t c = 0u; c < sizeof(dims) / sizeof(dims[0]); c++) {
        const size_t D = (size_t)dims[c][0];
        size_t R = (size_t)dims[c][1];
        if (R > D) R = D;
        const size_t P = wubu_tangent_flow_param_count((int)D, (int)R);
        float *raw = (float *)calloc(P, sizeof(float));
        float *x = (float *)calloc(rows * D, sizeof(float));
        float *y_cpu = (float *)calloc(rows * D, sizeof(float));
        float *y_gpu = (float *)calloc(rows * D, sizeof(float));
        float *dy0 = (float *)calloc(rows * D, sizeof(float));
        float *dy_cpu = (float *)calloc(rows * D, sizeof(float));
        float *dy_gpu = (float *)calloc(rows * D, sizeof(float));
        float *g_cpu = (float *)calloc(P, sizeof(float));
        float *g_gpu = (float *)calloc(P, sizeof(float));
        if (!raw || !x || !y_cpu || !y_gpu || !dy0 || !dy_cpu || !dy_gpu ||
            !g_cpu || !g_gpu) { printf("FAIL kernel_math_parity alloc\n"); return 1; }
        wubu_tangent_flow_init((int)D, (int)R, raw);
        unsigned seed = 4242u + (unsigned)c * 17u;
        for (size_t i = 0u; i < P; i++) raw[i] += (float)(0.3 * frand(&seed));
        for (size_t i = 0u; i < rows * D; i++) {
            x[i] = (float)frand(&seed);
            dy0[i] = (float)frand(&seed);
        }
        for (int identity = 0; identity <= 1; identity++) {
            for (size_t i = 0u; i < rows; i++) {
                (void)wubu_tangent_flow_forward((int)D, (int)R, raw, x + i * D,
                                                y_cpu + i * D, 1.0f, identity);
            }
            tf_gpu_emulate_fwd(x, y_gpu, raw, rows, D, R, 1.0f, identity);
            double fmax = 0.0;
            for (size_t i = 0u; i < rows * D; i++) {
                const double d = fabs((double)y_cpu[i] - (double)y_gpu[i]);
                if (d > fmax) fmax = d;
            }
            if (!(fmax < 1e-5)) {
                printf("FAIL kernel_math_parity fwd D=%zu R=%zu id=%d err=%.3g\n",
                       D, R, identity, fmax);
                return 1;
            }
            memset(g_cpu, 0, P * sizeof(float));
            memset(g_gpu, 0, P * sizeof(float));
            memcpy(dy_cpu, dy0, rows * D * sizeof(float));
            memcpy(dy_gpu, dy0, rows * D * sizeof(float));
            for (size_t i = 0u; i < rows; i++) {
                (void)wubu_tangent_flow_backward((int)D, (int)R, raw, x + i * D,
                                                 dy_cpu + i * D, dy_cpu + i * D,
                                                 g_cpu, 1.0f, identity);
            }
            tf_gpu_emulate_bwd(x, dy_gpu, raw, g_gpu, rows, D, R, 1.0f,
                               identity);
            double bmax = 0.0, gmax = 0.0;
            for (size_t i = 0u; i < rows * D; i++) {
                const double d = fabs((double)dy_cpu[i] - (double)dy_gpu[i]);
                if (d > bmax) bmax = d;
            }
            for (size_t i = 0u; i < P; i++) {
                const double d = fabs((double)g_cpu[i] - (double)g_gpu[i]);
                if (d > gmax) gmax = d;
            }
            if (!(bmax < 1e-4) || !(gmax < 1e-4)) {
                printf("FAIL kernel_math_parity bwd D=%zu R=%zu id=%d dv=%.3g "
                       "grad=%.3g\n", D, R, identity, bmax, gmax);
                return 1;
            }
        }
        free(raw); free(x); free(y_cpu); free(y_gpu); free(dy0);
        free(dy_cpu); free(dy_gpu); free(g_cpu); free(g_gpu);
    }
    printf("PASS cuda_kernel_math_parity\n");
    return 0;
}

int main(void)
{
    int rc = 0;
    rc |= check_dims(6, 3);
    rc |= check_dims(8, 1);
    rc |= check_dims(16, 4);
    rc |= check_dims(5, 9);   /* rank clamps to d */
    rc |= test_model_wiring();
    rc |= test_kernel_math_parity();
    return rc;
}

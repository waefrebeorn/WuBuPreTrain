/* Standalone finite-difference test for the level descriptor / spread module. */
#include "wubu_nest_desc.h"
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double frand(unsigned *s)
{
    *s = (*s) * 1664525u + 1013904223u;
    return ((double)(*s & 0xFFFFFFu) / (double)0x1000000u) * 2.0 - 1.0;
}

static int check_dims(int d)
{
    const size_t P = wubu_nest_desc_param_count(d);
    float *raw = (float *)calloc(P, sizeof(float));
    float *ld_rot = (float *)calloc((size_t)d, sizeof(float));
    float *ld_in = (float *)calloc((size_t)d, sizeof(float));
    float *ctx = (float *)calloc((size_t)d, sizeof(float));
    float *dctx = (float *)calloc((size_t)d, sizeof(float));
    float *dldr = (float *)calloc((size_t)d, sizeof(float));
    float *g = (float *)calloc(P, sizeof(float));
    float *g2 = (float *)calloc(P, sizeof(float));
    if (!raw || !ld_rot || !ld_in || !ctx || !dctx || !dldr || !g || !g2) {
        free(raw); free(ld_rot); free(ld_in); free(ctx); free(dctx);
        free(dldr); free(g); free(g2);
        return 1;
    }
    wubu_nest_desc_init(d, raw);
    unsigned seed = 9001u + (unsigned)d;
    for (int i = 0; i < d; i++) ld_rot[i] = (float)frand(&seed);
    float sigma = 0.0f;
    wubu_nest_desc_forward(d, raw, ld_rot, ld_in, ctx, &sigma);
    if (fabs((double)sigma - 1.0) > 1e-5) {
        printf("FAIL init sigma d=%d (%.6f)\n", d, sigma);
        return 1;
    }
    for (int i = 0; i < d; i++) {
        if (fabs((double)ctx[i]) > 1e-6 || fabs((double)ld_in[i]) > 1e-6) {
            printf("FAIL init identity d=%d i=%d\n", d, i);
            return 1;
        }
    }
    /* sigma stays strictly positive across the raw range */
    for (int i = 0; i < 12; i++) {
        float probe[64];
        memset(probe, 0, sizeof(probe));
        probe[d] = (float)((i - 6) * 3.0);
        float sv = wubu_nest_desc_sigma(probe, d);
        if (!(sv > 0.0f) || !isfinite(sv)) {
            printf("FAIL sigma positivity %g -> %g\n", probe[d], sv);
            return 1;
        }
    }
    /* perturb away from the identity init */
    for (size_t i = 0; i < P; i++) raw[i] += (float)(0.2 * frand(&seed));
    for (int i = 0; i < d; i++) dctx[i] = (float)frand(&seed);
    const float dsig = (float)(0.3 * frand(&seed));
    wubu_nest_desc_forward(d, raw, ld_rot, ld_in, ctx, &sigma);
    memset(dldr, 0, (size_t)d * sizeof(float));
    wubu_nest_desc_backward(d, raw, ld_in, ld_rot, sigma, dctx, &dsig, dldr, g);

    /* finite differences over all params and over ld_rot */
    const double eps = 1e-3;
    for (size_t i = 0; i < P; i++) {
        double orig = (double)raw[i];
        float li1[64], c1[64], li2[64], c2[64], s1, s2;
        raw[i] = (float)(orig + eps);
        wubu_nest_desc_forward(d, raw, ld_rot, li1, c1, &s1);
        double v1 = 0.0;
        for (int j = 0; j < d; j++) v1 += (double)dctx[j] * (double)c1[j];
        v1 += (double)dsig * (double)s1;
        raw[i] = (float)(orig - eps);
        wubu_nest_desc_forward(d, raw, ld_rot, li2, c2, &s2);
        double v2 = 0.0;
        for (int j = 0; j < d; j++) v2 += (double)dctx[j] * (double)c2[j];
        v2 += (double)dsig * (double)s2;
        raw[i] = (float)orig;
        double fd = (v1 - v2) / (2.0 * eps);
        if (fabs(fd - (double)g[i]) > 2e-2 * (1.0 + fabs(fd))) {
            printf("FAIL grad d=%d param=%zu analytic=%.6f fd=%.6f\n",
                   d, i, (double)g[i], fd);
            return 1;
        }
    }
    for (int i = 0; i < d; i++) {
        double orig = (double)ld_rot[i];
        float li1[64], c1[64], li2[64], c2[64], s1, s2;
        ld_rot[i] = (float)(orig + eps);
        wubu_nest_desc_forward(d, raw, ld_rot, li1, c1, &s1);
        double v1 = 0.0;
        for (int j = 0; j < d; j++) v1 += (double)dctx[j] * (double)c1[j];
        ld_rot[i] = (float)(orig - eps);
        wubu_nest_desc_forward(d, raw, ld_rot, li2, c2, &s2);
        double v2 = 0.0;
        for (int j = 0; j < d; j++) v2 += (double)dctx[j] * (double)c2[j];
        ld_rot[i] = (float)orig;
        double fd = (v1 - v2) / (2.0 * eps);
        if (fabs(fd - (double)dldr[i]) > 2e-2 * (1.0 + fabs(fd))) {
            printf("FAIL grad d=%d ld_rot[%d] analytic=%.6f fd=%.6f\n",
                   d, i, (double)dldr[i], fd);
            return 1;
        }
    }
    free(raw); free(ld_rot); free(ld_in); free(ctx); free(dctx);
    free(dldr); free(g); free(g2);
    return 0;
}

/* ---- Wired-path checks (CPU trainer, control branch, checkpoint KV) ---- */
static WuBuConfig desc_cfg(uint32_t mode)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.vocab_size = WUBU_MODEL_VOCAB;
    cfg.n_layers = 2u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 8u;
    cfg.nest_descriptor = mode;
    /* Exercise the plain ball recurrence (tangent lift) instead of the SSM
     * override and give it a curvature where sigma moves the loss above
     * float rounding. */
    cfg.ssm_mask = 0u;
    cfg.curv_init_frac = 1.0f;
    return cfg;
}

/* sigma_raw gradient accumulated per layer by a single backward pass. */
static int desc_sigma_grads(const WuBuModel *m, double *grad, double *out, uint32_t n)
{
    const size_t D = (size_t)m->cfg.d_model;
    for (uint32_t l = 0u; l < n; l++) {
        const size_t base = m->off_layers + (size_t)l * m->layer_stride;
        out[l] = grad[base + m->lo_nest_desc + D];
    }
    return 0;
}

/* A parametrised step perturbs every descriptor/spread parameter so the
 * gradient is not stuck at the exact-identity init. */
static void desc_perturb(WuBuModel *m, double scale)
{
    const size_t D = (size_t)m->cfg.d_model;
    const size_t npd = wubu_nest_desc_param_count((int)D);
    for (uint32_t l = 0u; l < m->cfg.n_layers; l++) {
        const size_t base = m->off_layers + (size_t)l * m->layer_stride
                          + m->lo_nest_desc;
        for (size_t i = 0u; i < npd; i++) {
            const double h = sin((double)(l * 131u + i) * 0.7);
            m->params[base + i] = (float)((double)m->params[base + i] + scale * h);
        }
    }
}

static int check_wired_control_sigma_grad(void)
{
    WuBuConfig cfg = desc_cfg(2u);            /* matched-parameter control */
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 0xC0FFEEULL) != 0) {
        printf("FAIL wired control: init\n");
        return 1;
    }
    desc_perturb(&m, 0.15);
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    if (!grad) { wubu_free(&m); return 1; }
    uint8_t toks[8];
    for (size_t i = 0u; i < 8u; i++) toks[i] = (uint8_t)(3u + i * 17u);
    const double loss = wubu_seq_forward_backward(&m, toks, 8u, grad, NULL);
    if (!isfinite(loss)) {
        printf("FAIL wired control: non-finite loss (%.6f)\n", loss);
        free(grad); wubu_free(&m);
        return 1;
    }
    double sg[8];
    desc_sigma_grads(&m, grad, sg, cfg.n_layers);
    int rc = 0;
    for (uint32_t l = 0u; l < cfg.n_layers; l++) {
        if (sg[l] != 0.0) {
            printf("FAIL wired control: layer %u sigma_raw grad %.6e must be 0 "
                   "(control hard-pins sigma=1)\n", l, sg[l]);
            rc = 1;
        }
    }
    free(grad);
    wubu_free(&m);
    return rc;
}

static int check_wired_on_sigma_grad(void)
{
    WuBuConfig cfg = desc_cfg(1u);            /* design on */
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 0xC0FFEEULL) != 0) {
        printf("FAIL wired on: init\n");
        return 1;
    }
    desc_perturb(&m, 0.15);
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    if (!grad) { wubu_free(&m); return 1; }
    uint8_t toks[8];
    for (size_t i = 0u; i < 8u; i++) toks[i] = (uint8_t)(3u + i * 17u);
    const double loss = wubu_seq_forward_backward(&m, toks, 8u, grad, NULL);
    double sg[8];
    desc_sigma_grads(&m, grad, sg, cfg.n_layers);
    double tot = 0.0;
    for (uint32_t l = 0u; l < cfg.n_layers; l++) tot += fabs(sg[l]);
    int rc = 0;
    if (!isfinite(loss) || !(tot > 0.0)) {
        printf("FAIL wired on: sigma_raw receives no gradient (%.6e)\n", tot);
        rc = 1;
    }
    free(grad);
    wubu_free(&m);
    return rc;
}

/* The spread must actually enter the live tangent lift: perturbing sigma_raw
 * has to move the training loss. */
static int check_wired_sigma_affects_loss(void)
{
    WuBuConfig cfg = desc_cfg(1u);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 0xC0FFEEULL) != 0) {
        printf("FAIL wired sigma: init\n");
        return 1;
    }
    uint8_t toks[8];
    for (size_t i = 0u; i < 8u; i++) toks[i] = (uint8_t)(3u + i * 17u);
    const double l0 = wubu_seq_forward_backward(&m, toks, 8u, NULL, NULL);
    const size_t D = (size_t)cfg.d_model;
    for (uint32_t l = 0u; l < cfg.n_layers; l++) {
        const size_t base = m.off_layers + (size_t)l * m.layer_stride
                          + m.lo_nest_desc;
        m.params[base + D] = (float)((double)m.params[base + D] + 0.6);
    }
    const double l1 = wubu_seq_forward_backward(&m, toks, 8u, NULL, NULL);
    int rc = 0;
    if (!isfinite(l0) || !isfinite(l1) || fabs(l1 - l0) < 1e-9) {
        printf("FAIL wired sigma: sigma_raw does not move the loss (%.9f vs %.9f)\n",
               l0, l1);
        rc = 1;
    }
    wubu_free(&m);
    return rc;
}

static int check_ckpt_kv_roundtrip(void)
{
    WuBuConfig cfg = desc_cfg(1u);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 0xC0FFEEULL) != 0) {
        printf("FAIL ckpt: init\n");
        return 1;
    }
    desc_perturb(&m, 0.15);
    const size_t D = (size_t)cfg.d_model;
    const size_t npd = wubu_nest_desc_param_count((int)D);
    const char *path = "/tmp/wubu_nest_desc_rt.wubu";
    if (wubu_save(&m, path, false) != 0) {
        printf("FAIL ckpt: save\n");
        wubu_free(&m);
        return 1;
    }
    WuBuModel r;
    memset(&r, 0, sizeof(r));
    if (wubu_load(&r, path) != 0) {
        printf("FAIL ckpt: load\n");
        wubu_free(&m);
        return 1;
    }
    int rc = 0;
    if (r.cfg.nest_descriptor != 1u) {
        printf("FAIL ckpt: nest_descriptor KV %u != 1\n", r.cfg.nest_descriptor);
        rc = 1;
    }
    if (r.lo_nest_desc == SIZE_MAX) {
        printf("FAIL ckpt: descriptor slice missing after load\n");
        rc = 1;
    } else {
        for (uint32_t l = 0u; l < cfg.n_layers; l++) {
            const size_t base = m.off_layers + (size_t)l * m.layer_stride
                              + m.lo_nest_desc;
            const size_t rbase = r.off_layers + (size_t)l * r.layer_stride
                               + r.lo_nest_desc;
            if (memcmp(m.params + base, r.params + rbase,
                       npd * sizeof(float)) != 0) {
                printf("FAIL ckpt: layer %u descriptor params differ after reload\n", l);
                rc = 1;
            }
        }
    }
    remove(path);
    wubu_free(&r);
    wubu_free(&m);
    return rc;
}

/* Defect guard for the CUDA mirror: wubu_t_nest_desc_bwd_kernel accumulates
 * d_sigma per thread over its strided jj slice, so the write to g_sig must be
 * fed by a block-wide reduction (a bare `threadIdx.x == 0` write drops the
 * sigma gradient of every j handled by the other threads). */
static int check_cuda_sigma_block_reduction(void)
{
    FILE *f = fopen("src/wubu_gpu_kernels.cu", "rb");
    if (!f) {
        printf("FAIL cuda: cannot open src/wubu_gpu_kernels.cu\n");
        return 1;
    }
    static char buf[1 << 22];
    const size_t n = fread(buf, 1u, sizeof(buf) - 1u, f);
    fclose(f);
    if (n == 0u || n >= sizeof(buf) - 1u) {
        printf("FAIL cuda: unreadable gpu kernel source (%zu bytes)\n", n);
        return 1;
    }
    buf[n] = '\0';
    const char *start = strstr(buf, "wubu_t_nest_desc_bwd_kernel");
    if (!start) {
        printf("FAIL cuda: nest_desc bwd kernel not found\n");
        return 1;
    }
    const char *end = strstr(start + 1, "__global__");
    const size_t len = end ? (size_t)(end - start) : strlen(start);
    /* The kernel's d_sigma local must be reduced across the block before the
     * g_sig write, exactly like the CPU double accumulator. */
    const char *write = strstr(start, "g_sig[0] +=");
    const char *red = strstr(start, "wubu_t_block_sum(d_sigma");
    if (!write || (size_t)(write - start) > len) {
        printf("FAIL cuda: g_sig write missing in nest_desc bwd kernel\n");
        return 1;
    }
    if (!red || (size_t)(red - start) > len) {
        printf("FAIL cuda: nest_desc bwd kernel writes g_sig without a block "
               "reduction of d_sigma (sigma gradient lost for non-zero threads)\n");
        return 1;
    }
    return 0;
}

int main(void)
{
    int fails = 0;
    int dims[] = {4, 8, 16, 32, 64};
    for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); i++)
        fails += check_dims(dims[i]);
    fails += check_wired_control_sigma_grad();
    fails += check_wired_on_sigma_grad();
    fails += check_wired_sigma_affects_loss();
    fails += check_ckpt_kv_roundtrip();
    fails += check_cuda_sigma_block_reduction();
    if (fails) { printf("FAILED %d\n", fails); return 1; }
    printf("OK nest_desc\n");
    return 0;
}

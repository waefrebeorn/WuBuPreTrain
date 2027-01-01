/*
 * wubu_block_probe.c -- Live WuBu transformer-block invariant probe (G5).
 *
 * Exercises the real WuBuPreTrain block forward (src/wubu_model.c,
 * seq_forward_backward_impl through wubu_model_block_probe_forward) on a
 * deterministic seeded tensor and asserts the WuBuMath hblock / hstack /
 * hdropout properties against the live model.  Read-only; fails closed.
 */
#include "wubu_block_probe.h"
#include "wubu_model.h"
#include "../src/wubu_gpu_backend.h"
#include "../src/wubu_gpu_kernel_math.h"
#include "wubu_space.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t bp_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static void bp_observe(WuBuBlockProbeReport *res, int ok)
{
    res->checks++;
    if (!ok) res->failures++;
}

static int bp_run_capture(const WuBuModel *m, const uint8_t *tokens, size_t T,
                          uint32_t L, float *in, float *attn,
                          float *ffn, float *out, uint32_t *captured)
{
    wubu_block_probe_begin_capture(in, attn, ffn, out, T, (size_t)m->cfg.d_model, L);
    double loss = wubu_model_block_probe_forward(m, tokens, T);
    *captured = wubu_block_probe_captured_layers();
    wubu_block_probe_end_capture();
    return isfinite(loss) ? 0 : -1;
}

void wubu_block_probe_cfg_default(WuBuBlockProbeCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled = 0;
    cfg->every_steps = 1000u;
    cfg->seq_len = 8u;
    cfg->seed = 0x9E3779B97F4A7C15ULL;
    cfg->dist_ratio_min = 0.10;
    cfg->cpu_gpu_tol = 1e-5;
}

double wubu_block_probe_ball_max(const float *x, size_t rows, size_t dim,
                                 double c, int *all_inside)
{
    double max_bn2 = 0.0;
    int ok = (x != NULL && dim > 0u && c > 0.0 && isfinite(c)) ? 1 : 0;
    if (ok) {
        for (size_t r = 0; r < rows; r++) {
            double n2 = 0.0;
            for (size_t j = 0; j < dim; j++) {
                double v = (double)x[r * dim + j];
                n2 += v * v;
            }
            double bn2 = c * n2;
            if (!isfinite(bn2)) { max_bn2 = INFINITY; ok = 0; continue; }
            if (bn2 > max_bn2) max_bn2 = bn2;
            if (!(bn2 < 1.0)) ok = 0;
        }
    }
    if (all_inside) *all_inside = ok;
    return max_bn2;
}

/* Mean pairwise Poincare distance over T rows of a [T x D] float buffer. */
static double bp_mean_pairwise_dist(const float *x, size_t T, size_t D, double c)
{
    if (!x || T < 2u || D == 0u) return 0.0;
    double *a = (double *)malloc(D * sizeof(double));
    double *b = (double *)malloc(D * sizeof(double));
    if (!a || !b) { free(a); free(b); return 0.0; }
    double sum = 0.0;
    size_t pairs = 0u;
    for (size_t i = 0; i < T; i++) {
        for (size_t j = i + 1u; j < T; j++) {
            for (size_t k = 0; k < D; k++) {
                a[k] = (double)x[i * D + k];
                b[k] = (double)x[j * D + k];
            }
            double d = wubu_poincare_dist(c, a, b, D);
            if (isfinite(d)) sum += d;
            pairs++;
        }
    }
    free(a); free(b);
    return (pairs > 0u) ? (sum / (double)pairs) : 0.0;
}

/* Small CPU/GPU kernel parity probe: the same RMSNorm -> GEMM -> Mobius-add
 * tiny block executed through the active dispatch backend and the shared
 * host kernel math.  Uses layer-0 weights from the live model. */
static double bp_gpu_parity_probe(const WuBuModel *m,
                                  const WuBuBlockProbeCfg *cfg,
                                  int *gpu_ran, int *ok)
{
    *gpu_ran = 0;
    *ok = 0;
    if (!m || !m->params || m->cfg.d_model < 2u || m->cfg.d_model > 1024u ||
        m->off_layers == SIZE_MAX)
        return INFINITY;
    const size_t D = (size_t)m->cfg.d_model;
    const size_t T = 4u;
    double c = wubu_layer_curvature(m, 0u);
    if (!(c > 0.0) || !isfinite(c)) c = 1.0;
    const double radius = 1.0 / sqrt(c);

    float *x = (float *)calloc(T * D, sizeof(float));
    float *w = (float *)calloc(D, sizeof(float));
    float *A = (float *)calloc(D * D, sizeof(float));
    float *xn_c = (float *)calloc(T * D, sizeof(float));
    float *xn_g = (float *)calloc(T * D, sizeof(float));
    float *lin_c = (float *)calloc(T * D, sizeof(float));
    float *lin_g = (float *)calloc(T * D, sizeof(float));
    float *out_c = (float *)calloc(T * D, sizeof(float));
    float *out_g = (float *)calloc(T * D, sizeof(float));
    float *out_g2 = (float *)calloc(T * D, sizeof(float));
    float *rrms = (float *)calloc(T, sizeof(float));
    if (!x || !w || !A || !xn_c || !xn_g || !lin_c || !lin_g ||
        !out_c || !out_g || !out_g2 || !rrms) {
        free(x); free(w); free(A); free(xn_c); free(xn_g); free(lin_c);
        free(lin_g); free(out_c); free(out_g); free(out_g2); free(rrms);
        return INFINITY;
    }

    const float *lp = m->params + m->off_layers;
    const float *ln1 = (m->lo_ln1 != SIZE_MAX) ? (lp + m->lo_ln1) : NULL;
    const float *win = (m->lo_w_in != SIZE_MAX) ? (lp + m->lo_w_in) : NULL;
    for (size_t j = 0; j < D; j++) w[j] = ln1 ? ln1[j] : 1.0f;
    for (size_t i = 0; i < D * D; i++) {
        uint64_t st = cfg->seed ^ (UINT64_C(0xA5A5) + (uint64_t)i);
        float v = (float)((double)(bp_splitmix64(&st) >> 40) / 16777216.0 - 0.5) * 0.05f;
        A[i] = win ? win[i] : v;
    }
    uint64_t st = cfg->seed ^ UINT64_C(0x5EED5EED);
    for (size_t t = 0; t < T; t++) {
        double n2 = 0.0;
        for (size_t j = 0; j < D; j++) {
            float v = (float)((double)(bp_splitmix64(&st) >> 40) / 16777216.0 - 0.5) * 0.10f;
            x[t * D + j] = v;
            n2 += (double)v * (double)v;
        }
        if (n2 > 0.0) {
            double s = (0.5 * radius) / sqrt(n2);
            for (size_t j = 0; j < D; j++) x[t * D + j] = (float)((double)x[t * D + j] * s);
        }
    }

    const float max_norm = (float)(0.9 * radius);
    /* Host reference through the shared kernel math (exact same formulas). */
    wubu_kmath_host_rmsnorm(1e-5f, x, w, xn_c, rrms, T, D);
    wubu_kmath_host_gemm(1.0f, 0.0f, 0, 1, xn_c, A, lin_c, T, D, D, D, D, D);
    wubu_kmath_host_mobius_add((float)c, max_norm, x, lin_c, out_c, T, D);

    /* Active dispatch backend (CUDA/HIP when selected; CPU otherwise). */
    WuBuGpuRmsNormConfig rcfg = { 1e-5f, 32u };
    WuBuGpuGemmConfig gcfg = { 2u, 3u, 2u };
    WuBuGpuBallConfig bcfg;
    bcfg.curvature = (float)c;
    bcfg.max_norm = max_norm;
    bcfg.domain_eps = 1e-6f;
    bcfg.block_size = 32u;
    int rc = wubu_gpu_rmsnorm_f32(&rcfg, x, w, xn_g, rrms, T, D);
    if (rc == 0)
        rc = wubu_gpu_gemm_f32(&gcfg, 1.0f, 0.0f, false, true,
                               xn_g, A, lin_g, T, D, D, D, D, D);
    if (rc == 0)
        rc = wubu_gpu_mobius_add_f32(&bcfg, x, lin_g, out_g, T, D);
    if (rc == 0)
        rc = wubu_gpu_rmsnorm_f32(&rcfg, x, w, xn_g, rrms, T, D);
    if (rc == 0)
        rc = wubu_gpu_gemm_f32(&gcfg, 1.0f, 0.0f, false, true,
                               xn_g, A, lin_g, T, D, D, D, D, D);
    if (rc == 0)
        rc = wubu_gpu_mobius_add_f32(&bcfg, x, lin_g, out_g2, T, D);
    if (rc != 0) {
        free(x); free(w); free(A); free(xn_c); free(xn_g); free(lin_c);
        free(lin_g); free(out_c); free(out_g); free(out_g2); free(rrms);
        return INFINITY;
    }

    double max_diff = 0.0;
    double max_n2 = 0.0;
    for (size_t i = 0; i < T * D; i++) {
        double d = fabs((double)out_g[i] - (double)out_c[i]);
        if (!isfinite(d)) d = INFINITY;
        if (d > max_diff) max_diff = d;
    }
    for (size_t t = 0; t < T; t++) {
        double n2 = 0.0;
        for (size_t j = 0; j < D; j++) n2 += (double)out_g[t * D + j] * (double)out_g[t * D + j];
        if (c * n2 > max_n2) max_n2 = c * n2;
    }
    int determin = (memcmp(out_g, out_g2, T * D * sizeof(float)) == 0);
    *gpu_ran = (wubu_gpu_active_kind() != WUBU_GPU_NONE_CPU) ? 1 : 0;
    /* Fail closed: CPU-only dispatch must never claim device parity. */
    *ok = (*gpu_ran) && (max_diff <= cfg->cpu_gpu_tol) && determin &&
          (max_n2 < 1.0);

    free(x); free(w); free(A); free(xn_c); free(xn_g); free(lin_c);
    free(lin_g); free(out_c); free(out_g); free(out_g2); free(rrms);
    return max_diff;
}

int wubu_block_probe_run(const WuBuModel *m,
                         const WuBuBlockProbeCfg *cfg,
                         WuBuBlockProbeReport *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->gpu_ran = 0;
    if (!cfg) return -1;
    if (!m) return -1;
    if (!cfg->enabled) return 0;
    if (!(cfg->dist_ratio_min > 0.0) || !isfinite(cfg->dist_ratio_min)) return -1;
    if (!(cfg->cpu_gpu_tol > 0.0) || !isfinite(cfg->cpu_gpu_tol)) return -1;
    if (cfg->cpu_gpu_tol > 1e-5) return -1;
    if (!m->params || m->cfg.d_model == 0u || m->cfg.n_layers == 0u) return -1;

    size_t T = (cfg->seq_len > 0u) ? (size_t)cfg->seq_len : 8u;
    if (T > (size_t)m->cfg.ctx_len) T = (size_t)m->cfg.ctx_len;
    if (T > 64u) T = 64u;
    if (T < 2u) return -1;
    uint32_t L = m->cfg.n_layers;
    if (L > WUBU_MODEL_MAX_LAYERS) L = WUBU_MODEL_MAX_LAYERS;
    const size_t D = (size_t)m->cfg.d_model;
    const size_t n = (size_t)L * T * D;

    uint8_t *tokens = (uint8_t *)calloc(T, 1u);
    float *in1 = (float *)calloc(n, sizeof(float));
    float *at1 = (float *)calloc(n, sizeof(float));
    float *ff1 = (float *)calloc(n, sizeof(float));
    float *ou1 = (float *)calloc(n, sizeof(float));
    float *in2 = (float *)calloc(n, sizeof(float));
    float *at2 = (float *)calloc(n, sizeof(float));
    float *ff2 = (float *)calloc(n, sizeof(float));
    float *ou2 = (float *)calloc(n, sizeof(float));
    if (!tokens || !in1 || !at1 || !ff1 || !ou1 || !in2 || !at2 || !ff2 || !ou2) {
        free(tokens); free(in1); free(at1); free(ff1); free(ou1);
        free(in2); free(at2); free(ff2); free(ou2);
        return -1;
    }
    uint64_t st = cfg->seed;
    uint32_t V = m->cfg.vocab_size ? m->cfg.vocab_size : 256u;
    for (size_t t = 0; t < T; t++) tokens[t] = (uint8_t)(bp_splitmix64(&st) % V);

    uint32_t cap1 = 0u, cap2 = 0u;
    int rc1 = bp_run_capture(m, tokens, T, L, in1, at1, ff1, ou1, &cap1);
    int rc2 = bp_run_capture(m, tokens, T, L, in2, at2, ff2, ou2, &cap2);
    if (rc1 != 0 || rc2 != 0 || cap1 == 0u || cap1 != cap2) {
        bp_observe(out, 0);
        out->finite_ok = 0;
        free(tokens); free(in1); free(at1); free(ff1); free(ou1);
        free(in2); free(at2); free(ff2); free(ou2);
        return 1;
    }
    out->layers = cap1;

    /* 1. finiteness of every captured state. */
    int finite_ok = 1;
    const size_t cn = (size_t)cap1 * T * D;
    for (size_t i = 0; i < cn; i++) {
        if (!isfinite(in1[i]) || !isfinite(at1[i]) ||
            !isfinite(ff1[i]) || !isfinite(ou1[i])) {
            finite_ok = 0;
            break;
        }
    }
    out->finite_ok = finite_ok;
    bp_observe(out, finite_ok);

    /* 2. two identical calls must be bitwise identical. */
    int det_ok = (memcmp(in1, in2, cn * sizeof(float)) == 0) &&
                 (memcmp(at1, at2, cn * sizeof(float)) == 0) &&
                 (memcmp(ff1, ff2, cn * sizeof(float)) == 0) &&
                 (memcmp(ou1, ou2, cn * sizeof(float)) == 0);
    out->deterministic_ok = det_ok;
    bp_observe(out, det_ok);

    /* 3. every sublayer output stays inside the active Poincare ball.
     *    Scan every captured row (no early exit) so the reported maxima are
     *    the true maxima across all captured sublayers. */
    int ball_ok = finite_ok;
    double max_bn2 = 0.0, max_rad = 0.0;
    for (uint32_t l = 0; l < cap1; l++) {
        double c = wubu_layer_curvature(m, l);
        if (!(c > 0.0) || !isfinite(c)) { ball_ok = 0; continue; }
        const float *bufs[3] = {
            at1 + (size_t)l * T * D,
            ff1 + (size_t)l * T * D,
            ou1 + (size_t)l * T * D
        };
        for (int which = 0; which < 3; which++) {
            int inside = 0;
            double bn2 = wubu_block_probe_ball_max(bufs[which], T, D, c, &inside);
            if (bn2 > max_bn2) max_bn2 = bn2;
            double rad = isfinite(bn2) ? sqrt(bn2 / c) : INFINITY;
            if (rad > max_rad) max_rad = rad;
            if (!inside) ball_ok = 0;
        }
    }
    out->max_ball_norm2 = max_bn2;
    out->max_ball_radius = max_rad;
    out->ball_ok = ball_ok;
    bp_observe(out, ball_ok);

    /* 4. residual alpha = 0 reproduces the block input (live residual path). */
    wubu_block_probe_set_res_alpha(0.0f);
    uint32_t cap3 = 0u;
    int rc3 = bp_run_capture(m, tokens, T, L, in2, NULL, ff2, NULL, &cap3);
    wubu_block_probe_set_res_alpha(1.0f);
    double alpha_diff = INFINITY;
    if (rc3 == 0 && cap3 == cap1) {
        alpha_diff = 0.0;
        for (size_t i = 0; i < cn; i++) {
            double d = fabs((double)ff2[i] - (double)in2[i]);
            if (!isfinite(d)) { alpha_diff = INFINITY; break; }
            if (d > alpha_diff) alpha_diff = d;
        }
    }
    out->alpha0_max_diff = alpha_diff;
    int alpha_ok = (alpha_diff <= 1e-7);
    out->alpha0_ok = alpha_ok;
    bp_observe(out, alpha_ok);

    /* 5. live dropout rate = 0 is an identity.  Exercise the same scale
     *    function the training embedding path uses, on the live block inputs;
     *    a positive control at rate > 0 proves the dropout path is wired. */
    double drop_diff = 0.0;
    int drop_ok = 1;
    int live_drop_seen = 0;
    for (uint32_t l = 0; l < cap1 && drop_ok; l++) {
        for (size_t t = 0; t < T && drop_ok; t++) {
            const float *row = in1 + ((size_t)l * T + t) * D;
            float s0 = wubu_emb_dropout_scale(0.0f, (uint64_t)m->step, t, tokens[t]);
            float sp = wubu_emb_dropout_scale(0.5f, (uint64_t)m->step, t, tokens[t]);
            if (sp == 0.0f) live_drop_seen = 1;
            for (size_t j = 0; j < D; j++) {
                double d = fabs((double)(row[j] * s0) - (double)row[j]);
                if (!isfinite(d)) { drop_ok = 0; break; }
                if (d > drop_diff) drop_diff = d;
            }
        }
    }
    if (!live_drop_seen) drop_ok = 0;
    out->dropout0_max_diff = drop_diff;
    int dropout_ok = drop_ok && (drop_diff <= cfg->cpu_gpu_tol);
    out->dropout0_ok = dropout_ok;
    bp_observe(out, dropout_ok);

    /* 6. anti-oversmoothing: mean pairwise distance ratio across the stack. */
    {
        double c0 = wubu_layer_curvature(m, 0u);
        double d_in = bp_mean_pairwise_dist(in1, T, D, c0);
        double sum_out = 0.0;
        uint32_t layers_eval = cap1 < 4u ? cap1 : 4u;
        for (uint32_t l = 0; l < layers_eval; l++) {
            double cl = wubu_layer_curvature(m, l);
            sum_out += bp_mean_pairwise_dist(ou1 + (size_t)l * T * D, T, D, cl);
        }
        double d_out = (layers_eval > 0u) ? (sum_out / (double)layers_eval) : 0.0;
        double ratio = (d_in > 0.0) ? (d_out / d_in) : 0.0;
        out->dist_in = d_in;
        out->dist_out = d_out;
        out->dist_ratio = ratio;
        int over_ok = (d_in > 0.0) && isfinite(ratio) &&
                      (ratio >= cfg->dist_ratio_min);
        out->oversmooth_ok = over_ok;
        bp_observe(out, over_ok);
    }

    /* 7. CPU/GPU forward parity on a small live-weight block. */
    {
        int gpu_ran = 0, gpu_ok = 0;
        double diff = bp_gpu_parity_probe(m, cfg, &gpu_ran, &gpu_ok);
        out->gpu_ran = gpu_ran;
        out->cpu_gpu_max_diff = diff;
        out->cpu_gpu_ok = gpu_ok;
        bp_observe(out, gpu_ok);
    }

    int pass = (out->failures == 0u);
    if (out->failures > 0u)
        fprintf(stderr,
                "[block-probe] FAIL checks=%u failures=%u finite=%d ball=%d det=%d "
                "alpha0=%d dropout0=%d oversmooth=%d gpu=%d\n",
                out->checks, out->failures, out->finite_ok, out->ball_ok,
                out->deterministic_ok, out->alpha0_ok, out->dropout0_ok,
                out->oversmooth_ok, out->cpu_gpu_ok);

    free(tokens); free(in1); free(at1); free(ff1); free(ou1);
    free(in2); free(at2); free(ff2); free(ou2);
    return pass ? 0 : 1;
}

int wubu_block_probe_write_json(FILE *fp, uint64_t step,
                                const WuBuBlockProbeCfg *cfg,
                                const WuBuBlockProbeReport *res)
{
    if (!fp || !cfg || !res) return -1;
    fprintf(fp,
            "{\"event\":\"block_probe\",\"step\":%llu,\"layers\":%u,"
            "\"checks\":%u,\"failures\":%u,\"finite\":%d,\"ball\":%d,"
            "\"deterministic\":%d,\"alpha0\":%d,\"dropout0\":%d,"
            "\"oversmooth\":%d,\"cpu_gpu\":%d,\"gpu_ran\":%d,"
            "\"max_ball_norm2\":%.9g,\"max_ball_radius\":%.9g,"
            "\"dist_ratio\":%.9g,\"alpha0_max_diff\":%.9g,"
            "\"dropout0_max_diff\":%.9g,\"cpu_gpu_max_diff\":%.9g,"
            "\"dist_min\":%.9g,\"tol\":%.9g}\n",
            (unsigned long long)step, res->layers, res->checks, res->failures,
            res->finite_ok, res->ball_ok, res->deterministic_ok,
            res->alpha0_ok, res->dropout0_ok, res->oversmooth_ok,
            res->cpu_gpu_ok, res->gpu_ran, res->max_ball_norm2,
            res->max_ball_radius, res->dist_ratio, res->alpha0_max_diff,
            res->dropout0_max_diff, res->cpu_gpu_max_diff,
            cfg->dist_ratio_min, cfg->cpu_gpu_tol);
    return fflush(fp) == 0 ? 0 : -1;
}
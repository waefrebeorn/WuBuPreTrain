/* Finite-difference check for the readout chain: ln_f -> ball VAE ->
 * Mobius translation -> readout. No optimizer step is taken. */
#include "wubu_model.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double loss_and_grad(WuBuModel *m, const uint8_t *tok, size_t n, double *g)
{
    memset(g, 0, m->n_params * sizeof(double));
    double mb = 0.0;
    return wubu_seq_forward_backward(m, tok, n, g, &mb);
}

int main(void)
{
    WuBuConfig c = wubu_preset(WUBU_SCALE_TINY);
    c.ctx_len = 16u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &c, 42u) != 0) return 1;
    if (m.off_mobius_proj == SIZE_MAX || m.cfg.ball_vae_weight <= 0.0f) {
        fprintf(stderr, "FAIL: Mobius readout or ball VAE is not on\n");
        wubu_free(&m);
        return 1;
    }
    const size_t D = m.cfg.d_model;
    for (size_t j = 0; j < D; j++)
        m.params[m.off_mobius_proj + j] = (float)(0.04 * sin((double)(j + 1u)));

    const char *text = "the quick brown";
    const uint8_t *tok = (const uint8_t *)text;
    const size_t n = strlen(text);
    double *g = (double *)calloc(m.n_params, sizeof(double));
    if (!g) { wubu_free(&m); return 1; }

    int fail = 0;
    double max_ratio = 0.0;
    double l = loss_and_grad(&m, tok, n, g);
    if (!isfinite(l) || l < 0.0) fail = 1;
    const size_t count = 12u;
    for (size_t k = 0; k < count; k++) {
        size_t base = k < 8u ? m.off_ln_f : m.off_mobius_proj;
        size_t idx = base + (k * 5u + 1u) % D;
        (void)loss_and_grad(&m, tok, n, g);
        double ana = g[idx];
        float orig = m.params[idx];
        m.params[idx] = orig + 1e-3f;
        float plus = m.params[idx];
        double lp = loss_and_grad(&m, tok, n, g);
        m.params[idx] = orig - 1e-3f;
        float minus = m.params[idx];
        double lm = loss_and_grad(&m, tok, n, g);
        m.params[idx] = orig;
        double fd = (lp - lm) / ((double)plus - (double)minus);
        double err = fabs(fd - ana);
        double tol = 2e-4 + 0.02 * fmax(fabs(fd), fabs(ana));
        if (!isfinite(err) || err > tol) fail = 1;
        if (err / tol > max_ratio) max_ratio = err / tol;
        printf("%s[%zu] analytic=%.8f fd=%.8f err=%.8f tol=%.8f\n",
               k < 8u ? "ln_f" : "mobius_proj", idx - base, ana, fd, err, tol);
    }
    printf("mobius/vae backward: %s max error/tolerance=%.4f\n",
           fail ? "FAIL" : "PASS", max_ratio);
    free(g);
    wubu_free(&m);
    return fail ? 1 : 0;
}

/*
 * test_hebb_eval.c -- matched-token A/B of a WuBu checkpoint on a held-out
 * byte file with and without bounded Hebbian fast-weight logit bias.
 *
 * Usage:
 *   test_hebb_eval <ckpt.wubu> <support.txt> <holdout.txt>
 *                  [n_feat] [lr] [decay] [gate] [radius] [ctx_window] [gain]
 */
#include "wubu_model.h"
#include "wubu_hebb_mem.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int check(int ok, const char *msg)
{
    if (!ok) fprintf(stderr, "ERROR: %s\n", msg);
    return ok;
}

static uint8_t *read_file(const char *path, size_t *out_len)
{
    if (!path || !out_len) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (n <= 0) { fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)n);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1, (size_t)n, fp);
    fclose(fp);
    if (got != (size_t)n) { free(buf); return NULL; }
    *out_len = got;
    return buf;
}

static double ce_bpc(const float *logits, uint32_t V, uint32_t target)
{
    double mx = -1e30;
    for (uint32_t v = 0; v < V; v++)
        if ((double)logits[v] > mx) mx = (double)logits[v];
    double sum = 0.0;
    for (uint32_t v = 0; v < V; v++) sum += exp((double)logits[v] - mx);
    double lse = mx + log(sum);
    double ce = lse - (double)logits[target];
    return ce / log(2.0);
}

static int eval_window(const WuBuModel *m, const WuBuHebbMem *mem,
                       const uint8_t *window, size_t T, double gain,
                       int with_hebb, double *out_bpc, size_t *out_tok)
{
    const uint32_t V = m->cfg.vocab_size;
    uint32_t loops = (m->cfg.n_loops > 0u) ? m->cfg.n_loops : 1u;
    float *logits = (float *)malloc(T * V * sizeof(float));
    float *row = (float *)malloc(V * sizeof(float));
    if (!check(logits && row, "out of memory for logits")) {
        free(logits); free(row);
        return -1;
    }
    if (!check(wubu_seq_logits_all(m, window, T, loops, logits) == 0,
               "wubu_seq_logits_all failed")) {
        free(logits); free(row);
        return -1;
    }
    double sum = 0.0;
    size_t n = 0u;
    for (size_t t = 0; t + 1u < T; t++) {
        const float *lp = logits + t * V;
        if (with_hebb) {
            memcpy(row, lp, V * sizeof(float));
            if (!check(wubu_hebb_bias_logits(mem, window, t + 1u, gain, row, V) == 0,
                       "wubu_hebb_bias_logits failed")) {
                free(logits); free(row);
                return -1;
            }
            lp = row;
        }
        sum += ce_bpc(lp, V, (uint32_t)window[t + 1u]);
        n++;
    }
    free(logits);
    free(row);
    if (n == 0u) return -1;
    *out_bpc = sum / (double)n;
    *out_tok = n;
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr,
                "usage: %s <ckpt.wubu> <support.txt> <holdout.txt> "
                "[n_feat lr decay gate radius ctx_window gain]\n", argv[0]);
        return 2;
    }
    const char *ckpt = argv[1], *support_path = argv[2], *holdout_path = argv[3];
    WuBuHebbCfg hcfg;
    wubu_hebb_default_cfg(&hcfg);
    if (argc > 4) hcfg.n_feat = (uint32_t)atoi(argv[4]);
    if (argc > 5) hcfg.lr = atof(argv[5]);
    if (argc > 6) hcfg.decay = atof(argv[6]);
    if (argc > 7) hcfg.gate = atof(argv[7]);
    if (argc > 8) hcfg.ball_radius = atof(argv[8]);
    if (argc > 9) hcfg.ctx_window = (uint32_t)atoi(argv[9]);
    double gain = (argc > 10) ? atof(argv[10]) : 1.0;

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (!check(wubu_load(&m, ckpt) == 0, "cannot load checkpoint")) {
        fprintf(stderr, "ERROR: cannot load %s\n", ckpt);
        return 1;
    }
    hcfg.vocab = m.cfg.vocab_size;

    size_t slen = 0, hlen = 0;
    uint8_t *support = read_file(support_path, &slen);
    uint8_t *holdout = read_file(holdout_path, &hlen);
    if (!check(support && holdout, "cannot read support/holdout")) {
        fprintf(stderr, "ERROR: cannot read support/holdout\n");
        wubu_free(&m);
        free(support); free(holdout);
        return 1;
    }
    WuBuHebbMem *mem = wubu_hebb_new(&hcfg);
    if (!check(mem != NULL, "cannot allocate fast weights")) {
        fprintf(stderr, "ERROR: cannot allocate fast weights\n");
        wubu_free(&m);
        free(support); free(holdout);
        return 1;
    }
    for (size_t i = 1u; i < slen; i++)
        (void)wubu_hebb_learn_gated(mem, support, i, support[i], hcfg.gate);

    size_t T = (size_t)m.cfg.ctx_len;
    if (T > hlen - 1u) T = hlen - 1u;
    size_t n_win = 16u;
    double sum_base = 0.0, sum_hebb = 0.0;
    size_t tok_base = 0, tok_hebb = 0;
    double t_base = 0.0, t_hebb = 0.0;
    for (size_t w = 0; w < n_win; w++) {
        size_t off = (n_win > 1u) ? (w * (hlen - T - 1u)) / (n_win - 1u) : 0u;
        double b = 0.0, hb = 0.0;
        size_t tb = 0, th = 0;
        double t0 = now_seconds();
        if (eval_window(&m, mem, holdout + off, T, gain, 0, &b, &tb) != 0) {
            fprintf(stderr, "ERROR: baseline eval failed\n");
            break;
        }
        t_base += now_seconds() - t0;
        t0 = now_seconds();
        if (eval_window(&m, mem, holdout + off, T, gain, 1, &hb, &th) != 0) {
            fprintf(stderr, "ERROR: hebb eval failed\n");
            break;
        }
        t_hebb += now_seconds() - t0;
        sum_base += b * (double)tb;
        sum_hebb += hb * (double)th;
        tok_base += tb;
        tok_hebb += th;
    }
    double base = tok_base ? sum_base / (double)tok_base : NAN;
    double hebb = tok_hebb ? sum_hebb / (double)tok_hebb : NAN;
    double maxn = 0.0, meann = 0.0;
    wubu_hebb_norms(mem, &maxn, &meann);
    size_t resident = (size_t)hcfg.vocab * (size_t)hcfg.n_feat * sizeof(double)
                    + (size_t)hcfg.n_feat * 2u * sizeof(double);

    printf("{\"checkpoint\":\"%s\",\"support\":\"%s\",\"holdout\":\"%s\","
           "\"params\":%zu,\"ctx_len\":%u,\"tokens\":%zu,"
           "\"baseline_bpc\":%.6f,\"hebb_bpc\":%.6f,\"delta_bpc\":%.6f,"
           "\"baseline_us_per_tok\":%.3f,\"hebb_us_per_tok\":%.3f,"
           "\"hebb_resident_bytes\":%zu,\"hebb_disk_bytes\":%zu,"
           "\"n_feat\":%u,\"lr\":%.6g,\"decay\":%.6g,\"gate\":%.6g,"
           "\"radius\":%.6g,\"ctx_window\":%u,\"gain\":%.6g,"
           "\"max_ball_norm\":%.6f,\"mean_ball_norm\":%.6f}\n",
           ckpt, support_path, holdout_path, m.n_params, m.cfg.ctx_len,
           tok_base, base, hebb, hebb - base,
           tok_base ? 1e6 * t_base / (double)tok_base : NAN,
           tok_hebb ? 1e6 * t_hebb / (double)tok_hebb : NAN,
           resident, resident + 64u,
           hcfg.n_feat, hcfg.lr, hcfg.decay, hcfg.gate, hcfg.ball_radius,
           hcfg.ctx_window, gain, maxn, meann);

    wubu_hebb_free(mem);
    wubu_free(&m);
    free(support);
    free(holdout);
    return 0;
}

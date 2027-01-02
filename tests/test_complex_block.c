/*
 * tests/test_complex_block.c -- numerical parity of the fused 2x2 complex
 * block GEMM against the explicit real 4x4 control, plus backward FD.
 */
#include "wubu_complex_block.h"
#include "wubu_model.h"

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

/* Independent 2x2 complex block layout: gate g[8] is
 * [re00, im00, re01, im01, re10, im10, re11, im11] acting on
 * [re z0, im z0, re z1, im z1].  This table is written by hand from the
 * complex multiplication definition and is NOT derived from the
 * implementation's expand helper, so a shared sign/order bug cannot pass. */
static const int k_gate_of[4][4] = {
    {0, 1, 2, 3},
    {1, 0, 3, 2},
    {4, 5, 6, 7},
    {5, 4, 7, 6}
};
static const double k_sign_of[4][4] = {
    { 1.0, -1.0,  1.0, -1.0},
    { 1.0,  1.0,  1.0,  1.0},
    { 1.0, -1.0,  1.0, -1.0},
    { 1.0,  1.0,  1.0,  1.0}
};

static void independent_expand_4x4(const float g[8], float m[16])
{
    for (size_t i = 0; i < 4u; i++)
        for (size_t j = 0; j < 4u; j++)
            m[i * 4u + j] = (float)(k_sign_of[i][j] *
                                    (double)g[k_gate_of[i][j]]);
}

#define CHECK(cond, fmt, ...)                                               \
    do {                                                                    \
        if (cond) g_pass++;                                                 \
        else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n",         \
                                 __FILE__, __LINE__, ##__VA_ARGS__); }      \
    } while (0)

static uint32_t rng_state = 0x5EED1234u;
static float rnd(void)
{
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (float)((double)(rng_state & 0xFFFFFFu) / 0x800000u - 1.0);
}

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static WuBuConfig complex_test_cfg(uint32_t on)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 8u;
    cfg.attn_window = 8u;
    cfg.ssm_mask = 0u;
    cfg.curv_moe_experts = 0u;
    cfg.complex_block = on;
    return cfg;
}

/* Copy a checkpoint while dropping selected KV entries (used to emulate a
 * pre-complex-block checkpoint that never wrote the complex_block KV). */
static int write_stripped_ckpt(const char *src, const char *dst, const char *drop_key)
{
    FILE *f = fopen(src, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long n = ftell(f);
    if (n <= 56) { fclose(f); return -1; }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)n);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return -1; }
    fclose(f);

    uint32_t n_kv = 0u;
    memcpy(&n_kv, buf + 8, 4);
    uint8_t *out = (uint8_t *)malloc((size_t)n + 64u);
    if (!out) { free(buf); return -1; }
    memcpy(out, buf, 56u);
    size_t cur = 56u, out_pos = 56u;
    uint32_t kept = 0u;
    for (uint32_t i = 0; i < n_kv; i++) {
        size_t e0 = cur;
        uint32_t klen = 0u, vtype = 0u, vlen = 0u;
        memcpy(&klen, buf + cur, 4u); cur += 4u;
        const char *key = (const char *)(buf + cur);
        cur += klen;
        memcpy(&vtype, buf + cur, 4u); cur += 4u;
        memcpy(&vlen, buf + cur, 4u); cur += 4u;
        cur += vlen;
        (void)vtype;
        int drop = (klen == (uint32_t)strlen(drop_key) &&
                    memcmp(key, drop_key, klen) == 0) ||
                   (klen == (uint32_t)strlen("section_table") &&
                    memcmp(key, "section_table", klen) == 0) ||
                   (klen == (uint32_t)strlen("file_size_bytes") &&
                    memcmp(key, "file_size_bytes", klen) == 0);
        if (!drop) {
            memcpy(out + out_pos, buf + e0, cur - e0);
            out_pos += cur - e0;
            kept++;
        }
    }
    size_t tail = (size_t)n - cur;
    memcpy(out + out_pos, buf + cur, tail);
    size_t new_len = out_pos + tail;
    memcpy(out + 8, &kept, 4u);
    uint64_t zero = 0ULL;
    memcpy(out + 48, &zero, 8u);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < new_len; i++) {
        h ^= (uint64_t)out[i];
        h *= 1099511628211ULL;
    }
    memcpy(out + 48, &h, 8u);

    FILE *o = fopen(dst, "wb");
    if (!o) { free(out); free(buf); return -1; }
    int ok = (fwrite(out, 1, new_len, o) == new_len) ? 0 : -1;
    fclose(o);
    free(out);
    free(buf);
    return ok;
}

static int spawn_cmd(char *const argv[])
{
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        execv(argv[0], argv);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return -1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
}

static void test_live_wiring(void)
{
    WuBuConfig cfg = complex_test_cfg(1u);
    WuBuModel model;
    memset(&model, 0, sizeof(model));
    int mrc = wubu_init(&model, &cfg, 0xC0FFEEULL);
    CHECK(mrc == 0, "model init rc %d", mrc);
    CHECK(mrc == 0 && model.lo_complex_q != SIZE_MAX,
          "complex-block query block allocated");
    if (mrc == 0 && model.lo_complex_q != SIZE_MAX) {
        double *mgrad = (double *)calloc(model.n_params, sizeof(double));
        CHECK(mgrad != NULL, "grad alloc");
        if (mgrad) {
            uint8_t toks[8];
            for (size_t i = 0; i < 8u; i++) toks[i] = (uint8_t)(1u + i * 7u);
            /* Zero-init block: baseline loss on the dense path. */
            double loss_zero = wubu_seq_forward_backward(&model, toks, 8u, mgrad, NULL);
            CHECK(isfinite(loss_zero), "zero-block model loss finite %.6f", loss_zero);

            /* Nonzero block weights must change the forward result.  Without
             * the forward residual wire in wubu_ball_attn the loss would stay
             * bit-identical and only dw would be nonzero. */
            const size_t ncw = wubu_complex_block_weight_count(32u, 32u);
            const size_t qoff = model.off_layers + model.lo_complex_q;
            for (size_t i = 0; i < ncw; i++)
                model.params[qoff + i] = (float)(0.13 * ((double)(i % 7u) - 3.0));
            double loss_on = wubu_seq_forward_backward(&model, toks, 8u, mgrad, NULL);
            CHECK(isfinite(loss_on), "nonzero-block model loss finite %.6f", loss_on);
            CHECK(fabs(loss_on - loss_zero) > 1e-8,
                  "complex-q forward wiring changes loss: zero=%.9f on=%.9f",
                  loss_zero, loss_on);
            double cg = 0.0;
            for (size_t i = 0; i < ncw; i++)
                cg += fabs(mgrad[qoff + i]);
            CHECK(cg > 1e-12, "complex-block query receives gradient %.3e", cg);
            free(mgrad);
        }
    }
    wubu_free(&model);
}

static void test_control_arm_off(void)
{
    WuBuConfig on_cfg = complex_test_cfg(1u);
    WuBuConfig off_cfg = complex_test_cfg(0u);
    WuBuModel m_on, m_off;
    memset(&m_on, 0, sizeof(m_on));
    memset(&m_off, 0, sizeof(m_off));
    int rc_on = wubu_init(&m_on, &on_cfg, 0xA11CEULL);
    int rc_off = wubu_init(&m_off, &off_cfg, 0xA11CEULL);
    CHECK(rc_on == 0 && rc_off == 0, "control init rc on=%d off=%d", rc_on, rc_off);
    if (rc_on == 0 && rc_off == 0) {
        CHECK(m_off.cfg.complex_block == 0u, "control arm keeps complex_block off");
        CHECK(m_off.lo_complex_q == SIZE_MAX, "control arm allocates no block");
        const size_t ncw = wubu_complex_block_weight_count(32u, 32u);
        CHECK(m_on.n_params == m_off.n_params + ncw,
              "control arm is the exact matched baseline: on=%zu off=%zu block=%zu",
              m_on.n_params, m_off.n_params, ncw);
        double *mgrad = (double *)calloc(m_off.n_params, sizeof(double));
        CHECK(mgrad != NULL, "control grad alloc");
        if (mgrad) {
            uint8_t toks[8];
            for (size_t i = 0; i < 8u; i++) toks[i] = (uint8_t)(1u + i * 7u);
            double l = wubu_seq_forward_backward(&m_off, toks, 8u, mgrad, NULL);
            CHECK(isfinite(l), "control arm loss finite %.6f", l);
            free(mgrad);
        }
    }
    wubu_free(&m_on);
    wubu_free(&m_off);
}

static void test_checkpoint_paths(void)
{
    WuBuConfig on_cfg = complex_test_cfg(1u);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &on_cfg, 7u) == 0, "init for complex-block roundtrip");
    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubu_complex_rt_%ld.wubu", (long)getpid());
    CHECK(wubu_save(&m, path, false) == 0, "save complex checkpoint");
    WuBuModel loaded;
    memset(&loaded, 0, sizeof(loaded));
    int rc = wubu_load(&loaded, path);
    CHECK(rc == 0, "load complex checkpoint");
    if (rc == 0) {
        CHECK(loaded.cfg.complex_block == 1u, "complex_block flag serialized");
        CHECK(loaded.lo_complex_q == m.lo_complex_q,
              "complex_q offset preserved");
        CHECK(loaded.n_params == m.n_params, "param count preserved");
        const size_t qoff = loaded.off_layers + loaded.lo_complex_q;
        CHECK(fabsf(loaded.params[qoff + 5u] -
                    m.params[m.off_layers + m.lo_complex_q + 5u]) < 1e-7f,
              "complex_q params round-trip");
        wubu_free(&loaded);
    }
    wubu_free(&m);
    unlink(path);

    /* Legacy checkpoint: no complex_block KV, no complex_q params. */
    WuBuConfig leg_cfg = complex_test_cfg(0u);
    WuBuModel lm;
    memset(&lm, 0, sizeof(lm));
    CHECK(wubu_init(&lm, &leg_cfg, 13u) == 0, "init legacy-base model");
    char lpath[256], lpath2[256];
    snprintf(lpath, sizeof(lpath), "/tmp/wubu_complex_legacy_%ld.wubu", (long)getpid());
    snprintf(lpath2, sizeof(lpath2), "/tmp/wubu_complex_legacy_stripped_%ld.wubu",
             (long)getpid());
    CHECK(wubu_save(&lm, lpath, false) == 0, "save legacy-base checkpoint");
    size_t legacy_n = lm.n_params;
    wubu_free(&lm);
    int lrc = write_stripped_ckpt(lpath, lpath2, "complex_block");
    CHECK(lrc == 0, "legacy checkpoint rebuilt without complex_block KV");
    if (lrc == 0) {
        WuBuModel lg;
        memset(&lg, 0, sizeof(lg));
        int lrc2 = wubu_load(&lg, lpath2);
        CHECK(lrc2 == 0, "legacy checkpoint (no complex_block KV) loads");
        if (lrc2 == 0) {
            CHECK(lg.cfg.complex_block == 0u,
                  "legacy checkpoint keeps complex-block feature off");
            CHECK(lg.lo_complex_q == SIZE_MAX,
                  "legacy checkpoint allocates no complex params");
            CHECK(lg.n_params == legacy_n,
                  "legacy checkpoint keeps its param layout");
            wubu_free(&lg);
        }
    }
    unlink(lpath);
    unlink(lpath2);
}

static void test_cli_control_flags(void)
{
    if (access("./wubu_fast", X_OK) != 0) {
        CHECK(0, "wubu_fast binary missing (build it for the CLI control gate)");
        return;
    }
    char txt[256];
    snprintf(txt, sizeof(txt), "/tmp/wubu_complex_cli_%ld.txt", (long)getpid());
    FILE *f = fopen(txt, "wb");
    CHECK(f != NULL, "write cli train text");
    if (!f) return;
    static const char body[] =
        "wubu complex block cli smoke test attention projection learns from "
        "text bytes in a tiny model with one layer and a short context window.\n";
    for (int i = 0; i < 32; i++) fputs(body, f);
    fclose(f);

    const char *flags[3][2] = {
        {"--complex-block", "0"},
        {"--no-complex-block", NULL},
        {"--complex-block", "1"}
    };
    const uint32_t want[3] = {0u, 0u, 1u};
    for (int k = 0; k < 3; k++) {
        char ckpt[256];
        snprintf(ckpt, sizeof(ckpt), "/tmp/wubu_complex_cli_%d_%ld.wubu",
                 k, (long)getpid());
        unlink(ckpt);
        char *argv[32];
        int n = 0;
        argv[n++] = (char *)"./wubu_fast";
        argv[n++] = (char *)"--train"; argv[n++] = txt;
        argv[n++] = (char *)"--steps"; argv[n++] = (char *)"1";
        argv[n++] = (char *)"--batch"; argv[n++] = (char *)"2";
        argv[n++] = (char *)"--workers"; argv[n++] = (char *)"1";
        argv[n++] = (char *)"--d-model"; argv[n++] = (char *)"16";
        argv[n++] = (char *)"--n-layers"; argv[n++] = (char *)"1";
        argv[n++] = (char *)"--n-heads"; argv[n++] = (char *)"2";
        argv[n++] = (char *)"--ff"; argv[n++] = (char *)"32";
        argv[n++] = (char *)"--ctx-len"; argv[n++] = (char *)"64";
        argv[n++] = (char *)"--attn-window"; argv[n++] = (char *)"16";
        argv[n++] = (char *)"--vocab-size"; argv[n++] = (char *)"256";
        argv[n++] = (char *)"--seed"; argv[n++] = (char *)"1";
        argv[n++] = (char *)"--lr"; argv[n++] = (char *)"0.0008";
        argv[n++] = (char *)flags[k][0];
        if (flags[k][1]) argv[n++] = (char *)flags[k][1];
        argv[n++] = (char *)"--save"; argv[n++] = ckpt;
        argv[n] = NULL;
        int rc = spawn_cmd(argv);
        CHECK(rc == 0, "cli %s %s train rc=%d", flags[k][0],
              flags[k][1] ? flags[k][1] : "", rc);
        WuBuModel cm;
        memset(&cm, 0, sizeof(cm));
        int lrc = wubu_load(&cm, ckpt);
        CHECK(lrc == 0, "cli %s %s checkpoint loads", flags[k][0],
              flags[k][1] ? flags[k][1] : "");
        if (lrc == 0) {
            CHECK(cm.cfg.complex_block == want[k],
                  "cli %s %s sets complex_block=%u (got %u)", flags[k][0],
                  flags[k][1] ? flags[k][1] : "", want[k], cm.cfg.complex_block);
            CHECK((want[k] == 1u) == (cm.lo_complex_q != SIZE_MAX),
                  "cli %s %s matches block allocation", flags[k][0],
                  flags[k][1] ? flags[k][1] : "");
            wubu_free(&cm);
        }
        unlink(ckpt);
    }
    unlink(txt);
}

static void run_model_tests(void)
{
    test_live_wiring();
    test_control_arm_off();
    test_checkpoint_paths();
    test_cli_control_flags();
}

int main(void)
{
    const size_t rows = 7u, N = 16u, K = 12u;
    const size_t n_w = wubu_complex_block_weight_count(N, K);
    CHECK(n_w == (N / 4u) * (K / 4u) * 8u, "weight count %zu", n_w);
    CHECK(n_w * 2u == N * K, "structured is half dense: %zu vs %zu", n_w, N * K);

    float *w = (float *)calloc(n_w, sizeof(float));
    float *x = (float *)calloc(rows * K, sizeof(float));
    float *y = (float *)calloc(rows * N, sizeof(float));
    float *y_ref = (float *)calloc(rows * N, sizeof(float));
    float *dx = (float *)calloc(rows * K, sizeof(float));
    float *dx_ref = (float *)calloc(rows * K, sizeof(float));
    float *dw = (float *)calloc(n_w, sizeof(float));
    float *dw_ref = (float *)calloc(n_w, sizeof(float));
    float *dy = (float *)calloc(rows * N, sizeof(float));
    CHECK(w && x && y && y_ref && dx && dx_ref && dw && dw_ref && dy, "alloc");
    if (!w || !x || !y || !y_ref || !dx || !dx_ref || !dw || !dw_ref || !dy)
        return 1;

    for (size_t i = 0; i < n_w; i++) w[i] = rnd();
    for (size_t i = 0; i < rows * K; i++) x[i] = rnd();
    for (size_t i = 0; i < rows * N; i++) dy[i] = rnd();

    int rc = wubu_complex_block_gemm_rows(rows, N, K, x, K, w, y, N, 0);
    CHECK(rc == 0, "gemm rc %d", rc);

    /* Explicit real 4x4 control built from the independent hand-written
     * gate->matrix table, then dense GEMM. */
    const size_t nb_out = N / 4u, nb_in = K / 4u;
    double max_expand_err = 0.0;
    for (size_t ob = 0; ob < nb_out; ob++) {
        for (size_t ib = 0; ib < nb_in; ib++) {
            const float *g = w + (ob * nb_in + ib) * 8u;
            float m_ind[16], m_exp[16];
            independent_expand_4x4(g, m_ind);
            wubu_complex_block_expand_4x4(g, m_exp);
            for (size_t k = 0; k < 16u; k++) {
                double e = fabs((double)m_ind[k] - (double)m_exp[k]);
                if (e > max_expand_err) max_expand_err = e;
            }
        }
    }
    CHECK(max_expand_err == 0.0,
          "expand_4x4 matches independent layout max_abs_err=%.3e",
          max_expand_err);

    double max_fwd_err = 0.0;
    for (size_t r = 0; r < rows; r++) {
        for (size_t ob = 0; ob < nb_out; ob++) {
            for (size_t i = 0; i < 4u; i++) {
                double acc = 0.0;
                for (size_t ib = 0; ib < nb_in; ib++) {
                    float m[16];
                    independent_expand_4x4(w + (ob * nb_in + ib) * 8u, m);
                    for (size_t j = 0; j < 4u; j++)
                        acc += (double)m[i * 4u + j] * (double)x[r * K + ib * 4u + j];
                }
                y_ref[r * N + ob * 4u + i] = (float)acc;
            }
        }
    }
    for (size_t i = 0; i < rows * N; i++) {
        double e = fabs((double)y[i] - (double)y_ref[i]);
        if (e > max_fwd_err) max_fwd_err = e;
    }
    CHECK(max_fwd_err < 1e-4, "forward parity max_abs_err=%.3e", max_fwd_err);

    rc = wubu_complex_block_gemm_backward(rows, N, K, x, K, dy, N, w,
                                          dx, 0, dw, 0);
    CHECK(rc == 0, "backward rc %d", rc);

    /* Dense control backward on the independently expanded real 4x4 blocks. */
    for (size_t r = 0; r < rows; r++) {
        for (size_t ob = 0; ob < nb_out; ob++) {
            for (size_t ib = 0; ib < nb_in; ib++) {
                float m[16];
                const float *g = w + (ob * nb_in + ib) * 8u;
                independent_expand_4x4(g, m);
                double *dg = (double *)calloc(8u, sizeof(double));
                if (!dg) continue;
                for (size_t i = 0; i < 4u; i++) {
                    double d = (double)dy[r * N + ob * 4u + i];
                    for (size_t j = 0; j < 4u; j++) {
                        double xv = (double)x[r * K + ib * 4u + j];
                        dx_ref[r * K + ib * 4u + j] += (float)(m[i * 4u + j] * d);
                        /* Map real-matrix entry M[i,j] to gate g[k]*sign. */
                        dg[k_gate_of[i][j]] += k_sign_of[i][j] * d * xv;
                    }
                }
                for (size_t k = 0; k < 8u; k++)
                    dw_ref[(ob * nb_in + ib) * 8u + k] += (float)dg[k];
                free(dg);
            }
        }
    }
    double max_dx_err = 0.0, max_dw_err = 0.0;
    for (size_t i = 0; i < rows * K; i++) {
        double e = fabs((double)dx[i] - (double)dx_ref[i]);
        if (e > max_dx_err) max_dx_err = e;
    }
    for (size_t i = 0; i < n_w; i++) {
        double e = fabs((double)dw[i] - (double)dw_ref[i]);
        if (e > max_dw_err) max_dw_err = e;
    }
    CHECK(max_dx_err < 1e-4, "dx parity max_abs_err=%.3e", max_dx_err);
    CHECK(max_dw_err < 1e-4, "dw parity max_abs_err=%.3e", max_dw_err);

    /* Finite-difference check of one weight entry. */
    double base = 0.0; float eps = 1e-3f;
    for (size_t i = 0; i < rows * N; i++) base += (double)y[i] * (double)dy[i];
    size_t probe = 3u;
    w[probe] += eps;
    wubu_complex_block_gemm_rows(rows, N, K, x, K, w, y, N, 0);
    double plus = 0.0;
    for (size_t i = 0; i < rows * N; i++) plus += (double)y[i] * (double)dy[i];
    w[probe] -= 2.0f * eps;
    wubu_complex_block_gemm_rows(rows, N, K, x, K, w, y, N, 0);
    double minus = 0.0;
    for (size_t i = 0; i < rows * N; i++) minus += (double)y[i] * (double)dy[i];
    w[probe] += eps;
    double fd = (plus - minus) / (2.0 * (double)eps);
    CHECK(fabs(fd - (double)dw[probe]) < 1e-2,
          "FD dw[%zu] analytic=%.4f fd=%.4f", probe, (double)dw[probe], fd);

    /* Timing: report structural kernel speed vs an unrolled dense control. */
    const size_t big_rows = 2048u, bigN = 64u, bigK = 64u;
    const size_t big_w = wubu_complex_block_weight_count(bigN, bigK);
    float *bw = (float *)calloc(big_w, sizeof(float));
    float *bx = (float *)calloc(big_rows * bigK, sizeof(float));
    float *by = (float *)calloc(big_rows * bigN, sizeof(float));
    float *bw_dense = (float *)calloc(bigN * bigK, sizeof(float));
    if (bw && bx && by && bw_dense) {
        for (size_t i = 0; i < big_w; i++) bw[i] = rnd();
        for (size_t i = 0; i < big_rows * bigK; i++) bx[i] = rnd();
        for (size_t ob = 0; ob < bigN / 4u; ob++)
            for (size_t ib = 0; ib < bigK / 4u; ib++) {
                float m[16];
                wubu_complex_block_expand_4x4(bw + (ob * (bigK / 4u) + ib) * 8u, m);
                for (size_t i = 0; i < 4u; i++)
                    for (size_t j = 0; j < 4u; j++)
                        bw_dense[ob * 4u * bigK + ib * 4u + i * 4u + j] = m[i * 4u + j];
            }
        double t0 = now_sec();
        for (int it = 0; it < 20; it++)
            wubu_complex_block_gemm_rows(big_rows, bigN, bigK, bx, bigK, bw, by, bigN, 0);
        double t_cb = now_sec() - t0;
        t0 = now_sec();
        for (int it = 0; it < 20; it++) {
            for (size_t r = 0; r < big_rows; r++) {
                for (size_t ob = 0; ob < bigN / 4u; ob++)
                    for (size_t ib = 0; ib < bigK / 4u; ib++) {
                        const float *m = bw_dense + ob * 4u * bigK + ib * 4u;
                        const float *v = bx + r * bigK + ib * 4u;
                        float *yr = by + r * bigN + ob * 4u;
                        for (size_t i = 0; i < 4u; i++) {
                            double acc = 0.0;
                            for (size_t j = 0; j < 4u; j++)
                                acc += (double)m[i * 4u + j] * (double)v[j];
                            yr[i] = (float)acc;
                        }
                    }
            }
        }
        double t_dense = now_sec() - t0;
        printf("METRIC complex_block_forward_max_abs_err=%.3e\n", max_fwd_err);
        printf("METRIC complex_block_dx_max_abs_err=%.3e\n", max_dx_err);
        printf("METRIC complex_block_dw_max_abs_err=%.3e\n", max_dw_err);
        printf("METRIC complex_block_latency_complex_sec=%.6f\n", t_cb);
        printf("METRIC complex_block_latency_real4x4_sec=%.6f\n", t_dense);
    } else {
        printf("METRIC complex_block_latency_skipped=1\n");
    }

    free(bw); free(bx); free(by); free(bw_dense);
    free(w); free(x); free(y); free(y_ref);
    free(dx); free(dx_ref); free(dw); free(dw_ref); free(dy);

    run_model_tests();
    printf("complex_block gate: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
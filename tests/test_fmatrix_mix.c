/*
 * test_fmatrix_mix.c -- Fibonacci F-matrix butterfly mixer gate.
 *
 * 1. The fixed 2x2 F-matrix is orthogonal, symmetric, an involution, and its
 *    powers alternate F (odd) and I (even).
 * 2. The butterfly forward/backward pair is exact (finite-difference match for
 *    the input gradient and the scalar residual gate) for every power 0..3.
 * 3. The block is wired into the live sequence forward/backward path: its
 *    scalar gate receives a gradient, matches finite differences, and the
 *    zero gate reproduces the "output projection removed" loss bit-for-bit.
 * 4. Checkpoint save/load round-trips the config and the gate tensor; a legacy
 *    checkpoint without the fmatrix_mix KV loads with the butterfly off.
 */
#include "wubu_model.h"
#include "wubu_fmatrix_mix.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int tests_run = 0;
static int tests_failed = 0;

#define CHECK(cond, msg) do { \
    tests_run++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s\n", (msg)); \
        tests_failed++; \
    } \
} while (0)

static void test_matrix_algebra(void)
{
    const double phi = 0.5 * (1.0 + sqrt(5.0));
    const double a = 1.0 / phi;
    const double b = 1.0 / sqrt(phi);
    float m1[4], m2[4];
    wubu_fmatrix_mix_matrix(1u, m1);
    wubu_fmatrix_mix_matrix(2u, m2);
    CHECK(fabs((double)m1[0] - a) < 1e-6, "F[0][0] == 1/phi");
    CHECK(fabs((double)m1[1] - b) < 1e-6, "F[0][1] == 1/sqrt(phi)");
    CHECK(fabs((double)m1[2] - b) < 1e-6, "F[1][0] == 1/sqrt(phi)");
    CHECK(fabs((double)m1[3] + a) < 1e-6, "F[1][1] == -1/phi");
    /* Orthogonality: F^T F = I */
    double o00 = (double)m1[0]*m1[0] + (double)m1[2]*m1[2];
    double o01 = (double)m1[0]*m1[1] + (double)m1[2]*m1[3];
    double o11 = (double)m1[1]*m1[1] + (double)m1[3]*m1[3];
    CHECK(fabs(o00 - 1.0) < 1e-6, "F^T F [0][0] == 1");
    CHECK(fabs(o01) < 1e-6, "F^T F [0][1] == 0");
    CHECK(fabs(o11 - 1.0) < 1e-6, "F^T F [1][1] == 1");
    /* Involution: F^2 = I */
    CHECK(fabs((double)m2[0] - 1.0) < 1e-6, "F^2 [0][0] == 1");
    CHECK(fabs((double)m2[1]) < 1e-6, "F^2 [0][1] == 0");
    CHECK(fabs((double)m2[2]) < 1e-6, "F^2 [1][0] == 0");
    CHECK(fabs((double)m2[3] - 1.0) < 1e-6, "F^2 [1][1] == 1");
    /* Powers alternate: 3 == 1, 4 == I */
    float m3[4], m4[4];
    wubu_fmatrix_mix_matrix(3u, m3);
    wubu_fmatrix_mix_matrix(4u, m4);
    for (int i = 0; i < 4; i++) {
        CHECK(fabsf(m3[i] - m1[i]) < 1e-7f, "F^3 == F");
        CHECK(fabsf(m4[i] - m2[i]) < 1e-7f, "F^4 == I");
    }
}

static void test_butterfly_gradients(void)
{
    const size_t rows = 3u, dim = 5u;   /* odd dim exercises the pass-through tail */
    float in[15], dout[15], out[15], din[15];
    for (size_t i = 0; i < rows * dim; i++) {
        in[i] = (float)(0.3 * sin(0.7 * (double)i + 1.0));
        dout[i] = (float)(0.2 * cos(0.5 * (double)i - 0.4));
    }
    for (uint32_t power = 0; power <= 3u; power++) {
        const float gate = 0.83f;
        CHECK(wubu_fmatrix_mix_fwd(in, gate, power, out, rows, dim) == 0,
              "butterfly fwd ok");
        double dgate = 0.0;
        CHECK(wubu_fmatrix_mix_bwd(in, dout, gate, power, din, &dgate,
                                   rows, dim) == 0, "butterfly bwd ok");

        /* finite difference for the scalar gate */
        float outp[15], outm[15];
        (void)wubu_fmatrix_mix_fwd(in, gate + 1e-3f, power, outp, rows, dim);
        (void)wubu_fmatrix_mix_fwd(in, gate - 1e-3f, power, outm, rows, dim);
        double fd_gate = 0.0;
        for (size_t i = 0; i < rows * dim; i++)
            fd_gate += (double)dout[i] * ((double)outp[i] - (double)outm[i]) / 2e-3;
        CHECK(fabs(fd_gate - dgate) < 2e-2 * (1.0 + fabs(fd_gate)),
              "butterfly gate gradient matches finite difference");

        /* finite difference for one input coordinate */
        const size_t idx = 2u;   /* row 0, channel 2 (start of a pair) */
        float in2[15];
        memcpy(in2, in, sizeof(in2));
        const double h = 1e-3;
        in2[idx] = (float)((double)in[idx] + h);
        (void)wubu_fmatrix_mix_fwd(in2, gate, power, outp, rows, dim);
        in2[idx] = (float)((double)in[idx] - h);
        (void)wubu_fmatrix_mix_fwd(in2, gate, power, outm, rows, dim);
        double fd_in = 0.0;
        for (size_t i = 0; i < rows * dim; i++)
            fd_in += (double)dout[i] * ((double)outp[i] - (double)outm[i]) / (2.0 * h);
        CHECK(fabs(fd_in - (double)din[idx]) < 5e-2 * (1.0 + fabs(fd_in)),
              "butterfly input gradient matches finite difference");
    }
}

static WuBuConfig fmatrix_test_cfg(uint32_t mode, uint32_t block)
{
    WuBuConfig c = wubu_preset(WUBU_SCALE_TINY);
    c.n_layers = 2u;
    c.d_model = 16u;
    c.n_heads = 2u;
    c.d_ff = 32u;
    c.ctx_len = 8u;
    c.vocab_size = 256u;
    c.n_loops = 1u;
    c.huginn = 0u;
    c.curv_router = 0u;
    c.curv_moe_experts = 0u;
    c.nested_balls = 1u;
    c.ssm_mask = 0u;
    c.delta_mem = 0u;
    c.ball_hops = 0u;
    c.ball_flow_weight = 0.0f;
    c.ball_infonce_weight = 0.0f;
    c.entail_cone_weight = 0.0f;
    c.shell_spread_lambda = 0.0f;
    c.layer_transport = 0u;
    c.nest_transition = 0u;
    c.loxorel = 0u;
    c.mp2s = 0u;
    c.llb = 0u;
    c.hyp_rmsnorm = 0u;
    c.hyp_rope = 0u;
    c.product_head_split = 0u;
    c.lorentz_readout = 0u;
    c.geodesic_decode = 0u;
    c.einstein_readout = 0u;
    c.mobius_proj = 0u;
    c.shell_router = 0u;
    c.riem_embed_adam = 0u;
    c.radial_tower = 0u;
    c.fmatrix_mix = mode;
    c.fmatrix_mix_block = block;
    c.fmatrix_mix_power = 1u;
    c.attn_window = c.ctx_len;
    c.lambda_conf = 0.0f;
    return c;
}

static double run_loss(WuBuModel *m, const uint8_t *toks, size_t n,
                       double *grad)
{
    if (grad) memset(grad, 0, m->n_params * sizeof(double));
    return wubu_seq_forward_backward(m, toks, n, grad, NULL);
}

static void copy_shared_params(const WuBuModel *on, WuBuModel *off, size_t L)
{
    memcpy(off->params, on->params, on->off_layers * sizeof(float));
    for (size_t l = 0; l < L; l++) {
        const float *sl = on->params + on->off_layers + l * on->layer_stride;
        float *dl = off->params + off->off_layers + l * off->layer_stride;
        memcpy(dl, sl, off->lo_w_gate * sizeof(float));
        memcpy(dl + off->lo_w_gate, sl + on->lo_w_gate,
               (on->layer_stride - on->lo_w_gate) * sizeof(float));
    }
    size_t on_end = on->off_layers + on->layer_stride * L;
    size_t off_end = off->off_layers + off->layer_stride * L;
    memcpy(off->params + off_end, on->params + on_end,
           (on->n_params - on_end) * sizeof(float));
}

static void test_live_wiring(void)
{
    const uint8_t toks[9] = { 65, 66, 67, 68, 69, 70, 71, 72, 73 };
    const uint32_t block = 1u;   /* last block */

    WuBuConfig on_cfg  = fmatrix_test_cfg(WUBU_FMATRIX_MIX_ON, block);
    WuBuConfig off_cfg = fmatrix_test_cfg(WUBU_FMATRIX_MIX_OFF, block);

    WuBuModel m_on, m_off;
    CHECK(wubu_init(&m_on, &on_cfg, 42u) == 0, "init fmatrix model");
    CHECK(wubu_init(&m_off, &off_cfg, 42u) == 0, "init control model");
    CHECK(m_on.cfg.fmatrix_mix == WUBU_FMATRIX_MIX_ON, "fmatrix flag kept on");
    CHECK(m_on.cfg.fmatrix_mix_block == block, "fmatrix block kept");
    CHECK(m_on.n_params == m_off.n_params,
          "fmatrix arm and dense control have equal parameter counts");
    CHECK(m_on.lo_fmatrix_gate != SIZE_MAX, "fmatrix gate slot allocated");
    CHECK(m_off.lo_fmatrix_gate != SIZE_MAX,
          "control arm carries the same gate slot (uniform layout)");
    CHECK(m_on.lo_fmatrix_gate == m_off.lo_fmatrix_gate,
          "fmatrix gate offset is identical in both arms");
    CHECK(m_on.params[m_on.off_layers + m_on.lo_fmatrix_gate] == 0.0f,
          "fmatrix gate is zero-initialised (identity-preserving)");
    CHECK(m_off.params[m_off.off_layers + m_off.lo_fmatrix_gate] == 0.0f,
          "control arm gate slot stays zero (unused)");

    double *grad = (double *)calloc(m_on.n_params, sizeof(double));
    double l_on = run_loss(&m_on, toks, 8u, grad);
    CHECK(isfinite(l_on), "fmatrix forward finite");
    double gmax = 0.0;
    for (size_t l = 0; l < m_on.cfg.n_layers; l++) {
        double a = fabs(grad[m_on.off_layers + m_on.lo_fmatrix_gate + l * m_on.layer_stride]);
        if (a > gmax) gmax = a;
    }
    CHECK(gmax > 0.0, "fmatrix gate receives a gradient in the live path");

    /* Zero gate + fmatrix on must equal the control with w_out removed, at
     * identical shared weights. */
    WuBuModel m_offzero;
    CHECK(wubu_init(&m_offzero, &off_cfg, 42u) == 0, "init zero-w_out control");
    copy_shared_params(&m_on, &m_offzero, m_on.cfg.n_layers);
    {
        float *wo = m_offzero.params + m_offzero.off_layers +
                    (size_t)block * m_offzero.layer_stride + m_offzero.lo_w_out;
        memset(wo, 0, (size_t)m_offzero.cfg.d_model * m_offzero.cfg.d_model * sizeof(float));
    }
    double *grad2 = (double *)calloc(m_offzero.n_params, sizeof(double));
    double l_offzero = run_loss(&m_offzero, toks, 8u, grad2);
    free(grad2);
    printf("fmatrix identity: gate0 loss=%.9f zero-wout control=%.9f\n",
           l_on, l_offzero);
    CHECK(fabs(l_on - l_offzero) < 1e-5,
          "zero gate reproduces the removed-output-projection loss");
    CHECK(l_on == l_offzero,
          "zero gate reproduces the removed-output-projection loss bit-for-bit");

    /* Finite-difference check of the live gate gradient. */
    const size_t gi = m_on.off_layers + m_on.lo_fmatrix_gate +
                      (size_t)block * m_on.layer_stride;
    const double h = 1e-3;
    double orig = (double)m_on.params[gi];
    m_on.params[gi] = (float)(orig + h);
    double lp = run_loss(&m_on, toks, 8u, NULL);
    m_on.params[gi] = (float)(orig - h);
    double lm = run_loss(&m_on, toks, 8u, NULL);
    m_on.params[gi] = (float)orig;
    double fd = (lp - lm) / (2.0 * h);
    double an = grad[gi];
    printf("live fmatrix gate fd: analytic=%.6e fd=%.6e\n", an, fd);
    CHECK(fabs(fd - an) <= 2e-2 + 2e-2 * fabs(fd),
          "live fmatrix gate gradient matches finite difference");

    /* Even power degenerates to the identity mapping. */
    {
        float x[5] = { 0.25f, -0.5f, 0.75f, 1.0f, -0.125f }, y[5];
        CHECK(wubu_fmatrix_mix_fwd(x, 0.5f, 2u, y, 1u, 5u) == 0,
              "even power fwd ok");
        for (size_t i = 0; i < 5u; i++)
            CHECK(fabsf(y[i] - 0.5f * x[i]) < 1e-7f,
                  "even F-matrix power is the identity times the gate");
    }

    free(grad);
    wubu_free(&m_on);
    wubu_free(&m_off);
    wubu_free(&m_offzero);
}

static int write_legacy_ckpt(const char *src, const char *dst)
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
        int drop = (klen == (uint32_t)strlen("fmatrix_mix") &&
                    memcmp(key, "fmatrix_mix", klen) == 0) ||
                   (klen == (uint32_t)strlen("fmatrix_mix_block") &&
                    memcmp(key, "fmatrix_mix_block", klen) == 0) ||
                   (klen == (uint32_t)strlen("fmatrix_mix_power") &&
                    memcmp(key, "fmatrix_mix_power", klen) == 0) ||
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

static void test_legacy_checkpoint_defaults_off(void)
{
    WuBuConfig cfg = fmatrix_test_cfg(WUBU_FMATRIX_MIX_OFF, 0u);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 11u) == 0, "init legacy-base model");
    char path[256], lpath[256];
    snprintf(path, sizeof(path), "/tmp/wubu_fmatrix_legacy_%ld.wubu", (long)getpid());
    snprintf(lpath, sizeof(lpath), "/tmp/wubu_fmatrix_legacy_stripped_%ld.wubu", (long)getpid());
    CHECK(wubu_save(&m, path, false) == 0, "save legacy-base checkpoint");
    wubu_free(&m);

    int lrc = write_legacy_ckpt(path, lpath);
    CHECK(lrc == 0, "legacy checkpoint rebuilt without fmatrix KV");
    if (lrc == 0) {
        WuBuModel lg;
        memset(&lg, 0, sizeof(lg));
        int rc = wubu_load(&lg, lpath);
        CHECK(rc == 0, "legacy checkpoint (no fmatrix KV) loads");
        if (rc == 0) {
            CHECK(lg.cfg.fmatrix_mix == WUBU_FMATRIX_MIX_OFF,
                  "legacy checkpoint keeps the F-matrix butterfly off");
            CHECK(lg.lo_fmatrix_gate != SIZE_MAX,
                  "legacy checkpoint keeps the uniform gate slot layout");
            if (lg.lo_fmatrix_gate != SIZE_MAX) {
                CHECK(lg.params[lg.off_layers + lg.lo_fmatrix_gate] == 0.0f,
                      "legacy checkpoint gate slot is zero");
            }
            wubu_free(&lg);
        }
    }
    unlink(path);
    unlink(lpath);
}

static void test_power_zero(void)
{
    /* F^0 is the identity mapping; the config value 0 must survive wubu_init
     * instead of being rewritten to the default power 1. */
    float m0[4];
    wubu_fmatrix_mix_matrix(0u, m0);
    CHECK(m0[0] == 1.0f && m0[1] == 0.0f && m0[2] == 0.0f && m0[3] == 1.0f,
          "F^0 is the identity matrix");
    WuBuConfig cfg = fmatrix_test_cfg(WUBU_FMATRIX_MIX_ON, 1u);
    cfg.fmatrix_mix_power = 0u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 5u) == 0, "init power-0 model");
    CHECK(m.cfg.fmatrix_mix_power == 0u,
          "power 0 is preserved through init (identity, not default 1)");
    if (m.cfg.fmatrix_mix_power == 0u) {
        const uint8_t toks[9] = { 65, 66, 67, 68, 69, 70, 71, 72, 73 };
        double l0 = run_loss(&m, toks, 8u, NULL);
        CHECK(isfinite(l0), "power-0 live forward finite");
    }
    wubu_free(&m);
}

static char *read_text_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)n + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    buf[got] = '\0';
    return buf;
}

static void test_source_contracts(void)
{
    /* The CLI must accept --fmatrix-mix-power 0: the value 0 is the identity
     * power, so it cannot double as the unset sentinel. */
    char *main_src = read_text_file("src/wubu_main.c");
    CHECK(main_src != NULL, "read src/wubu_main.c");
    if (main_src) {
        CHECK(strstr(main_src, "fmatrix_mix_power_cli > 0u") == NULL,
              "CLI does not treat fmatrix power 0 as unset");
        CHECK(strstr(main_src, "has_fmatrix_mix_power") != NULL,
              "CLI tracks whether --fmatrix-mix-power was given");
        free(main_src);
    }

    /* The CUDA fmatrix path runs on the host between kernel launches, so the
     * gate scalar must be staged from device memory instead of dereferencing
     * the cudaMalloc'd d_params array on the host. */
    char *cu_src = read_text_file("src/wubu_gpu_kernels.cu");
    CHECK(cu_src != NULL, "read src/wubu_gpu_kernels.cu");
    if (cu_src) {
        CHECK(strstr(cu_src, "const float fm_gate = tr->d_params[") == NULL,
              "CUDA fmatrix gate is not host-dereferenced from device params");
        const char *needle =
            "cudaMemcpy(&fm_gate, tr->d_params + base + tr->lo_fmatrix_gate";
        size_t copies = 0;
        const char *p = cu_src;
        while ((p = strstr(p, needle)) != NULL) {
            copies++;
            p += strlen(needle);
        }
        CHECK(copies >= 2u,
              "CUDA fmatrix gate is copied device-to-host before forward and backward launches");
        free(cu_src);
    }
}

static void test_checkpoint_roundtrip(void)
{
    WuBuConfig cfg = fmatrix_test_cfg(WUBU_FMATRIX_MIX_ON, 1u);
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 7u) == 0, "init model for checkpoint roundtrip");
    for (size_t l = 0; l < m.cfg.n_layers; l++) {
        float *g = m.params + m.off_layers + l * m.layer_stride + m.lo_fmatrix_gate;
        *g = 0.375f;
    }
    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubu_fmatrix_mix_%ld.wubu", (long)getpid());
    CHECK(wubu_save(&m, path, false) == 0, "save fmatrix checkpoint");
    WuBuModel loaded;
    memset(&loaded, 0, sizeof(loaded));
    int rc = wubu_load(&loaded, path);
    CHECK(rc == 0, "load fmatrix checkpoint");
    if (rc == 0) {
        CHECK(loaded.cfg.fmatrix_mix == WUBU_FMATRIX_MIX_ON,
              "fmatrix_mix flag serialized");
        CHECK(loaded.cfg.fmatrix_mix_block == 1u,
              "fmatrix_mix_block serialized");
        CHECK(loaded.cfg.fmatrix_mix_power == 1u,
              "fmatrix_mix_power serialized");
        CHECK(loaded.n_params == m.n_params, "param count preserved");
        CHECK(loaded.lo_fmatrix_gate == m.lo_fmatrix_gate,
              "fmatrix gate offset preserved");
        const float *g = loaded.params + loaded.off_layers + loaded.lo_fmatrix_gate;
        CHECK(fabsf(*g - 0.375f) < 1e-7f, "fmatrix gate round-trips");
        wubu_free(&loaded);
    }
    unlink(path);
    wubu_free(&m);
}

int main(void)
{
    test_matrix_algebra();
    test_butterfly_gradients();
    test_live_wiring();
    test_power_zero();
    test_source_contracts();
    test_checkpoint_roundtrip();
    test_legacy_checkpoint_defaults_off();
    printf("pass=%d fail=%d\n", tests_run, tests_failed);
    return tests_failed == 0 ? 0 : 1;
}
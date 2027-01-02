/*
 * test_entail_cone.c -- deterministic regression test for the GAP-D030
 * Poincare entailment-cone auxiliary loss.
 *
 * Covers the WuBuMath wubu_entail2 contract:
 *   - aperture in (0, pi/2] for interior parents
 *   - inward child is entailed, far off-axis child is not
 *   - loss for the entailed child is lower than the off-axis child
 *   - analytic gradients match central finite differences
 *   - parent/child spans are recovered from document structure
 *   - the config default is enabled and the live trainer's aux loss is active
 */
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
        }                                                                      \
    } while (0)

static void test_contract(void)
{
    enum { D = 8 };
    float parent[D], inward[D], offaxis[D];
    memset(parent, 0, sizeof(parent));
    memset(inward, 0, sizeof(inward));
    memset(offaxis, 0, sizeof(offaxis));
    parent[0] = 0.4f;          /* norm 0.4 */
    inward[0] = 0.16f;         /* 0.4 * parent, straight inward */
    offaxis[1] = 0.4f;         /* orthogonal direction at the same norm */
    const double c = 1.0;

    double ap = wubu_entail_cone_aperture_f64(c, parent, D);
    CHECK(ap > 0.0 && ap <= 1.57079632679489661923,
          "aperture out of (0, pi/2]: %.9f", ap);
    CHECK(wubu_entail_cone_entailed_f64(c, 0.0, parent, inward, D) == 1,
          "inward child must be entailed");
    CHECK(wubu_entail_cone_entailed_f64(c, 0.0, parent, offaxis, D) == 0,
          "far off-axis child must not be entailed");
    CHECK(wubu_entail_cone_entailed_f64(c, 0.5, parent, inward, D) == 1,
          "inward child must be entailed at explicit aperture 0.5");
    CHECK(wubu_entail_cone_entailed_f64(c, 0.5, parent, offaxis, D) == 0,
          "off-axis child must not be entailed at explicit aperture 0.5");

    /* The reported aperture must be the same half-angle the automatic gate
     * enforces: feeding aperture() back into the predicate must reproduce the
     * auto-aperture decision for every child angle. */
    {
        enum { NS = 64 };
        int mismatches = 0;
        for (int k = 0; k < NS; k++) {
            double ang = (1.57079632679489661923 * (double)k) / (double)(NS - 1);
            float child[D];
            memset(child, 0, sizeof(child));
            child[0] = (float)(0.30 * cos(ang));
            child[1] = (float)(0.30 * sin(ang));
            int auto_g = wubu_entail_cone_entailed_f64(c, 0.0, parent, child, D);
            int manual_g = wubu_entail_cone_entailed_f64(c, ap, parent, child, D);
            if (auto_g != manual_g) mismatches++;
        }
        CHECK(mismatches == 0,
              "aperture() %.9f disagrees with auto gate in %d/%d angles",
              ap, mismatches, NS);
    }

    /* Boundary: child placed exactly at angle = aperture() is entailed, and a
     * child just outside that angle is not. */
    {
        float inside[D], outside[D];
        double a_in = 0.95 * ap, a_out = 1.05 * ap;
        double alpha_in = 3.14159265358979323846 - 2.0 * a_in;
        double alpha_out = 3.14159265358979323846 - 2.0 * a_out;
        memset(inside, 0, sizeof(inside));
        memset(outside, 0, sizeof(outside));
        inside[0] = (float)(0.4 * cos(alpha_in));
        inside[1] = (float)(0.4 * sin(alpha_in));
        outside[0] = (float)(0.4 * cos(alpha_out));
        outside[1] = (float)(0.4 * sin(alpha_out));
        CHECK(wubu_entail_cone_entailed_f64(c, ap, parent, inside, D) == 1,
              "child at 0.95*aperture must be entailed");
        CHECK(wubu_entail_cone_entailed_f64(c, ap, parent, outside, D) == 0,
              "child at 1.05*aperture must not be entailed");
    }

    double l_in = wubu_entail_cone_pair_loss_grad(c, 0.0, D, parent, inward, NULL, NULL);
    double l_off = wubu_entail_cone_pair_loss_grad(c, 0.0, D, parent, offaxis, NULL, NULL);
    CHECK(l_in == 0.0, "entailed child loss must be zero (got %.9g)", l_in);
    CHECK(l_off > 0.0 && l_in < l_off,
          "entailed child loss %.9g must be lower than off-axis %.9g", l_in, l_off);
}

static void fd_check(double aperture, const char *label)
{
    enum { D = 4 };
    float parent[D] = { 0.30f, 0.12f, -0.05f, 0.03f };
    float child[D]  = { -0.10f, 0.28f, 0.06f, -0.02f };
    const double c = 1.0;
    float gp[D], gc[D];
    double base = wubu_entail_cone_pair_loss_grad(c, aperture, D, parent, child, gp, gc);
    CHECK(base > 0.0, "FD fixture (%s) must have a positive violation", label);
    const double h = 2e-3;
    double max_err_p = 0.0, max_err_c = 0.0;
    for (int i = 0; i < D; i++) {
        float p_plus[D], p_minus[D], c_plus[D], c_minus[D];
        memcpy(p_plus, parent, sizeof(parent));
        memcpy(p_minus, parent, sizeof(parent));
        memcpy(c_plus, child, sizeof(child));
        memcpy(c_minus, child, sizeof(child));
        p_plus[i] += (float)h;
        p_minus[i] -= (float)h;
        c_plus[i] += (float)h;
        c_minus[i] -= (float)h;
        double lp = wubu_entail_cone_pair_loss_grad(c, aperture, D, p_plus, child, NULL, NULL);
        double lm = wubu_entail_cone_pair_loss_grad(c, aperture, D, p_minus, child, NULL, NULL);
        double fd_p = (lp - lm) / (2.0 * h);
        double lcp = wubu_entail_cone_pair_loss_grad(c, aperture, D, parent, c_plus, NULL, NULL);
        double lcm = wubu_entail_cone_pair_loss_grad(c, aperture, D, parent, c_minus, NULL, NULL);
        double fd_c = (lcp - lcm) / (2.0 * h);
        double ep = fabs(fd_p - (double)gp[i]);
        double ec = fabs(fd_c - (double)gc[i]);
        if (ep > max_err_p) max_err_p = ep;
        if (ec > max_err_c) max_err_c = ec;
    }
    CHECK(max_err_p < 2e-2, "parent FD mismatch (%s) max_err=%.6g", label, max_err_p);
    CHECK(max_err_c < 2e-2, "child FD mismatch (%s) max_err=%.6g", label, max_err_c);
}

static void test_gradients(void)
{
    fd_check(0.35, "explicit aperture");
    /* aperture == 0 exercises the geometric auto-aperture term dL/dalpha. */
    fd_check(0.0, "auto aperture");
}

static void test_hierarchy_spans(void)
{
    const char *doc = "# Root\n## Child A\n  - item one\n  - item two\n## Child B\nplain line\n";
    uint32_t ps[16], pe[16], cs[16], ce[16];
    size_t np = wubu_hierarchy_span_pairs((const uint8_t *)doc, strlen(doc),
                                          ps, pe, cs, ce, 16u);
    CHECK(np >= 3u, "expected structured pairs, got %zu", np);
    int saw_root = 0, saw_item = 0;
    for (size_t i = 0; i < np; i++) {
        size_t pl = (size_t)(pe[i] - ps[i]);
        size_t cl = (size_t)(ce[i] - cs[i]);
        const char *p = doc + ps[i], *ch = doc + cs[i];
        if (pl >= 4u && memcmp(p, "Root", 4u) == 0 &&
            cl >= 7u && memcmp(ch, "Child A", 7u) == 0) saw_root = 1;
        if (pl >= 7u && memcmp(p, "Child A", 7u) == 0 &&
            cl >= 4u && memcmp(ch, "item", 4u) == 0) saw_item = 1;
    }
    CHECK(saw_root, "missing Root -> Child A hierarchy pair");
    CHECK(saw_item, "missing Child A -> item hierarchy pair");

    /* Structureless prose lines are not a parent/child hierarchy; pairing
     * them made the cone aux loss degrade the Gate AJ teacher. */
    const char *prose = "plain line one\nplain line two\nplain line three\n";
    uint32_t p2s[16], p2e[16], c2s[16], c2e[16];
    size_t np_prose = wubu_hierarchy_span_pairs((const uint8_t *)prose,
                                                strlen(prose), p2s, p2e,
                                                c2s, c2e, 16u);
    CHECK(np_prose == 0u, "prose lines must not produce hierarchy pairs (%zu)",
          np_prose);
}

static void test_span_support(void)
{
    const char *doc = "# Root\n## Child A\n  - item one\n  - item two\n## Child B\nplain line\n";
    size_t T = strlen(doc);
    enum { D = 8 };
    float *xf = (float *)malloc(T * D * sizeof(float));
    float *dxf = (float *)calloc(T * D, sizeof(float));
    if (!xf || !dxf) {
        free(xf); free(dxf);
        CHECK(0, "span-support allocation failed");
        return;
    }
    uint32_t rng = 12345u;
    for (size_t i = 0; i < T * D; i++) {
        rng = rng * 1664525u + 1013904223u;
        xf[i] = ((float)(rng >> 8) / (float)(1u << 24)) * 0.8f - 0.4f;
    }
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.entail_cone_weight = 1.0f;
    cfg.entail_cone_aperture = 0.2f;
    double loss = wubu_entail_cone_seq_loss_grad(&cfg, (const uint8_t *)doc, T, D,
                                                 xf, dxf, 1.0);
    CHECK(loss > 0.0, "span-support fixture must produce a positive cone loss");

    uint32_t ps[16], pe[16], cs[16], ce[16];
    size_t np = wubu_hierarchy_span_pairs((const uint8_t *)doc, T, ps, pe, cs, ce, 16u);
    int *mask = (int *)calloc(T, sizeof(int));
    if (!mask) { free(xf); free(dxf); CHECK(0, "mask alloc failed"); return; }
    for (size_t pi = 0; pi < np; pi++) {
        for (uint32_t t = ps[pi]; t < pe[pi]; t++) mask[t] = 1;
        for (uint32_t t = cs[pi]; t < ce[pi]; t++) mask[t] = 1;
    }
    double off = 0.0, on = 0.0;
    for (size_t t = 0; t < T; t++) {
        for (size_t j = 0; j < D; j++) {
            double g = fabs((double)dxf[t * D + j]);
            if (mask[t]) on += g; else off += g;
        }
    }
    CHECK(off == 0.0, "aux gradient leaked outside span rows (sum=%.9g)", off);
    CHECK(on > 0.0, "aux gradient is empty on span rows");

    memset(dxf, 0, T * D * sizeof(float));
    cfg.entail_cone_weight = 0.0f;
    double loss0 = wubu_entail_cone_seq_loss_grad(&cfg, (const uint8_t *)doc, T, D,
                                                  xf, dxf, 1.0);
    double leak0 = 0.0;
    for (size_t i = 0; i < T * D; i++) leak0 += fabs((double)dxf[i]);
    CHECK(loss0 == 0.0, "weight=0 cone loss must be zero (got %.9g)", loss0);
    CHECK(leak0 == 0.0, "weight=0 cone gradient must be zero (sum=%.9g)", leak0);

    free(mask);
    free(xf);
    free(dxf);
}

static void test_gradient_bound(void)
{
    /* The cone loss is direction-only, so its gradient diverges like
     * 1/||h|| and 1/||p-q||: near-coincident span means used to blow the pair
     * gradient to ~1e4-1e6 and spike the all-on raw byte trainer
     * (gn 3 -> 5e5 by step 180). The cap must bound the pair-gradient NORM
     * and cap=0 must disable it exactly. */
    enum { D = 8 };
    float par[D] = { 0.0063f, -0.0041f, 0.0022f, 0.0055f,
                     -0.0010f, 0.0031f, 0.0061f, -0.0052f };
    float ch[D]  = { 0.0064f, -0.0040f, 0.0023f, 0.0054f,
                     -0.0011f, 0.0030f, 0.0062f, -0.0051f };
    float gp[D], gq[D], gp_cap[D], gq_cap[D], gp_ref[D], gq_ref[D];
    const double cap = 10.0;
    double loss0 = wubu_entail_cone_pair_loss_grad_capped(
        1.0, 0.5, D, par, ch, gp, gq, 0.0);
    double norm0 = 0.0, norm_cap = 0.0;
    for (int i = 0; i < D; i++)
        norm0 += (double)gp[i] * (double)gp[i] + (double)gq[i] * (double)gq[i];
    norm0 = sqrt(norm0);
    CHECK(loss0 > 0.0, "pair fixture must violate the cone (loss=%.6g)", loss0);
    CHECK(norm0 > 4.0 * cap,
          "pair fixture must exercise the cap (uncapped norm=%.6g)", norm0);

    double loss_cap = wubu_entail_cone_pair_loss_grad_capped(
        1.0, 0.5, D, par, ch, gp_cap, gq_cap, cap);
    for (int i = 0; i < D; i++)
        norm_cap += (double)gp_cap[i] * (double)gp_cap[i] +
                    (double)gq_cap[i] * (double)gq_cap[i];
    norm_cap = sqrt(norm_cap);
    CHECK(loss_cap == loss0, "cap must not change the pair loss (%.9g vs %.9g)",
          loss_cap, loss0);
    CHECK(norm_cap <= cap * (1.0 + 1e-6),
          "capped pair gradient norm must be <= cap %.3g (got %.6g)",
          cap, norm_cap);
    CHECK(norm_cap < 0.5 * norm0,
          "cap must shrink the pair gradient norm (%.6g -> %.6g)",
          norm0, norm_cap);

    /* cap = 0 must reproduce the uncapped pair gradient bit-for-bit. */
    double loss_ref = wubu_entail_cone_pair_loss_grad(1.0, 0.5, D, par, ch,
                                                       gp_ref, gq_ref);
    double max_diff = 0.0;
    for (int i = 0; i < D; i++) {
        double dp = fabs((double)gp_ref[i] - (double)gp[i]);
        double dq = fabs((double)gq_ref[i] - (double)gq[i]);
        if (dp > max_diff) max_diff = dp;
        if (dq > max_diff) max_diff = dq;
    }
    CHECK(loss_ref == loss0, "cap=0 must match the uncapped reference loss");
    CHECK(max_diff == 0.0,
          "cap=0 must disable the cap exactly (max diff=%.6g)", max_diff);

    /* Sequence-level fixture: default cap shrinks the singular aux gradient
     * and keeps it finite. */
    const char *doc = "# Root\n## Child A\n  - item one\n";
    size_t T = strlen(doc);
    float *xf = (float *)malloc(T * D * sizeof(float));
    float *dxf = (float *)calloc(T * D, sizeof(float));
    if (!xf || !dxf) {
        free(xf); free(dxf);
        CHECK(0, "bound fixture allocation failed");
        return;
    }
    uint32_t rng = 777u;
    for (size_t i = 0; i < T * D; i++) {
        rng = rng * 1664525u + 1013904223u;
        double u = ((double)(rng >> 8) / (double)(1u << 24)) * 2.0 - 1.0;
        xf[i] = (float)(0.0063 * u);
    }
    for (size_t i = 0; i < T * D; i++) {
        rng = rng * 1664525u + 1013904223u;
        double u = ((double)(rng >> 8) / (double)(1u << 24)) * 2.0 - 1.0;
        xf[i] = (float)((double)xf[i] * (1.0 + 0.0042 * u));
    }

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.entail_cone_weight = 1.0f;
    cfg.entail_cone_aperture = 0.5f;
    CHECK(cfg.entail_cone_grad_cap > 0.0f,
          "entail cone grad cap must be ON by default (got %.9g)",
          (double)cfg.entail_cone_grad_cap);

    cfg.entail_cone_grad_cap = 0.0f;
    double loss_uncapped = wubu_entail_cone_seq_loss_grad(
        &cfg, (const uint8_t *)doc, T, D, xf, dxf, 1.0);
    double max_uncapped = 0.0;
    for (size_t i = 0; i < T * D; i++)
        if (fabs((double)dxf[i]) > max_uncapped) max_uncapped = fabs((double)dxf[i]);

    memset(dxf, 0, T * D * sizeof(float));
    cfg.entail_cone_grad_cap = 10.0f;
    double loss_capped = wubu_entail_cone_seq_loss_grad(
        &cfg, (const uint8_t *)doc, T, D, xf, dxf, 1.0);
    double max_capped = 0.0;
    int finite = 1;
    for (size_t i = 0; i < T * D; i++) {
        if (!isfinite(dxf[i])) finite = 0;
        if (fabs((double)dxf[i]) > max_capped) max_capped = fabs((double)dxf[i]);
    }
    CHECK(isfinite(loss_uncapped) && isfinite(loss_capped),
          "cone losses finite (%.9g / %.9g)", loss_uncapped, loss_capped);
    CHECK(finite, "capped cone gradient finite");
    CHECK(max_uncapped > 10.0,
          "uncapped singular gradient must be large (max=%.6g)", max_uncapped);
    CHECK(max_capped < max_uncapped,
          "cap must shrink the singular gradient (%.6g -> %.6g)",
          max_uncapped, max_capped);
    free(xf);
    free(dxf);
}

static void test_config_and_live_path(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    CHECK(cfg.entail_cone_weight > 0.0f, "entail cone weight must be ON by default");
    CHECK(cfg.entail_cone_aperture > 0.0f &&
          cfg.entail_cone_aperture <= 1.5707964f,
          "entail cone aperture default out of range");

    const char *doc = "# Root\n## Child A\n  - item one\n  - item two\n## Child B\nplain line\n";
    size_t n = strlen(doc);
    if (n < 3u) return;
    size_t T = n - 1u;
    if (T > (size_t)cfg.ctx_len) T = (size_t)cfg.ctx_len;
    if (T < 2u) return;

    WuBuModel m;
    if (wubu_init(&m, &cfg, 42u) != 0) {
        CHECK(0, "tiny model init failed");
        return;
    }
    double *grad_a = (double *)calloc(m.n_params, sizeof(double));
    double *grad_b = (double *)calloc(m.n_params, sizeof(double));
    double *grad_aux = (double *)calloc(m.n_params, sizeof(double));
    if (!grad_a || !grad_b || !grad_aux) {
        free(grad_a); free(grad_b); free(grad_aux);
        wubu_free(&m);
        CHECK(0, "gradient allocation failed");
        return;
    }
    m.cfg.entail_cone_weight = 0.0f;
    double loss_a = wubu_seq_forward_backward(&m, (const uint8_t *)doc, T, grad_a, NULL);
    double loss_b = wubu_seq_forward_backward(&m, (const uint8_t *)doc, T, grad_b, NULL);
    CHECK(isfinite(loss_a), "CE loss must be finite (got %.9g)", loss_a);
    CHECK(loss_a == loss_b, "baseline loss must be deterministic (%.9g vs %.9g)",
          loss_a, loss_b);
    double leak = 0.0;
    for (size_t i = 0; i < m.n_params; i++) {
        if (grad_a[i] != grad_b[i]) leak += fabs(grad_a[i] - grad_b[i]);
    }
    CHECK(leak == 0.0, "weight=0 must not perturb the baseline gradient (sum=%.9g)", leak);

    m.cfg.entail_cone_weight = 1.0f;
    m.cfg.entail_cone_aperture = 0.25f;
    double loss_aux = wubu_seq_forward_backward(&m, (const uint8_t *)doc, T, grad_aux, NULL);
    CHECK(isfinite(loss_aux), "aux loss must be finite (got %.9g)", loss_aux);
    CHECK(loss_aux > loss_a, "aux term must add loss (%.9g vs %.9g)", loss_aux, loss_a);
    double diff = 0.0;
    for (size_t i = 0; i < m.n_params; i++) {
        if (!isfinite(grad_aux[i])) {
            CHECK(0, "aux gradient non-finite at %zu", i);
            break;
        }
        diff += fabs(grad_aux[i] - grad_a[i]);
    }
    CHECK(diff > 0.0, "aux loss must change the gradient");
    free(grad_a);
    free(grad_b);
    free(grad_aux);
    wubu_free(&m);
}

static void test_checkpoint_roundtrip(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.entail_cone_weight = 0.37f;
    cfg.entail_cone_aperture = 0.23f;
    cfg.entail_cone_grad_cap = 7.5f;
    WuBuModel m;
    if (wubu_init(&m, &cfg, 7u) != 0) {
        CHECK(0, "roundtrip model init failed");
        return;
    }
    char path[] = "/tmp/test_entail_cone_ckpt_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) {
        wubu_free(&m);
        CHECK(0, "mkstemp failed");
        return;
    }
    close(fd);
    CHECK(wubu_save(&m, path, false) == 0, "checkpoint save failed");
    WuBuModel loaded;
    memset(&loaded, 0, sizeof(loaded));
    int rc = wubu_load(&loaded, path);
    CHECK(rc == 0, "checkpoint load failed (rc=%d)", rc);
    if (rc == 0) {
        CHECK(fabsf(loaded.cfg.entail_cone_weight - 0.37f) < 1e-6f,
              "entail_cone_weight did not persist (got %.9g)",
              (double)loaded.cfg.entail_cone_weight);
        CHECK(fabsf(loaded.cfg.entail_cone_aperture - 0.23f) < 1e-6f,
              "entail_cone_aperture did not persist (got %.9g)",
              (double)loaded.cfg.entail_cone_aperture);
        CHECK(fabsf(loaded.cfg.entail_cone_grad_cap - 7.5f) < 1e-6f,
              "entail_cone_grad_cap did not persist (got %.9g)",
              (double)loaded.cfg.entail_cone_grad_cap);
        wubu_free(&loaded);
    }
    unlink(path);
    wubu_free(&m);
}

static uint64_t ec_fnv1a_update(uint64_t h, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct {
    char     magic[8];
    uint32_t n_kv;
    uint32_t n_tensors;
    uint64_t step;
    uint64_t tokens_seen;
    double   best_val_bpc;
    double   last_train_loss;
    uint64_t fnv1a_checksum;
} EcCkptHdr;

static uint32_t ec_crc32c(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int k = 0; k < 8; k++)
            crc = (crc >> 1) ^ (0x82F63B78u & (uint32_t)-(int32_t)(crc & 1u));
    }
    return ~crc;
}

static int ec_rewrite_cfg_hash(const char *path, uint64_t new_hash)
{
    FILE *f = fopen(path, "r+b");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long fsz = ftell(f);
    if (fsz < (long)sizeof(EcCkptHdr)) { fclose(f); return -1; }
    rewind(f);
    uint8_t *raw = (uint8_t *)malloc((size_t)fsz);
    if (!raw) { fclose(f); return -1; }
    if (fread(raw, 1, (size_t)fsz, f) != (size_t)fsz) {
        free(raw); fclose(f); return -1;
    }
    EcCkptHdr hdr;
    memcpy(&hdr, raw, sizeof(hdr));
    uint8_t *payload = raw + sizeof(EcCkptHdr);
    size_t payload_len = (size_t)fsz - sizeof(EcCkptHdr);
    size_t pos = 0u;
    size_t cfg_val_off = SIZE_MAX;
    size_t section_val_off = SIZE_MAX;
    for (uint32_t i = 0u; i < hdr.n_kv; i++) {
        if (pos + 12u > payload_len) break;
        uint32_t klen = 0u, vtype = 0u, vlen = 0u;
        memcpy(&klen, payload + pos, 4u); pos += 4u;
        if (pos + (size_t)klen + 8u > payload_len) break;
        const char *key = (const char *)(payload + pos);
        pos += (size_t)klen;
        memcpy(&vtype, payload + pos, 4u); pos += 4u;
        memcpy(&vlen, payload + pos, 4u); pos += 4u;
        (void)vtype;
        if (pos + (size_t)vlen > payload_len) break;
        if (klen == 8u && memcmp(key, "cfg_hash", 8u) == 0 && vlen == 8u)
            cfg_val_off = pos;
        else if (klen == 13u && memcmp(key, "section_table", 13u) == 0 &&
                 vlen == 80u)
            section_val_off = pos;
        pos += (size_t)vlen;
    }
    if (cfg_val_off == SIZE_MAX) { free(raw); fclose(f); return -1; }
    memcpy(payload + cfg_val_off, &new_hash, 8u);
    /* Re-sign the KV-prefix section CRC (section_table.sections[0].crc32c is
     * at value offset 40) so the whole-file load still passes its CRC gate. */
    if (section_val_off != SIZE_MAX && section_val_off < cfg_val_off) {
        free(raw);
        fclose(f);
        return -1;
    }
    if (section_val_off != SIZE_MAX) {
        uint32_t kv_crc = ec_crc32c(payload, section_val_off);
        memcpy(payload + section_val_off + 40u, &kv_crc, 4u);
    }
    hdr.fnv1a_checksum = 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = ec_fnv1a_update(h, &hdr, sizeof(hdr));
    h = ec_fnv1a_update(h, payload, payload_len);
    hdr.fnv1a_checksum = h;
    memcpy(raw, &hdr, sizeof(hdr));
    rewind(f);
    int ok = (fwrite(raw, 1, (size_t)fsz, f) == (size_t)fsz);
    fclose(f);
    free(raw);
    return ok ? 0 : -1;
}

static void test_pre_cap_checkpoint_compat(void)
{
    /* A checkpoint saved before entail_cone_grad_cap joined the fingerprint
     * hashed only entail_cone_weight/aperture in the entail branch. With
     * non-default weight/aperture (like the roundtrip fixture) the current
     * fingerprint differs, so load must still accept the pre-cap hash. */
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.entail_cone_weight = 0.37f;
    cfg.entail_cone_aperture = 0.23f;
    cfg.entail_cone_grad_cap = 10.0f;
    WuBuModel m;
    if (wubu_init(&m, &cfg, 11u) != 0) {
        CHECK(0, "pre-cap model init failed");
        return;
    }
    cfg = m.cfg;
    char path[] = "/tmp/test_entail_cone_precap_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) { wubu_free(&m); CHECK(0, "mkstemp failed"); return; }
    close(fd);
    int saved = wubu_save(&m, path, false);
    wubu_free(&m);
    CHECK(saved == 0, "pre-cap checkpoint save failed");
    if (saved != 0) { unlink(path); return; }

    uint64_t new_fp = wubu_config_fingerprint(&cfg);
    uint64_t old_fp = wubu_config_fingerprint_pre_entail_cap(&cfg);
    CHECK(old_fp != new_fp,
          "pre-cap fingerprint must differ for non-default weight/aperture");
    CHECK(ec_rewrite_cfg_hash(path, old_fp) == 0, "cfg_hash rewrite failed");

    WuBuModel loaded;
    memset(&loaded, 0, sizeof(loaded));
    int rc = wubu_load(&loaded, path);
    CHECK(rc == 0, "pre-cap checkpoint must load (rc=%d)", rc);
    if (rc == 0) {
        CHECK(fabsf(loaded.cfg.entail_cone_weight - 0.37f) < 1e-6f,
              "pre-cap weight did not load (got %.9g)",
              (double)loaded.cfg.entail_cone_weight);
        CHECK(fabsf(loaded.cfg.entail_cone_aperture - 0.23f) < 1e-6f,
              "pre-cap aperture did not load (got %.9g)",
              (double)loaded.cfg.entail_cone_aperture);
        wubu_free(&loaded);
    }
    unlink(path);
}

int main(void)
{
    test_contract();
    test_gradients();
    test_hierarchy_spans();
    test_span_support();
    test_gradient_bound();
    test_config_and_live_path();
    test_checkpoint_roundtrip();
    test_pre_cap_checkpoint_compat();
    printf("RESULT pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
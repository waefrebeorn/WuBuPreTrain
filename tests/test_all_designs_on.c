/*
 * tests/test_all_designs_on.c -- runtime checks for the 2026-12-31 all-on
 * defaults: a design being flagged in WuBuConfig is not the same as being
 * exercised by the live model path.
 *
 * 1. Curvature-router FFN tail: the router has its own parameter block, so the
 *    last WUBU_CURV_ROUTER_PAD_ROWS SwiGLU channels of the dense FFN must
 *    receive gradients in training and must affect logits in the generate path.
 * 2. Huginn reports its effective state (tiny presets degrade it off).
 * 3. Shell-router runtime counters distinguish "flag on" from "table applied".
 * 4. Same-seed model init is bitwise deterministic.
 */
#include "wubu_model.h"
#include "wubu_ball_linsep.h"
#include "wubu_curv_router.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                 \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,    \
                    ##__VA_ARGS__);                                           \
        }                                                                     \
    } while (0)

static WuBuConfig ffn_tail_cfg(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.vocab_size = WUBU_MODEL_VOCAB;
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 8u;
    cfg.curv_moe_experts = 0u;  /* dense SwiGLU branch carries the old tail mask */
    cfg.curv_router = 2u;
    return cfg;
}

static void test_ffn_tail_grad(void)
{
    WuBuConfig cfg = ffn_tail_cfg();
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int rc = wubu_init(&m, &cfg, 0xC0FFEEULL);
    CHECK(rc == 0, "ffn tail model init (%d)", rc);
    if (rc != 0) return;

    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "grad alloc");
    if (!grad) { wubu_free(&m); return; }

    uint8_t toks[8];
    for (size_t i = 0u; i < 8u; i++) toks[i] = (uint8_t)(1u + i * 13u);
    double loss = wubu_seq_forward_backward(&m, toks, 8u, grad, NULL);
    CHECK(isfinite(loss), "ffn tail loss finite (%.6f)", loss);

    const size_t F = (size_t)cfg.d_ff;
    const size_t D = (size_t)cfg.d_model;
    const size_t pad = (size_t)WUBU_CURV_ROUTER_PAD_ROWS;
    const size_t layer0 = m.off_layers;
    double g_gate = 0.0, g_up = 0.0, g_down = 0.0;
    for (size_t k = F - pad; k < F; k++) {
        for (size_t j = 0u; j < D; j++) {
            g_gate += fabs(grad[layer0 + m.lo_w_gate + k * D + j]);
            g_up   += fabs(grad[layer0 + m.lo_w_up   + k * D + j]);
            g_down += fabs(grad[layer0 + m.lo_w_down + j * F + k]);
        }
    }
    CHECK(g_gate > 1e-12,
          "curv router must not mask last %zu SwiGLU gate rows (|grad|=%.3e)",
          pad, g_gate);
    CHECK(g_up > 1e-12,
          "curv router must not mask last %zu SwiGLU up rows (|grad|=%.3e)",
          pad, g_up);
    CHECK(g_down > 1e-12,
          "curv router must not mask last %zu SwiGLU down cols (|grad|=%.3e)",
          pad, g_down);

    free(grad);
    wubu_free(&m);
}

static void test_ffn_tail_forward(void)
{
    WuBuConfig cfg = ffn_tail_cfg();
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int rc = wubu_init(&m, &cfg, 0xBEEFULL);
    CHECK(rc == 0, "ffn tail generate model init (%d)", rc);
    if (rc != 0) return;

    WuBuModel m2 = m;
    float *params2 = (float *)malloc(m.n_params * sizeof(float));
    CHECK(params2 != NULL, "params clone alloc");
    if (!params2) { wubu_free(&m); return; }
    memcpy(params2, m.params, m.n_params * sizeof(float));
    m2.params = params2;

    const size_t F = (size_t)cfg.d_ff;
    const size_t D = (size_t)cfg.d_model;
    const size_t pad = (size_t)WUBU_CURV_ROUTER_PAD_ROWS;
    for (size_t j = 0u; j < D; j++)
        for (size_t k = F - pad; k < F; k++)
            params2[m.lo_w_down + j * F + k] += 1.0f;

    WuBuState s1, s2;
    CHECK(wubu_state_init(&s1, &m.cfg) == 0, "state init 1");
    CHECK(wubu_state_init(&s2, &m.cfg) == 0, "state init 2");
    float l1[WUBU_MODEL_MAX_VOCAB], l2[WUBU_MODEL_MAX_VOCAB];
    double max_diff = 0.0;
    for (size_t i = 0u; i < 4u; i++) {
        uint8_t tok = (uint8_t)(7u + i);
        wubu_step_token(&m, &s1, tok, l1);
        wubu_step_token(&m2, &s2, tok, l2);
        for (size_t v = 0u; v < (size_t)cfg.vocab_size; v++) {
            double d = fabs((double)l1[v] - (double)l2[v]);
            if (d > max_diff) max_diff = d;
        }
    }
    CHECK(max_diff > 1e-9,
          "curv router must not zero last %zu SwiGLU channels in generate "
          "path (max_diff=%.3e)", pad, max_diff);

    wubu_state_free(&s1);
    wubu_state_free(&s2);
    free(params2);
    wubu_free(&m);
}

static void test_huginn_reported(void)
{
    WuBuConfig tiny = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int rc = wubu_init(&m, &tiny, 1u);
    CHECK(rc == 0, "tiny huginn model init (%d)", rc);
    if (rc == 0) {
        CHECK(m.cfg.huginn == 0u, "tiny preset degrades huginn off");
        CHECK(m.huginn_active == 0u, "effective huginn state reported off");
        wubu_free(&m);
    }

    WuBuConfig base = wubu_preset(WUBU_SCALE_BASE);
    WuBuModel mb;
    memset(&mb, 0, sizeof(mb));
    rc = wubu_init(&mb, &base, 1u);
    CHECK(rc == 0, "base huginn model init (%d)", rc);
    if (rc == 0) {
        CHECK(mb.cfg.huginn == 1u, "base preset keeps huginn on");
        CHECK(mb.huginn_active == 1u, "effective huginn state reported on");
        wubu_free(&mb);
    }
}

static size_t router_corpus(uint8_t *buf, size_t cap)
{
    static const char *chunk =
        "WuBu nested Poincare ball shell router scores 0123456789 digits, "
        "UPPER lower MiXeD letters, and punctuation! line breaks and\ttabs\n";
    size_t n = 0u, clen = strlen(chunk);
    while (n + 1u < cap) {
        size_t take = (n + clen < cap) ? clen : (cap - 1u - n);
        memcpy(buf + n, chunk, take);
        n += take;
    }
    buf[n] = '\0';
    return n;
}

static void test_shell_router_counted(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    CHECK(cfg.shell_router == 1u, "shell router flag on by default in preset");
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int rc = wubu_init(&m, &cfg, 0x5EEDULL);
    CHECK(rc == 0, "shell router model init (%d)", rc);
    if (rc != 0) return;

    WuBuState st;
    CHECK(wubu_state_init(&st, &cfg) == 0, "shell router state init");
    float logits[WUBU_MODEL_MAX_VOCAB];

    wubu_model_shell_router_reset_counters();
    wubu_step_token(&m, &st, 'a', logits);
    CHECK(wubu_model_shell_router_hits() == 0u,
          "no fitted table -> no router hits");
    CHECK(wubu_model_shell_router_skips() > 0u,
          "enabled router without a table is counted as a skip (skips=%llu)",
          (unsigned long long)wubu_model_shell_router_skips());

    uint8_t corpus[2048];
    size_t len = router_corpus(corpus, sizeof(corpus));
    WuBuBallLinsep bl;
    int fit_rc = wubu_shell_router_fit(&m, corpus, len, 512u, &bl);
    CHECK(fit_rc == 0, "fit shell router from text (%d)", fit_rc);
    if (fit_rc == 0) {
        wubu_state_free(&st);
        CHECK(wubu_state_init(&st, &cfg) == 0, "shell router state reinit");
        CHECK(wubu_state_install_shell_router(&st, &bl) == 0,
              "install fitted router into live state");
        wubu_model_shell_router_reset_counters();
        wubu_step_token(&m, &st, 'a', logits);
        CHECK(wubu_model_shell_router_hits() > 0u,
              "installed table is applied on the live path (hits=%llu)",
              (unsigned long long)wubu_model_shell_router_hits());
        CHECK(wubu_model_shell_router_skips() == 0u,
              "installed table leaves no skips");
        wubu_ball_linsep_free(&bl);
    }
    wubu_state_free(&st);
    wubu_free(&m);
}

static void test_init_deterministic(void)
{
    WuBuConfig cfg = ffn_tail_cfg();
    WuBuModel a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    CHECK(wubu_init(&a, &cfg, 77u) == 0, "deterministic init a");
    CHECK(wubu_init(&b, &cfg, 77u) == 0, "deterministic init b");
    CHECK(a.n_params == b.n_params &&
          memcmp(a.params, b.params, a.n_params * sizeof(float)) == 0,
          "same-seed init is bitwise deterministic including nest rotation");
    wubu_free(&a);
    wubu_free(&b);
}


/* 5. All-designs resume migration must actually turn every design on.
 *    A checkpoint saved with the later designs off (ball hops, entailment
 *    cone, ball flow matching, EuclidParam) and with n_loops=1 (which forces
 *    Huginn off) used to reload through wubu_load_with_all_designs() with
 *    those designs still off while printing "migrated ... all WuBu designs on". */
static void test_resume_migration_all_on(void)
{
    const char *path = "/tmp/wubu_all_designs_migration_test.wubu";
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 3u;
    cfg.n_loops = 1u;
    cfg.huginn = 0u;
    cfg.ball_hops = 0u;
    cfg.ball_hop_window = 0u;
    cfg.ball_hop_tau = 0.0f;
    cfg.ball_hop_geo = 0.0f;
    cfg.entail_cone_weight = 0.0f;
    cfg.entail_cone_aperture = 0.0f;
    cfg.ball_flow_weight = 0.0f;
    cfg.ball_flow_steps = 0u;
    cfg.euclidparam_embed = 0u;
    cfg.euclidparam_readout = 0u;
    cfg.mobius_proj = 0u;
    cfg.einstein_readout = 0u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 3u) == 0, "migration fixture init");
    CHECK(wubu_save(&m, path, false) == 0, "migration fixture save");
    wubu_free(&m);

    WuBuModel r;
    memset(&r, 0, sizeof(r));
    CHECK(wubu_load_with_all_designs(&r, path) == 0, "all-designs resume load");
    const WuBuConfig def = wubu_preset(WUBU_SCALE_BASE);
    CHECK(r.cfg.ball_hops == def.ball_hops && r.cfg.ball_hops > 0u,
          "resume migration enables ball_hops (got %u)", r.cfg.ball_hops);
    CHECK(r.cfg.ball_hop_window > 0u, "resume migration restores ball_hop_window");
    CHECK(r.cfg.entail_cone_weight > 0.0f,
          "resume migration enables entail_cone_weight (got %.4f)", (double)r.cfg.entail_cone_weight);
    CHECK(r.cfg.entail_cone_aperture > 0.0f, "resume migration restores entail_cone_aperture");
    CHECK(r.cfg.ball_flow_weight > 0.0f,
          "resume migration enables ball_flow_weight (got %.4f)", (double)r.cfg.ball_flow_weight);
    CHECK(r.cfg.ball_flow_steps >= 1u, "resume migration restores ball_flow_steps");
    CHECK(r.cfg.euclidparam_embed == 1u && r.cfg.euclidparam_readout == 1u,
          "resume migration enables EuclidParam embed/readout (got %u/%u)",
          r.cfg.euclidparam_embed, r.cfg.euclidparam_readout);
    CHECK(r.cfg.mobius_proj == 1u && r.cfg.einstein_readout == 1u,
          "resume migration keeps Mobius projection and Einstein readout on (got %u/%u)",
          r.cfg.mobius_proj, r.cfg.einstein_readout);
    CHECK(r.cfg.n_loops >= 2u && r.cfg.huginn == 1u,
          "resume migration enables Huginn with n_loops>=2 (loops=%u huginn=%u)",
          r.cfg.n_loops, r.cfg.huginn);
    wubu_free(&r);
    remove(path);
}


/* 6. Lorentz readout must run under the all-on geodesic shared decoding.
 *    geodesic_decode removes lm_head (off_lm_w == SIZE_MAX) and the Lorentz
 *    branch used to require off_lm_w, so lorentz_readout=1 was inert. */
static double lorentz_probe_loss(int lorentz, double *mix_grad, double *emb_grad)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2u; cfg.d_model = 32u; cfg.n_heads = 4u; cfg.d_ff = 64u; cfg.ctx_len = 16u;
    cfg.huginn = 0u; cfg.n_loops = 1u;
    cfg.geodesic_decode = 1u;
    cfg.lorentz_readout = lorentz ? 1u : 0u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 42u) != 0) return NAN;
    uint8_t tok[12] = {'a','b','c','d','e','f','g','h','i','j','k','l'};
    double *g = (double *)calloc(m.n_params, sizeof(double));
    double loss = wubu_seq_forward_backward(&m, tok, 12u, g, NULL);
    if (mix_grad) *mix_grad = (m.off_lorentz_mix != SIZE_MAX) ? g[m.off_lorentz_mix] : 0.0;
    if (emb_grad) {
        const double eps = 1e-3;
        size_t idx = m.off_emb + 3u * cfg.d_model + 5u;
        float save = m.params[idx];
        m.params[idx] = save + (float)eps;
        double lp = wubu_seq_forward_backward(&m, tok, 12u, NULL, NULL);
        m.params[idx] = save - (float)eps;
        double lm = wubu_seq_forward_backward(&m, tok, 12u, NULL, NULL);
        m.params[idx] = save;
        double fd = (lp - lm) / (2.0 * eps);
        emb_grad[0] = g[idx];
        emb_grad[1] = fd;
    }
    free(g);
    wubu_free(&m);
    return loss;
}

static void test_lorentz_under_geodesic(void)
{
    double mix_on = 0.0, eg[2] = {0.0, 0.0};
    double on = lorentz_probe_loss(1, &mix_on, eg);
    double off = lorentz_probe_loss(0, NULL, NULL);
    CHECK(isfinite(on) && isfinite(off) && fabs(on - off) > 1e-6,
          "lorentz_readout changes the loss under geodesic decode (on=%.9f off=%.9f)", on, off);
    CHECK(mix_on != 0.0, "lorentz mix scalar receives a gradient under geodesic decode (got %.3e)", mix_on);
    double rel = fabs(eg[0] - eg[1]) / fmax(1e-6, fabs(eg[0]) + fabs(eg[1]));
    CHECK(rel < 1e-2, "shared-table Lorentz embedding gradient matches FD (analytic=%.6e fd=%.6e rel=%.3e)",
          eg[0], eg[1], rel);
}

static void test_curv_moe_hidden(void)
{
    WuBuConfig cfg = ffn_tail_cfg();
    cfg.curv_moe_experts = 4u;
    cfg.curv_moe_topk = 2u;
    cfg.curv_moe_hidden = 8u;
    cfg.d_ff = 4u * 8u;
    cfg.curv_router = 0u;

    WuBuConfig bad = cfg;
    bad.d_ff = 16u;
    CHECK(wubu_validate_config(&bad, NULL, 0u) != 0,
          "curv_moe_hidden mismatch must fail validation");

    WuBuModel badm;
    memset(&badm, 0, sizeof(badm));
    CHECK(wubu_init(&badm, &bad, 0xC0FFEEULL) != 0,
          "wubu_init must reject d_ff != E*hidden");

    /* Validation must catch an implied-width layout (hidden==0) whose d_ff
     * cannot be split into E equal experts instead of failing in wubu_init. */
    WuBuConfig indiv = cfg;
    indiv.curv_moe_experts = 3u;
    indiv.curv_moe_hidden = 0u;
    indiv.d_ff = 32u;
    CHECK(wubu_validate_config(&indiv, NULL, 0u) != 0,
          "d_ff not divisible by curv_moe_experts must fail validation");

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int rc = wubu_init(&m, &cfg, 0xC0FFEEULL);
    CHECK(rc == 0, "curv_moe_hidden model init (%d)", rc);
    if (rc != 0) return;

    /* The per-expert width must survive a checkpoint round trip: if the KV is
     * dropped the reload silently falls back to d_ff/E and this fails. */
    const char *ckpt = "/tmp/wubu_curv_moe_hidden_ckpt.wubu";
    CHECK(wubu_save(&m, ckpt, false) == 0, "curv_moe_hidden checkpoint save");
    WuBuModel r;
    memset(&r, 0, sizeof(r));
    int lrc = wubu_load(&r, ckpt);
    CHECK(lrc == 0, "curv_moe_hidden checkpoint load (%d)", lrc);
    if (lrc == 0) {
        CHECK(r.cfg.curv_moe_hidden == 8u,
              "curv_moe_hidden checkpoint KV round-trip (got %u)", r.cfg.curv_moe_hidden);
        CHECK(r.cfg.curv_moe_experts == 4u && r.n_params == m.n_params,
              "curv_moe_hidden checkpoint keeps the layout (E=%u params=%zu vs %zu)",
              r.cfg.curv_moe_experts, r.n_params, m.n_params);
        wubu_free(&r);
        memset(&r, 0, sizeof(r));
        CHECK(wubu_load_with_all_designs(&r, ckpt) == 0,
              "curv_moe_hidden all-designs resume load");
        CHECK(r.cfg.curv_moe_experts == 4u && r.cfg.curv_moe_topk == 2u &&
              r.cfg.curv_moe_hidden == 8u,
              "all-designs resume preserves curv_moe E/topk/hidden (E=%u topk=%u hidden=%u)",
              r.cfg.curv_moe_experts, r.cfg.curv_moe_topk, r.cfg.curv_moe_hidden);
        wubu_free(&r);
    }
    remove(ckpt);

    WuBuConfig implied = cfg;
    implied.curv_moe_hidden = 0u;
    WuBuModel m2;
    memset(&m2, 0, sizeof(m2));
    rc = wubu_init(&m2, &implied, 0xC0FFEEULL);
    CHECK(rc == 0, "curv_moe implied-width init (%d)", rc);
    if (rc == 0) {
        CHECK(m.n_params == m2.n_params, "hidden width yields the same layout (%zu vs %zu)",
              m.n_params, m2.n_params);
        wubu_free(&m2);
    }

    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "curv_moe_hidden grad alloc");
    if (grad) {
        uint8_t toks[8];
        for (size_t i = 0u; i < 8u; i++) toks[i] = (uint8_t)(1u + i * 13u);
        double loss = wubu_seq_forward_backward(&m, toks, 8u, grad, NULL);
        CHECK(isfinite(loss), "curv_moe_hidden loss finite (%.6f)", loss);
        double g_proto = 0.0;
        if (m.lo_moe_proto != SIZE_MAX) {
            for (size_t i = 0u; i < (size_t)cfg.curv_moe_experts * cfg.d_model; i++)
                g_proto += fabs(grad[m.off_layers + m.lo_moe_proto + i]);
        }
        CHECK(g_proto > 0.0, "curv_moe_hidden router prototypes receive gradient (%.3e)", g_proto);
        free(grad);
    }
    wubu_free(&m);
}

int main(void)
{
    test_ffn_tail_grad();
    test_ffn_tail_forward();
    test_huginn_reported();
    test_shell_router_counted();
    test_init_deterministic();
    test_resume_migration_all_on();
    test_lorentz_under_geodesic();
    test_curv_moe_hidden();
    printf("test_all_designs_on: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

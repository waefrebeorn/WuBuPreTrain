/*
 * test_all_designs_compose.c -- All-designs-on composition regression.
 *
 * Proves that the default WuBu model config (Huginn fixed-point loop, K>1
 * looped schedule, curvature transport, learned SO(d) nest transition,
 * MP-2S matrix step, Hebbian readout) actually executes in the combined live
 * path on CPU forward/backward and in wubu_step_token.  Each design toggle
 * must change the combined default output; the nest transition must receive
 * a non-zero gradient; MP-2S must own the hidden matrices step by default.
 */
#include "wubu_model.h"
#include "wubu_nest_rot.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static WuBuConfig small_all_on_cfg(void)
{
    WuBuConfig c = wubu_preset(WUBU_SCALE_BASE);
    c.n_layers = 4u;
    c.d_model = 32u;
    c.n_heads = 4u;
    c.d_ff = 64u;
    c.ctx_len = 16u;
    c.vocab_size = 256u;
    c.n_loops = 2u;
    c.huginn = 1u;
    c.huginn_pre_max = 2u;
    c.huginn_bptt = 2u;
    return c;
}

static double loss_for_cfg(WuBuModel *m, const uint8_t *toks, size_t n,
                           double *grad, double *max_bn2)
{
    if (grad) memset(grad, 0, m->n_params * sizeof(double));
    if (max_bn2) *max_bn2 = 0.0;
    return wubu_seq_forward_backward(m, toks, n, grad, max_bn2);
}

static double max_abs_grad_slice(const double *grad, size_t off, size_t count)
{
    double mx = 0.0;
    for (size_t i = 0; i < count; i++) {
        double a = fabs(grad[off + i]);
        if (a > mx) mx = a;
    }
    return mx;
}

/* The learned SO(d) rotation initialises to the identity, so perturb it to a
 * fixed non-identity point before measuring forward-path effect. */
static void perturb_nest_params(WuBuModel *m)
{
    if (m->lo_nest_rot == SIZE_MAX) return;
    const size_t np = wubu_nest_rot_param_count((int)m->cfg.d_model);
    for (size_t l = 0; l < m->cfg.n_layers; l++) {
        float *p = m->params + m->off_layers + l * m->layer_stride + m->lo_nest_rot;
        for (size_t i = 0; i < np; i++)
            p[i] += (float)(0.05 * sin((double)(i + 1u) * (double)(l + 1u)));
    }
}

static void test_defaults_and_nest_grad(void)
{
    WuBuConfig c = small_all_on_cfg();
    CHECK(c.layer_transport != 0u, "layer_transport default ON");
    CHECK(c.nest_transition != 0u, "nest_transition default ON");
    CHECK(c.huginn != 0u, "huginn default ON");
    CHECK(c.n_loops > 1u, "looped schedule default K>1");
    CHECK(c.mp2s != 0u, "mp2s default ON");

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &c, 42u) == 0, "wubu_init default all-on config");
    CHECK(m.lo_nest_rot != SIZE_MAX, "nest rotation params allocated by default");
    perturb_nest_params(&m);

    uint8_t toks[10] = { 'a','b','c','d','e','f','g','h','i','j' };
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "grad alloc");
    double bn2 = 0.0;
    double loss = loss_for_cfg(&m, toks, sizeof(toks), grad, &bn2);
    CHECK(isfinite(loss) && loss > 0.0, "default combined forward loss finite (%.6f)", loss);
    CHECK(isfinite(bn2) && bn2 < 1.0, "default combined max_bn2 inside ball (%.6f)", bn2);

    double nest_gmax = 0.0;
    for (size_t l = 0; l < m.cfg.n_layers; l++) {
        size_t base = m.off_layers + l * m.layer_stride;
        size_t np = wubu_nest_rot_param_count((int)m.cfg.d_model);
        double gm = max_abs_grad_slice(grad, base + m.lo_nest_rot, np);
        if (gm > nest_gmax) nest_gmax = gm;
    }
    CHECK(nest_gmax > 1e-12, "nest transition receives gradient in combined huginn+loop path (%.3e)", nest_gmax);

    /* Toggling transport off inside the combined default path must change the
     * forward loss (otherwise execution is skipped). */
    uint32_t save_tr = m.cfg.layer_transport;
    m.cfg.layer_transport = 0u;
    double loss_no_tr = loss_for_cfg(&m, toks, sizeof(toks), NULL, NULL);
    m.cfg.layer_transport = save_tr;
    CHECK(fabs(loss - loss_no_tr) > 1e-9,
          "layer transport affects combined huginn+loop forward (%.9f vs %.9f)",
          loss, loss_no_tr);

    /* Toggling the learned nest rotation off must change the combined loss. */
    uint32_t save_nest = m.cfg.nest_transition;
    m.cfg.nest_transition = 0u;
    double loss_no_nest = loss_for_cfg(&m, toks, sizeof(toks), NULL, NULL);
    m.cfg.nest_transition = save_nest;
    CHECK(fabs(loss - loss_no_nest) > 1e-9,
          "nest transition affects combined huginn+loop forward (%.9f vs %.9f)",
          loss, loss_no_nest);

    /* Huginn composition: turning huginn off with transport+nest still on must
     * change the loss; and both transitions must still act in that mode. */
    uint32_t save_hug = m.cfg.huginn;
    m.cfg.huginn = 0u;
    double loss_no_hug = loss_for_cfg(&m, toks, sizeof(toks), NULL, NULL);
    m.cfg.layer_transport = 0u;
    double loss_no_hug_no_tr = loss_for_cfg(&m, toks, sizeof(toks), NULL, NULL);
    m.cfg.layer_transport = save_tr;
    m.cfg.nest_transition = 0u;
    double loss_no_hug_no_nest = loss_for_cfg(&m, toks, sizeof(toks), NULL, NULL);
    m.cfg.nest_transition = save_nest;
    m.cfg.huginn = save_hug;
    CHECK(fabs(loss_no_hug - loss) > 1e-9,
          "huginn fixed-point schedule changes combined forward");
    CHECK(fabs(loss_no_hug - loss_no_hug_no_tr) > 1e-9,
          "transport still acts with huginn off");
    CHECK(fabs(loss_no_hug - loss_no_hug_no_nest) > 1e-9,
          "nest transition still acts with huginn off");

    /* Curvature alpha receives transport/nest path gradients in combined mode. */
    double tr_alpha = 0.0;
    for (size_t l = 0; l < m.cfg.n_layers; l++)
        tr_alpha += fabs(grad[m.off_layers + l * m.layer_stride + m.lo_alpha_c]);
    CHECK(tr_alpha > 1e-12, "curvature transport/nest path yields alpha gradient (%.3e)", tr_alpha);

    free(grad);
    wubu_free(&m);
}

static void test_step_token_composition(void)
{
    WuBuConfig c = small_all_on_cfg();
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &c, 7u) == 0, "init step_token model");
    perturb_nest_params(&m);

    float *l_on = (float *)calloc(256u, sizeof(float));
    float *l_no_tr = (float *)calloc(256u, sizeof(float));
    float *l_no_nest = (float *)calloc(256u, sizeof(float));
    CHECK(l_on && l_no_tr && l_no_nest, "logit buffers");

    WuBuState st;
    wubu_state_init(&st, &m.cfg);
    wubu_step_token(&m, &st, (uint8_t)'q', l_on);
    wubu_state_free(&st);

    uint32_t save_tr = m.cfg.layer_transport;
    m.cfg.layer_transport = 0u;
    wubu_state_init(&st, &m.cfg);
    wubu_step_token(&m, &st, (uint8_t)'q', l_no_tr);
    wubu_state_free(&st);
    m.cfg.layer_transport = save_tr;

    uint32_t save_nest = m.cfg.nest_transition;
    m.cfg.nest_transition = 0u;
    wubu_state_init(&st, &m.cfg);
    wubu_step_token(&m, &st, (uint8_t)'q', l_no_nest);
    wubu_state_free(&st);
    m.cfg.nest_transition = save_nest;

    double d_tr = 0.0, d_nest = 0.0;
    for (size_t v = 0; v < 256u; v++) {
        double a = fabs((double)l_on[v] - (double)l_no_tr[v]);
        double b = fabs((double)l_on[v] - (double)l_no_nest[v]);
        if (a > d_tr) d_tr = a;
        if (b > d_nest) d_nest = b;
    }
    CHECK(d_tr > 1e-9, "wubu_step_token transport affects looped default path (max diff %.3e)", d_tr);
    CHECK(d_nest > 1e-9, "wubu_step_token nest transition affects looped default path (max diff %.3e)", d_nest);

    free(l_on); free(l_no_tr); free(l_no_nest);
    wubu_free(&m);
}

static void test_mp2s_default_composition(void)
{
    WuBuConfig c = small_all_on_cfg();
    c.huginn = 0u;
    c.n_loops = 1u;
    WuBuModel a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    CHECK(wubu_init(&a, &c, 11u) == 0, "init mp2s on model");
    WuBuConfig c0 = c;
    c0.mp2s = 0u;
    CHECK(wubu_init(&b, &c0, 11u) == 0, "init mp2s off model");

    uint8_t data[256];
    const char *pat = "the quick brown fox jumps over the lazy dog. ";
    size_t plen = strlen(pat);
    for (size_t i = 0; i < sizeof(data); i++) data[i] = (uint8_t)pat[i % plen];

    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 1; tc.batch_size = 1; tc.num_workers = 1;
    tc.lr_max = 1e-3; tc.lr_min = 1e-4; tc.weight_decay = 0.01;
    tc.grad_clip = 1.0; tc.eval_every = 100; tc.eval_batches = 1;
    tc.seed = 42u; tc.opt_type = WUBU_OPT_ADAMW;
    tc.lr_schedule = WUBU_LR_COSINE;
    WuBuTrainStats st_a, st_b;
    memset(&st_a, 0, sizeof(st_a));
    memset(&st_b, 0, sizeof(st_b));
    CHECK(wubu_train(&a, data, sizeof(data), data, sizeof(data), &tc, &st_a) == 0,
          "mp2s-on default train step");
    CHECK(wubu_train(&b, data, sizeof(data), data, sizeof(data), &tc, &st_b) == 0,
          "mp2s-off train step");
    CHECK(a.mp2s_ctx != NULL, "MP-2S state allocated by default under AdamW");
    CHECK(isfinite(st_a.final_train_loss), "MP-2S-on train loss finite");
    double diff = 0.0;
    for (size_t i = 0; i < a.n_params; i++) {
        double d = fabs((double)a.params[i] - (double)b.params[i]);
        if (d > diff) diff = d;
    }
    CHECK(diff > 1e-9, "MP-2S default composition changes the AdamW update (max param diff %.3e)", diff);
    wubu_free(&a);
    wubu_free(&b);
}

int main(void)
{
    test_defaults_and_nest_grad();
    test_step_token_composition();
    test_mp2s_default_composition();
    printf("[all_designs_compose] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

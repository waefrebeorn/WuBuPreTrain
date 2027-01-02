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
#include "wubu_hebb_mem.h"
#include "wubu_hyper_rl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

static size_t phys_layers(const WuBuConfig *cfg)
{
    return (cfg->share_every2 != 0u) ? (((size_t)cfg->n_layers + 1u) / 2u)
                                     : (size_t)cfg->n_layers;
}

/* The six hidden matrices MP-2S owns per physical layer. */
static int mp2s_owned_param(const WuBuModel *m, size_t idx)
{
    const size_t D = (size_t)m->cfg.d_model;
    const size_t F = (size_t)m->cfg.d_ff;
    const size_t L = phys_layers(&m->cfg);
    for (size_t l = 0; l < L; l++) {
        const size_t base = m->off_layers + l * m->layer_stride;
        const size_t offs[6] = {
            base + m->lo_w_in, base + m->lo_w_decay, base + m->lo_w_out,
            base + m->lo_w_gate, base + m->lo_w_up, base + m->lo_w_down
        };
        const size_t lens[6] = { D * D, D * D, D * D, F * D, F * D, D * F };
        for (int k = 0; k < 6; k++) {
            if (idx >= offs[k] && idx < offs[k] + lens[k]) return 1;
        }
    }
    return 0;
}

/* Full declared default composition (Huginn + K>1 + MP-2S): the MP-2S step
 * must own exactly the six hidden matrices per layer and leave every other
 * parameter bit-identical to the AdamW-only control. */
static void test_mp2s_matrix_ownership(void)
{
    WuBuConfig c = small_all_on_cfg();
    WuBuModel a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    CHECK(c.huginn != 0u && c.n_loops > 1u && c.mp2s != 0u,
          "default composition has Huginn + K>1 + MP-2S");
    CHECK(wubu_init(&a, &c, 11u) == 0, "init mp2s-on default model");
    WuBuConfig c0 = c;
    c0.mp2s = 0u;
    CHECK(wubu_init(&b, &c0, 11u) == 0, "init mp2s-off default model");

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
          "mp2s-on default train step under Huginn+K>1");
    CHECK(wubu_train(&b, data, sizeof(data), data, sizeof(data), &tc, &st_b) == 0,
          "mp2s-off default train step under Huginn+K>1");
    CHECK(a.mp2s_ctx != NULL, "MP-2S state allocated by default under AdamW");

    size_t nonowned_diff = 0u, owned_diff = 0u;
    for (size_t i = 0; i < a.n_params; i++) {
        int differs = memcmp(&a.params[i], &b.params[i], sizeof(float)) != 0;
        if (!differs) continue;
        if (mp2s_owned_param(&a, i)) owned_diff++;
        else nonowned_diff++;
    }
    CHECK(nonowned_diff == 0u,
          "MP-2S update touches no parameter outside the six hidden matrices (non-owned changed=%zu)",
          nonowned_diff);
    CHECK(owned_diff > 0u,
          "MP-2S update changes the owned hidden matrices relative to AdamW (owned changed=%zu)",
          owned_diff);
    wubu_free(&a);
    wubu_free(&b);
}

/* AdamW (called with muon_active) must skip the six MP-2S-owned matrices. */
static void test_adamw_excludes_mp2s_matrices(void)
{
    WuBuConfig c = small_all_on_cfg();
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &c, 7u) == 0, "init model for AdamW exclusion test");
    double *grad = (double *)malloc(m.n_params * sizeof(double));
    double *before = (double *)malloc(m.n_params * sizeof(double));
    CHECK(grad != NULL && before != NULL, "allocate AdamW exclusion buffers");
    if (!grad || !before) { free(grad); free(before); wubu_free(&m); return; }
    for (size_t i = 0; i < m.n_params; i++) {
        grad[i] = 0.01 * sin((double)(i + 1u));
        before[i] = (double)m.params[i];
    }
    m.step = 1u;
    if (!m.opt_m) m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    if (!m.opt_v) m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    CHECK(m.opt_m != NULL && m.opt_v != NULL, "allocate AdamW moments for exclusion test");
    if (!m.opt_m || !m.opt_v) { free(grad); free(before); wubu_free(&m); return; }
    WuBuAdamWConfig cfg = wubu_adamw_config_default();
    cfg.weight_decay = 0.01;
    wubu_model_adamw_update_conformal(&m, grad, 1e-3, 1.0, &cfg,
                                      true /* muon_active */, false, 1.0, 1.0,
                                      false, 0.0, 0.0);
    size_t owned_changed = 0u, nonowned_changed = 0u;
    for (size_t i = 0; i < m.n_params; i++) {
        int differs = memcmp(&m.params[i], &(float){ (float)before[i] }, sizeof(float)) != 0;
        if (!differs) continue;
        if (mp2s_owned_param(&m, i)) owned_changed++;
        else nonowned_changed++;
    }
    CHECK(owned_changed == 0u,
          "AdamW with muon_active skips the six MP-2S matrices (owned changed=%zu)", owned_changed);
    CHECK(nonowned_changed > 0u,
          "AdamW still updates non-MP-2S parameters (non-owned changed=%zu)", nonowned_changed);
    free(grad);
    free(before);
    wubu_free(&m);
}

/* The Hebbian canary commit must require a strict BPC improvement. */
static void test_hebb_canary_strict(void)
{
    CHECK(wubu_hebb_canary_accepted(1.0, 1.0, 10u) == 0,
          "Hebbian canary rejects equal BPC (no improvement)");
    CHECK(wubu_hebb_canary_accepted(1.0, 1.0 + 1e-13, 10u) == 0,
          "Hebbian canary rejects any regression");
    CHECK(wubu_hebb_canary_accepted(1.0, 1.0 - 1e-9, 10u) == 1,
          "Hebbian canary accepts strict BPC improvement");
    CHECK(wubu_hebb_canary_accepted(1.0, 0.5, 0u) == 0,
          "Hebbian canary rejects when nothing was learned");
    CHECK(wubu_hebb_canary_accepted(1.0, NAN, 10u) == 0,
          "Hebbian canary rejects non-finite post BPC");
    CHECK(wubu_hebb_canary_accepted(INFINITY, 1.0, 10u) == 0,
          "Hebbian canary requires a finite pre-update baseline");
}

/* The hash-chained ledger round-trips append + anchor and rejects tampering. */
static void test_ledger_roundtrip(void)
{
    char base[256], jsonl[300], anchor[300];
    snprintf(base, sizeof(base), "/tmp/wubu_compose_ledger_%ld", (long)getpid());
    snprintf(jsonl, sizeof(jsonl), "%s.jsonl", base);
    snprintf(anchor, sizeof(anchor), "%s.jsonl.anchor", base);
    unlink(jsonl);
    unlink(anchor);

    WuBuChainLedger *w = wubu_chain_new();
    CHECK(w != NULL, "create ledger chain");
    if (!w) return;
    for (int i = 0; i < 2; i++) {
        WuBuChainRecord rec;
        memset(&rec, 0, sizeof(rec));
        rec.interaction_id = (uint64_t)(i + 1);
        rec.admitted = 1u;
        rec.committed = (i == 0) ? 1u : 0u;
        rec.rolled_back = (i == 0) ? 0u : 1u;
        CHECK(wubu_chain_append(w, &rec) == 0, "append ledger row %d", i);
    }
    CHECK(wubu_chain_append_jsonl(w, jsonl) == 0, "append ledger rows to jsonl");
    CHECK(wubu_chain_write_anchor(w, jsonl) == 0, "write ledger anchor");
    CHECK(wubu_chain_len(w) == 2u, "ledger holds two rows");
    wubu_chain_free(w);

    WuBuChainLedger *r = wubu_chain_new();
    CHECK(r != NULL, "reload ledger chain");
    if (r) {
        CHECK(wubu_chain_load_jsonl(r, jsonl) == 0, "reload ledger jsonl");
        CHECK(wubu_chain_len(r) == 2u, "reloaded ledger has two rows");
        CHECK(wubu_chain_check_anchor(r, jsonl) == 0, "reloaded ledger anchor matches");
        CHECK(wubu_chain_verify(r) == 1, "reloaded ledger hash chain verifies");
        WuBuChainRecord got;
        CHECK(wubu_chain_get(r, 1u, &got) == 0 && got.committed == 0u &&
              got.rolled_back == 1u, "reloaded row preserves decision fields");
        wubu_chain_free(r);
    }

    FILE *ap = fopen(anchor, "r");
    CHECK(ap != NULL, "anchor file exists after write");
    if (ap) {
        char buf[512];
        size_t n = fread(buf, 1, sizeof(buf) - 1, ap);
        fclose(ap);
        (void)n;
        FILE *tw = fopen(anchor, "w");
        if (tw) {
            fputs("0\n", tw);
            fclose(tw);
        }
        WuBuChainLedger *t = wubu_chain_new();
        if (t) {
            CHECK(wubu_chain_load_jsonl(t, jsonl) == 0, "reload for anchor tamper check");
            CHECK(wubu_chain_check_anchor(t, jsonl) < 0,
                  "tampered ledger anchor is rejected");
            wubu_chain_free(t);
        }
    }
    unlink(jsonl);
    unlink(anchor);
}

/* The default HyperRL stage must run on the default composition and be finite. */
static void test_hyper_rl_default_stage(void)
{
    WuBuConfig c = small_all_on_cfg();
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &c, 3u) == 0, "init all-on model for default HyperRL stage");
    WuBuHyperRlModelCfg hcfg;
    wubu_hyper_rl_model_default_cfg(&hcfg);
    WuBuHyperRlModelStats hst;
    memset(&hst, 0, sizeof(hst));
    int rc = wubu_hyper_rl_model_train(&m, &hcfg, &hst);
    CHECK(rc == 0, "default HyperRL stage runs on the all-on default model");
    CHECK(hst.steps_done == hcfg.steps, "default HyperRL stage completes its steps (%u)",
          (unsigned)hst.steps_done);
    CHECK(hst.finite == 1, "default HyperRL stage stays finite");
    wubu_free(&m);
}

/* At the bounded-curvature clamp the integrated dL/dalpha must vanish:
 * the forward curvature is constant in alpha, so a nonzero analytic gradient
 * cannot match central finite differences. */
static void test_clamped_curvature_gradient(void)
{
    WuBuConfig c = small_all_on_cfg();
    c.huginn = 0u;
    c.n_loops = 1u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &c, 23u) == 0, "init clamped-curvature model");
    const size_t idx = m.off_layers + m.lo_alpha_c;
    m.params[idx] = 12.0f;  /* softplus(12)+floor is above the clamp upper bound */

    uint8_t toks[8] = { 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h' };
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(grad != NULL, "clamped-curvature grad alloc");
    double loss = loss_for_cfg(&m, toks, sizeof(toks), grad, NULL);
    double ana = grad[idx];

    const double eps = 1e-3;
    const float orig = m.params[idx];
    m.params[idx] = (float)((double)orig + eps);
    double lp = loss_for_cfg(&m, toks, sizeof(toks), NULL, NULL);
    m.params[idx] = (float)((double)orig - eps);
    double lm = loss_for_cfg(&m, toks, sizeof(toks), NULL, NULL);
    m.params[idx] = orig;
    double fd = (lp - lm) / (2.0 * eps);
    printf("    clamped curvature gradient: analytic=%.3e fd=%.3e (loss %.6f)\n",
           ana, fd, loss);
    CHECK(fabs(ana - fd) < 1e-5,
          "clamped curvature gradient matches FD (ana=%.3e fd=%.3e)", ana, fd);
    free(grad);
    wubu_free(&m);
}

int main(void)
{
    test_defaults_and_nest_grad();
    test_step_token_composition();
    test_mp2s_default_composition();
    test_mp2s_matrix_ownership();
    test_adamw_excludes_mp2s_matrices();
    test_hebb_canary_strict();
    test_ledger_roundtrip();
    test_hyper_rl_default_stage();
    test_clamped_curvature_gradient();
    printf("[all_designs_compose] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

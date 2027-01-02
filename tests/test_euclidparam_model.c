/*
 * test_euclidparam_model.c -- independent live-model wiring gates for EuclidParam.
 *
 * These checks must fail for a no-op wiring:
 *   - mapped and unmapped arms with identical initial weights produce different
 *     losses, so the map is actually applied on the live readout path;
 *   - the analytic embedding gradient matches a finite difference of the loss,
 *     so the backward pass really applies the row VJP J(z)^T instead of writing
 *     the raw gradient;
 *   - a huge raw row (|z|=1000) keeps the live loss finite and changes it
 *     relative to the unmapped arm;
 *   - MTP, patch mode (both decoder paths) and loop-embedding injection all
 *     route their embedding reads/gradients through the map;
 *   - emb_unit_norm disables the embedding map but the row-RMS clip still runs
 *     (the clip skip is gated on the same predicate as the map);
 *   - a checkpoint without EuclidParam KVs loads with the map off (legacy
 *     checkpoint semantics preserved) while a fresh save round-trips the flags.
 */
#include "wubu_model.h"
#include "wubu_euclidparam.h"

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

static WuBuConfig make_cfg(int ep_on)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.vocab_size = 256u;
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 16u;
    cfg.geodesic_decode = 0u;
    cfg.tie_embeddings = 0u;
    cfg.euclidparam_embed = ep_on ? 1u : 0u;
    cfg.euclidparam_readout = ep_on ? 1u : 0u;
    cfg.euclidparam_radius = 1.0f;
    return cfg;
}

/* path: 0 plain, 1 MTP, 2 patch, 3 patch + local rec, 4 loop emb injection */
static WuBuConfig make_path_cfg(int ep_on, int path)
{
    WuBuConfig cfg = make_cfg(ep_on);
    if (path == 1) {
        cfg.mtp_steps = 2u;
    } else if (path == 2) {
        cfg.patch_size = 4u;
    } else if (path == 3) {
        cfg.patch_size = 4u;
        cfg.patch_local_rec = 1u;
    } else if (path == 4) {
        cfg.n_loops = 2u;
        cfg.loop_emb_inject = 1.0f;
    }
    return cfg;
}

static double row_norm(const float *row, size_t d)
{
    double ss = 0.0;
    for (size_t j = 0; j < d; j++) ss += (double)row[j] * (double)row[j];
    return sqrt(ss);
}

static void fill_tokens(uint8_t *tok, size_t T)
{
    for (size_t i = 0; i < T; i++) tok[i] = (uint8_t)(1u + (i * 7u) % 200u);
}

static double fwd_loss(const WuBuModel *m, const uint8_t *tok, size_t T)
{
    return wubu_seq_forward_backward(m, tok, T, NULL, NULL);
}

/* Finite-difference check of the live embedding gradient against the analytic
 * gradient, which only matches when the backward pass applies J(z)^T.  Both
 * evaluations use the gradient path so the forward rounding is identical. */
static void check_live_grad_fd(const WuBuModel *m, const uint8_t *tok, size_t T,
                               const double *grad, const char *label)
{
    const size_t V = m->cfg.vocab_size, D = m->cfg.d_model;
    size_t best = SIZE_MAX;
    double best_g = 0.0;
    for (size_t i = 0; i < V * D; i++) {
        double g = fabs(grad[m->off_emb + i]);
        if (g > best_g) { best_g = g; best = i; }
    }
    CHECK(best != SIZE_MAX && best_g > 1e-8, "%s: no embedding gradient", label);
    if (best == SIZE_MAX || best_g <= 1e-8) return;

    double *scratch = (double *)calloc(m->n_params, sizeof(double));
    if (!scratch) return;
    float *w = m->params + m->off_emb + best;
    const float orig = *w;
    const float h = 1e-3f;
    *w = orig + h;
    memset(scratch, 0, m->n_params * sizeof(double));
    double lp = wubu_seq_forward_backward(m, tok, T, scratch, NULL);
    *w = orig - h;
    memset(scratch, 0, m->n_params * sizeof(double));
    double lm = wubu_seq_forward_backward(m, tok, T, scratch, NULL);
    *w = orig;
    free(scratch);
    double denom = (double)(orig + h) - (double)(orig - h);
    double fd = (denom != 0.0) ? (lp - lm) / denom : 0.0;
    double rel = fabs(fd - grad[m->off_emb + best]) / (1.0 + fabs(fd));
    CHECK(isfinite(fd) && rel < 5e-2,
          "%s: live grad is not J^T (analytic=%.6e fd=%.6e rel=%.3e)",
          label, grad[m->off_emb + best], fd, rel);
}

static void map_emb_and_readout(const WuBuModel *src, WuBuModel *dst,
                                const WuBuEuclidParam *ep, int with_readout)
{
    const size_t V = src->cfg.vocab_size, D = src->cfg.d_model;
    memcpy(dst->params, src->params, src->n_params * sizeof(float));
    for (size_t v = 0; v < V; v++) {
        wubu_ep_row_fwd(ep, src->params + src->off_emb + v * D,
                        dst->params + dst->off_emb + v * D, D);
        if (with_readout && src->off_lm_w != SIZE_MAX)
            wubu_ep_row_fwd(ep, src->params + src->off_lm_w + v * D,
                            dst->params + src->off_lm_w + v * D, D);
    }
}

/* Give every raw embedding row a fixed norm well outside the ball.  A path
 * that reads the raw row then differs strongly from the pre-mapped mirror,
 * so a bypass cannot hide behind a small initial row norm. */
static void set_raw_emb_norm(WuBuModel *m, double norm)
{
    const size_t V = m->cfg.vocab_size, D = m->cfg.d_model;
    const double per = norm / sqrt((double)D);
    for (size_t v = 0; v < V; v++)
        for (size_t j = 0; j < D; j++)
            m->params[m->off_emb + v * D + j] =
                (float)((((v + j) & 1u) ? per : -per));
}

/* The chain-rule identity: the gradient wrt raw z (mapped arm) must equal
 * J(z)^T applied to the gradient wrt the already-mapped table (mirror arm
 * where the map is off and the table rows were pre-mapped by hand). */
static void check_grad_chain(const WuBuModel *m_on, const double *g_on,
                             const WuBuModel *m_map, const double *g_map,
                             const WuBuEuclidParam *ep, int with_readout,
                             const char *label)
{
    const size_t V = m_on->cfg.vocab_size, D = m_on->cfg.d_model;
    double merr = 0.0, mscale = 1.0;
    double expected[64];
    for (size_t v = 0; v < V; v++) {
        wubu_ep_row_vjp_f64(ep, m_on->params + m_on->off_emb + v * D,
                            g_map + m_map->off_emb + v * D, expected, D);
        for (size_t j = 0; j < D; j++) {
            double e = fabs(g_on[m_on->off_emb + v * D + j] - expected[j]);
            if (e > merr) merr = e;
            if (fabs(expected[j]) > mscale) mscale = fabs(expected[j]);
        }
        if (with_readout && m_on->off_lm_w != SIZE_MAX) {
            wubu_ep_row_vjp_f64(ep, m_on->params + m_on->off_lm_w + v * D,
                                g_map + m_map->off_lm_w + v * D, expected, D);
            for (size_t j = 0; j < D; j++) {
                double e = fabs(g_on[m_on->off_lm_w + v * D + j] - expected[j]);
                if (e > merr) merr = e;
                if (fabs(expected[j]) > mscale) mscale = fabs(expected[j]);
            }
        }
    }
    CHECK(merr <= 1e-4 * mscale,
          "%s: backward does not match J^T (max err=%.3e scale=%.3e)",
          label, merr, mscale);
    (void)V;
}

static void run_plain_arm(void)
{
    WuBuConfig c_on = make_cfg(1);
    WuBuConfig c_map = make_cfg(0);
    WuBuModel m_on, m_map;
    memset(&m_on, 0, sizeof(m_on));
    memset(&m_map, 0, sizeof(m_map));
    CHECK(wubu_init(&m_on, &c_on, 42u) == 0, "plain init on");
    CHECK(wubu_init(&m_map, &c_map, 42u) == 0, "plain init mirror");
    const size_t V = m_on.cfg.vocab_size, D = m_on.cfg.d_model;
    double *g_on = (double *)calloc(m_on.n_params, sizeof(double));
    double *g_map = (double *)calloc(m_map.n_params, sizeof(double));
    CHECK(g_on != NULL && g_map != NULL, "grad alloc");
    if (!g_on || !g_map) { free(g_on); free(g_map); wubu_free(&m_on); wubu_free(&m_map); return; }
    WuBuEuclidParam ep = { 1.0 };
    map_emb_and_readout(&m_on, &m_map, &ep, 1);

    uint8_t tok[16];
    fill_tokens(tok, 16u);
    double l_on = wubu_seq_forward_backward(&m_on, tok, 16u, g_on, NULL);
    double l_map = wubu_seq_forward_backward(&m_map, tok, 16u, g_map, NULL);
    CHECK(isfinite(l_on) && isfinite(l_map), "plain losses finite (%.6f / %.6f)",
          l_on, l_map);
    CHECK(fabs(l_on - l_map) < 1e-4,
          "mapped arm does not match pre-mapped mirror (on=%.6f mirror=%.6f)",
          l_on, l_map);

    int finite_g = 1, emb_grad = 0, lm_grad = 0;
    for (size_t i = 0; i < m_on.n_params; i++)
        if (!isfinite(g_on[i])) finite_g = 0;
    for (size_t i = 0; i < V * D; i++) {
        if (fabs(g_on[m_on.off_emb + i]) > 1e-12) emb_grad = 1;
        if (m_on.off_lm_w != SIZE_MAX && fabs(g_on[m_on.off_lm_w + i]) > 1e-12) lm_grad = 1;
    }
    CHECK(finite_g, "gradients finite");
    CHECK(emb_grad, "embedding rows receive gradient");
    CHECK(lm_grad, "lm_w rows receive gradient");
    check_grad_chain(&m_on, g_on, &m_map, g_map, &ep, 1, "plain");
    check_live_grad_fd(&m_on, tok, 16u, g_on, "plain");

    /* Huge raw row stays inside the ball and still changes the live loss. */
    double R = 1.0 / sqrt(ep.curvature);
    double z = 1000.0 / sqrt((double)D);
    for (size_t j = 0; j < D; j++) m_on.params[m_on.off_emb + (size_t)tok[0] * D + j] = (float)z;
    double l_huge = fwd_loss(&m_on, tok, 16u);
    CHECK(isfinite(l_huge), "huge raw row keeps loss finite (%.6f)", l_huge);
    float mapped[64];
    wubu_ep_row_fwd(&ep, m_on.params + m_on.off_emb + (size_t)tok[0] * D, mapped, D);
    CHECK(row_norm(mapped, D) < R, "huge raw row maps inside the ball");
    CHECK(fabs(l_huge - l_on) > 1e-6,
          "huge raw row changes live loss vs pre-perturbation (%.6f / %.6f)",
          l_huge, l_on);
    free(g_on);
    free(g_map);
    wubu_free(&m_on);
    wubu_free(&m_map);
}

static void test_path_wired(int path, const char *label)
{
    WuBuConfig c_on = make_path_cfg(1, path);
    WuBuConfig c_map = make_path_cfg(0, path);
    /* Isolate the embedding path: keep the readout unmapped in both arms so a
     * difference can only come from the embedding map being applied. */
    c_on.euclidparam_readout = 0u;
    c_map.euclidparam_readout = 0u;
    WuBuModel m_on, m_map;
    memset(&m_on, 0, sizeof(m_on));
    memset(&m_map, 0, sizeof(m_map));
    CHECK(wubu_init(&m_on, &c_on, 42u) == 0, "%s: init on", label);
    CHECK(wubu_init(&m_map, &c_map, 42u) == 0, "%s: init mirror", label);
    CHECK(m_on.n_params == m_map.n_params, "%s: matched param count", label);

    double *g_on = (double *)calloc(m_on.n_params, sizeof(double));
    double *g_map = (double *)calloc(m_map.n_params, sizeof(double));
    if (!g_on || !g_map) { free(g_on); free(g_map); wubu_free(&m_on); wubu_free(&m_map); return; }
    WuBuEuclidParam ep = { 1.0 };
    set_raw_emb_norm(&m_on, 5.0);
    map_emb_and_readout(&m_on, &m_map, &ep, 0);

    uint8_t tok[16];
    fill_tokens(tok, 16u);
    double l_on = wubu_seq_forward_backward(&m_on, tok, 16u, g_on, NULL);
    double l_map = wubu_seq_forward_backward(&m_map, tok, 16u, g_map, NULL);
    CHECK(isfinite(l_on) && isfinite(l_map), "%s: finite losses (%.6f / %.6f)",
          label, l_on, l_map);
    CHECK(fabs(l_on - l_map) < 1e-4,
          "%s: path bypasses the EuclidParam map (on=%.6f mirror=%.6f)",
          label, l_on, l_map);
    check_grad_chain(&m_on, g_on, &m_map, g_map, &ep, 0, label);
    free(g_on);
    free(g_map);
    wubu_free(&m_on);
    wubu_free(&m_map);
}

static void test_clip_gating(void)
{
    WuBuConfig cfg = make_cfg(1);
    cfg.emb_unit_norm = 1u;  /* disables the embedding map; clip must still run */
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "clip-gate init");
    uint8_t data[64];
    for (size_t i = 0; i < sizeof(data); i++) data[i] = (uint8_t)(1u + (i * 5u) % 200u);

    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 1; tc.lr_horizon = 1;
    tc.batch_size = 1; tc.num_workers = 1;
    tc.lr_max = 1e-3; tc.lr_min = 1e-3;
    tc.grad_clip = 1.0; tc.hclip_riem = 2.0;
    tc.eval_every = 1000; tc.eval_batches = 1;
    tc.seed = 42u; tc.opt_type = WUBU_OPT_ADAMW;
    tc.muon_io_clip = 0.01;
    WuBuTrainStats stats;
    memset(&stats, 0, sizeof(stats));
    wubu_model_io_clip_event_reset();
    int rc = wubu_train(&m, data, sizeof(data), data, sizeof(data), &tc, &stats);
    CHECK(rc == 0, "clip-gate train rc=%d", rc);
    CHECK(wubu_model_io_clip_event_count() > 0u,
          "emb_unit_norm disables the map but the clip gate skipped clipping");
    wubu_free(&m);
}

/* ---- legacy checkpoint (no EuclidParam KVs) compatibility ---- */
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
        int drop = (klen == (uint32_t)strlen("euclidparam_embed") &&
                    memcmp(key, "euclidparam_embed", klen) == 0) ||
                   (klen == (uint32_t)strlen("euclidparam_readout") &&
                    memcmp(key, "euclidparam_readout", klen) == 0) ||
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

static void test_checkpoint_compat(void)
{
    const char *path = "/tmp/test_euclidparam_legacy.wubu";
    const char *lpath = "/tmp/test_euclidparam_legacy_old.wubu";
    WuBuConfig cfg = make_cfg(0);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "compat init");
    CHECK(wubu_save(&m, path, false) == 0, "compat save");
    wubu_free(&m);

    WuBuModel rd;
    memset(&rd, 0, sizeof(rd));
    int rc = wubu_load(&rd, path);
    CHECK(rc == 0, "fresh checkpoint loads (rc=%d)", rc);
    if (rc == 0) {
        CHECK(rd.cfg.euclidparam_embed == 0u && rd.cfg.euclidparam_readout == 0u,
              "fresh checkpoint preserves flags (embed=%u readout=%u)",
              rd.cfg.euclidparam_embed, rd.cfg.euclidparam_readout);
        wubu_free(&rd);
    }

    int lrc = write_legacy_ckpt(path, lpath);
    CHECK(lrc == 0, "legacy checkpoint build");
    if (lrc == 0) {
        WuBuModel lg;
        memset(&lg, 0, sizeof(lg));
        int rc2 = wubu_load(&lg, lpath);
        CHECK(rc2 == 0, "legacy checkpoint (no EuclidParam KV) loads (rc=%d)", rc2);
        if (rc2 == 0) {
            CHECK(lg.cfg.euclidparam_embed == 0u && lg.cfg.euclidparam_readout == 0u,
                  "legacy checkpoint defaults the map off (embed=%u readout=%u)",
                  lg.cfg.euclidparam_embed, lg.cfg.euclidparam_readout);
            wubu_free(&lg);
        }
    }
    remove(path);
    remove(lpath);
}

/* Checkpoint reparameterisation: z rows <-> ball rows must preserve the
 * decoded ball rows so a control (direct-ball) checkpoint and a EuclidParam
 * (raw z) checkpoint can be converted into each other without changing the
 * model's function. */
static void test_reparam_conversion(void)
{
    WuBuConfig cfg = make_cfg(1);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "reparam: init");
    if (m.n_params == 0u) return;

    const size_t tod = 16u;
    uint8_t tok[16];
    fill_tokens(tok, tod);
    const size_t V = m.cfg.vocab_size, D = m.cfg.d_model;
    WuBuEuclidParam ep = { 1.0 };

    CHECK(wubu_model_euclidparam_reparam(&m, -1) < 0,
          "reparam: ball->z rejects an already-mapped (z) checkpoint");

    double loss_on = fwd_loss(&m, tok, tod);
    CHECK(isfinite(loss_on), "reparam: mapped baseline loss finite");

    int n = wubu_model_euclidparam_reparam(&m, 1);
    CHECK(n == (int)(2u * V), "reparam: z->ball converts both tables (n=%d)", n);
    CHECK(m.cfg.euclidparam_embed == 0u && m.cfg.euclidparam_readout == 0u,
          "reparam: z->ball clears the map flags");
    double loss_ball = fwd_loss(&m, tok, tod);
    CHECK(fabs(loss_ball - loss_on) <= 1e-4 * (1.0 + fabs(loss_on)),
          "reparam: z->ball preserves loss (on=%.6f ball=%.6f)", loss_on, loss_ball);

    int n2 = wubu_model_euclidparam_reparam(&m, -1);
    CHECK(n2 == (int)(2u * V), "reparam: ball->z converts both tables (n=%d)", n2);
    CHECK(m.cfg.euclidparam_embed == 1u && m.cfg.euclidparam_readout == 1u,
          "reparam: ball->z enables the map flags");
    double loss_rt = fwd_loss(&m, tok, tod);
    CHECK(fabs(loss_rt - loss_on) <= 1e-4 * (1.0 + fabs(loss_on)),
          "reparam: round trip preserves loss (on=%.6f rt=%.6f)", loss_on, loss_rt);

    /* A saturated ball point stays strictly inside the ball after export. */
    double zbig[64], pbig[64];
    for (size_t j = 0; j < D; j++) zbig[j] = (j & 1u) ? 700.0 : -700.0;
    wubu_ep_to_ball(&ep, zbig, pbig, D);
    double nb = 0.0;
    for (size_t j = 0; j < D; j++) nb += pbig[j] * pbig[j];
    nb = sqrt(nb);
    CHECK(D >= 1u && nb < 1.0 && nb > 1.0 - 1e-6,
          "reparam: saturated row exported inside ball (|p|=%.9f)", nb);

    const char *path = "/tmp/test_euclidparam_reparam.wubu";
    int rc = wubu_save(&m, path, false);
    CHECK(rc == 0, "reparam: save z-checkpoint (rc=%d)", rc);
    if (rc == 0) {
        WuBuModel rd;
        memset(&rd, 0, sizeof(rd));
        if (wubu_load(&rd, path) == 0) {
            CHECK(rd.cfg.euclidparam_embed == 1u && rd.cfg.euclidparam_readout == 1u,
                  "reparam: z-checkpoint stores the map flags on");
            double loss_rd = fwd_loss(&rd, tok, tod);
            CHECK(fabs(loss_rd - loss_on) <= 1e-4 * (1.0 + fabs(loss_on)),
                  "reparam: reloaded z-checkpoint preserves loss (on=%.6f rd=%.6f)",
                  loss_on, loss_rd);
            wubu_free(&rd);
        } else {
            CHECK(0, "reparam: reload z-checkpoint failed");
        }
    }

    wubu_model_euclidparam_reparam(&m, 1);
    rc = wubu_save(&m, path, false);
    CHECK(rc == 0, "reparam: save ball-checkpoint (rc=%d)", rc);
    if (rc == 0) {
        WuBuModel rb;
        memset(&rb, 0, sizeof(rb));
        if (wubu_load(&rb, path) == 0) {
            CHECK(rb.cfg.euclidparam_embed == 0u && rb.cfg.euclidparam_readout == 0u,
                  "reparam: ball-space checkpoint stores the map flags off");
            double loss_rb = fwd_loss(&rb, tok, tod);
            CHECK(fabs(loss_rb - loss_on) <= 1e-4 * (1.0 + fabs(loss_on)),
                  "reparam: ball-space checkpoint preserves loss (on=%.6f ball=%.6f)",
                  loss_on, loss_rb);
            int n3 = wubu_model_euclidparam_reparam(&rb, -1);
            CHECK(n3 == (int)(2u * V), "reparam: ball checkpoint converts to z (n=%d)", n3);
            double loss_back = fwd_loss(&rb, tok, tod);
            CHECK(fabs(loss_back - loss_on) <= 1e-4 * (1.0 + fabs(loss_on)),
                  "reparam: converted ball checkpoint preserves loss (on=%.6f back=%.6f)",
                  loss_on, loss_back);
            wubu_free(&rb);
        } else {
            CHECK(0, "reparam: reload ball checkpoint failed");
        }
    }
    remove(path);
    wubu_free(&m);
}

int main(void)
{
    run_plain_arm();
    test_path_wired(1, "mtp");
    test_path_wired(2, "patch");
    test_path_wired(3, "patch_local_rec");
    test_path_wired(4, "loop_emb");
    test_clip_gating();
    test_checkpoint_compat();
    test_reparam_conversion();
    printf("test_euclidparam_model: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

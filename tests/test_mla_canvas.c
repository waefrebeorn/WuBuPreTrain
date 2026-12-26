/*
 * test_mla_canvas.c -- End-to-end gates for:
 *   1. DeepSeek-style Multi-Head Latent Attention (MLA) compressed KV cache
 *      wired into the live WuBuModel (--mla-rank).
 *   2. Live 2D CanvasGPT page masked diffusion unmasking on WuBuModel logits.
 *
 * Gates:
 *   - MLA finite-difference gradient check (< 1e-5 relative error)
 *   - MLA KV cache compression ratio >= 4x at mla_rank = d_model / 4
 *   - MLA checkpoint save/load parity (< 1e-6)
 *   - MLA 100-step training BPC drop (real optimizer steps)
 *   - 2D canvas diffusion monotone unmasking to 100%, finite logits, non-degenerate tokens
 */
#include "wubu_ball_attn.h"
#include "wubu_flex_infer.h"
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(actual, expected, tol, msg)                                 \
    do {                                                                       \
        double a_ = (actual);                                                  \
        double e_ = (expected);                                                \
        if (fabs(a_ - e_) <= tol) {                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s (actual=%.12g expected=%.12g)\n",  \
                    __FILE__, __LINE__, msg, a_, e_);                          \
        }                                                                      \
    } while (0)

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;

static double rng_u01(void)
{
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)((g_rng >> 11) & 0x1fffffULL) / 2097152.0;
}

static double rng_gauss(void)
{
    double a = rng_u01();
    double b = rng_u01();
    if (a < 1e-12) a = 1e-12;
    return sqrt(-2.0 * log(a)) * cos(6.283185307179586 * b);
}

/* ---------------- 1. MLA finite-difference gradient check ---------------- */

static double mla_objective(const WuBuMlaAttnCfg *cfg, const double *x,
                            const double *w_dkv, const double *w_uk,
                            const double *w_uv, const double *w_kr,
                            const double *w_q, const double *w_o,
                            const double *log_beta, const double *tgt, size_t T)
{
    size_t D = cfg->d_model;
    double *out = (double *)malloc(T * D * sizeof(double));
    if (!out) return NAN;
    double s = 0.0;
    if (wubu_mla_attn_forward(cfg, x, w_dkv, w_uk, w_uv, w_kr, w_q, w_o,
                              log_beta, T, out, NULL) != 0) {
        free(out);
        return NAN;
    }
    for (size_t i = 0; i < T * D; i++) s += out[i] * tgt[i];
    free(out);
    return s;
}

static int check_mla_gradients(void)
{
    WuBuMlaAttnCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_heads = 4u;
    cfg.d_head = 4u;
    cfg.d_model = 16u;
    cfg.mla_rank = 4u;
    cfg.rope_dim = 2u;
    cfg.causal = 1;
    cfg.tangent_beta = 0.25;
    cfg.rope_base = 10000.0;

    const size_t T = 5u, D = cfg.d_model, R = cfg.mla_rank;
    const size_t r = cfg.rope_dim, H = cfg.n_heads;

    double *x = (double *)malloc(T * D * sizeof(double));
    double *tgt = (double *)malloc(T * D * sizeof(double));
    double *w_dkv = (double *)malloc(R * D * sizeof(double));
    double *w_uk = (double *)malloc(D * R * sizeof(double));
    double *w_uv = (double *)malloc(D * R * sizeof(double));
    double *w_kr = (double *)malloc(r * D * sizeof(double));
    double *w_q = (double *)malloc(D * D * sizeof(double));
    double *w_o = (double *)malloc(D * D * sizeof(double));
    double *lb = (double *)malloc(H * sizeof(double));
    double *d_dkv = (double *)calloc(R * D, sizeof(double));
    double *d_uk = (double *)calloc(D * R, sizeof(double));
    double *d_uv = (double *)calloc(D * R, sizeof(double));
    double *d_kr = (double *)calloc(r * D, sizeof(double));
    double *d_q = (double *)calloc(D * D, sizeof(double));
    double *d_o = (double *)calloc(D * D, sizeof(double));
    double *d_lb = (double *)calloc(H, sizeof(double));
    double *dx = (double *)calloc(T * D, sizeof(double));
    double *out = (double *)malloc(T * D * sizeof(double));
    CHECK(x && tgt && w_dkv && w_uk && w_uv && w_kr && w_q && w_o && lb &&
          d_dkv && d_uk && d_uv && d_kr && d_q && d_o && d_lb && dx && out,
          "MLA gradient check allocations");
    if (!x || !tgt || !w_dkv || !w_uk || !w_uv || !w_kr || !w_q || !w_o || !lb ||
        !d_dkv || !d_uk || !d_uv || !d_kr || !d_q || !d_o || !d_lb || !dx || !out) {
        return -1;
    }

    for (size_t i = 0; i < T * D; i++) {
        x[i] = rng_gauss() * 0.5;
        tgt[i] = rng_gauss() * 0.5;
    }
    for (size_t i = 0; i < R * D; i++) w_dkv[i] = rng_gauss() * 0.5;
    for (size_t i = 0; i < D * R; i++) {
        w_uk[i] = rng_gauss() * 0.5;
        w_uv[i] = rng_gauss() * 0.5;
    }
    for (size_t i = 0; i < r * D; i++) w_kr[i] = rng_gauss() * 0.5;
    for (size_t i = 0; i < D * D; i++) {
        w_q[i] = rng_gauss() * 0.5;
        w_o[i] = rng_gauss() * 0.5;
    }
    for (size_t i = 0; i < H; i++) lb[i] = rng_gauss() * 0.1;

    WuBuBallAttnCache *cache = NULL;
    int fwd_ok = (wubu_mla_attn_forward(&cfg, x, w_dkv, w_uk, w_uv, w_kr, w_q, w_o,
                                        lb, T, out, &cache) == 0);
    CHECK(fwd_ok && cache != NULL, "MLA forward with cache");
    double maxrel = 1e30;
    if (fwd_ok && cache) {
        wubu_mla_attn_backward(&cfg, cache, w_dkv, w_uk, w_uv, w_kr, w_q, w_o,
                               tgt, T, dx, d_dkv, d_uk, d_uv, d_kr, d_q, d_o, d_lb);
        const double eps = 1e-6;
        maxrel = 0.0;
#define CHECK_ARR(arr, darr, n)                                                \
        do {                                                                   \
            for (size_t ii = 0; ii < (n); ii++) {                              \
                double orig = (arr)[ii];                                       \
                (arr)[ii] = orig + eps;                                        \
                double fp = mla_objective(&cfg, x, w_dkv, w_uk, w_uv, w_kr,    \
                                          w_q, w_o, lb, tgt, T);               \
                (arr)[ii] = orig - eps;                                        \
                double fm = mla_objective(&cfg, x, w_dkv, w_uk, w_uv, w_kr,    \
                                          w_q, w_o, lb, tgt, T);               \
                (arr)[ii] = orig;                                              \
                double fd = (fp - fm) / (2.0 * eps);                           \
                double rel = fabs(fd - (darr)[ii]) /                           \
                             (fabs(fd) + fabs((darr)[ii]) + 1e-12);            \
                if (rel > maxrel) maxrel = rel;                                \
            }                                                                  \
        } while (0)
        CHECK_ARR(w_dkv, d_dkv, R * D);
        CHECK_ARR(w_uk, d_uk, D * R);
        CHECK_ARR(w_uv, d_uv, D * R);
        CHECK_ARR(w_kr, d_kr, r * D);
        CHECK_ARR(w_q, d_q, D * D);
        CHECK_ARR(w_o, d_o, D * D);
        CHECK_ARR(lb, d_lb, H);
#undef CHECK_ARR
        wubu_ball_attn_cache_free(cache);
    }
    printf("[mla_canvas] MLA FD max relative error = %.3e (gate < 1e-5)\n", maxrel);
    CHECK(maxrel < 1e-5, "MLA FD gradient relative error < 1e-5");

    double ratio = wubu_mla_attn_kv_compression_ratio(&cfg);
    printf("[mla_canvas] MLA KV compression ratio at R=4/D=16: %.3fx\n", ratio);
    CHECK(ratio >= 4.0, "MLA KV compression ratio >= 4x");

    free(x); free(tgt); free(w_dkv); free(w_uk); free(w_uv); free(w_kr);
    free(w_q); free(w_o); free(lb);
    free(d_dkv); free(d_uk); free(d_uv); free(d_kr); free(d_q); free(d_o);
    free(d_lb); free(dx); free(out);
    return 0;
}

/* ---------------- 2. Model-level MLA gates ---------------- */

static WuBuConfig make_mla_cfg(uint32_t mla_rank)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.mla_rank = mla_rank;
    cfg.mla_rope_dim = 0u;
    cfg.attn_window = 16u;
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    return cfg;
}

static int check_mla_kv_ratio_model(void)
{
    WuBuConfig cfg = make_mla_cfg(16u);
    WuBuModel m;
    if (wubu_init(&m, &cfg, 123ULL) != 0) {
        CHECK(0, "MLA model init for KV ratio");
        return -1;
    }
    double ratio = wubu_model_mla_kv_ratio(&m.cfg);
    size_t elems = wubu_model_mla_kv_elements(&m.cfg, 32u);
    size_t full  = (size_t)m.cfg.n_layers * 32u * 2u * (size_t)m.cfg.d_model;
    double full_over = (double)full / (double)(elems ? elems : 1u);
    printf("[mla_canvas] model MLA rank=%u rope=%u elems(T=32)=%zu ratio=%.3fx full/compressed=%.3fx\n",
           m.cfg.mla_rank, m.cfg.mla_rope_dim, elems, ratio, full_over);
    CHECK(ratio >= 4.0 && full_over >= 4.0, "model MLA KV ratio >= 4x at mla_rank = d_model/4");
    wubu_free(&m);
    return 0;
}

static int check_mla_checkpoint_parity(void)
{
    WuBuConfig cfg = make_mla_cfg(16u);
    WuBuModel m;
    if (wubu_init(&m, &cfg, 321ULL) != 0) {
        CHECK(0, "MLA model init for checkpoint parity");
        return -1;
    }
    uint8_t seq[16];
    for (size_t i = 0; i < sizeof(seq); i++) seq[i] = (uint8_t)('A' + (i % 7u));
    float la[256], lb[256];
    memset(la, 0, sizeof(la));
    memset(lb, 0, sizeof(lb));
    int ok_a = (wubu_seq_logits(&m, seq, sizeof(seq), 2u, la) == 0);
    const char *path = "/tmp/test_mla_canvas_ckpt.wubu";
    int save_ok = (wubu_save(&m, path, false) == 0);
    WuBuModel m2;
    memset(&m2, 0, sizeof(m2));
    int load_ok = (wubu_load(&m2, path) == 0);
    remove(path);
    CHECK(ok_a && save_ok && load_ok, "MLA checkpoint save/load roundtrip");
    double maxdiff = 1e30;
    if (save_ok && load_ok) {
        CHECK(m2.cfg.mla_rank == m.cfg.mla_rank &&
              m2.cfg.mla_rope_dim == m.cfg.mla_rope_dim,
              "MLA KV metadata persisted (rank/rope_dim)");
        int ok_b = (wubu_seq_logits(&m2, seq, sizeof(seq), 2u, lb) == 0);
        CHECK(ok_b, "MLA checkpoint logits call");
        maxdiff = 0.0;
        for (size_t i = 0; i < 256u; i++) {
            double d = fabs((double)la[i] - (double)lb[i]);
            if (d > maxdiff) maxdiff = d;
        }
        printf("[mla_canvas] MLA checkpoint logits max|diff| = %.3e (gate < 1e-6)\n", maxdiff);
        CHECK(maxdiff < 1e-6, "MLA checkpoint logits parity < 1e-6");
        wubu_free(&m2);
    }
    wubu_free(&m);
    return 0;
}

static int check_mla_training_bpc_drop(void)
{
    WuBuConfig cfg = make_mla_cfg(16u);
    WuBuModel m;
    if (wubu_init(&m, &cfg, 777ULL) != 0) {
        CHECK(0, "MLA model init for 100-step training");
        return -1;
    }
    static const char pattern[] = "wubu latent ball canvas diffusion cache.\n";
    const size_t plen = sizeof(pattern) - 1u;
    const size_t n = 2048u;
    uint8_t *corpus = (uint8_t *)malloc(n);
    CHECK(corpus != NULL, "MLA training corpus alloc");
    if (!corpus) { wubu_free(&m); return -1; }
    for (size_t i = 0; i < n; i++) corpus[i] = (uint8_t)pattern[i % plen];

    WuBuEvalStats before;
    memset(&before, 0, sizeof(before));
    int eb = wubu_eval_bytes(&m, corpus, 512u, 1, &before);
    CHECK(eb == 0 && isfinite(before.bpc), "MLA pre-training eval BPC finite");

    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 100;
    tc.batch_size = 2;
    tc.num_workers = 1;
    tc.lr_max = 5e-3;
    tc.lr_min = 5e-4;
    tc.warmup_steps = 5;
    tc.grad_clip = 1.0;
    tc.hclip_riem = 2.0;
    tc.eval_every = 1000;
    tc.eval_batches = 1;
    tc.seed = 42ULL;
    WuBuTrainStats ts;
    memset(&ts, 0, sizeof(ts));
    int tr = wubu_train(&m, corpus, n, corpus, 512u, &tc, &ts);
    CHECK(tr == 0 && ts.steps_done == 100u, "MLA 100-step training completed");

    WuBuEvalStats after;
    memset(&after, 0, sizeof(after));
    int ea = wubu_eval_bytes(&m, corpus, 512u, 1, &after);
    CHECK(ea == 0 && isfinite(after.bpc), "MLA post-training eval BPC finite");
    printf("[mla_canvas] MLA 100-step BPC: %.4f -> %.4f (drop %.4f)\n",
           before.bpc, after.bpc, before.bpc - after.bpc);
    CHECK(after.bpc < before.bpc, "MLA 100-step training BPC drop");

    free(corpus);
    wubu_free(&m);
    return 0;
}

/* ---------------- 3. Live 2D CanvasGPT masked diffusion ---------------- */

typedef struct {
    const WuBuModel *m;
    uint32_t rows;
    uint32_t cols;
    uint32_t loops;
    uint32_t vocab;
    uint32_t mask_token;
    int saw_nonfinite;
    int callbacks;
} CanvasLiveCtx;

static void canvas_live_logits_cb(const uint32_t *grid, uint32_t n_pos,
                                  uint32_t step, uint32_t steps, void *vctx,
                                  float *logits_out)
{
    (void)step; (void)steps;
    CanvasLiveCtx *cc = (CanvasLiveCtx *)vctx;
    if (!cc || !grid || !logits_out) return;
    cc->callbacks++;
    const uint32_t rows = cc->rows, cols = cc->cols;
    size_t cap = (size_t)rows * ((size_t)cols + 1u) + 2u;
    uint8_t *seq = (uint8_t *)malloc(cap);
    if (!seq) {
        cc->saw_nonfinite = 1;
        return;
    }
    for (uint32_t pos = 0; pos < n_pos; pos++) {
        uint32_t r = pos / cols, c = pos % cols;
        size_t n = 0u;
        for (uint32_t rr = 0; rr < r; rr++) {
            for (uint32_t cx = 0; cx < cols; cx++) {
                uint32_t tok = grid[rr * cols + cx];
                seq[n++] = (uint8_t)((tok == cc->mask_token) ? (uint32_t)'?' : tok);
            }
            seq[n++] = (uint8_t)'\n';
        }
        for (uint32_t cx = 0; cx < c; cx++) {
            uint32_t tok = grid[r * cols + cx];
            seq[n++] = (uint8_t)((tok == cc->mask_token) ? (uint32_t)'?' : tok);
        }
        if (n == 0u) seq[n++] = (uint8_t)'\n';
        float *row = logits_out + (size_t)pos * (size_t)cc->vocab;
        if (wubu_seq_logits(cc->m, seq, n, cc->loops, row) != 0) {
            cc->saw_nonfinite = 1;
            memset(row, 0, (size_t)cc->vocab * sizeof(float));
        }
        for (uint32_t v = 0; v < cc->vocab; v++) {
            if (!isfinite(row[v])) cc->saw_nonfinite = 1;
        }
    }
    free(seq);
}

static int check_canvas_diffusion(void)
{
    WuBuConfig cfg = make_mla_cfg(16u);
    WuBuModel m;
    if (wubu_init(&m, &cfg, 999ULL) != 0) {
        CHECK(0, "Canvas diffusion model init");
        return -1;
    }
    const uint32_t rows = 4u, cols = 4u, n_cells = rows * cols;
    const uint32_t vocab = m.cfg.vocab_size;
    const uint32_t mask_tok = vocab - 1u;
    uint32_t initial[16], out[16];
    for (uint32_t i = 0; i < n_cells; i++) initial[i] = mask_tok;

    WuBuDiffusionConfig dc;
    memset(&dc, 0, sizeof(dc));
    dc.vocab = vocab;
    dc.steps = 4u;
    dc.mask_token = mask_tok;
    dc.unmask_fraction = 1.0f / 4.0f;
    dc.min_unmask = 1u;
    dc.temperature = 1.0f;
    dc.confidence_mode = 0u;
    dc.rows = rows;
    dc.cols = cols;

    CanvasLiveCtx cc;
    memset(&cc, 0, sizeof(cc));
    cc.m = &m;
    cc.rows = rows;
    cc.cols = cols;
    cc.loops = 2u;
    cc.vocab = vocab;
    cc.mask_token = mask_tok;

    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, 12345ULL);
    WuBuDiffusionStats st;
    memset(&st, 0, sizeof(st));
    int rc = wubu_canvas_diffusion_unmask(&dc, initial, canvas_live_logits_cb,
                                          &cc, &rng, out, &st);
    CHECK(rc == 0, "canvas diffusion unmask rc==0");
    CHECK(cc.callbacks == 4, "canvas diffusion called live model logits each step");
    CHECK(!cc.saw_nonfinite, "canvas diffusion logits finite");
    CHECK(st.initial_masked == n_cells, "canvas diffusion all cells initially masked");
    CHECK(st.remaining_masked == 0u, "canvas diffusion reached 100% unmasked");
    CHECK(st.unmasked_total == n_cells, "canvas diffusion unmasked total == page cells");
    CHECK(st.history_len == 4u, "canvas diffusion recorded 4 steps");

    int monotone = 1;
    uint32_t prev_rem = n_cells;
    for (uint32_t h = 0; h < st.history_len; h++) {
        if (st.step_unmasked[h] == 0u) monotone = 0;
        if (st.step_remaining[h] >= prev_rem) monotone = 0;
        if (st.step_masked[h] > prev_rem) monotone = 0;
        prev_rem = st.step_remaining[h];
    }
    CHECK(monotone, "canvas diffusion unmasked count monotone to 100%");

    int distinct = 0;
    int seen[256];
    memset(seen, 0, sizeof(seen));
    for (uint32_t i = 0; i < n_cells; i++) {
        CHECK(out[i] < vocab && out[i] != mask_tok, "canvas diffusion token valid & not mask");
        if (out[i] < 256u && !seen[out[i]]) { seen[out[i]] = 1; distinct++; }
    }
    CHECK(distinct >= 2, "canvas diffusion produced non-degenerate tokens");

    double mean_bn2 = wubu_canvas_page_mean_ball_norm2(rows, cols,
                                                       wubu_layer_curvature(&m, 0));
    printf("[mla_canvas] canvas diffusion steps=%u remaining=%u distinct=%d ball_norm2_mean=%.6f\n",
           st.steps_used, st.remaining_masked, distinct, mean_bn2);
    CHECK(mean_bn2 > 0.0 && mean_bn2 < 1.0, "canvas page nested inside the Poincare ball");

    wubu_free(&m);
    return 0;
}

int main(void)
{
    printf("=== test_mla_canvas ===\n");
    check_mla_gradients();
    check_mla_kv_ratio_model();
    check_mla_checkpoint_parity();
    check_mla_training_bpc_drop();
    check_canvas_diffusion();
    printf("[mla_canvas] %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

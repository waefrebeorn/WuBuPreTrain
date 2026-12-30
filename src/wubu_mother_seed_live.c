/*
 * wubu_mother_seed_live.c -- Live Streaming Dory2.0 Mother-Seed Geodesic
 * Grafting Driver.
 *
 * Flow:
 *   1. stream row blocks out of a safetensors embedding shard (bounded RAM)
 *   2. project each block onto the student's interior Poincare ball with
 *      Plato's Key (randomized-SVD spectral projection + geodesic exp_0)
 *   3. optionally geodesically blend externally supplied teacher-pool ball
 *      rows into the embedding table via exp_s(a log_s(t))
 *   4. train a matched-budget control and the grafted student, measure the
 *      held-out BPC drop, and fail closed unless max_bn2 < bn2_max
 *   5. save the checkpoint atomically and prove the reload is exact
 */
#include "wubu_mother_seed_live.h"
#include "wubu_plato_absorb.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- *
 * Deterministic RNG + corpus helpers
 * ------------------------------------------------------------------------- */

static uint64_t live_rng(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static const char *const LIVE_WORDS[] = {
    "wubu", "ball", "curve", "tangent", "loop", "plato", "key", "graft",
    "student", "teacher", "shard", "manifold", "geodesic", "token", "stream",
    "batch", "seed", "dory", "poincare", "hole", "inside", "closure"
};
#define LIVE_N_WORDS (sizeof(LIVE_WORDS) / sizeof(LIVE_WORDS[0]))

static void live_fill_corpus(uint8_t *buf, size_t len, uint64_t seed)
{
    if (!buf || len == 0u) return;
    uint64_t rng = seed ? seed : UINT64_C(0x5755425557495A);
    size_t pos = 0u;
    while (pos < len) {
        size_t word = (size_t)(live_rng(&rng) % LIVE_N_WORDS);
        const char *w = LIVE_WORDS[word];
        size_t wl = strlen(w);
        for (size_t i = 0u; i < wl && pos < len; i++) buf[pos++] = (uint8_t)w[i];
        if (pos < len) {
            uint64_t sep_roll = live_rng(&rng) % 5u;
            buf[pos++] = (sep_roll == 0u) ? (uint8_t)'\n' : (uint8_t)' ';
        }
    }
}

static int live_read_file(const char *path, uint8_t **out, size_t *out_len)
{
    if (!path || !out || !out_len) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return -1; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
    size_t n = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(n ? n : 1u);
    if (!buf) { fclose(fp); return -1; }
    if (n > 0u && fread(buf, 1u, n, fp) != n) {
        free(buf); fclose(fp); return -1;
    }
    fclose(fp);
    *out = buf;
    *out_len = n;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Config helpers
 * ------------------------------------------------------------------------- */

void wubu_mother_seed_live_default_cfg(WuBuMotherSeedLiveCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    WuBuConfig preset = wubu_preset(WUBU_SCALE_TINY);
    cfg->n_layers   = preset.n_layers;
    cfg->d_model    = preset.d_model;
    cfg->n_heads    = preset.n_heads;
    cfg->d_ff       = preset.d_ff;
    cfg->vocab_size = preset.vocab_size;
    cfg->ctx_len    = preset.ctx_len;

    cfg->tensor_name       = "model.embed_tokens.weight";
    cfg->ball_tensor       = "teacher.ball_rows";
    cfg->block_rows        = 0u;   /* largest block that fits the shard buffer */
    cfg->max_rows          = 0u;
    cfg->target_row_offset = 0u;
    cfg->pool_row_offset   = 0u;
    cfg->graft_alpha       = 0.5;

    cfg->curvature       = 0.0;    /* derive from student layer 0 */
    cfg->max_norm_ratio  = 0.85;
    cfg->eps             = 1e-12;
    cfg->bn2_max         = 0.85;

    cfg->steps           = 40u;
    cfg->batch_size      = 4u;
    cfg->power_iters     = 2u;
    cfg->seed            = 42u;
    cfg->lr_max          = 0.01;
    cfg->lr_min          = 0.001;
    cfg->weight_decay    = 0.01;
    cfg->grad_clip       = 1.0;
    cfg->min_bpc_drop    = 0.05;

    cfg->repo            = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
    cfg->license         = "OpenMDW 1.1";
}

static int live_config_to_model(const WuBuMotherSeedLiveCfg *cfg, WuBuConfig *out)
{
    if (!cfg || !out) return -1;
    WuBuConfig c = wubu_preset(WUBU_SCALE_TINY);
    if (cfg->n_layers > 0u)   c.n_layers   = cfg->n_layers;
    if (cfg->d_model > 0u)    c.d_model    = cfg->d_model;
    if (cfg->n_heads > 0u)    c.n_heads    = cfg->n_heads;
    if (cfg->d_ff > 0u)       c.d_ff       = cfg->d_ff;
    if (cfg->vocab_size > 0u) c.vocab_size = cfg->vocab_size;
    if (cfg->ctx_len > 0u)    c.ctx_len    = cfg->ctx_len;
    if (c.vocab_size > WUBU_MODEL_MAX_VOCAB) return -1;
    if (c.n_layers == 0u || c.n_layers > WUBU_MODEL_MAX_LAYERS) return -1;
    if (c.d_model == 0u || c.n_heads == 0u || c.d_model % c.n_heads != 0u) return -1;
    if (c.d_ff == 0u || c.ctx_len < 2u) return -1;
    char err[256];
    err[0] = '\0';
    if (wubu_validate_config(&c, err, sizeof(err)) != 0) return -1;
    *out = c;
    return 0;
}

static double live_curvature(const WuBuModel *m, const WuBuMotherSeedLiveCfg *cfg)
{
    double c = (cfg && cfg->curvature > 0.0) ? cfg->curvature : 0.0;
    if (!(c > 0.0) || !isfinite(c)) {
        c = wubu_layer_curvature(m, 0u);
        if (!(c > 0.0) || !isfinite(c)) c = 1.0;
    }
    return c;
}

static double live_embedding_max_bn2(const WuBuModel *m, double c)
{
    if (!m || !m->params || m->cfg.d_model == 0u) return -1.0;
    const size_t V = (size_t)m->cfg.vocab_size;
    const size_t D = (size_t)m->cfg.d_model;
    const float *emb = m->params + m->off_emb;
    double worst = 0.0;
    for (size_t v = 0u; v < V; v++) {
        double r2 = 0.0;
        for (size_t j = 0u; j < D; j++) {
            double x = (double)emb[v * D + j];
            r2 += x * x;
        }
        double bn2 = c * r2;
        if (!isfinite(bn2)) return -1.0;
        if (bn2 > worst) worst = bn2;
    }
    return worst;
}

static int live_clamp_embeddings(WuBuModel *m, double c, double ratio, double eps)
{
    if (!m || !m->params) return -1;
    const size_t V = (size_t)m->cfg.vocab_size;
    const size_t D = (size_t)m->cfg.d_model;
    float *emb = m->params + m->off_emb;
    double *row = (double *)malloc(D * sizeof(double));
    if (!row) return -1;
    for (size_t v = 0u; v < V; v++) {
        for (size_t j = 0u; j < D; j++) row[j] = (double)emb[v * D + j];
        if (wubu_absorb_clamp(row, (uint32_t)D, c, ratio, eps) != 0) {
            free(row);
            return -1;
        }
        for (size_t j = 0u; j < D; j++) emb[v * D + j] = (float)row[j];
    }
    free(row);
    return 0;
}

static int live_eval_bpc(const WuBuModel *m, const uint8_t *data, size_t len,
                         double *out_bpc, double *out_max_bn2)
{
    if (!m || !data || len < (size_t)m->cfg.ctx_len + 2u) return -1;
    WuBuEvalStats ev;
    memset(&ev, 0, sizeof(ev));
    if (wubu_eval_bytes(m, data, len, 64, &ev) != 0) return -1;
    if (!isfinite(ev.bpc) || ev.bpc <= 0.0) return -1;
    if (!isfinite(ev.max_ball_norm2)) return -1;
    if (out_bpc) *out_bpc = ev.bpc;
    if (out_max_bn2) *out_max_bn2 = ev.max_ball_norm2;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Streaming mother-seed graft
 * ------------------------------------------------------------------------- */

int wubu_mother_seed_graft_stream(WuBuModel *model,
                                  const char *shard_path,
                                  const char *tensor_name,
                                  const WuBuMotherSeedLiveCfg *cfg,
                                  WuBuMotherSeedLiveReport *report)
{
    if (!model || !model->params || !shard_path || !shard_path[0]) return -1;
    WuBuMotherSeedLiveCfg defc;
    if (!cfg) { wubu_mother_seed_live_default_cfg(&defc); cfg = &defc; }
    if (!(cfg->bn2_max > 0.0) || cfg->bn2_max >= 1.0) return -1;

    WuBuShard shard;
    memset(&shard, 0, sizeof(shard));
    if (wubu_shard_load_header(shard_path, &shard) != 0) return -1;

    const char *tname = (tensor_name && tensor_name[0])
                      ? tensor_name : "model.embed_tokens.weight";
    const WuBuShardTensorInfo *ti = wubu_shard_find(&shard, tname);
    if (!ti) {
        for (size_t i = 0u; i < shard.count; i++) {
            if (shard.tensors[i].rank == 2u) { ti = &shard.tensors[i]; break; }
        }
    }
    if (!ti || ti->rank != 2u) { wubu_shard_free(&shard); return -1; }

    WuBuShardStream st;
    if (wubu_shard_stream_open(&st, shard_path, &shard, ti, cfg->block_rows) != 0) {
        wubu_shard_free(&shard);
        return -1;
    }

    const uint64_t V = (uint64_t)model->cfg.vocab_size;
    uint64_t row_offset = (uint64_t)cfg->target_row_offset;
    if (row_offset >= V) { wubu_shard_free(&shard); return -1; }
    uint64_t limit = (cfg->max_rows > 0u) ? cfg->max_rows : ti->shape[0];
    if (limit > ti->shape[0]) limit = ti->shape[0];
    if (limit > V - row_offset) limit = V - row_offset;
    if (limit == 0u) { wubu_shard_free(&shard); return -1; }

    float *block = (float *)malloc((size_t)st.block_elems * sizeof(float));
    if (!block) { wubu_shard_free(&shard); return -1; }

    uint64_t blocks = 0u, rows_streamed = 0u, rows_grafted = 0u;
    double energy_sum = 0.0, corr_min = 1.0, max_bn2 = 0.0;
    uint32_t dim_in = 0u, dim_out = 0u;
    double curvature = live_curvature(model, cfg);
    int rc = 0;

    while (rows_streamed < limit) {
        uint64_t base_off = 0u;
        uint32_t rows = 0u;
        int s = wubu_shard_stream_next(&st, block, (size_t)st.block_elems,
                                       &base_off, &rows);
        if (s == 1) break;
        if (s != 0 || rows == 0u) { rc = -1; break; }
        uint64_t take = rows;
        if (rows_streamed + take > limit) take = limit - rows_streamed;
        if (take < rows) rows = (uint32_t)take;

        WuBuMotherSeedCfg mcfg;
        wubu_mother_seed_default_cfg(&mcfg);
        mcfg.curvature = curvature;
        mcfg.max_norm_ratio = cfg->max_norm_ratio;
        mcfg.seed = (uint32_t)(cfg->seed & 0xFFFFFFFFu);
        mcfg.power_iters = cfg->power_iters;
        mcfg.target_row_offset = (uint32_t)(row_offset + rows_streamed);
        mcfg.max_rows = 0u;
        mcfg.repo = cfg->repo;
        mcfg.license = cfg->license;

        /* Snapshot destination rows so the projected seed can be geodesically
         * blended instead of overwriting a trained embedding table. */
        const uint32_t d_out = model->cfg.d_model;
        const uint32_t target_off = mcfg.target_row_offset;
        uint64_t snap_n = (uint64_t)rows;
        if (snap_n > (uint64_t)model->cfg.vocab_size - (uint64_t)target_off)
            snap_n = (uint64_t)model->cfg.vocab_size - (uint64_t)target_off;
        double *orig_rows = snap_n
            ? (double *)malloc((size_t)snap_n * d_out * sizeof(double)) : NULL;
        double *tmp1 = (double *)malloc((size_t)d_out * sizeof(double));
        double *tmp2 = (double *)malloc((size_t)d_out * sizeof(double));
        double *tmp3 = (double *)malloc((size_t)d_out * sizeof(double));
        double *tmp4 = (double *)malloc((size_t)d_out * sizeof(double));
        if ((snap_n && !orig_rows) || !tmp1 || !tmp2 || !tmp3 || !tmp4) {
            free(orig_rows); free(tmp1); free(tmp2); free(tmp3); free(tmp4);
            rc = -1;
            break;
        }
        if (snap_n) {
            const float *emb0 = model->params + model->off_emb;
            for (size_t r = 0u; r < (size_t)snap_n; r++)
                for (uint32_t j = 0u; j < d_out; j++)
                    orig_rows[r * d_out + j] =
                        (double)emb0[(target_off + r) * (size_t)d_out + j];
        }

        WuBuMotherSeedReport mrep;
        memset(&mrep, 0, sizeof(mrep));
        if (wubu_plato_absorb_mother_seed_slice(model, shard_path, &shard, ti,
                                                base_off, rows, &mcfg, &mrep) != 0) {
            free(orig_rows); free(tmp1); free(tmp2); free(tmp3); free(tmp4);
            rc = -1;
            break;
        }

        double block_bn2 = mrep.max_bn2;
        double alpha = cfg->graft_alpha;
        double rmax = cfg->max_norm_ratio;
        if (!(rmax > 0.0) || !(rmax < 1.0)) rmax = 0.85;
        double eps = (cfg->eps > 0.0 && cfg->eps < 1.0) ? cfg->eps : 1e-12;
        if (isfinite(alpha) && alpha >= 0.0 && alpha < 1.0 && snap_n > 0u) {
            float *embw = model->params + model->off_emb;
            size_t blend_rows = (size_t)mrep.rows_written;
            if (blend_rows > (size_t)snap_n) blend_rows = (size_t)snap_n;
            for (size_t r = 0u; r < blend_rows; r++) {
                for (uint32_t j = 0u; j < d_out; j++)
                    tmp1[j] = orig_rows[r * d_out + j];
                if (wubu_absorb_clamp(tmp1, d_out, curvature, rmax, eps) != 0 ||
                    wubu_absorb_log0(tmp1, d_out, curvature, eps, tmp2) != 0) {
                    rc = -1;
                    break;
                }
                for (uint32_t j = 0u; j < d_out; j++)
                    tmp1[j] = (double)embw[(target_off + r) * (size_t)d_out + j];
                if (wubu_absorb_clamp(tmp1, d_out, curvature, rmax, eps) != 0 ||
                    wubu_absorb_log0(tmp1, d_out, curvature, eps, tmp3) != 0) {
                    rc = -1;
                    break;
                }
                for (uint32_t j = 0u; j < d_out; j++)
                    tmp1[j] = (1.0 - alpha) * tmp2[j] + alpha * tmp3[j];
                if (wubu_absorb_exp0(tmp1, d_out, curvature, rmax, eps, tmp4) != 0 ||
                    wubu_absorb_clamp(tmp4, d_out, curvature, rmax, eps) != 0) {
                    rc = -1;
                    break;
                }
                double r2 = 0.0;
                for (uint32_t j = 0u; j < d_out; j++) {
                    embw[(target_off + r) * (size_t)d_out + j] = (float)tmp4[j];
                    r2 += tmp4[j] * tmp4[j];
                }
                double bn2 = curvature * r2;
                if (!isfinite(bn2)) { rc = -1; break; }
                if (bn2 > block_bn2) block_bn2 = bn2;
            }
        }
        free(orig_rows); free(tmp1); free(tmp2); free(tmp3); free(tmp4);
        if (rc != 0) break;

        blocks += 1u;
        rows_streamed += take;
        rows_grafted += mrep.rows_written;
        energy_sum += mrep.spectral_energy * (double)mrep.rows_written;
        if (mrep.cosine_corr < corr_min) corr_min = mrep.cosine_corr;
        if (block_bn2 > max_bn2) max_bn2 = block_bn2;
        if (dim_in == 0u) dim_in = mrep.dim_in;
        dim_out = mrep.dim_out;
        if (!isfinite(max_bn2) || max_bn2 >= cfg->bn2_max) { rc = -1; break; }
    }

    free(block);
    wubu_shard_stream_close(&st);
    wubu_shard_free(&shard);
    if (rc != 0) return rc;

    if (rows_grafted == 0u) return -1;
    if (report) {
        report->blocks_streamed += blocks;
        report->rows_streamed += rows_streamed;
        report->rows_grafted += rows_grafted;
        report->dim_in = dim_in;
        report->dim_out = dim_out;
        report->spectral_energy = (rows_grafted > 0u)
            ? energy_sum / (double)rows_grafted : 0.0;
        if (report->cosine_corr_min == 0.0 || corr_min < report->cosine_corr_min)
            report->cosine_corr_min = corr_min;
        if (max_bn2 > report->absorb_max_bn2) report->absorb_max_bn2 = max_bn2;
        if (max_bn2 > report->max_bn2) report->max_bn2 = max_bn2;
        report->curvature = curvature;
    }
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Geodesic graft of external teacher-pool ball rows
 * ------------------------------------------------------------------------- */

/* True Poincare geodesic interpolant between two points s, t in B_c^dim:
 *   gamma(alpha) = exp_s(alpha * log_s(t))
 *                = s (+) (alpha (x) ((-s) (+) t))
 * with Mobius addition (+) and gyrovector scaling
 *   alpha (x) u = (1/sqrt(c)) * tanh(alpha * atanh(sqrt(c) * ||u||)) * u/||u||.
 * Unlike tangent-space interpolation at the origin this traces the actual
 * hyperbolic geodesic, so d(s, gamma(alpha)) = alpha * d(s, t). */
static int live_geodesic_interp(const double *s, const double *t, uint32_t dim,
                                double c, double alpha, double rmax, double eps,
                                double *out)
{
    if (!s || !t || !out || dim == 0u || !(c > 0.0) ||
        !(alpha >= 0.0) || !(alpha <= 1.0) ||
        !(rmax > 0.0) || !(rmax < 1.0) ||
        !(eps > 0.0) || !(eps < 1.0)) return -1;

    double *neg_s = (double *)malloc((size_t)dim * sizeof(double));
    double *u     = (double *)malloc((size_t)dim * sizeof(double));
    double *w     = (double *)malloc((size_t)dim * sizeof(double));
    if (!neg_s || !u || !w) { free(neg_s); free(u); free(w); return -1; }

    for (uint32_t j = 0u; j < dim; j++) neg_s[j] = -s[j];
    /* Intermediate mobius_add uses 1-eps so only the final blend is clamped
     * to the requested interior ratio rmax. */
    int rc = wubu_absorb_mobius_add(neg_s, t, dim, c, 1.0 - eps, eps, u);
    if (rc == 0) {
        double un2 = 0.0;
        for (uint32_t j = 0u; j < dim; j++) un2 += u[j] * u[j];
        double un = sqrt(un2);
        double sc = sqrt(c);
        double scale = 0.0;
        if (un > 0.0 && alpha > 0.0) {
            double arg = sc * un;
            double lim = 1.0 - eps;
            if (arg > lim) arg = lim;
            scale = tanh(alpha * atanh(arg)) / (sc * un);
        }
        for (uint32_t j = 0u; j < dim; j++) w[j] = u[j] * scale;
        rc = wubu_absorb_mobius_add(s, w, dim, c, 1.0 - eps, eps, out);
    }
    if (rc == 0) rc = wubu_absorb_clamp(out, dim, c, rmax, eps);
    free(neg_s); free(u); free(w);
    return rc;
}

int wubu_mother_seed_graft_ball_rows(WuBuModel *model,
                                     const float *ball_rows, size_t n_rows,
                                     uint32_t dim, uint64_t row_offset,
                                     const WuBuMotherSeedLiveCfg *cfg,
                                     double *out_max_bn2)
{
    if (out_max_bn2) *out_max_bn2 = 0.0;
    if (!model || !model->params || !ball_rows || n_rows == 0u || dim == 0u)
        return -1;
    WuBuMotherSeedLiveCfg defc;
    if (!cfg) { wubu_mother_seed_live_default_cfg(&defc); cfg = &defc; }

    const uint32_t D = model->cfg.d_model;
    const uint64_t V = (uint64_t)model->cfg.vocab_size;
    if (D == 0u || row_offset >= V || n_rows > V - row_offset) return -1;
    double alpha = cfg->graft_alpha;
    if (!(alpha >= 0.0) || alpha > 1.0 || !isfinite(alpha)) return -1;
    double c = live_curvature(model, cfg);
    double rmax = cfg->max_norm_ratio;
    if (!(rmax > 0.0) || !(rmax < 1.0)) rmax = 0.85;
    double eps = (cfg->eps > 0.0 && cfg->eps < 1.0) ? cfg->eps : 1e-12;
    if (cfg->bn2_max > 0.0 && rmax * rmax >= cfg->bn2_max) return -1;

    uint32_t dm = (dim > D) ? D : dim;
    double *t_lift  = (double *)malloc((size_t)D * sizeof(double));
    double *s_row   = (double *)malloc((size_t)D * sizeof(double));
    double *out_row = (double *)malloc((size_t)D * sizeof(double));
    if (!t_lift || !s_row || !out_row) {
        free(t_lift); free(s_row); free(out_row);
        return -1;
    }

    float *emb = model->params + model->off_emb;
    double worst = 0.0;
    int rc = 0;
    for (size_t i = 0u; i < n_rows && rc == 0; i++) {
        /* Isometrically lift the source ball row into the D-dimensional ball:
         * leading coordinates are kept, the remainder is zero-padded. */
        const float *src = ball_rows + i * (size_t)dim;
        for (uint32_t j = 0u; j < D; j++)
            t_lift[j] = (j < dm) ? (double)src[j] : 0.0;
        if (wubu_absorb_clamp(t_lift, D, c, rmax, eps) != 0) { rc = -1; break; }

        float *dst = emb + (row_offset + (uint64_t)i) * (size_t)D;
        for (uint32_t j = 0u; j < D; j++) s_row[j] = (double)dst[j];
        if (wubu_absorb_clamp(s_row, D, c, rmax, eps) != 0) { rc = -1; break; }

        if (live_geodesic_interp(s_row, t_lift, D, c, alpha, rmax, eps,
                                 out_row) != 0) { rc = -1; break; }

        double r2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) r2 += out_row[j] * out_row[j];
        double bn2 = c * r2;
        if (!isfinite(bn2)) { rc = -1; break; }
        if (bn2 > worst) worst = bn2;
        if (cfg->bn2_max > 0.0 && bn2 >= cfg->bn2_max) { rc = -1; break; }
        for (uint32_t j = 0u; j < D; j++) dst[j] = (float)out_row[j];
    }

    free(t_lift); free(s_row); free(out_row);
    if (rc != 0) return rc;
    if (out_max_bn2) *out_max_bn2 = worst;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Matched-budget live training
 * ------------------------------------------------------------------------- */

static int live_train_matched(WuBuModel *m, const uint8_t *train, size_t train_len,
                              const uint8_t *val, size_t val_len,
                              const WuBuMotherSeedLiveCfg *cfg,
                              double *out_bpc, double *out_max_bn2)
{
    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = (int)cfg->steps;
    tc.max_seconds = 0.0;
    tc.batch_size = (int)cfg->batch_size;
    tc.num_workers = 1;
    tc.lr_max = cfg->lr_max;
    tc.lr_min = cfg->lr_min;
    tc.warmup_steps = (cfg->steps >= 20u) ? (int)(cfg->steps / 10u) : 1;
    tc.weight_decay = cfg->weight_decay;
    tc.grad_clip = cfg->grad_clip;
    tc.hclip_riem = 2.0;
    tc.eval_every = (int)(cfg->steps ? cfg->steps : 1u);
    tc.eval_batches = 8;
    tc.seed = cfg->seed;
    tc.save_opt_state = false;
    tc.max_bn2_guard = cfg->bn2_max;
    tc.lr_schedule = (WuBuLrSchedule)m->cfg.lr_schedule;
    tc.warmup_frac = (double)m->cfg.warmup_frac;
    tc.decay_frac = (double)m->cfg.decay_frac;
    tc.min_lr_ratio = (double)m->cfg.min_lr_ratio;
    tc.opt_type = (WuBuOptType)m->cfg.opt_type;
    tc.muon_lr = (double)m->cfg.muon_lr;
    tc.muon_beta = (double)m->cfg.muon_beta;
    tc.ns_steps = (int)m->cfg.ns_steps;
    tc.ns_a = (double)m->cfg.ns_a;
    tc.ns_b = (double)m->cfg.ns_b;
    tc.ns_c = (double)m->cfg.ns_c;

    WuBuTrainStats st;
    memset(&st, 0, sizeof(st));
    if (wubu_train(m, train, train_len, val, val_len, &tc, &st) != 0) return -1;
    if (!isfinite(st.final_val_bpc) || st.final_val_bpc <= 0.0) return -1;
    if (!isfinite(st.max_ball_norm2)) return -1;
    if (out_bpc) *out_bpc = st.final_val_bpc;
    if (out_max_bn2) *out_max_bn2 = st.max_ball_norm2;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Checkpoint reload verification
 * ------------------------------------------------------------------------- */

static int live_verify_reload(const WuBuModel *student, const char *path,
                              uint64_t *out_params, bool *out_exact)
{
    if (out_params) *out_params = 0u;
    if (out_exact) *out_exact = false;
    if (!student || !path || !path[0]) return -1;

    WuBuModel reloaded;
    memset(&reloaded, 0, sizeof(reloaded));
    if (wubu_load(&reloaded, path) != 0) return -1;

    bool same_params = (reloaded.n_params == student->n_params) &&
                       (reloaded.n_params > 0u) &&
                       (memcmp(reloaded.params, student->params,
                               student->n_params * sizeof(float)) == 0);
    bool same_cfg = (wubu_config_fingerprint(&reloaded.cfg) ==
                     wubu_config_fingerprint(&student->cfg));

    if (out_params) *out_params = (uint64_t)reloaded.n_params;
    if (out_exact) *out_exact = (same_params && same_cfg);
    wubu_free(&reloaded);
    return (same_params && same_cfg) ? 0 : -1;
}

/* ------------------------------------------------------------------------- *
 * End-to-end live grafting driver
 * ------------------------------------------------------------------------- */

int wubu_mother_seed_live_run(const WuBuMotherSeedLiveCfg *cfg,
                              WuBuMotherSeedLiveReport *report)
{
    WuBuMotherSeedLiveReport local;
    memset(&local, 0, sizeof(local));
    local.status = -1;
    local.cosine_corr_min = 1.0;
    if (!cfg) return -1;
    if (cfg->steps == 0u || cfg->batch_size == 0u || cfg->steps > 100000u) return -1;
    if (!(cfg->bn2_max > 0.0) || cfg->bn2_max >= 1.0) return -1;
    if (!(cfg->min_bpc_drop >= 0.0)) return -1;

    WuBuConfig scfg;
    if (cfg->warm_start_path && cfg->warm_start_path[0]) {
        /* An existing trained checkpoint defines the geometry for BOTH the
         * matched-budget control and the grafted student. */
        WuBuModel tpl;
        memset(&tpl, 0, sizeof(tpl));
        if (wubu_load(&tpl, cfg->warm_start_path) != 0) return -1;
        scfg = tpl.cfg;
        wubu_free(&tpl);
    } else if (live_config_to_model(cfg, &scfg) != 0) {
        return -1;
    }

    uint8_t *train = NULL;
    uint8_t *val = NULL;
    size_t train_len = 0u;
    size_t val_len = 0u;
    WuBuModel control, student;
    bool control_ok = false, student_ok = false;
    memset(&control, 0, sizeof(control));
    memset(&student, 0, sizeof(student));

    if (cfg->train_path && cfg->train_path[0]) {
        if (live_read_file(cfg->train_path, &train, &train_len) != 0) goto cleanup;
    } else {
        train_len = 8192u;
        train = (uint8_t *)malloc(train_len);
        if (!train) goto cleanup;
        live_fill_corpus(train, train_len, cfg->seed ^ UINT64_C(0xA1B2C3D4E5F60718));
    }
    if (cfg->val_path && cfg->val_path[0]) {
        if (live_read_file(cfg->val_path, &val, &val_len) != 0) goto cleanup;
    } else {
        val_len = 2048u;
        val = (uint8_t *)malloc(val_len);
        if (!val) goto cleanup;
        live_fill_corpus(val, val_len, cfg->seed ^ UINT64_C(0x0F1E2D3C4B5A6978));
    }

    /* Matched-budget control: same starting point (fresh init or the same
     * warm-start checkpoint), identical training, no graft. */
    const bool warm_start = (cfg->warm_start_path && cfg->warm_start_path[0]);
    if (warm_start) {
        if (wubu_load(&control, cfg->warm_start_path) != 0) goto cleanup;
        local.warm_started = true;
    } else if (wubu_init(&control, &scfg, cfg->seed) != 0) {
        goto cleanup;
    }
    control_ok = true;
    double control_bpc = 0.0, control_bn2 = 0.0;
    if (live_train_matched(&control, train, train_len, val, val_len, cfg,
                           &control_bpc, &control_bn2) != 0) goto cleanup;
    local.control_bpc = control_bpc;
    if (control_bn2 > local.max_bn2) local.max_bn2 = control_bn2;

    /* Student: identical starting point, then stream-graft. */
    if (warm_start) {
        if (wubu_load(&student, cfg->warm_start_path) != 0) goto cleanup;
    } else if (wubu_init(&student, &scfg, cfg->seed) != 0) {
        goto cleanup;
    }
    student_ok = true;

    double abs_bn2 = 0.0;
    if (cfg->shard_path && cfg->shard_path[0]) {
        WuBuMotherSeedLiveReport srep;
        memset(&srep, 0, sizeof(srep));
        srep.cosine_corr_min = 1.0;
        if (wubu_mother_seed_graft_stream(&student, cfg->shard_path,
                                          cfg->tensor_name, cfg, &srep) != 0) {
            goto cleanup;
        }
        local.blocks_streamed = srep.blocks_streamed;
        local.rows_streamed = srep.rows_streamed;
        local.rows_grafted = srep.rows_grafted;
        local.dim_in = srep.dim_in;
        local.dim_out = srep.dim_out;
        local.spectral_energy = srep.spectral_energy;
        local.cosine_corr_min = srep.cosine_corr_min;
        local.absorb_max_bn2 = srep.absorb_max_bn2;
        local.curvature = srep.curvature;
        if (srep.max_bn2 > local.max_bn2) local.max_bn2 = srep.max_bn2;
    }

    /* Optional teacher-pool ball rows: read a 2-D safetensors tensor and
     * geodesically blend it into the student embedding table. */
    if (cfg->ball_path && cfg->ball_path[0]) {
        WuBuShard bsh;
        memset(&bsh, 0, sizeof(bsh));
        if (wubu_shard_load_header(cfg->ball_path, &bsh) != 0) goto cleanup;
        const char *btname = (cfg->ball_tensor && cfg->ball_tensor[0])
                           ? cfg->ball_tensor : "teacher.ball_rows";
        const WuBuShardTensorInfo *bti = wubu_shard_find(&bsh, btname);
        if (!bti) {
            for (size_t i = 0u; i < bsh.count; i++) {
                if (bsh.tensors[i].rank == 2u) { bti = &bsh.tensors[i]; break; }
            }
        }
        if (!bti || bti->rank != 2u || bti->shape[0] == 0u || bti->shape[1] == 0u) {
            wubu_shard_free(&bsh);
            goto cleanup;
        }
        size_t nrows = (size_t)bti->shape[0];
        uint32_t bdim = (uint32_t)bti->shape[1];
        float *brows = (float *)malloc((size_t)nrows * (size_t)bdim * sizeof(float));
        size_t nread = 0u;
        if (!brows ||
            wubu_shard_read_tensor_full(cfg->ball_path, &bsh, bti, brows,
                                        (size_t)nrows * (size_t)bdim, &nread) != 0 ||
            nread != nrows * (size_t)bdim) {
            free(brows);
            wubu_shard_free(&bsh);
            goto cleanup;
        }
        double pb = 0.0;
        int grc = wubu_mother_seed_graft_ball_rows(&student, brows, nrows, bdim,
                                                   cfg->pool_row_offset, cfg, &pb);
        free(brows);
        wubu_shard_free(&bsh);
        if (grc != 0) goto cleanup;
        local.pool_blocks += 1u;
        local.pool_rows_grafted = (uint64_t)nrows;
        local.pool_max_bn2 = pb;
        if (pb > local.max_bn2) local.max_bn2 = pb;
        if (pb >= cfg->bn2_max) goto cleanup;
    }

    /* Interior closure check right after grafting. */
    {
        double c = live_curvature(&student, cfg);
        double emb_bn2 = live_embedding_max_bn2(&student, c);
        if (!(emb_bn2 >= 0.0) || emb_bn2 >= cfg->bn2_max) goto cleanup;
        if (emb_bn2 > local.max_bn2) local.max_bn2 = emb_bn2;
    }

    double abs_bpc = 0.0;
    if (live_eval_bpc(&student, val, val_len, &abs_bpc, &abs_bn2) != 0) goto cleanup;
    local.absorbed_bpc = abs_bpc;
    if (abs_bn2 > local.max_bn2) local.max_bn2 = abs_bn2;
    if (local.max_bn2 >= cfg->bn2_max) goto cleanup;

    /* Matched-budget training of the grafted student. */
    double grafted_bpc = 0.0, train_bn2 = 0.0;
    if (live_train_matched(&student, train, train_len, val, val_len, cfg,
                           &grafted_bpc, &train_bn2) != 0) goto cleanup;
    local.grafted_bpc = grafted_bpc;
    if (train_bn2 > local.max_bn2) local.max_bn2 = train_bn2;
    local.bpc_drop = control_bpc - grafted_bpc;

    {
        double c = live_curvature(&student, cfg);
        if (live_clamp_embeddings(&student, c, cfg->max_norm_ratio, cfg->eps) != 0)
            goto cleanup;
        double emb_bn2 = live_embedding_max_bn2(&student, c);
        if (!(emb_bn2 >= 0.0) || emb_bn2 >= cfg->bn2_max) goto cleanup;
        if (emb_bn2 > local.max_bn2) local.max_bn2 = emb_bn2;
    }

    /* Gate BEFORE any save: a rejected graft must leave save_path untouched. */
    local.interior_ok = (local.max_bn2 > 0.0) && (local.max_bn2 < cfg->bn2_max);
    local.bpc_drop_ok = isfinite(local.bpc_drop) && (local.bpc_drop >= cfg->min_bpc_drop);

    if (!isfinite(local.control_bpc) || !isfinite(local.grafted_bpc) ||
        !isfinite(local.absorbed_bpc) || !isfinite(local.bpc_drop) ||
        !isfinite(local.max_bn2)) {
        goto cleanup;
    }
    if (!local.interior_ok || !local.bpc_drop_ok) {
        local.rolled_back = true;
        goto cleanup;
    }

    /* Save to a candidate path, prove the reload is exact, then promote
     * atomically so the existing checkpoint survives a rejected graft. */
    if (cfg->save_path && cfg->save_path[0]) {
        char cand[1024];
        int n = snprintf(cand, sizeof(cand), "%s.candidate", cfg->save_path);
        if (n <= 0 || (size_t)n >= sizeof(cand)) goto cleanup;
        if (wubu_save(&student, cand, false) != 0) goto cleanup;
        if (live_verify_reload(&student, cand,
                               &local.reloaded_params, &local.reload_exact) != 0) {
            remove(cand);
            local.rolled_back = true;
            goto cleanup;
        }
        if (rename(cand, cfg->save_path) != 0) {
            remove(cand);
            local.rolled_back = true;
            goto cleanup;
        }
    } else {
        local.reload_exact = true;
        local.reloaded_params = (uint64_t)student.n_params;
    }
    if (!local.reload_exact) {
        local.rolled_back = true;
        goto cleanup;
    }

    local.status = 0;
    goto done;

cleanup:
    local.status = -1;
done:
    if (control_ok) wubu_free(&control);
    if (student_ok) wubu_free(&student);
    free(train);
    free(val);
    if (report) *report = local;
    return local.status;
}
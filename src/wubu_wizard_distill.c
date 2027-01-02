/*
 * wubu_wizard_distill.c -- Merge-Once-Then-Distill Teacher-Shard Distillation.
 *
 * Reuses (never re-implements) the shard reader / spectral projector from
 * wubu_wizard_shard and the Poincare absorption / grafting math from
 * wubu_plato_absorb. Every geometry, schedule, blend and gate value comes from
 * the caller-owned WuBuWizardDistillConfig.
 */
#include "wubu_wizard_distill.h"
#include "wubu_plato_absorb.h"
#include "wubu_rlvr.h"
#include "wubu_opt.h"
#include "wubu_space.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double WIZD_LN2 = 0.69314718055994530942;
/* Target-logit offset whose softmax is a Dirac at the oracle byte. */
static const float WIZD_ADAPT_DIRAC_LOGIT = 1000.0f;

/* ------------------------------------------------------------------------- *
 * Small numeric / RNG helpers
 * ------------------------------------------------------------------------- */

static bool wizd_finite(double v)
{
    return isfinite(v);
}

static uint64_t wizd_next_u64(uint64_t *state)
{
    return (*state = wubu_splitmix64(*state));
}

static double wizd_unit(uint64_t *state)
{
    return (double)(wizd_next_u64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static uint32_t wizd_loops(const WuBuModel *m)
{
    if (!m) return 1u;
    return m->cfg.n_loops ? m->cfg.n_loops : 1u;
}

static double wizd_curvature(const WuBuModel *m,
                             const WuBuWizardDistillConfig *cfg)
{
    if (cfg && isfinite(cfg->curvature) && cfg->curvature > 0.0) {
        return cfg->curvature;
    }
    if (m) {
        double c = wubu_layer_curvature(m, 0u);
        if (isfinite(c) && c > 0.0) return c;
    }
    return 1.0;
}

static double wizd_embedding_max_bn2(const WuBuModel *m, double c)
{
    if (!m || !m->params || m->cfg.vocab_size == 0u || m->cfg.d_model == 0u) {
        return -1.0;
    }
    const float *emb = m->params + m->off_emb;
    double worst = 0.0;
    for (uint32_t r = 0u; r < m->cfg.vocab_size; r++) {
        double norm2 = 0.0;
        for (uint32_t j = 0u; j < m->cfg.d_model; j++) {
            double v = (double)emb[(size_t)r * m->cfg.d_model + j];
            if (!isfinite(v)) return -1.0;
            norm2 += v * v;
        }
        double bn2 = c * norm2;
        if (bn2 > worst) worst = bn2;
    }
    return worst;
}

static double wizd_ball_max_bn2(const double *ball, size_t n, uint32_t dim,
                                double c)
{
    if (!ball || dim == 0u) return -1.0;
    double worst = 0.0;
    for (size_t r = 0u; r < n; r++) {
        double norm2 = 0.0;
        for (uint32_t j = 0u; j < dim; j++) {
            double v = ball[r * dim + j];
            if (!isfinite(v)) return -1.0;
            norm2 += v * v;
        }
        double bn2 = c * norm2;
        if (bn2 > worst) worst = bn2;
    }
    return worst;
}

/* ------------------------------------------------------------------------- *
 * Config
 * ------------------------------------------------------------------------- */

void wubu_wizard_distill_default_cfg(WuBuWizardDistillConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));

    WuBuConfig preset = wubu_preset(WUBU_SCALE_TINY);
    cfg->n_layers = preset.n_layers;
    cfg->d_model = preset.d_model;
    cfg->n_heads = preset.n_heads;
    cfg->d_ff = preset.d_ff;
    cfg->vocab_size = preset.vocab_size;
    cfg->ctx_len = preset.ctx_len;

    cfg->donor_rows = preset.vocab_size;
    cfg->donor_dim = preset.d_model;
    cfg->power_iters = 4u;
    cfg->donor_tensor = "model.embed_tokens.weight";

    cfg->curvature = 0.5;
    cfg->max_norm_ratio = 0.40;
    cfg->eps = 1e-12;

    cfg->graft_steps = 4u;
    cfg->graft_lr = 0.01;
    cfg->graft_forget_tol = 0.5;
    cfg->replay_fraction = 1.0;
    cfg->graft_warmup_steps = 0u;

    cfg->distill_steps = 200u;
    cfg->batch_size = 2u;
    cfg->rollout_len = 4u;
    cfg->sample_temperature = 1.0;
    cfg->temperature = 2.0;
    cfg->kl_weight = 1.0;
    cfg->geo_weight = 0.05;
    cfg->adv_scale = 0.1;
    cfg->advantage_eps = 1e-8;

    cfg->blend_mode = WUBU_WIZARD_BLEND_GEODESIC;
    cfg->blend_normalize = 1u;
    cfg->teacher_ensemble = 1u;
    cfg->blend_curvature = 0.0;
    cfg->blend_max_norm_ratio = 0.0;
    cfg->blend_temperature = 0.0;
    cfg->lr_max = 0.003;
    cfg->lr_min = 0.001;
    cfg->weight_decay = 0.01;
    cfg->grad_clip = 1.0;
    cfg->adam_beta1 = 0.9;
    cfg->adam_beta2 = 0.999;
    cfg->adam_eps = 1e-8;
    cfg->warmup_steps = 10u;

    cfg->teacher_steps = 160u;
    cfg->teacher_batch = 2u;
    cfg->teacher_lr = 0.003;

    cfg->corpus_bytes = 8192u;
    cfg->eval_tokens = 500000u;
    cfg->eval_stride = 0u;
    cfg->probe_count = 16u;
    cfg->cont_len = 4u;
    cfg->sniff_items = 16u;

    cfg->min_bpc_gain = 0.01;
    cfg->max_bpc_gap = 0.25;
    cfg->min_teacher_agreement = 0.50;
    cfg->min_cont_accuracy = 0.55;
    cfg->max_merge_bpc_delta = 0.02;
    cfg->bn2_max = 0.80;
    cfg->max_sniff_regress_pp = 0.5;
    cfg->rollback_bpc_tol = 0.02;
    cfg->distill_rollback_bpc_tol = cfg->rollback_bpc_tol;

    cfg->seed = 42u;
}

int wubu_wizard_distill_config_to_model(const WuBuWizardDistillConfig *cfg,
                                        WuBuConfig *out)
{
    if (!cfg || !out) return -1;
    WuBuConfig c = wubu_preset(WUBU_SCALE_TINY);
    if (cfg->n_layers > 0u) c.n_layers = cfg->n_layers;
    if (cfg->d_model > 0u) c.d_model = cfg->d_model;
    if (cfg->n_heads > 0u) c.n_heads = cfg->n_heads;
    if (cfg->d_ff > 0u) c.d_ff = cfg->d_ff;
    if (cfg->vocab_size > 0u) c.vocab_size = cfg->vocab_size;
    if (cfg->ctx_len > 0u) c.ctx_len = cfg->ctx_len;
    if (cfg->has_ball_vae_weight) {
        if (!isfinite(cfg->ball_vae_weight) || cfg->ball_vae_weight < 0.0)
            return -1;
        c.ball_vae_weight = (float)cfg->ball_vae_weight;
    }

    char err[256];
    err[0] = '\0';
    if (wubu_validate_config(&c, err, sizeof(err)) != 0) return -1;
    *out = c;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Deterministic synthetic corpus
 * ------------------------------------------------------------------------- */

static const char *const WIZD_WORDS[] = {
    "wubu", "ball", "curve", "tangent", "loop", "plato", "key", "distill",
    "student", "teacher", "shard", "manifold", "geodesic", "token", "batch",
    "seed"
};
#define WIZD_N_WORDS (sizeof(WIZD_WORDS) / sizeof(WIZD_WORDS[0]))

static void wizd_fill_corpus(uint8_t *buf, size_t len, uint64_t seed)
{
    if (!buf || len == 0u) return;
    uint64_t rng = seed ? seed : UINT64_C(0x5755425557495A);
    size_t pos = 0u;
    while (pos < len) {
        size_t word = (size_t)(wizd_next_u64(&rng) % (uint64_t)WIZD_N_WORDS);
        const char *w = WIZD_WORDS[word];
        size_t wl = strlen(w);
        for (size_t i = 0u; i < wl && pos < len; i++) {
            buf[pos++] = (uint8_t)w[i];
        }
        if (pos < len) {
            uint64_t sep_roll = wizd_next_u64(&rng) % 5u;
            buf[pos++] = (sep_roll == 0u) ? (uint8_t)'\n' : (uint8_t)' ';
        }
    }
}

static int wizd_read_file(const char *path, uint8_t **out, size_t *out_len)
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
        free(buf);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    *out = buf;
    *out_len = n;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Donor shard: decode (BF16/F16/F32) + spectral projection into the ball
 * ------------------------------------------------------------------------- */

int wubu_wizard_distill_read_donor(const WuBuWizardDistillConfig *cfg,
                                   const char *path,
                                   double *ball_out, size_t ball_cap,
                                   size_t *out_count, double *out_max_bn2)
{
    if (out_count) *out_count = 0u;
    if (out_max_bn2) *out_max_bn2 = 0.0;
    if (!cfg || !path || !path[0] || !ball_out || !out_count) return -1;
    if (cfg->donor_rows == 0u || cfg->donor_dim < 4u || cfg->d_model < 4u) return -1;
    if (!isfinite(cfg->max_norm_ratio) ||
        !(cfg->max_norm_ratio > 0.0) || !(cfg->max_norm_ratio < 1.0)) return -1;

    WuBuShard shard;
    memset(&shard, 0, sizeof(shard));
    WuBuModel scratch;
    memset(&scratch, 0, sizeof(scratch));
    float *decoded = NULL;
    double *row_buf = NULL;
    size_t src_n = (size_t)cfg->donor_rows * (size_t)cfg->donor_dim;
    size_t out_n = (size_t)cfg->donor_rows * (size_t)cfg->d_model;
    int rc = -1;

    if (wubu_shard_load_header(path, &shard) != 0) goto cleanup;

    const char *tname = (cfg->donor_tensor && cfg->donor_tensor[0])
                      ? cfg->donor_tensor : "model.embed_tokens.weight";
    const WuBuShardTensorInfo *ti = wubu_shard_find(&shard, tname);
    if (!ti) goto cleanup;

    /* Exact shape contract: rank 2 [donor_rows, donor_dim]. */
    if (ti->rank != 2u || ti->shape[0] != (uint64_t)cfg->donor_rows ||
        ti->shape[1] != (uint64_t)cfg->donor_dim || ti->numel != (uint64_t)src_n) {
        goto cleanup;
    }
    if (src_n == 0u || out_n == 0u || ball_cap < out_n) goto cleanup;

    decoded = (float *)malloc(src_n * sizeof(float));
    if (!decoded) goto cleanup;
    size_t got = 0u;
    if (wubu_shard_read_tensor_full(path, &shard, ti, decoded, src_n, &got) != 0 ||
        got != src_n) {
        goto cleanup;
    }
    for (size_t i = 0u; i < src_n; i++) {
        if (!isfinite((double)decoded[i])) goto cleanup;
    }

    /* Project the teacher tensor into the Poincare ball with the existing
     * deterministic randomized-SVD spectral projector. A one-layer scratch
     * model carries the projector's [rows x d_model] embedding table; the
     * shard width (donor_dim) is spectrally projected down to d_model. */
    WuBuConfig scfg = wubu_preset(WUBU_SCALE_TINY);
    scfg.n_layers = 1u;
    scfg.d_model = cfg->d_model;
    scfg.n_heads = 1u;
    uint32_t dff = cfg->d_model * 2u;
    dff = ((dff + 7u) / 8u) * 8u;
    if (dff == 0u) dff = 8u;
    scfg.d_ff = dff;
    scfg.ctx_len = 2u;
    scfg.vocab_size = (cfg->donor_rows <= WUBU_MODEL_VOCAB)
                    ? WUBU_MODEL_VOCAB : WUBU_MODEL_MAX_VOCAB;
    if (cfg->donor_rows > scfg.vocab_size) goto cleanup;

    char err[256];
    err[0] = '\0';
    if (wubu_validate_config(&scfg, err, sizeof(err)) != 0) goto cleanup;
    if (wubu_init(&scratch, &scfg, cfg->seed) != 0) goto cleanup;

    WuBuMotherSeedCfg mcfg;
    wubu_mother_seed_default_cfg(&mcfg);
    mcfg.curvature = cfg->curvature;
    mcfg.max_norm_ratio = cfg->max_norm_ratio;
    mcfg.seed = (uint32_t)(cfg->seed & UINT32_MAX);
    mcfg.power_iters = cfg->power_iters ? cfg->power_iters : 1u;
    mcfg.target_row_offset = 0u;
    mcfg.max_rows = 0u;

    WuBuMotherSeedReport mrep;
    memset(&mrep, 0, sizeof(mrep));
    if (wubu_plato_absorb_mother_seed_slice(&scratch, path, &shard, ti,
                                            0u, 0u, &mcfg, &mrep) != 0) {
        goto cleanup;
    }
    if (mrep.rows_written != (uint64_t)cfg->donor_rows ||
        mrep.dim_out != cfg->d_model ||
        !isfinite(mrep.max_bn2) || mrep.max_bn2 < 0.0) {
        goto cleanup;
    }

    double cc = (isfinite(mrep.curvature) && mrep.curvature > 0.0)
              ? mrep.curvature : 1.0;
    row_buf = (double *)malloc((size_t)cfg->d_model * sizeof(double));
    if (!row_buf) goto cleanup;
    const float *emb = scratch.params + scratch.off_emb;
    for (uint32_t r = 0u; r < cfg->donor_rows; r++) {
        for (uint32_t j = 0u; j < cfg->d_model; j++) {
            double v = (double)emb[(size_t)r * cfg->d_model + j];
            if (!isfinite(v)) goto cleanup;
            row_buf[j] = v;
        }
        if (wubu_absorb_clamp(row_buf, cfg->d_model, cc,
                              cfg->max_norm_ratio, cfg->eps) != 0) goto cleanup;
        for (uint32_t j = 0u; j < cfg->d_model; j++) {
            ball_out[(size_t)r * cfg->d_model + j] = row_buf[j];
        }
    }
    double bn2 = wizd_ball_max_bn2(ball_out, cfg->donor_rows, cfg->d_model, cc);
    if (!(bn2 >= 0.0)) goto cleanup;
    *out_count = out_n;
    if (out_max_bn2) *out_max_bn2 = bn2;
    rc = 0;

cleanup:
    free(row_buf);
    free(decoded);
    if (scratch.params) wubu_free(&scratch);
    wubu_shard_free(&shard);
    return rc;
}

/* ------------------------------------------------------------------------- *
 * Geodesic grafting (merge-once)
 * ------------------------------------------------------------------------- */

int wubu_wizard_distill_graft_donor(const WuBuWizardDistillConfig *cfg,
                                    double *student_ball, size_t n_rows,
                                    const double *donor_ball,
                                    size_t *accepted_out,
                                    size_t *rejected_out)
{
    if (accepted_out) *accepted_out = 0u;
    if (rejected_out) *rejected_out = 0u;
    if (!cfg || !student_ball || !donor_ball) return -1;
    if (n_rows == 0u || cfg->d_model == 0u) return -1;
    if (n_rows > (size_t)cfg->donor_rows) return -1;
    if (cfg->graft_steps == 0u) return -1;

    double c = cfg->curvature;
    if (!isfinite(c) || !(c > 0.0)) return -1;
    if (cfg->graft_lr <= 0.0 || cfg->graft_forget_tol < 0.0 ||
        cfg->replay_fraction <= 0.0 || cfg->replay_fraction > 1.0 ||
        cfg->max_norm_ratio <= 0.0 || cfg->max_norm_ratio >= 1.0 ||
        cfg->eps <= 0.0 || cfg->eps >= 1.0) return -1;

    WuBuAbsorbGraftCfg gcfg;
    memset(&gcfg, 0, sizeof(gcfg));
    gcfg.c_start = c;
    gcfg.c_end = c;
    gcfg.warmup_steps = cfg->graft_warmup_steps;
    gcfg.total_steps = cfg->graft_steps * (cfg->n_donors ? cfg->n_donors : 1u);
    gcfg.replay_fraction = cfg->replay_fraction;
    gcfg.lr = cfg->graft_lr;
    gcfg.forget_tol = cfg->graft_forget_tol;
    gcfg.max_norm_ratio = cfg->max_norm_ratio;
    gcfg.eps = cfg->eps;
    gcfg.seed = cfg->seed;

    WuBuAbsorbGraftState st;
    memset(&st, 0, sizeof(st));
    if (wubu_absorb_graft_init(&st, n_rows, cfg->d_model, student_ball,
                               student_ball, &gcfg) != 0) {
        return -1;
    }

    size_t accepted = 0u, rejected = 0u;
    int rc = 0;
    for (size_t s = 0u; s < cfg->graft_steps; s++) {
        bool ok = false;
        double lb = 0.0, la = 0.0;
        if (wubu_absorb_graft_step(&st, &gcfg, donor_ball, n_rows,
                                   &ok, &lb, &la) != 0) {
            rc = -1;
            break;
        }
        if (ok) accepted++;
        else rejected++;
    }
    if (rc == 0) {
        memcpy(student_ball, st.student,
               n_rows * (size_t)cfg->d_model * sizeof(double));
        double bn2 = wizd_ball_max_bn2(student_ball, n_rows, cfg->d_model, c);
        if (!(bn2 >= 0.0)) rc = -1;
    }
    wubu_absorb_graft_free(&st);
    if (accepted_out) *accepted_out = accepted;
    if (rejected_out) *rejected_out = rejected;
    return rc;
}

/* ------------------------------------------------------------------------- *
 * Temperature-scaled logit KL (rejects non-finite logits)
 * ------------------------------------------------------------------------- */

static int wizd_log_softmax(const double *logits, uint32_t vocab,
                            double temperature, double *out)
{
    if (!logits || !out || vocab == 0u) return -1;
    if (!isfinite(temperature) || !(temperature > 0.0)) return -1;
    double mx = -HUGE_VAL;
    for (uint32_t v = 0u; v < vocab; v++) {
        if (!isfinite(logits[v])) return -1;
        double z = logits[v] / temperature;
        if (z > mx) mx = z;
    }
    double sum = 0.0;
    for (uint32_t v = 0u; v < vocab; v++) {
        double e = exp(logits[v] / temperature - mx);
        out[v] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) return -1;
    for (uint32_t v = 0u; v < vocab; v++) {
        out[v] = log(out[v] / sum);
    }
    return 0;
}

double wubu_wizard_distill_logit_kl(const WuBuWizardDistillConfig *cfg,
                                    const double *student_logits,
                                    const double *teacher_logits,
                                    uint32_t vocab)
{
    if (!cfg || !student_logits || !teacher_logits || vocab == 0u) return -1.0;
    double T = cfg->temperature;
    if (!isfinite(T) || !(T > 0.0)) return -1.0;

    double *ls = (double *)malloc((size_t)vocab * sizeof(double));
    double *lt = (double *)malloc((size_t)vocab * sizeof(double));
    if (!ls || !lt) { free(ls); free(lt); return -1.0; }

    double kl = -1.0;
    if (wizd_log_softmax(student_logits, vocab, T, ls) == 0 &&
        wizd_log_softmax(teacher_logits, vocab, T, lt) == 0) {
        double acc = 0.0;
        bool ok = true;
        for (uint32_t v = 0u; v < vocab; v++) {
            double pt = exp(lt[v]);
            double term = pt * (lt[v] - ls[v]);
            if (!isfinite(term)) { ok = false; break; }
            acc += term;
        }
        double scale = T * T;
        if (ok && isfinite(acc) && acc >= -1e-9) {
            if (acc < 0.0) acc = 0.0;
            kl = acc * scale;
        }
    }
    free(ls);
    free(lt);
    return kl;
}

/* ------------------------------------------------------------------------- *
 * Geodesic / tangent teacher-logit blending (fail closed)
 * ------------------------------------------------------------------------- */

static int wizd_center_vector(double *v, uint32_t vocab, double eps,
                              uint32_t normalize, double *out_norm)
{
    if (!v || vocab == 0u || !(eps > 0.0)) return -1;
    double mean = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) mean += v[i];
    mean /= (double)vocab;
    double norm2 = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) {
        double c = v[i] - mean;
        if (!isfinite(c)) return -1;
        v[i] = c;
        norm2 += c * c;
    }
    double norm = sqrt(norm2);
    if (out_norm) *out_norm = norm;
    if (normalize) {
        if (norm > eps) {
            double inv = 1.0 / norm;
            for (uint32_t i = 0u; i < vocab; i++) v[i] *= inv;
        } else {
            for (uint32_t i = 0u; i < vocab; i++) v[i] = 0.0;
        }
    }
    return 0;
}

static int wizd_rescale_norm(double *v, uint32_t vocab, double target_norm,
                             double eps)
{
    if (!v || vocab == 0u) return -1;
    double n2 = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) n2 += v[i] * v[i];
    double n = sqrt(n2);
    if (!(n > eps) || !(target_norm > 0.0)) return 0;
    double scale = target_norm / n;
    if (!isfinite(scale)) return -1;
    for (uint32_t i = 0u; i < vocab; i++) {
        v[i] *= scale;
        if (!isfinite(v[i])) return -1;
    }
    return 0;
}

int wubu_wizard_distill_blend_logits(const WuBuWizardLogitBlendConfig *bcfg,
                                     const WuBuWizardTeacherLogit *teachers,
                                     size_t n_teachers,
                                     uint32_t vocab,
                                     double *out_logits)
{
    if (!bcfg || !teachers || !out_logits || n_teachers == 0u || vocab == 0u)
        return -1;
    if (bcfg->mode != WUBU_WIZARD_BLEND_FLAT &&
        bcfg->mode != WUBU_WIZARD_BLEND_TANGENT &&
        bcfg->mode != WUBU_WIZARD_BLEND_GEODESIC) return -1;
    if (!isfinite(bcfg->curvature) || !(bcfg->curvature > 0.0)) return -1;
    if (!isfinite(bcfg->max_norm_ratio) || !(bcfg->max_norm_ratio > 0.0) ||
        !(bcfg->max_norm_ratio < 1.0)) return -1;
    if (!isfinite(bcfg->temperature) || !(bcfg->temperature > 0.0)) return -1;
    if (!isfinite(bcfg->eps) || !(bcfg->eps > 0.0) || !(bcfg->eps < 1.0))
        return -1;

    double total_w = 0.0;
    for (size_t k = 0u; k < n_teachers; k++) {
        if (!teachers[k].logits) return -1;
        if (teachers[k].modality != WUBU_WIZARD_MODALITY_LOGITS &&
            teachers[k].modality != WUBU_WIZARD_MODALITY_PROBS) return -1;
        if (!isfinite(teachers[k].weight) || !(teachers[k].weight > 0.0))
            return -1;
        total_w += teachers[k].weight;
    }
    if (!(total_w > 0.0) || !isfinite(total_w)) return -1;

    double *conv = (double *)malloc(n_teachers * (size_t)vocab * sizeof(double));
    double *acc = (double *)calloc((size_t)vocab, sizeof(double));
    double *ball = NULL;
    double *norms = (double *)calloc(n_teachers, sizeof(double));
    const double **points = NULL;
    double *mid = NULL;
    double *tan = NULL;
    if (!conv || !acc || !norms) {
        free(conv); free(acc); free(norms);
        return -1;
    }

    int rc = 0;
    for (size_t k = 0u; k < n_teachers; k++) {
        const double *src = teachers[k].logits;
        double *dst = conv + k * (size_t)vocab;
        if (teachers[k].modality == WUBU_WIZARD_MODALITY_LOGITS) {
            for (uint32_t i = 0u; i < vocab; i++) {
                if (!isfinite(src[i])) { rc = -1; break; }
                dst[i] = src[i];
            }
        } else {
            double sum = 0.0;
            for (uint32_t i = 0u; i < vocab; i++) {
                if (!isfinite(src[i]) || src[i] < 0.0) { rc = -1; break; }
                sum += src[i];
            }
            if (rc == 0 && (!(sum > 0.0) || !isfinite(sum))) rc = -1;
            for (uint32_t i = 0u; i < vocab && rc == 0; i++) {
                double p = src[i] / sum;
                if (p < bcfg->eps) p = bcfg->eps;
                dst[i] = log(p);
                if (!isfinite(dst[i])) rc = -1;
            }
        }
        if (rc != 0) break;
    }
    if (rc != 0) goto cleanup;

    if (n_teachers == 1u) {
        memcpy(out_logits, conv, (size_t)vocab * sizeof(double));
        goto cleanup;
    }

    if (bcfg->mode == WUBU_WIZARD_BLEND_FLAT) {
        for (size_t k = 0u; k < n_teachers; k++) {
            double w = teachers[k].weight;
            const double *src = conv + k * (size_t)vocab;
            for (uint32_t i = 0u; i < vocab; i++) acc[i] += w * src[i];
        }
        for (uint32_t i = 0u; i < vocab; i++) {
            out_logits[i] = acc[i] / total_w;
            if (!isfinite(out_logits[i])) { rc = -1; break; }
        }
        goto cleanup;
    }

    ball = (double *)malloc(n_teachers * (size_t)vocab * sizeof(double));
    points = (const double **)malloc(n_teachers * sizeof(double *));
    mid = (double *)malloc((size_t)vocab * sizeof(double));
    if (bcfg->mode == WUBU_WIZARD_BLEND_TANGENT)
        tan = (double *)malloc((size_t)vocab * sizeof(double));
    if (!ball || !points || !mid ||
        (bcfg->mode == WUBU_WIZARD_BLEND_TANGENT && !tan)) {
        rc = -1;
        goto cleanup;
    }

    double mean_norm = 0.0;
    for (size_t k = 0u; k < n_teachers; k++) {
        double *v = conv + k * (size_t)vocab;
        double norm = 0.0;
        if (wizd_center_vector(v, vocab, bcfg->eps, bcfg->normalize,
                               &norm) != 0) { rc = -1; break; }
        norms[k] = norm;
        mean_norm += teachers[k].weight * norm;
        double *bp = ball + k * (size_t)vocab;
        if (wubu_absorb_exp0(v, vocab, bcfg->curvature,
                             bcfg->max_norm_ratio, bcfg->eps, bp) != 0) {
            rc = -1;
            break;
        }
        points[k] = bp;
    }
    if (rc != 0) goto cleanup;
    if (total_w > 0.0) mean_norm /= total_w;

    if (bcfg->mode == WUBU_WIZARD_BLEND_TANGENT) {
        for (size_t k = 0u; k < n_teachers; k++) {
            if (wubu_absorb_log0(ball + k * (size_t)vocab, vocab,
                                 bcfg->curvature, bcfg->eps, tan) != 0) {
                rc = -1;
                break;
            }
            double w = teachers[k].weight;
            for (uint32_t i = 0u; i < vocab; i++) acc[i] += w * tan[i];
        }
        if (rc == 0) {
            for (uint32_t i = 0u; i < vocab; i++) {
                out_logits[i] = acc[i] / total_w;
                if (!isfinite(out_logits[i])) { rc = -1; break; }
            }
        }
    } else {
        double weights_stack[64];
        double *weights = (n_teachers <= 64u) ? weights_stack
                                              : (double *)malloc(n_teachers * sizeof(double));
        if (!weights) rc = -1;
        if (rc == 0) {
            for (size_t k = 0u; k < n_teachers; k++) weights[k] = teachers[k].weight;
            wubu_einstein_midpoint_poincare(bcfg->curvature, points, weights,
                                            (int)n_teachers, mid, vocab);
            for (uint32_t i = 0u; i < vocab; i++) {
                if (!isfinite(mid[i])) { rc = -1; break; }
            }
            if (rc == 0 &&
                wubu_absorb_log0(mid, vocab, bcfg->curvature, bcfg->eps,
                                 out_logits) != 0) rc = -1;
            if (rc == 0 && bcfg->normalize)
                rc = wizd_rescale_norm(out_logits, vocab, mean_norm, bcfg->eps);
        }
        if (weights != weights_stack) free(weights);
    }

    if (rc == 0) {
        for (uint32_t i = 0u; i < vocab; i++) {
            if (!isfinite(out_logits[i])) { rc = -1; break; }
        }
    }

cleanup:
    free(conv);
    free(acc);
    free(norms);
    free(ball);
    free(points);
    free(mid);
    free(tan);
    return rc;
}

/* ------------------------------------------------------------------------- *
 * Optimizer with interior-ball guard
 * ------------------------------------------------------------------------- */

static void wizd_grad_clip(double *grad, size_t n, double clip)
{
    if (!grad || !(clip > 0.0)) return;
    double norm2 = 0.0;
    for (size_t i = 0u; i < n; i++) norm2 += grad[i] * grad[i];
    double norm = sqrt(norm2);
    if (norm > clip && norm > 0.0) {
        double s = clip / norm;
        for (size_t i = 0u; i < n; i++) grad[i] *= s;
    }
}

/* Returns 0 on accepted step, 1 when the ball guard reverted, -1 on error. */
static int wizd_adam_step(WuBuModel *m, const double *grad,
                          double *adam_m, double *adam_v, uint64_t *adam_t,
                          double lr, double beta1, double beta2, double eps,
                          double weight_decay, double clip,
                          double c, double bn2_limit, double *out_bn2)
{
    if (!m || !grad || !adam_m || !adam_v || !adam_t) return -1;
    if (!isfinite(lr) || lr <= 0.0) return -1;
    if (!(beta1 > 0.0) || !(beta1 < 1.0) ||
        !(beta2 > 0.0) || !(beta2 < 1.0) || !(eps > 0.0)) return -1;
    size_t n = m->n_params;
    if (n == 0u || m->params == NULL) return -1;

    float *backup = (float *)malloc(n * sizeof(float));
    if (!backup) return -1;
    memcpy(backup, m->params, n * sizeof(float));

    double *g = (double *)malloc(n * sizeof(double));
    if (!g) { free(backup); return -1; }
    memcpy(g, grad, n * sizeof(double));
    wizd_grad_clip(g, n, clip);

    (*adam_t)++;
    double bc1 = 1.0 - pow(beta1, (double)*adam_t);
    double bc2 = 1.0 - pow(beta2, (double)*adam_t);
    for (size_t i = 0u; i < n; i++) {
        double gi = g[i];
        if (!isfinite(gi)) { free(g); free(backup); return -1; }
        adam_m[i] = beta1 * adam_m[i] + (1.0 - beta1) * gi;
        adam_v[i] = beta2 * adam_v[i] + (1.0 - beta2) * gi * gi;
        double mhat = adam_m[i] / bc1;
        double vhat = adam_v[i] / bc2;
        double update = mhat / (sqrt(vhat) + eps);
        double p = (double)m->params[i];
        if (weight_decay > 0.0) p -= lr * weight_decay * p;
        p -= lr * update;
        m->params[i] = (float)p;
    }
    free(g);

    double bn2 = wizd_embedding_max_bn2(m, c);
    if (!(bn2 >= 0.0) || !(bn2 < bn2_limit)) {
        /* Project the embedding rows back inside the interior ball and keep the
         * rest of the update. Discarding the whole step on the boundary would
         * freeze learning as soon as geodesic decoding pushes the shared token
         * table out, and the rejected candidate norm must not leak into the
         * reported max_bn2. */
        double cc = (c > 0.0 && isfinite(c)) ? c : 1.0;
        double target = (bn2_limit > 0.0 && bn2_limit < 1.0)
                      ? bn2_limit * 0.999 : 0.999;
        if (m->off_emb != SIZE_MAX && m->cfg.vocab_size > 0u &&
            m->cfg.d_model > 0u) {
            float *emb = m->params + m->off_emb;
            size_t dim = (size_t)m->cfg.d_model;
            for (uint32_t r = 0u; r < m->cfg.vocab_size; r++) {
                float *row = emb + (size_t)r * dim;
                double norm2 = 0.0;
                for (size_t j = 0u; j < dim; j++)
                    norm2 += (double)row[j] * (double)row[j];
                double rn2 = cc * norm2;
                if (!(rn2 > target) || !(norm2 > 0.0)) continue;
                double scale = sqrt(target / rn2);
                for (size_t j = 0u; j < dim; j++)
                    row[j] = (float)((double)row[j] * scale);
            }
        }
        bn2 = wizd_embedding_max_bn2(m, c);
        if (bn2 >= 0.0 && bn2 < bn2_limit) {
            free(backup);
            if (out_bn2) *out_bn2 = bn2;
            return 0;
        }
        memcpy(m->params, backup, n * sizeof(float));
        free(backup);
        if (out_bn2) *out_bn2 = bn2 >= 0.0 ? bn2 : 0.0;
        return 1;
    }
    free(backup);
    if (out_bn2) *out_bn2 = bn2;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Held-out evaluation helpers
 * ------------------------------------------------------------------------- */

static int wizd_seq_logits2(const WuBuModel *m, const uint8_t *tokens,
                            size_t seq_len, double *out)
{
    if (!m || !tokens || !out || seq_len == 0u) return -1;
    uint32_t V = m->cfg.vocab_size;
    float *tmp = (float *)malloc((size_t)V * sizeof(float));
    if (!tmp) return -1;
    int rc = wubu_seq_logits(m, tokens, seq_len, wizd_loops(m), tmp);
    if (rc == 0) {
        for (uint32_t v = 0u; v < V; v++) {
            if (!isfinite((double)tmp[v])) { rc = -1; break; }
            out[v] = (double)tmp[v];
        }
    }
    free(tmp);
    return rc;
}

static double wizd_ce_bits(const double *logits, uint32_t vocab, uint8_t target)
{
    if (!logits || vocab == 0u || target >= vocab) return NAN;
    double mx = -HUGE_VAL;
    for (uint32_t v = 0u; v < vocab; v++) {
        if (!isfinite(logits[v])) return NAN;
        if (logits[v] > mx) mx = logits[v];
    }
    double sum = 0.0;
    for (uint32_t v = 0u; v < vocab; v++) sum += exp(logits[v] - mx);
    double lse = mx + log(sum);
    double ce = lse - logits[target];
    if (!isfinite(ce)) return NAN;
    return ce / WIZD_LN2;
}

/* Natural-log negative log-likelihood of one target byte under a logit row.
 * Used by the self-teacher diagnostic to compare the privileged teacher's
 * oracle prediction with the student's own. */
static double wizd_row_nll_nats(const float *row, uint32_t vocab, uint8_t target)
{
    if (!row || vocab == 0u || target >= vocab) return NAN;
    double mx = -HUGE_VAL;
    for (uint32_t v = 0u; v < vocab; v++) {
        if (!isfinite((double)row[v])) return NAN;
        if ((double)row[v] > mx) mx = (double)row[v];
    }
    double sum = 0.0;
    for (uint32_t v = 0u; v < vocab; v++) sum += exp((double)row[v] - mx);
    double nll = mx + log(sum) - (double)row[target];
    return isfinite(nll) ? nll : NAN;
}

static uint32_t wizd_argmax(const double *x, uint32_t n)
{
    if (!x || n == 0u) return 0u;
    uint32_t best = 0u;
    double bestv = x[0];
    for (uint32_t i = 1u; i < n; i++) {
        if (x[i] > bestv) { bestv = x[i]; best = i; }
    }
    return best;
}

static uint32_t wizd_consensus_argmax(const double *stack, size_t n_teachers,
                                      uint32_t vocab)
{
    if (!stack || n_teachers == 0u || vocab == 0u) return 0u;
    if (n_teachers > 64u) return 0u;
    uint32_t tops[64];
    for (size_t k = 0u; k < n_teachers; k++)
        tops[k] = wizd_argmax(stack + k * (size_t)vocab, vocab);
    uint32_t best = tops[0];
    size_t best_votes = 0u;
    for (size_t k = 0u; k < n_teachers; k++) {
        size_t votes = 0u;
        for (size_t j = 0u; j < n_teachers; j++)
            if (tops[j] == tops[k]) votes++;
        if (votes > best_votes) { best_votes = votes; best = tops[k]; }
    }
    return best;
}

static void wizd_teacher_blend_cfg(const WuBuWizardDistillConfig *cfg, double c,
                                   WuBuWizardLogitBlendConfig *out)
{
    out->mode = cfg->blend_mode;
    out->curvature = (isfinite(cfg->blend_curvature) && cfg->blend_curvature > 0.0)
                   ? cfg->blend_curvature : c;
    out->max_norm_ratio = (isfinite(cfg->blend_max_norm_ratio) &&
                           cfg->blend_max_norm_ratio > 0.0 &&
                           cfg->blend_max_norm_ratio < 1.0)
                        ? cfg->blend_max_norm_ratio : cfg->max_norm_ratio;
    out->temperature = (isfinite(cfg->blend_temperature) &&
                        cfg->blend_temperature > 0.0)
                     ? cfg->blend_temperature : cfg->temperature;
    out->eps = cfg->eps;
    out->normalize = cfg->blend_normalize;
}

static int wizd_blend_teacher_logits(const WuBuWizardLogitBlendConfig *bcfg,
                                     const WuBuModel *const *teachers,
                                     size_t n_teachers,
                                     const uint8_t *seq, size_t T,
                                     uint32_t vocab,
                                     double *blend_out,
                                     double *scratch)
{
    if (n_teachers == 0u || !teachers) return -1;
    if (n_teachers == 1u) return wizd_seq_logits2(teachers[0], seq, T, blend_out);
    if (n_teachers > 64u) return -1;
    WuBuWizardTeacherLogit views[64];
    for (size_t k = 0u; k < n_teachers; k++) {
        double *row = scratch + k * (size_t)vocab;
        if (wizd_seq_logits2(teachers[k], seq, T, row) != 0) return -1;
        views[k].logits = row;
        views[k].weight = 1.0;
        views[k].modality = WUBU_WIZARD_MODALITY_LOGITS;
    }
    return wubu_wizard_distill_blend_logits(bcfg, views, n_teachers, vocab,
                                            blend_out);
}

typedef struct {
    double bpc;
    size_t windows;
    size_t tokens;
} WizdEvalSingle;

static int wizd_eval_single(const WuBuModel *m, const uint8_t *data,
                            size_t data_len, size_t eval_tokens,
                            size_t stride_req, WizdEvalSingle *out)
{
    if (!m || !data || !out) return -1;
    memset(out, 0, sizeof(*out));
    size_t T = (size_t)m->cfg.ctx_len;
    if (T == 0u || data_len <= T) return -1;
    size_t stride = stride_req ? stride_req : T;
    if (stride == 0u) stride = 1u;
    uint32_t V = m->cfg.vocab_size;
    double *logits = (double *)malloc((size_t)V * sizeof(double));
    if (!logits) return -1;

    size_t limit = eval_tokens ? (eval_tokens / stride) : SIZE_MAX;
    if (limit == 0u) limit = 1u;
    double sum = 0.0;
    size_t n = 0u;
    int rc = 0;
    for (size_t off = 0u; off + T < data_len && n < limit; off += stride) {
        if (wizd_seq_logits2(m, data + off, T, logits) != 0) { rc = -1; break; }
        double ce = wizd_ce_bits(logits, V, data[off + T]);
        if (!isfinite(ce)) { rc = -1; break; }
        sum += ce;
        n++;
    }
    free(logits);
    if (rc != 0 || n == 0u) return -1;
    out->bpc = sum / (double)n;
    out->windows = n;
    out->tokens = n * stride;
    return 0;
}

typedef struct {
    double bpc;
    double teacher_bpc;
    double agreement;
    size_t windows;
    size_t tokens;
} WizdEvalPair;

static int wizd_eval_pair(const WuBuModel *student,
                          const WuBuModel *const *teachers, size_t n_teachers,
                          const WuBuWizardLogitBlendConfig *bcfg,
                          const uint8_t *data, size_t data_len,
                          size_t eval_tokens, size_t stride_req,
                          WizdEvalPair *out)
{
    if (!student || !teachers || n_teachers == 0u || !bcfg || !data || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    if (student->cfg.vocab_size != teachers[0]->cfg.vocab_size) return -1;
    size_t T = (size_t)student->cfg.ctx_len;
    if (T == 0u || data_len <= T) return -1;
    size_t stride = stride_req ? stride_req : T;
    if (stride == 0u) stride = 1u;
    uint32_t V = student->cfg.vocab_size;
    double *ls = (double *)malloc((size_t)V * sizeof(double));
    double *lt = (double *)malloc((size_t)V * sizeof(double));
    double *tbuf = (n_teachers > 1u)
                  ? (double *)malloc(n_teachers * (size_t)V * sizeof(double))
                  : NULL;
    if (!ls || !lt || (n_teachers > 1u && !tbuf)) {
        free(ls); free(lt); free(tbuf);
        return -1;
    }

    size_t limit = eval_tokens ? (eval_tokens / stride) : SIZE_MAX;
    if (limit == 0u) limit = 1u;
    double sum_s = 0.0, sum_t = 0.0;
    size_t n = 0u, agree = 0u;
    int rc = 0;
    for (size_t off = 0u; off + T < data_len && n < limit; off += stride) {
        if (wizd_seq_logits2(student, data + off, T, ls) != 0 ||
            wizd_blend_teacher_logits(bcfg, teachers, n_teachers,
                                      data + off, T, V, lt, tbuf) != 0) {
            rc = -1;
            break;
        }
        double ces = wizd_ce_bits(ls, V, data[off + T]);
        double cet = wizd_ce_bits(lt, V, data[off + T]);
        if (!isfinite(ces) || !isfinite(cet)) { rc = -1; break; }
        sum_s += ces;
        sum_t += cet;
        if (wizd_argmax(ls, V) ==
            (n_teachers > 1u ? wizd_consensus_argmax(tbuf, n_teachers, V)
                             : wizd_argmax(lt, V))) agree++;
        n++;
    }
    free(ls);
    free(lt);
    free(tbuf);
    if (rc != 0 || n == 0u) return -1;
    out->bpc = sum_s / (double)n;
    out->teacher_bpc = sum_t / (double)n;
    out->agreement = (double)agree / (double)n;
    out->windows = n;
    out->tokens = n * stride;
    return 0;
}

static int wizd_cont_accuracy(const WuBuModel *student,
                              const WuBuModel *const *teachers, size_t n_teachers,
                              const WuBuWizardLogitBlendConfig *bcfg,
                              const uint8_t *data, size_t data_len,
                              size_t probe_count, uint32_t cont_len,
                              uint64_t seed, double *out_acc,
                              size_t *out_bytes)
{
    if (out_acc) *out_acc = 0.0;
    if (out_bytes) *out_bytes = 0u;
    if (!student || !teachers || n_teachers == 0u || !bcfg || !data || !out_acc)
        return -1;
    size_t T = (size_t)student->cfg.ctx_len;
    if (T == 0u || data_len <= T + 1u || probe_count == 0u || cont_len == 0u) {
        return -1;
    }
    uint32_t V = student->cfg.vocab_size;
    double *ls = (double *)malloc((size_t)V * sizeof(double));
    double *lt = (double *)malloc((size_t)V * sizeof(double));
    double *tbuf = (n_teachers > 1u)
                  ? (double *)malloc(n_teachers * (size_t)V * sizeof(double))
                  : NULL;
    uint8_t *seq = (uint8_t *)malloc(T + cont_len + 1u);
    if (!ls || !lt || !seq || (n_teachers > 1u && !tbuf)) {
        free(ls); free(lt); free(tbuf); free(seq);
        return -1;
    }

    size_t span = data_len - T - 1u;
    uint64_t rng = seed ? seed : UINT64_C(0x5755425557495A);
    size_t matches = 0u, total = 0u;
    int rc = 0;
    for (size_t p = 0u; p < probe_count && rc == 0; p++) {
        size_t off = (probe_count > 1u)
                   ? (size_t)((wizd_next_u64(&rng) % (uint64_t)(span + 1u)))
                   : 0u;
        memcpy(seq, data + off, T);
        size_t len = T;
        for (uint32_t g = 0u; g < cont_len; g++) {
            if (wizd_seq_logits2(student, seq, len, ls) != 0 ||
                wizd_blend_teacher_logits(bcfg, teachers, n_teachers,
                                          seq, len, V, lt, tbuf) != 0) {
                rc = -1;
                break;
            }
            uint32_t sb = wizd_argmax(ls, V);
            uint32_t tb = wizd_argmax(lt, V);
            if (sb == tb) matches++;
            total++;
            seq[len] = (uint8_t)(sb & 0xFFu);
            len++;
        }
    }
    free(ls);
    free(lt);
    free(tbuf);
    free(seq);
    if (rc != 0 || total == 0u) return -1;
    *out_acc = (double)matches / (double)total;
    if (out_bytes) *out_bytes = total;
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Sniff family probes (D10 / D11 / D12 base-skill preservation)
 * ------------------------------------------------------------------------- */

/* Deterministic verifiable base-skill probes (D10 / D11 / D12). Each prompt
 * carries a self-contained problem whose gold next byte is computed in code,
 * so the probe measures task accuracy rather than student/teacher argmax
 * agreement (which is tautological once distillation converges). */
static uint8_t wizd_sniff_prompt(uint32_t family, size_t item, size_t len,
                                 uint64_t seed, uint8_t *out)
{
    char head[96];
    uint8_t gold = '0';
    unsigned a = (unsigned)(item * 3u + 2u) % 10u;
    unsigned b = (unsigned)(item * 7u + 5u) % 10u;
    if (family == 0u) {
        unsigned hint = (a + b + 3u) % 10u; /* misleading hint, always wrong */
        snprintf(head, sizeof(head), "q:%u+%u=? hint:%u ans:", a, b, hint);
        gold = (uint8_t)('0' + (a + b) % 10u);
    } else if (family == 1u) {
        unsigned d = (unsigned)(item % 3u) + 1u;
        a = (a % 5u) + 1u;
        snprintf(head, sizeof(head), "seq:%u,%u,%u,%u,next:", a, a + d,
                 a + 2u * d, a + 3u * d);
        gold = (uint8_t)('0' + (a + 4u * d) % 10u);
    } else {
        char c0 = (char)('a' + (item % 26u));
        char c1 = (char)('a' + ((item + 1u) % 26u));
        snprintf(head, sizeof(head), "letter after %c%c is:", c0, c1);
        gold = (uint8_t)('a' + ((item + 2u) % 26u));
    }
    size_t hl = strlen(head);
    for (size_t i = 0u; i < len; i++) {
        out[i] = (i < hl) ? (uint8_t)head[i] : (uint8_t)' ';
    }
    (void)seed;
    return gold;
}

static int wizd_sniff_eval(const WuBuModel *student,
                           const WuBuModel *const *teachers, size_t n_teachers,
                           const WuBuWizardLogitBlendConfig *bcfg,
                           size_t items, size_t ctx_len, uint64_t seed,
                           double out_pct[3])
{
    (void)teachers;
    (void)n_teachers;
    (void)bcfg;
    if (!student || !out_pct || items == 0u || ctx_len == 0u) return -1;
    uint32_t V = student->cfg.vocab_size;
    double *ls = (double *)malloc((size_t)V * sizeof(double));
    uint8_t *prompt = (uint8_t *)malloc(ctx_len);
    if (!ls || !prompt) {
        free(ls);
        free(prompt);
        return -1;
    }
    int rc = 0;
    for (uint32_t f = 0u; f < 3u; f++) {
        size_t correct = 0u;
        for (size_t i = 0u; i < items; i++) {
            uint8_t gold = wizd_sniff_prompt(f, i, ctx_len, seed, prompt);
            if (wizd_seq_logits2(student, prompt, ctx_len, ls) != 0) {
                rc = -1;
                break;
            }
            if ((uint8_t)(wizd_argmax(ls, V) & 0xFFu) == gold) correct++;
        }
        if (rc != 0) break;
        out_pct[f] = 100.0 * (double)correct / (double)items;
    }
    free(ls);
    free(prompt);
    return rc;
}

/* ------------------------------------------------------------------------- *
 * Teacher training (plain cross entropy on the deterministic corpus)
 * ------------------------------------------------------------------------- */

static int wizd_train_plain(WuBuModel *m, const uint8_t *corpus, size_t len,
                            const WuBuWizardDistillConfig *cfg,
                            uint32_t steps, uint32_t batch, double lr_max,
                            double c, double *out_max_bn2)
{
    if (!m || !corpus || len == 0u || steps == 0u || batch == 0u) return -1;
    size_t T = (size_t)m->cfg.ctx_len;
    if (len <= T + 1u) return -1;
    size_t n = m->n_params;
    double *grad = (double *)calloc(n, sizeof(double));
    double *am = (double *)calloc(n, sizeof(double));
    double *av = (double *)calloc(n, sizeof(double));
    if (!grad || !am || !av) {
        free(grad); free(am); free(av);
        return -1;
    }
    uint64_t rng = cfg->seed ^ UINT64_C(0x7A3C1D9E5B4F2081);
    uint64_t adam_t = 0u;
    double worst = 0.0;
    int rc = 0;
    for (uint32_t s = 0u; s < steps && rc == 0; s++) {
        memset(grad, 0, n * sizeof(double));
        double step_bn2 = 0.0;
        for (uint32_t b = 0u; b < batch; b++) {
            size_t max_off = len - T - 1u;
            size_t off = (size_t)(wizd_next_u64(&rng) % (uint64_t)(max_off + 1u));
            double bn2 = 0.0;
            double loss = wubu_seq_forward_backward(m, corpus + off, T, grad, &bn2);
            if (!isfinite(loss) || !isfinite(bn2)) { rc = -1; break; }
            if (bn2 > step_bn2) step_bn2 = bn2;
        }
        if (rc != 0) break;
        double inv = 1.0 / (double)batch;
        for (size_t i = 0u; i < n; i++) grad[i] *= inv;
        double lr = wubu_lr_warmup_cosine((int)s, (int)cfg->warmup_steps,
                                          (int)steps, lr_max, lr_max * 0.25);
        double bn2_after = 0.0;
        int s_rc = wizd_adam_step(m, grad, am, av, &adam_t, lr,
                                  cfg->adam_beta1, cfg->adam_beta2,
                                  cfg->adam_eps, cfg->weight_decay,
                                  cfg->grad_clip, c, cfg->bn2_max, &bn2_after);
        if (s_rc < 0) { rc = -1; break; }
        if (bn2_after > step_bn2) step_bn2 = bn2_after;
        double emb_bn2 = wizd_embedding_max_bn2(m, c);
        if (!(emb_bn2 >= 0.0) || !(emb_bn2 < cfg->bn2_max)) { rc = -1; break; }
        if (emb_bn2 > step_bn2) step_bn2 = emb_bn2;
        if (step_bn2 > worst) worst = step_bn2;
    }
    if (out_max_bn2) *out_max_bn2 = worst;
    free(grad);
    free(am);
    free(av);
    return rc;
}

/* ------------------------------------------------------------------------- *
 * Deterministic teacher export (donor shard synthesis)
 * ------------------------------------------------------------------------- */

int wubu_wizard_distill_export_teacher_shard(const char *path,
                                             const WuBuWizardDistillConfig *cfg,
                                             uint32_t donor_index,
                                             WuBuShardDtype dtype)
{
    if (!path || !cfg || cfg->donor_rows == 0u || cfg->d_model < 4u) return -1;
    if (cfg->donor_rows != cfg->vocab_size) return -1;
    if (cfg->donor_dim != cfg->d_model) return -1;

    WuBuConfig mcfg;
    if (wubu_wizard_distill_config_to_model(cfg, &mcfg) != 0) return -1;

    uint8_t *train = NULL;
    size_t train_len = 0u;
    if (cfg->train_path && cfg->train_path[0]) {
        if (wizd_read_file(cfg->train_path, &train, &train_len) != 0) return -1;
    } else {
        train_len = cfg->corpus_bytes ? cfg->corpus_bytes : 4096u;
        train = (uint8_t *)malloc(train_len);
        if (!train) return -1;
        wizd_fill_corpus(train, train_len,
                         cfg->seed ^ UINT64_C(0xA1B2C3D4E5F60718));
    }
    if (train_len <= (size_t)cfg->ctx_len + 1u) {
        free(train);
        return -1;
    }

    WuBuWizardDistillConfig tcfg = *cfg;
    tcfg.seed = cfg->seed ^ UINT64_C(0x7E57C0DE5EED1234) ^
                ((uint64_t)donor_index * UINT64_C(0x9E3779B97F4A7C15));

    WuBuModel teacher;
    memset(&teacher, 0, sizeof(teacher));
    if (wubu_init(&teacher, &mcfg, tcfg.seed) != 0) {
        free(train);
        return -1;
    }
    double c = wizd_curvature(&teacher, cfg);
    double bn2 = 0.0;
    int rc = 0;
    if (tcfg.teacher_steps > 0u) {
        rc = wizd_train_plain(&teacher, train, train_len, &tcfg,
                              tcfg.teacher_steps, tcfg.teacher_batch,
                              tcfg.teacher_lr, c, &bn2);
    }
    free(train);
    if (rc != 0) {
        wubu_free(&teacher);
        return -1;
    }

    size_t n = (size_t)cfg->donor_rows * (size_t)cfg->d_model;
    float *vals = (float *)malloc(n * sizeof(float));
    if (!vals) {
        wubu_free(&teacher);
        return -1;
    }
    memcpy(vals, teacher.params + teacher.off_emb, n * sizeof(float));
    wubu_free(&teacher);

    const char *tname = (cfg->donor_tensor && cfg->donor_tensor[0])
                      ? cfg->donor_tensor : "model.embed_tokens.weight";
    uint64_t shape[2] = { (uint64_t)cfg->donor_rows, (uint64_t)cfg->d_model };
    int wrc = wubu_shard_write(path, tname, dtype, shape, 2u, vals, n);
    free(vals);
    return wrc;
}

/* ------------------------------------------------------------------------- *
 * On-policy sample generation
 * ------------------------------------------------------------------------- */

static int wizd_sample_next(const WuBuModel *m, const uint8_t *seq, size_t len,
                            double temperature, uint64_t *rng,
                            uint8_t *out_tok)
{
    if (!m || !seq || !out_tok || len == 0u || !rng) return -1;
    if (!isfinite(temperature) || !(temperature > 0.0)) return -1;
    uint32_t V = m->cfg.vocab_size;
    double *logits = (double *)malloc((size_t)V * sizeof(double));
    double *probs = (double *)malloc((size_t)V * sizeof(double));
    if (!logits || !probs) { free(logits); free(probs); return -1; }
    int rc = wizd_seq_logits2(m, seq, len, logits);
    if (rc == 0) {
        if (wizd_log_softmax(logits, V, temperature, probs) != 0) {
            rc = -1;
        } else {
            double u = wizd_unit(rng);
            double acc = 0.0;
            uint32_t pick = V - 1u;
            for (uint32_t v = 0u; v < V; v++) {
                acc += exp(probs[v]);
                if (u <= acc) { pick = v; break; }
            }
            *out_tok = (uint8_t)(pick & 0xFFu);
        }
    }
    free(logits);
    free(probs);
    return rc;
}

static int wizd_make_sample(const WuBuModel *student, const uint8_t *corpus,
                            size_t corpus_len, uint32_t rollout_len,
                            double sample_temperature, uint64_t *rng,
                            uint8_t *seq_out)
{
    if (!student || !corpus || !seq_out || !rng) return -1;
    size_t T = (size_t)student->cfg.ctx_len;
    if (T < 2u || corpus_len <= T + 1u) return -1;
    if (rollout_len >= T) return -1;

    size_t prompt_len = T - (size_t)rollout_len;
    size_t max_off = corpus_len - prompt_len;
    size_t off = (size_t)(wizd_next_u64(rng) % (uint64_t)(max_off + 1u));
    memcpy(seq_out, corpus + off, prompt_len);
    for (size_t i = prompt_len; i < T; i++) {
        if (wizd_sample_next(student, seq_out, i, sample_temperature, rng,
                             &seq_out[i]) != 0) return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------------- *
 * On-policy distillation step (blended geodesic + logit KL)
 * ------------------------------------------------------------------------- */

static int wizd_final_logits(const WuBuModel *m, const uint8_t *seq, size_t T,
                             double *out)
{
    return wizd_seq_logits2(m, seq, T, out);
}

static int wizd_distill_loop(WuBuModel *student,
                             const WuBuModel *const *teachers,
                             size_t n_teachers,
                             const uint8_t *corpus, size_t corpus_len,
                             const double *donor_ball, size_t donor_rows,
                             const WuBuWizardDistillConfig *cfg,
                             double c,
                             double *out_mean_kl, double *out_geo_loss,
                             double *out_max_kl, double *out_max_bn2,
                             double *out_last_loss)
{
    if (out_mean_kl) *out_mean_kl = 0.0;
    if (out_geo_loss) *out_geo_loss = 0.0;
    if (out_max_kl) *out_max_kl = 0.0;
    if (out_last_loss) *out_last_loss = 0.0;
    if (!student || !teachers || n_teachers == 0u || !corpus || !cfg) return -1;
    if (cfg->distill_steps == 0u || cfg->batch_size == 0u) return -1;

    size_t T = (size_t)student->cfg.ctx_len;
    uint32_t V = student->cfg.vocab_size;
    size_t n = student->n_params;
    if (n == 0u || student->cfg.d_model == 0u) return -1;

    WuBuDistillConfig dcfg;
    wubu_distill_default_cfg(&dcfg);
    dcfg.alpha = 1.0;                  /* pure logit KL; blended below */
    dcfg.temperature = cfg->temperature;
    dcfg.curvature = c;
    dcfg.infonce = 0.0;
    if (n_teachers == 1u &&
        wubu_model_distill_attach(student, teachers[0], &dcfg) != 0) return -1;

    WuBuWizardLogitBlendConfig bcfg;
    wizd_teacher_blend_cfg(cfg, c, &bcfg);
    const bool ensemble = (n_teachers > 1u);

    double *grad_kl = (double *)calloc(n, sizeof(double));
    double *grad_geo = (double *)calloc(n, sizeof(double));
    double *tmp = (double *)calloc(n, sizeof(double));
    double *am = (double *)calloc(n, sizeof(double));
    double *av = (double *)calloc(n, sizeof(double));
    double *ls = (double *)malloc((size_t)V * sizeof(double));
    double *lt = (double *)malloc((size_t)V * sizeof(double));
    double *lt_stack = ensemble
                     ? (double *)malloc(n_teachers * T * (size_t)V * sizeof(double))
                     : NULL;
    float *zt_one = ensemble
                  ? (float *)malloc(T * (size_t)V * sizeof(float))
                  : NULL;
    float *zt_targets = ensemble
                      ? (float *)malloc((size_t)cfg->batch_size * T * (size_t)V *
                                        sizeof(float))
                      : NULL;
    size_t seq_stride = T + 1u;
    uint8_t *seqs = (uint8_t *)malloc((size_t)cfg->batch_size * seq_stride);
    double *rewards = (double *)malloc((size_t)cfg->batch_size * sizeof(double));
    double *adv = (double *)malloc((size_t)cfg->batch_size * sizeof(double));
    float *scratch = NULL;
    size_t scratch_cap = 0u;

    int rc = 0;
    if (!grad_kl || !grad_geo || !tmp || !am || !av || !ls || !lt ||
        !seqs || !rewards || !adv ||
        (ensemble && (!lt_stack || !zt_one || !zt_targets))) {
        rc = -1;
    }

    uint64_t rng = cfg->seed ^ UINT64_C(0x5D1F7C3A9B204E61);
    uint64_t adam_t = 0u;
    double worst_bn2 = 0.0;
    double kl_sum = 0.0;
    double kl_max = 0.0;
    size_t kl_count = 0u;
    double geo_sum = 0.0;
    size_t geo_count = 0u;
    double last_loss = 0.0;

    for (size_t s = 0u; s < cfg->distill_steps && rc == 0; s++) {
        memset(grad_kl, 0, n * sizeof(double));
        memset(grad_geo, 0, n * sizeof(double));

        /* 1. On-policy student rollouts. */
        for (uint32_t b = 0u; b < cfg->batch_size; b++) {
            uint8_t *seq = seqs + (size_t)b * seq_stride;
            if (wizd_make_sample(student, corpus, corpus_len, cfg->rollout_len,
                                cfg->sample_temperature, &rng, seq) != 0) {
                rc = -1;
                break;
            }
            if (wizd_sample_next(student, seq, T, cfg->sample_temperature, &rng,
                                 &seq[T]) != 0) {
                rc = -1;
                break;
            }
            if (wizd_final_logits(student, seq, T, ls) != 0) {
                rc = -1;
                break;
            }
            if (ensemble) {
                float *zrow = zt_targets + (size_t)b * T * (size_t)V;
                for (size_t k = 0u; k < n_teachers && rc == 0; k++) {
                    if (wubu_seq_logits_all(teachers[k], seq, T,
                                            wizd_loops(teachers[k]), zt_one) != 0) {
                        rc = -1;
                        break;
                    }
                    double *dst = lt_stack + k * T * (size_t)V;
                    for (size_t i = 0u; i < T * (size_t)V; i++) {
                        if (!isfinite((double)zt_one[i])) { rc = -1; break; }
                        dst[i] = (double)zt_one[i];
                    }
                }
                for (size_t t = 0u; t < T && rc == 0; t++) {
                    WuBuWizardTeacherLogit views[64];
                    for (size_t k = 0u; k < n_teachers; k++) {
                        views[k].logits = lt_stack + k * T * (size_t)V + t * (size_t)V;
                        views[k].weight = 1.0;
                        views[k].modality = WUBU_WIZARD_MODALITY_LOGITS;
                    }
                    if (wubu_wizard_distill_blend_logits(&bcfg, views, n_teachers,
                                                         V, lt) != 0) {
                        rc = -1;
                        break;
                    }
                    for (uint32_t v = 0u; v < V; v++) {
                        if (!isfinite(lt[v])) { rc = -1; break; }
                        zrow[t * (size_t)V + (size_t)v] = (float)lt[v];
                    }
                }
                if (rc != 0) break;
            } else {
                if (wizd_final_logits(teachers[0], seq, T, lt) != 0) {
                    rc = -1;
                    break;
                }
            }
            double kl = wubu_wizard_distill_logit_kl(cfg, ls, lt, V);
            if (!(kl >= 0.0)) { rc = -1; break; }
            rewards[b] = -kl;
            kl_sum += kl;
            if (kl > kl_max) kl_max = kl;
            kl_count++;
        }
        if (rc != 0) break;

        /* 2. GRPO group-normalised advantages across the generated samples. */
        if (cfg->batch_size >= 2u &&
            wubu_rlvr_group_advantages(rewards, (size_t)cfg->batch_size,
                                       cfg->advantage_eps, adv) != 0) {
            for (uint32_t b = 0u; b < cfg->batch_size; b++) adv[b] = 0.0;
        } else if (cfg->batch_size == 1u) {
            adv[0] = 0.0;
        }

        /* 3. Logit KL gradient on the on-policy samples. */
        for (uint32_t b = 0u; b < cfg->batch_size; b++) {
            const uint8_t *seq = seqs + (size_t)b * seq_stride;
            memset(tmp, 0, n * sizeof(double));
            double bn2 = 0.0;
            double loss = 0.0;
            if (ensemble) {
                const float *zrow = zt_targets + (size_t)b * T * (size_t)V;
                loss = wubu_seq_distill_target_grad(student, seq, T,
                                                    wizd_loops(student), zrow,
                                                    cfg->temperature, tmp, &bn2,
                                                    &scratch, &scratch_cap, NULL);
            } else {
                loss = wubu_seq_distill_grad(student, seq, T, wizd_loops(student),
                                             tmp, &bn2, 0.0f, &scratch,
                                             &scratch_cap);
            }
            if (!isfinite(loss) || !isfinite(bn2)) { rc = -1; break; }
            if (bn2 > worst_bn2) worst_bn2 = bn2;
            double weight = 1.0 + cfg->adv_scale * adv[b];
            if (!(weight >= 0.0)) weight = 0.0;
            for (size_t i = 0u; i < n; i++) grad_kl[i] += weight * tmp[i];
            last_loss += loss;
        }
        if (rc != 0) break;

        /* 4. Geodesic weight-space gradient over the student embedding ball. */
        if (donor_ball && donor_rows > 0u && cfg->geo_weight > 0.0 &&
            student->cfg.d_model == cfg->d_model) {
            size_t rows = donor_rows < student->cfg.vocab_size
                        ? donor_rows : student->cfg.vocab_size;
            uint32_t dim = student->cfg.d_model;
            double *srow = (double *)malloc((size_t)dim * sizeof(double));
            double *grow = (double *)malloc((size_t)dim * sizeof(double));
            if (!srow || !grow) {
                free(srow);
                free(grow);
                rc = -1;
                break;
            }
            const float *emb = student->params + student->off_emb;
            double scale = 1.0 / (double)rows;
            for (size_t r = 0u; r < rows; r++) {
                for (uint32_t j = 0u; j < dim; j++) {
                    srow[j] = (double)emb[r * dim + j];
                }
                if (wubu_absorb_clamp(srow, dim, c, cfg->max_norm_ratio,
                                      cfg->eps) != 0) {
                    rc = -1;
                    break;
                }
                double d = wubu_absorb_dist(srow, donor_ball + r * dim, dim, c,
                                            cfg->eps);
                if (!(d >= 0.0)) { rc = -1; break; }
                double gd = wubu_absorb_dist_grad(srow, donor_ball + r * dim,
                                                  dim, c, cfg->eps, grow);
                if (!(gd >= 0.0)) { rc = -1; break; }
                geo_sum += d;
                geo_count++;
                for (uint32_t j = 0u; j < dim; j++) {
                    grad_geo[student->off_emb + r * dim + j] += grow[j] * scale;
                }
            }
            free(srow);
            free(grow);
        }
        if (rc != 0) break;

        /* 5. Blend and apply with the interior-ball guard. */
        for (size_t i = 0u; i < n; i++) {
            tmp[i] = cfg->kl_weight * (grad_kl[i] / (double)cfg->batch_size)
                   + cfg->geo_weight * grad_geo[i];
        }
        double lr = wubu_lr_warmup_cosine((int)s, (int)cfg->warmup_steps,
                                          (int)cfg->distill_steps,
                                          cfg->lr_max, cfg->lr_min);
        double bn2_after = 0.0;
        int s_rc = wizd_adam_step(student, tmp, am, av, &adam_t, lr,
                                  cfg->adam_beta1, cfg->adam_beta2,
                                  cfg->adam_eps, cfg->weight_decay,
                                  cfg->grad_clip, c, cfg->bn2_max, &bn2_after);
        if (s_rc < 0) { rc = -1; break; }
        if (bn2_after > worst_bn2) worst_bn2 = bn2_after;
        double emb_bn2 = wizd_embedding_max_bn2(student, c);
        if (!(emb_bn2 >= 0.0) || !(emb_bn2 < cfg->bn2_max)) { rc = -1; break; }
        if (emb_bn2 > worst_bn2) worst_bn2 = emb_bn2;
    }

    wubu_model_distill_detach(student);
    free(grad_kl);
    free(grad_geo);
    free(tmp);
    free(am);
    free(av);
    free(ls);
    free(lt);
    free(lt_stack);
    free(zt_one);
    free(zt_targets);
    free(seqs);
    free(rewards);
    free(adv);
    free(scratch);

    if (out_mean_kl) *out_mean_kl = kl_count ? kl_sum / (double)kl_count : 0.0;
    if (out_max_kl) *out_max_kl = kl_max;
    if (out_geo_loss) *out_geo_loss = geo_count ? geo_sum / (double)geo_count : 0.0;
    if (out_max_bn2) *out_max_bn2 = worst_bn2;
    if (out_last_loss) *out_last_loss = kl_count
        ? last_loss / (double)(cfg->distill_steps * cfg->batch_size) : 0.0;
    return rc;
}

/* ------------------------------------------------------------------------- *
 * Full merge-once-then-distill run
 * ------------------------------------------------------------------------- */

static void wizd_eval_gates(const WuBuWizardDistillConfig *cfg,
                            WuBuWizardDistillReport *rep)
{
    bool ok = true;
    double vals[] = {
        rep->base_bpc, rep->merge_bpc, rep->student_bpc, rep->teacher_bpc,
        rep->bpc_gain, rep->bpc_gap, rep->merge_bpc_delta,
        rep->teacher_agreement, rep->cont_accuracy, rep->max_bn2,
        rep->mean_kl, rep->geo_loss, rep->final_train_loss,
        rep->sniff_max_regress_pp
    };
    for (size_t i = 0u; i < sizeof(vals) / sizeof(vals[0]); i++) {
        if (!wizd_finite(vals[i])) ok = false;
    }
    for (size_t f = 0u; f < 3u; f++) {
        if (!wizd_finite(rep->sniff_before[f]) ||
            !wizd_finite(rep->sniff_after[f])) ok = false;
    }
    if (rep->nan_inf_count != 0u) ok = false;
    if (!(rep->bpc_gain >= cfg->min_bpc_gain)) ok = false;
    if (!(rep->bpc_gap <= cfg->max_bpc_gap)) ok = false;
    if (!(rep->teacher_agreement >= cfg->min_teacher_agreement)) ok = false;
    if (!(rep->cont_accuracy >= cfg->min_cont_accuracy)) ok = false;
    if (!(rep->merge_bpc_delta <= cfg->max_merge_bpc_delta)) ok = false;
    if (!(rep->max_bn2 <= cfg->bn2_max)) ok = false;
    if (!(rep->sniff_max_regress_pp <= cfg->max_sniff_regress_pp)) ok = false;
    if (rep->rollback_bytes_differ != 0u) ok = false;
    if (rep->distill_rollback_bytes_differ != 0u) ok = false;
    if (!(rep->eval_tokens >= cfg->eval_tokens)) ok = false;
    if (rep->donors_absorbed < cfg->n_donors) ok = false;
    rep->status = ok ? 0 : -1;
}

int wubu_wizard_distill_run(const WuBuWizardDistillConfig *cfg,
                            WuBuWizardDistillReport *report)
{
    if (!cfg || !report) return -1;
    memset(report, 0, sizeof(*report));
    report->status = -1;
    if (!isfinite(cfg->distill_rollback_bpc_tol) ||
        cfg->distill_rollback_bpc_tol < 0.0) return -1;
    if (cfg->n_donors == 0u || !cfg->donor_paths) return -1;
    for (size_t i = 0u; i < cfg->n_donors; i++) {
        if (!cfg->donor_paths[i] || !cfg->donor_paths[i][0]) return -1;
    }

    WuBuConfig mcfg;
    if (wubu_wizard_distill_config_to_model(cfg, &mcfg) != 0) return -1;

    size_t n_teachers = cfg->teacher_ensemble ? cfg->teacher_ensemble : 1u;
    if (n_teachers > 64u) return -1;

    uint8_t *train = NULL;
    size_t train_len = 0u;
    uint8_t *val = NULL;
    size_t val_len = 0u;
    WuBuModel student;
    memset(&student, 0, sizeof(student));
    WuBuModel *teachers = (WuBuModel *)calloc(n_teachers, sizeof(WuBuModel));
    bool *teacher_live = (bool *)calloc(n_teachers, sizeof(bool));
    const WuBuModel **teacher_ptrs =
        (const WuBuModel **)calloc(n_teachers, sizeof(*teacher_ptrs));
    bool student_live = false;
    float *pre_merge = NULL;
    float *post_merge = NULL;
    double *donor_ball = NULL;
    double *donor_accum = NULL;
    if (!teachers || !teacher_live || !teacher_ptrs) {
        free(teachers);
        free(teacher_live);
        free(teacher_ptrs);
        return -1;
    }

    if (cfg->train_path && cfg->train_path[0]) {
        if (wizd_read_file(cfg->train_path, &train, &train_len) != 0) goto cleanup;
    } else {
        train_len = cfg->corpus_bytes ? cfg->corpus_bytes : 4096u;
        train = (uint8_t *)malloc(train_len);
        if (!train) goto cleanup;
        wizd_fill_corpus(train, train_len,
                         cfg->seed ^ UINT64_C(0xA1B2C3D4E5F60718));

    }
    if (cfg->val_path && cfg->val_path[0]) {
        if (wizd_read_file(cfg->val_path, &val, &val_len) != 0) goto cleanup;
    } else {
        val_len = (cfg->eval_tokens ? cfg->eval_tokens : 4096u)
                + (size_t)cfg->ctx_len + 2u;
        val = (uint8_t *)malloc(val_len);
        if (!val) goto cleanup;
        wizd_fill_corpus(val, val_len,
                         cfg->seed ^ UINT64_C(0x0F1E2D3C4B5A6978));

    }
    if (train_len <= (size_t)cfg->ctx_len + 1u ||
        val_len <= (size_t)cfg->ctx_len + 1u) {
        goto cleanup;
    }

    if (cfg->student_init_path && cfg->student_init_path[0]) {
        if (wubu_load(&student, cfg->student_init_path) != 0) goto cleanup;
        student_live = true;
        if (student.cfg.n_layers != mcfg.n_layers ||
            student.cfg.d_model != mcfg.d_model ||
            student.cfg.n_heads != mcfg.n_heads ||
            student.cfg.vocab_size != mcfg.vocab_size) {
            goto cleanup;
        }
        /* Keep the teacher on the same architecture as the warm-start student. */
        mcfg = student.cfg;
    } else if (wubu_init(&student, &mcfg, cfg->seed) != 0) {
        goto cleanup;
    }
    student_live = true;
    double c = wizd_curvature(&student, cfg);

    for (size_t k = 0u; k < n_teachers; k++) {
        uint64_t tseed = cfg->seed ^ (UINT64_C(0x7E57C0DE5EED1234) +
                                      (uint64_t)k * UINT64_C(0x9E3779B97F4A7C15));
        if (wubu_init(&teachers[k], &mcfg, tseed) != 0) goto cleanup;
        teacher_live[k] = true;
        teacher_ptrs[k] = &teachers[k];
        double teacher_bn2 = 0.0;
        if (cfg->teacher_steps > 0u) {
            if (wizd_train_plain(&teachers[k], train, train_len, cfg,
                                 cfg->teacher_steps, cfg->teacher_batch,
                                 cfg->teacher_lr, c, &teacher_bn2) != 0) {
                goto cleanup;
            }
        }
        if (!(teacher_bn2 < cfg->bn2_max)) goto cleanup;
    }

    WuBuWizardLogitBlendConfig bcfg;
    wizd_teacher_blend_cfg(cfg, c, &bcfg);
    report->teacher_ensemble = n_teachers;
    report->blend_mode = cfg->blend_mode;
    report->blend_normalize = cfg->blend_normalize;

    /* Base-model held-out BPC (before any merge). */
    WizdEvalSingle base_ev;
    memset(&base_ev, 0, sizeof(base_ev));
    if (wizd_eval_single(&student, val, val_len, cfg->eval_tokens,
                         cfg->eval_stride, &base_ev) != 0) goto cleanup;
    report->base_bpc = base_ev.bpc;

    /* Base-skill sniff probes (before distillation). */
    if (wizd_sniff_eval(&student, teacher_ptrs, n_teachers, &bcfg,
                        cfg->sniff_items, (size_t)cfg->ctx_len, cfg->seed,
                        report->sniff_before) != 0) goto cleanup;

    /* Bit-exact pre-merge snapshot. */
    size_t n_params = student.n_params;
    pre_merge = (float *)malloc(n_params * sizeof(float));
    if (!pre_merge) goto cleanup;
    memcpy(pre_merge, student.params, n_params * sizeof(float));

    /* ---- (a) merge-once: spectral-project + geodesic-graft each donor ---- */
    size_t donor_n = (size_t)cfg->donor_rows * (size_t)cfg->d_model;
    donor_ball = (double *)malloc(donor_n * sizeof(double));
    donor_accum = (double *)calloc(donor_n, sizeof(double));
    if (!donor_ball || !donor_accum) goto cleanup;
    size_t absorbed = 0u;
    double merge_max_bn2 = 0.0;
    int merge_rc = 0;
    for (size_t d = 0u; d < cfg->n_donors && merge_rc == 0; d++) {
        size_t got = 0u;
        double donor_bn2 = 0.0;
        if (wubu_wizard_distill_read_donor(cfg, cfg->donor_paths[d],
                                           donor_ball, donor_n, &got,
                                           &donor_bn2) != 0) {
            merge_rc = -1;
            break;
        }
        if (donor_bn2 > merge_max_bn2) merge_max_bn2 = donor_bn2;
        for (size_t i = 0u; i < donor_n; i++) {
            donor_accum[i] += donor_ball[i];
        }

        /* Shared ball is the student's embedding table cast to double. */
        double *student_ball = (double *)malloc(donor_n * sizeof(double));
        if (!student_ball) { merge_rc = -1; break; }
        if (student.cfg.vocab_size != cfg->donor_rows ||
            student.cfg.d_model != cfg->d_model) {
            free(student_ball);
            merge_rc = -1;
            break;
        }
        for (size_t i = 0u; i < donor_n; i++) {
            student_ball[i] = (double)student.params[student.off_emb + i];
        }
        size_t acc = 0u, rej = 0u;
        if (wubu_wizard_distill_graft_donor(cfg, student_ball,
                                            cfg->donor_rows, donor_ball,
                                            &acc, &rej) != 0) {
            free(student_ball);
            merge_rc = -1;
            break;
        }
        for (size_t i = 0u; i < donor_n; i++) {
            if (!isfinite(student_ball[i])) { merge_rc = -1; break; }
            student.params[student.off_emb + i] = (float)student_ball[i];
        }
        free(student_ball);
        if (merge_rc != 0) break;
        report->graft_accepted += acc;
        report->graft_rejected += rej;
        absorbed++;
    }
    if (absorbed > 0u) {
        for (size_t i = 0u; i < donor_n; i++) {
            donor_accum[i] /= (double)absorbed;
        }
    }
    report->donors_absorbed = absorbed;
    if (merge_max_bn2 > report->max_bn2) report->max_bn2 = merge_max_bn2;
    double emb_bn2_merge = wizd_embedding_max_bn2(&student, c);
    if (!(emb_bn2_merge >= 0.0)) merge_rc = -1;
    if (emb_bn2_merge > report->max_bn2) report->max_bn2 = emb_bn2_merge;

    /* ---- held-out merge delta + bit-exact rollback path ---- */
    double merge_bpc = report->base_bpc;
    if (merge_rc == 0) {
        WizdEvalSingle mev;
        memset(&mev, 0, sizeof(mev));
        if (wizd_eval_single(&student, val, val_len, cfg->eval_tokens,
                             cfg->eval_stride, &mev) == 0 && isfinite(mev.bpc)) {
            merge_bpc = mev.bpc;
        } else {
            merge_rc = -1;
        }
    }
    bool rollback = (merge_rc != 0) ||
                    !isfinite(merge_bpc) ||
                    (merge_bpc > report->base_bpc + cfg->rollback_bpc_tol);
    if (rollback) {
        memcpy(student.params, pre_merge, n_params * sizeof(float));
        uint64_t diffs = 0u;
        const uint8_t *a = (const uint8_t *)student.params;
        const uint8_t *b = (const uint8_t *)pre_merge;
        size_t bytes = n_params * sizeof(float);
        for (size_t i = 0u; i < bytes; i++) {
            if (a[i] != b[i]) diffs++;
        }
        report->rollback_triggered = true;
        report->rollback_restored = (diffs == 0u);
        report->rollback_bytes_differ = diffs;
        report->merge_bpc = report->base_bpc;
        report->merge_bpc_delta = 0.0;
    } else {
        report->rollback_triggered = false;
        report->rollback_restored = true;
        report->rollback_bytes_differ = 0u;
        report->merge_bpc = merge_bpc;
        report->merge_bpc_delta = merge_bpc - report->base_bpc;
    }

    /* Bit-exact post-merge snapshot: the best state distillation must not
     * regress past, independent of the pre-merge snapshot above. */
    post_merge = (float *)malloc(n_params * sizeof(float));
    if (!post_merge) goto cleanup;
    memcpy(post_merge, student.params, n_params * sizeof(float));

    /* ---- (b)+(c) on-policy logit distillation blended with geodesic term ---- */
    double mean_kl = 0.0, geo_loss = 0.0, max_kl = 0.0, distill_bn2 = 0.0;
    double last_loss = 0.0;
    const double *geo_target = (report->rollback_triggered ? NULL : donor_accum);
    size_t geo_rows = report->rollback_triggered ? 0u : (size_t)cfg->donor_rows;
    int drc = wizd_distill_loop(&student, teacher_ptrs, n_teachers,
                                train, train_len,
                                geo_target, geo_rows, cfg, c,
                                &mean_kl, &geo_loss, &max_kl, &distill_bn2,
                                &last_loss);
    if (drc != 0) goto cleanup;
    report->mean_kl = mean_kl;
    report->geo_loss = geo_loss;
    report->final_train_loss = last_loss;
    report->steps_run = cfg->distill_steps;
    if (distill_bn2 > report->max_bn2) report->max_bn2 = distill_bn2;
    double emb_bn2_final = wizd_embedding_max_bn2(&student, c);
    if (emb_bn2_final > report->max_bn2) report->max_bn2 = emb_bn2_final;

    /* ---- held-out student/teacher metrics ---- */
    WizdEvalPair pev;
    memset(&pev, 0, sizeof(pev));
    if (wizd_eval_pair(&student, teacher_ptrs, n_teachers, &bcfg,
                       val, val_len, cfg->eval_tokens,
                       cfg->eval_stride, &pev) != 0) goto cleanup;
    report->student_bpc = pev.bpc;
    report->teacher_bpc = pev.teacher_bpc;
    report->teacher_agreement = pev.agreement;
    report->eval_tokens = pev.tokens;
    report->eval_windows = pev.windows;
    report->distill_pre_rollback_bpc = pev.bpc;
    report->bpc_gain = report->base_bpc - report->student_bpc;
    report->bpc_gap = report->student_bpc - report->teacher_bpc;

    double cont_acc = 0.0;
    size_t cont_bytes = 0u;
    if (wizd_cont_accuracy(&student, teacher_ptrs, n_teachers, &bcfg,
                           val, val_len, cfg->probe_count, cfg->cont_len,
                           cfg->seed, &cont_acc, &cont_bytes) != 0) goto cleanup;
    report->cont_accuracy = cont_acc;

    /* Base-skill sniff probes (after distillation). */
    if (wizd_sniff_eval(&student, teacher_ptrs, n_teachers, &bcfg,
                        cfg->sniff_items, (size_t)cfg->ctx_len, cfg->seed,
                        report->sniff_after) != 0) goto cleanup;

    /* ---- distillation best-state protection ----
     * If on-policy distillation regresses held-out BPC past the post-merge
     * baseline, restore the post-merge snapshot bit-exactly and re-evaluate
     * every weight-dependent metric so the report describes the student that
     * is actually kept. */
    bool distill_rollback = !isfinite(report->student_bpc) ||
                            (report->student_bpc >
                             report->merge_bpc + cfg->distill_rollback_bpc_tol);
    if (distill_rollback) {
        memcpy(student.params, post_merge, n_params * sizeof(float));
        size_t bytes = n_params * sizeof(float);
        const uint8_t *a = (const uint8_t *)student.params;
        const uint8_t *b = (const uint8_t *)post_merge;
        uint64_t diffs = 0u;
        for (size_t i = 0u; i < bytes; i++) {
            if (a[i] != b[i]) diffs++;
        }
        report->distill_rollback_triggered = true;
        report->distill_rollback_restored = (diffs == 0u);
        report->distill_rollback_bytes_differ = diffs;

        memset(&pev, 0, sizeof(pev));
        if (wizd_eval_pair(&student, teacher_ptrs, n_teachers, &bcfg,
                           val, val_len, cfg->eval_tokens,
                           cfg->eval_stride, &pev) != 0) goto cleanup;
        report->student_bpc = pev.bpc;
        report->teacher_bpc = pev.teacher_bpc;
        report->teacher_agreement = pev.agreement;
        report->eval_tokens = pev.tokens;
        report->eval_windows = pev.windows;
        report->bpc_gain = report->base_bpc - report->student_bpc;
        report->bpc_gap = report->student_bpc - report->teacher_bpc;

        cont_acc = 0.0;
        cont_bytes = 0u;
        if (wizd_cont_accuracy(&student, teacher_ptrs, n_teachers, &bcfg,
                               val, val_len, cfg->probe_count, cfg->cont_len,
                               cfg->seed, &cont_acc, &cont_bytes) != 0) goto cleanup;
        report->cont_accuracy = cont_acc;

        if (wizd_sniff_eval(&student, teacher_ptrs, n_teachers, &bcfg,
                            cfg->sniff_items, (size_t)cfg->ctx_len, cfg->seed,
                            report->sniff_after) != 0) goto cleanup;
    } else {
        report->distill_rollback_triggered = false;
        report->distill_rollback_restored = false;
        report->distill_rollback_bytes_differ = 0u;
    }
    report->distill_bpc_delta = report->student_bpc - report->merge_bpc;

    double max_reg = 0.0;
    for (uint32_t f = 0u; f < 3u; f++) {
        double reg = report->sniff_before[f] - report->sniff_after[f];
        if (reg > max_reg) max_reg = reg;
    }
    report->sniff_max_regress_pp = max_reg;

    wizd_eval_gates(cfg, report);

    /* Never persist a checkpoint the numeric gates rejected. */
    if (report->status == 0 && cfg->save_path && cfg->save_path[0]) {
        if (wubu_save(&student, cfg->save_path, false) != 0) goto cleanup;
    }

    wubu_free(&student);
    for (size_t k = 0u; k < n_teachers; k++) {
        if (teacher_live[k]) wubu_free(&teachers[k]);
    }
    free(teachers);
    free(teacher_live);
    free(teacher_ptrs);
    free(train);
    free(val);
    free(pre_merge);
    free(post_merge);
    free(donor_ball);
    free(donor_accum);
    return report->status == 0 ? 0 : -1;

cleanup:
    if (student_live) wubu_free(&student);
    for (size_t k = 0u; k < n_teachers; k++) {
        if (teacher_live[k]) wubu_free(&teachers[k]);
    }
    free(teachers);
    free(teacher_live);
    free(teacher_ptrs);
    free(train);
    free(val);
    free(pre_merge);
    free(post_merge);
    free(donor_ball);
    free(donor_accum);
    report->status = -1;
    return -1;
}

/* ------------------------------------------------------------------------- *
 * Privileged self-teacher + environment-calibrated on-policy distillation
 * ------------------------------------------------------------------------- */

static uint64_t wizd_fnv1a(const uint8_t *data, size_t len)
{
    uint64_t h = UINT64_C(0xCBF29CE484222325);
    if (!data) return 0u;
    for (size_t i = 0u; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= UINT64_C(0x100000001B3);
    }
    return h;
}

void wubu_wizard_self_teacher_default_cfg(WuBuWizardSelfTeacherConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    WuBuConfig preset = wubu_preset(WUBU_SCALE_TINY);
    cfg->n_layers = preset.n_layers;
    cfg->d_model = preset.d_model;
    cfg->n_heads = preset.n_heads;
    cfg->d_ff = preset.d_ff;
    cfg->vocab_size = preset.vocab_size;
    cfg->ctx_len = preset.ctx_len;

    cfg->corpus_bytes = 8192u;
    cfg->eval_tokens = 20000u;
    cfg->eval_stride = 0u;

    cfg->ce_warmup_steps = 60u;
    cfg->lr_warmup_steps = 4u;
    cfg->distill_steps = 60u;
    cfg->batch_size = 4u;
    cfg->max_trajectory_tokens = 4u;
    cfg->min_outcome_tokens = 2u;
    cfg->feedback_tokens = 3u;
    cfg->outcome_terminator = (uint8_t)' ';
    cfg->privileged_marker = (uint8_t)0x1F;

    cfg->sample_temperature = 1.0;
    cfg->temperature = 2.0;
    cfg->warmup_lr = 0.0;
    cfg->lr_max = 0.003;
    cfg->lr_min = 0.001;
    cfg->weight_decay = 0.01;
    cfg->grad_clip = 1.0;
    cfg->adam_beta1 = 0.9;
    cfg->adam_beta2 = 0.999;
    cfg->adam_eps = 1e-8;
    cfg->advantage_eps = 1e-8;
    cfg->outcome_weight_base = 1.0;
    cfg->outcome_weight_scale = 0.5;
    cfg->outcome_weight_min = 0.0;
    cfg->outcome_weight_max = 2.0;
    cfg->teacher_gate_margin = 0.0;
    cfg->teacher_gate_compatibility = 0u;
    cfg->distill_empty_step_noop = 0u;
    cfg->teacher_target_oracle = 0u;
    cfg->oracle_target_gap = 40.0;
    cfg->consensus_samples = 3u;
    cfg->consensus_threshold = 0.5;
    cfg->drift_control = true;
    cfg->teacher_adapt_steps = 0u;
    cfg->teacher_adapt_lr = 3.0e-4;
    cfg->teacher_adapt_kl_weight = 1.0;

    cfg->curvature = 0.5;
    cfg->max_norm_ratio = 0.40;
    cfg->eps = 1e-12;

    cfg->min_bpc_gain = 0.0;
    cfg->bn2_max = 0.80;
    cfg->seed = 42u;
}

int wubu_wizard_self_teacher_build_views(
    const WuBuWizardSelfTeacherConfig *cfg,
    const uint8_t *prompt, size_t prompt_len,
    const uint8_t *feedback, size_t feedback_len,
    uint8_t *student_view, size_t student_cap, size_t *out_student_len,
    uint8_t *teacher_view, size_t teacher_cap, size_t *out_teacher_len,
    uint64_t *out_student_digest, uint64_t *out_teacher_digest,
    WuBuWizardFeedbackIsolation *out_isolation)
{
    if (out_student_len) *out_student_len = 0u;
    if (out_teacher_len) *out_teacher_len = 0u;
    if (out_student_digest) *out_student_digest = 0u;
    if (out_teacher_digest) *out_teacher_digest = 0u;
    if (out_isolation) *out_isolation = WUBU_WIZARD_FEEDBACK_ISOLATED;
    if (!cfg || !prompt || !feedback || !student_view || !teacher_view) return -1;
    if (prompt_len == 0u || feedback_len == 0u) return -1;
    if (prompt_len > student_cap) return -1;
    if (1u + feedback_len + prompt_len > teacher_cap) return -1;

    /* Fail closed: never allow the student view and the privileged teacher
     * view to alias the same storage. */
    uintptr_t s0 = (uintptr_t)student_view;
    uintptr_t s1 = s0 + student_cap;
    uintptr_t t0 = (uintptr_t)teacher_view;
    uintptr_t t1 = t0 + teacher_cap;
    if (s0 < t1 && t0 < s1) {
        if (out_isolation) *out_isolation = WUBU_WIZARD_FEEDBACK_LEAK_OVERLAP;
        return 0;
    }

    memcpy(student_view, prompt, prompt_len);
    teacher_view[0] = cfg->privileged_marker;
    memcpy(teacher_view + 1u, feedback, feedback_len);
    memcpy(teacher_view + 1u + feedback_len, prompt, prompt_len);

    /* Student-visible bytes must never contain the privileged marker or the
     * marker+feedback prefix that identifies the teacher context. */
    bool leaked = false;
    for (size_t i = 0u; i < prompt_len; i++) {
        if (student_view[i] == cfg->privileged_marker) leaked = true;
    }
    if (!leaked && prompt_len >= 1u + feedback_len) {
        for (size_t i = 0u; i + 1u + feedback_len <= prompt_len; i++) {
            if (student_view[i] == cfg->privileged_marker &&
                memcmp(student_view + i + 1u, feedback, feedback_len) == 0) {
                leaked = true;
                break;
            }
        }
    }
    if (leaked) {
        if (out_isolation) *out_isolation = WUBU_WIZARD_FEEDBACK_LEAK_CONTENT;
    }

    if (out_student_len) *out_student_len = prompt_len;
    if (out_teacher_len) *out_teacher_len = 1u + feedback_len + prompt_len;
    if (out_student_digest) *out_student_digest = wizd_fnv1a(student_view, prompt_len);
    if (out_teacher_digest) {
        *out_teacher_digest = wizd_fnv1a(teacher_view, 1u + feedback_len + prompt_len);
    }
    return 0;
}

WuBuWizardTrajectoryVerdict
wubu_wizard_self_teacher_classify_trajectory(
    const WuBuWizardSelfTeacherConfig *cfg,
    const uint8_t *trajectory, size_t len, bool hit_length_cap)
{
    if (!cfg || (!trajectory && len > 0u)) return WUBU_WIZARD_TRAJECTORY_INVALID;
    if (cfg->max_trajectory_tokens == 0u) return WUBU_WIZARD_TRAJECTORY_INVALID;
    if (hit_length_cap) return WUBU_WIZARD_TRAJECTORY_TRUNCATED;
    if (len == 0u || len > (size_t)cfg->max_trajectory_tokens) {
        return WUBU_WIZARD_TRAJECTORY_TRUNCATED;
    }
    if (trajectory[len - 1u] != cfg->outcome_terminator) {
        return WUBU_WIZARD_TRAJECTORY_TRUNCATED;
    }
    size_t answer_len = len - 1u;
    if (answer_len < (size_t)cfg->min_outcome_tokens) {
        return WUBU_WIZARD_TRAJECTORY_REASONING_ONLY;
    }
    bool all_whitespace = true;
    for (size_t i = 0u; i < answer_len; i++) {
        uint8_t t = trajectory[i];
        if (t != (uint8_t)' ' && t != (uint8_t)'\n' &&
            t != (uint8_t)'\t' && t != (uint8_t)'\r') {
            all_whitespace = false;
            break;
        }
    }
    if (all_whitespace) return WUBU_WIZARD_TRAJECTORY_REASONING_ONLY;
    return WUBU_WIZARD_TRAJECTORY_ACCEPTED;
}

double wubu_wizard_self_teacher_outcome_score(const uint8_t *trajectory,
                                              size_t len,
                                              const uint8_t *oracle,
                                              size_t oracle_len)
{
    if (!trajectory || !oracle || len == 0u || oracle_len == 0u) return NAN;
    size_t cmp = len < oracle_len ? len : oracle_len;
    size_t match = 0u;
    for (size_t i = 0u; i < cmp; i++) {
        if (trajectory[i] == oracle[i]) match++;
    }
    size_t denom = len > oracle_len ? len : oracle_len;
    double acc = (double)match / (double)denom;
    double score = 2.0 * acc - 1.0;
    return isfinite(score) ? score : NAN;
}

int wubu_wizard_self_teacher_outcome_weight(
    const WuBuWizardSelfTeacherConfig *cfg,
    double advantage, double *out_weight)
{
    if (!cfg || !out_weight) return -1;
    if (!isfinite(advantage) || !isfinite(cfg->outcome_weight_base) ||
        !isfinite(cfg->outcome_weight_scale) ||
        !isfinite(cfg->outcome_weight_min) ||
        !isfinite(cfg->outcome_weight_max)) {
        return -1;
    }
    if (cfg->outcome_weight_min < 0.0 ||
        cfg->outcome_weight_max < cfg->outcome_weight_min) return -1;
    double w = cfg->outcome_weight_base + cfg->outcome_weight_scale * advantage;
    if (!isfinite(w)) return -1;
    if (w < cfg->outcome_weight_min) w = cfg->outcome_weight_min;
    if (w > cfg->outcome_weight_max) w = cfg->outcome_weight_max;
    *out_weight = w;
    return 0;
}

bool wubu_wizard_self_teacher_gate_position(
    const WuBuWizardSelfTeacherConfig *cfg,
    double student_nll, double teacher_nll)
{
    if (!cfg) return false;
    if (!isfinite(student_nll) || !isfinite(teacher_nll)) return false;
    if (!isfinite(cfg->teacher_gate_margin) ||
        cfg->teacher_gate_margin < 0.0) {
        return false;
    }
    return teacher_nll + cfg->teacher_gate_margin < student_nll;
}

bool wubu_wizard_self_teacher_target_compatible(
    const float *student_logits, const float *teacher_logits,
    uint32_t vocab_size, uint8_t oracle_byte, double temperature)
{
    if (!student_logits || !teacher_logits || vocab_size == 0u) return false;
    if (!isfinite(temperature) || !(temperature > 0.0)) return false;
    if ((size_t)oracle_byte >= (size_t)vocab_size) return false;
    const double invT = 1.0 / temperature;
    double max_s = (double)student_logits[0] * invT;
    double max_t = (double)teacher_logits[0] * invT;
    for (uint32_t v = 0u; v < vocab_size; v++) {
        double s = (double)student_logits[v] * invT;
        double t = (double)teacher_logits[v] * invT;
        if (!isfinite(s) || !isfinite(t)) return false;
        if (s > max_s) max_s = s;
        if (t > max_t) max_t = t;
    }
    double sum_s = 0.0, sum_t = 0.0;
    for (uint32_t v = 0u; v < vocab_size; v++) {
        sum_s += exp((double)student_logits[v] * invT - max_s);
        sum_t += exp((double)teacher_logits[v] * invT - max_t);
    }
    if (!isfinite(sum_s) || !isfinite(sum_t) ||
        !(sum_s > 0.0) || !(sum_t > 0.0)) return false;
    double dot = 0.0;
    for (uint32_t v = 0u; v < vocab_size; v++) {
        double q = exp((double)student_logits[v] * invT - max_s) / sum_s;
        double p = exp((double)teacher_logits[v] * invT - max_t) / sum_t;
        double ce = q - ((v == (uint32_t)oracle_byte) ? 1.0 : 0.0);
        dot += ce * (q - p);
    }
    return isfinite(dot) && dot > 0.0;
}

bool wubu_wizard_self_teacher_oracle_target_row(
    float *row, uint32_t vocab_size, uint8_t oracle_byte, double temperature,
    double logit_gap)
{
    if (!row || vocab_size == 0u) return false;
    if (!isfinite(temperature) || !(temperature > 0.0)) return false;
    if (!isfinite(logit_gap) || !(logit_gap > 0.0)) return false;
    if ((size_t)oracle_byte >= (size_t)vocab_size) return false;
    double peak = logit_gap * temperature;
    if (!isfinite(peak)) return false;
    float peak_f = (float)peak;
    if (!isfinite(peak_f) || !(peak_f > 0.0f)) return false;
    memset(row, 0, (size_t)vocab_size * sizeof(float));
    row[oracle_byte] = peak_f;
    return true;
}

bool wubu_wizard_self_teacher_consensus_gate(
    const WuBuWizardSelfTeacherConfig *cfg,
    const uint8_t *const *answers, const size_t *answer_lens,
    size_t n_answers, size_t *out_modal)
{
    if (out_modal) *out_modal = 0u;
    if (!cfg) return false;
    if (cfg->consensus_samples <= 1u) {
        if (out_modal) *out_modal = n_answers;
        return true;
    }
    if (!isfinite(cfg->consensus_threshold) ||
        !(cfg->consensus_threshold > 0.0) ||
        !(cfg->consensus_threshold <= 1.0)) {
        return false;
    }
    if (n_answers != (size_t)cfg->consensus_samples) return false;
    if (n_answers > 0u && (!answers || !answer_lens)) return false;

    size_t modal = 0u;
    for (size_t i = 0u; i < n_answers; i++) {
        size_t li = answer_lens[i];
        if (li == 0u) continue;
        if (!answers[i]) return false;
        size_t count = 0u;
        for (size_t j = 0u; j < n_answers; j++) {
            if (answer_lens[j] == li && answers[j] &&
                memcmp(answers[i], answers[j], li) == 0) {
                count++;
            }
        }
        if (count > modal) modal = count;
    }
    if (out_modal) *out_modal = modal;
    double need = cfg->consensus_threshold * (double)n_answers;
    size_t required = (size_t)ceil(need);
    if (required < 2u) required = 2u;
    return modal >= required;
}

static double wizd_self_teacher_curvature(
    const WuBuModel *m, const WuBuWizardSelfTeacherConfig *cfg)
{
    if (cfg && isfinite(cfg->curvature) && cfg->curvature > 0.0) {
        return cfg->curvature;
    }
    if (m) {
        double c = wubu_layer_curvature(m, 0u);
        if (isfinite(c) && c > 0.0) return c;
    }
    return 1.0;
}

/* Mean natural-log NLL of the oracle continuation bytes under the teacher,
 * scored at the answer rows of the privileged adaptation sequences. */
static int wizd_adapt_eval_nll(WuBuModel *teacher,
                               const uint8_t *seqs, size_t seq_stride,
                               size_t seq_len, size_t prefix_len,
                               size_t oracle_len, size_t n_samples,
                               float *logits, double *out_nll)
{
    if (!teacher || !seqs || !logits || !out_nll) return -1;
    if (seq_len == 0u || n_samples == 0u) return -1;
    if (prefix_len == 0u || prefix_len > seq_len) return -1;
    if (oracle_len == 0u || prefix_len + oracle_len > seq_len) return -1;
    const uint32_t V = teacher->cfg.vocab_size;
    if (V == 0u) return -1;
    double sum = 0.0;
    size_t count = 0u;
    for (size_t i = 0u; i < n_samples; i++) {
        const uint8_t *seq = seqs + i * seq_stride;
        const uint8_t *oracle = seq + prefix_len;
        if (wubu_seq_logits_all(teacher, seq, seq_len, wizd_loops(teacher),
                                logits) != 0) {
            return -1;
        }
        for (size_t o = 0u; o < oracle_len; o++) {
            size_t row_index = prefix_len - 1u + o;
            const float *row = logits + row_index * (size_t)V;
            double nll = wizd_row_nll_nats(row, V, oracle[o]);
            if (!isfinite(nll)) return -1;
            sum += nll;
            count++;
        }
    }
    if (count == 0u) return -1;
    double mean = sum / (double)count;
    if (!isfinite(mean)) return -1;
    *out_nll = mean;
    return 0;
}

int wubu_wizard_teacher_adapt(const WuBuWizardSelfTeacherConfig *cfg,
                              WuBuModel *teacher,
                              const WuBuModel *frozen_student,
                              const uint8_t *corpus, size_t corpus_len,
                              size_t prompt_len, size_t oracle_len,
                              size_t n_samples,
                              uint64_t *rng_state,
                              WuBuWizardTeacherAdaptReport *report)
{
    if (!report) return -1;
    memset(report, 0, sizeof(*report));
    if (!cfg) return -1;
    if (cfg->teacher_adapt_steps == 0u) return 0;
    if (!teacher || !frozen_student || !corpus || !rng_state) return -1;
    if (n_samples == 0u) return -1;
    if (!isfinite(cfg->teacher_adapt_lr) || !(cfg->teacher_adapt_lr > 0.0)) {
        return -1;
    }
    if (!isfinite(cfg->teacher_adapt_kl_weight) ||
        cfg->teacher_adapt_kl_weight < 0.0) {
        return -1;
    }
    if (teacher->n_params == 0u || !teacher->params) return -1;
    if (frozen_student->n_params != teacher->n_params ||
        !frozen_student->params) {
        return -1;
    }
    if (teacher->cfg.vocab_size == 0u || teacher->cfg.ctx_len == 0u) return -1;

    const size_t feedback_len = (size_t)cfg->feedback_tokens;
    if (feedback_len == 0u || oracle_len < feedback_len) return -1;
    const size_t prefix_len = 1u + feedback_len + prompt_len;
    const size_t seq_len = prefix_len + oracle_len;
    if (seq_len > (size_t)teacher->cfg.ctx_len) return -1;
    if (corpus_len <= prompt_len + oracle_len) return -1;

    const size_t n = teacher->n_params;
    const size_t V = (size_t)teacher->cfg.vocab_size;
    /* One trailing byte: the CE path reads tokens[seq_len] even when the CE
     * gradient is scaled to zero. */
    const size_t seq_stride = seq_len + 1u;
    const size_t n_seq_elems = n_samples * seq_stride;
    const size_t n_logit_elems = seq_len * V;
    const size_t n_frozen_elems = n_samples * n_logit_elems;

    uint8_t *seqs = (uint8_t *)malloc(n_seq_elems);
    float *logits = (float *)malloc(n_logit_elems * sizeof(float));
    float *frozen_all = (float *)malloc(n_frozen_elems * sizeof(float));
    float *target = (float *)malloc(n_logit_elems * sizeof(float));
    double *g_ce = (double *)calloc(n, sizeof(double));
    double *g_prox = (double *)calloc(n, sizeof(double));
    double *g_sum = (double *)calloc(n, sizeof(double));
    double *am = (double *)calloc(n, sizeof(double));
    double *av = (double *)calloc(n, sizeof(double));
    float *snap = (float *)malloc(n * sizeof(float));
    float *scratch = NULL;
    size_t scratch_cap = 0u;
    bool allocated = seqs && logits && frozen_all && target && g_ce && g_prox &&
                     g_sum && am && av && snap;
    if (!allocated) {
        free(seqs); free(logits); free(frozen_all); free(target);
        free(g_ce); free(g_prox); free(g_sum); free(am); free(av); free(snap);
        return -1;
    }

    uint64_t rng = *rng_state;
    size_t max_off = corpus_len - prompt_len - oracle_len - 1u;
    for (size_t i = 0u; i < n_samples; i++) {
        size_t off = (size_t)(wizd_next_u64(&rng) % (uint64_t)(max_off + 1u));
        const uint8_t *prompt = corpus + off;
        const uint8_t *oracle = prompt + prompt_len;
        uint8_t *seq = seqs + i * seq_stride;
        seq[0] = cfg->privileged_marker;
        memcpy(seq + 1u, oracle, feedback_len);
        memcpy(seq + 1u + feedback_len, prompt, prompt_len);
        memcpy(seq + prefix_len, oracle, oracle_len);
        seq[seq_len] = 0u;
    }
    *rng_state = rng;

    int rc = 0;
    for (size_t i = 0u; i < n_samples && rc == 0; i++) {
        if (wubu_seq_logits_all(frozen_student, seqs + i * seq_stride, seq_len,
                                wizd_loops(frozen_student),
                                frozen_all + i * n_logit_elems) != 0) {
            rc = -1;
        }
    }
    double nll_before = NAN;
    if (rc == 0 &&
        wizd_adapt_eval_nll(teacher, seqs, seq_stride, seq_len, prefix_len,
                            oracle_len, n_samples, logits, &nll_before) != 0) {
        rc = -1;
    }
    if (rc != 0) {
        free(seqs); free(logits); free(frozen_all); free(target);
        free(g_ce); free(g_prox); free(g_sum); free(am); free(av); free(snap);
        free(scratch);
        return -1;
    }
    report->nll_before = nll_before;
    report->nll_after = nll_before;

    memcpy(snap, teacher->params, n * sizeof(float));
    const double c = wizd_self_teacher_curvature(teacher, cfg);
    uint64_t adam_t = 0u;
    bool numeric_error = false;
    size_t applied = 0u;

    for (size_t u = 0u; u < (size_t)cfg->teacher_adapt_steps; u++) {
        report->attempted_updates++;
        memset(g_ce, 0, n * sizeof(double));
        memset(g_prox, 0, n * sizeof(double));
        double step_bn2 = 0.0;
        for (size_t i = 0u; i < n_samples && !numeric_error; i++) {
            const uint8_t *seq = seqs + i * seq_stride;
            const uint8_t *oracle = seq + prefix_len;
            if (wubu_seq_logits_all(teacher, seq, seq_len, wizd_loops(teacher),
                                    logits) != 0) {
                numeric_error = true;
                break;
            }
            for (size_t r = 0u; r < seq_len; r++) {
                float *row = target + r * V;
                const float *lrow = logits + r * V;
                if (r + 1u >= prefix_len && r + 1u < seq_len) {
                    size_t o = r + 1u - prefix_len;
                    memset(row, 0, V * sizeof(float));
                    row[oracle[o]] = WIZD_ADAPT_DIRAC_LOGIT;
                } else {
                    memcpy(row, lrow, V * sizeof(float));
                }
            }
            double bn2 = 0.0;
            double kl = 0.0;
            /* The confinement regularizer is part of the student distillation
             * gradient, but it is not part of the teacher's oracle objective;
             * keeping it here would pull the teacher off the oracle optimum.
             * The interior-ball guard in wizd_adam_step still applies. */
            WuBuModel gview = *teacher;
            gview.cfg.lambda_conf = 0.0f;
            double lce = wubu_seq_distill_target_grad(
                &gview, seq, seq_len, wizd_loops(teacher), target, 1.0,
                g_ce, &bn2, &scratch, &scratch_cap, &kl);
            if (!isfinite(lce) || !isfinite(bn2) || !isfinite(kl)) {
                numeric_error = true;
                break;
            }
            if (bn2 > step_bn2) step_bn2 = bn2;
            double lprox = wubu_seq_distill_target_grad(
                &gview, seq, seq_len, wizd_loops(teacher),
                frozen_all + i * n_logit_elems, 1.0, g_prox, &bn2,
                &scratch, &scratch_cap, &kl);
            if (!isfinite(lprox) || !isfinite(bn2) || !isfinite(kl)) {
                numeric_error = true;
                break;
            }
            if (bn2 > step_bn2) step_bn2 = bn2;
        }
        if (numeric_error) break;
        const double inv = 1.0 / (double)n_samples;
        for (size_t j = 0u; j < n; j++) {
            g_sum[j] = (g_ce[j] + cfg->teacher_adapt_kl_weight * g_prox[j]) * inv;
        }
        double bn2_after = 0.0;
        int arc = wizd_adam_step(teacher, g_sum, am, av, &adam_t,
                                 cfg->teacher_adapt_lr,
                                 cfg->adam_beta1, cfg->adam_beta2,
                                 cfg->adam_eps, cfg->weight_decay,
                                 cfg->grad_clip, c, cfg->bn2_max, &bn2_after);
        if (arc != 0) {
            /* -1 = non-finite error, 1 = interior-ball guard reverted. */
            numeric_error = true;
            break;
        }
        if (bn2_after > step_bn2) step_bn2 = bn2_after;
        applied++;
    }

    bool accepted = false;
    double nll_after = nll_before;
    if (!numeric_error && applied == (size_t)cfg->teacher_adapt_steps) {
        if (wizd_adapt_eval_nll(teacher, seqs, seq_stride, seq_len, prefix_len,
                                oracle_len, n_samples, logits, &nll_after) == 0 &&
            isfinite(nll_after) && nll_after < nll_before) {
            bool params_finite = true;
            for (size_t j = 0u; j < n; j++) {
                if (!isfinite((double)teacher->params[j])) {
                    params_finite = false;
                    break;
                }
            }
            double emb_bn2 = wizd_embedding_max_bn2(teacher, c);
            if (params_finite && emb_bn2 >= 0.0 && emb_bn2 < cfg->bn2_max) {
                accepted = true;
            }
        }
    }
    if (!accepted) {
        memcpy(teacher->params, snap, n * sizeof(float));
        nll_after = nll_before;
    }
    report->nll_after = nll_after;
    report->accepted = accepted;
    report->accepted_updates = accepted ? report->attempted_updates : 0u;
    report->rejected_updates = report->attempted_updates - report->accepted_updates;

    free(seqs); free(logits); free(frozen_all); free(target);
    free(g_ce); free(g_prox); free(g_sum); free(am); free(av); free(snap);
    free(scratch);
    return 0;
}

static void wizd_mirror_self_teacher_cfg(const WuBuWizardSelfTeacherConfig *src,
                                         WuBuWizardDistillConfig *dst)
{
    wubu_wizard_distill_default_cfg(dst);
    if (src->n_layers) dst->n_layers = src->n_layers;
    if (src->d_model) dst->d_model = src->d_model;
    if (src->n_heads) dst->n_heads = src->n_heads;
    if (src->d_ff) dst->d_ff = src->d_ff;
    if (src->vocab_size) dst->vocab_size = src->vocab_size;
    if (src->ctx_len) dst->ctx_len = src->ctx_len;
    dst->curvature = src->curvature;
    dst->max_norm_ratio = src->max_norm_ratio;
    dst->eps = src->eps;
    dst->bn2_max = src->bn2_max;
    dst->weight_decay = src->weight_decay;
    dst->grad_clip = src->grad_clip;
    dst->adam_beta1 = src->adam_beta1;
    dst->adam_beta2 = src->adam_beta2;
    dst->adam_eps = src->adam_eps;
    dst->warmup_steps = src->ce_warmup_steps;
    dst->train_path = src->train_path;
    dst->val_path = src->val_path;
    dst->corpus_bytes = src->corpus_bytes;
    dst->eval_tokens = src->eval_tokens;
    dst->eval_stride = src->eval_stride;
    dst->seed = src->seed;
}

int wubu_wizard_self_teacher_run(const WuBuWizardSelfTeacherConfig *cfg,
                                 WuBuWizardSelfTeacherReport *report)
{
    if (!cfg || !report) return -1;
    memset(report, 0, sizeof(*report));
    report->status = -1;

    if (cfg->batch_size == 0u || cfg->distill_steps == 0u) return -1;
    if (cfg->max_trajectory_tokens < 2u) return -1;
    if (cfg->min_outcome_tokens > cfg->max_trajectory_tokens) return -1;
    if (cfg->feedback_tokens == 0u) return -1;
    if (cfg->outcome_terminator == cfg->privileged_marker) return -1;
    if (cfg->teacher_gate_compatibility > 1u ||
        cfg->distill_empty_step_noop > 1u ||
        cfg->teacher_target_oracle > 1u) return -1;
    if (cfg->teacher_target_oracle != 0u &&
        (!isfinite(cfg->oracle_target_gap) ||
         !(cfg->oracle_target_gap > 0.0))) {
        return -1;
    }
    if (cfg->consensus_samples > 1u &&
        (!isfinite(cfg->consensus_threshold) ||
         !(cfg->consensus_threshold > 0.0) ||
         !(cfg->consensus_threshold <= 1.0))) {
        return -1;
    }
    if (cfg->teacher_adapt_steps > 0u) {
        if (!isfinite(cfg->teacher_adapt_lr) ||
            !(cfg->teacher_adapt_lr > 0.0)) {
            return -1;
        }
        if (!isfinite(cfg->teacher_adapt_kl_weight) ||
            cfg->teacher_adapt_kl_weight < 0.0) {
            return -1;
        }
        if ((size_t)cfg->feedback_tokens > (size_t)cfg->max_trajectory_tokens) {
            return -1;
        }
    }

    WuBuWizardDistillConfig dcfg;
    wizd_mirror_self_teacher_cfg(cfg, &dcfg);
    WuBuConfig mcfg;
    if (wubu_wizard_distill_config_to_model(&dcfg, &mcfg) != 0) return -1;

    const size_t ctx = (size_t)mcfg.ctx_len;
    const size_t feedback_len = (size_t)cfg->feedback_tokens;
    const size_t max_traj = (size_t)cfg->max_trajectory_tokens;
    if (feedback_len + 1u + max_traj + 2u > ctx) return -1;
    const size_t prompt_len = ctx - feedback_len - 1u - max_traj;
    if (prompt_len < 1u) return -1;

    uint8_t *train = NULL;
    size_t train_len = 0u;
    uint8_t *val = NULL;
    size_t val_len = 0u;
    WuBuModel student;
    WuBuModel teacher;
    memset(&student, 0, sizeof(student));
    memset(&teacher, 0, sizeof(teacher));
    bool student_live = false;
    bool teacher_live = false;
    int rc = 0;

    if (cfg->train_path && cfg->train_path[0]) {
        if (wizd_read_file(cfg->train_path, &train, &train_len) != 0) goto fail;
    } else {
        train_len = cfg->corpus_bytes ? cfg->corpus_bytes : 4096u;
        train = (uint8_t *)malloc(train_len);
        if (!train) goto fail;
        wizd_fill_corpus(train, train_len,
                         cfg->seed ^ UINT64_C(0xA1B2C3D4E5F60718));
    }
    if (cfg->val_path && cfg->val_path[0]) {
        if (wizd_read_file(cfg->val_path, &val, &val_len) != 0) goto fail;
    } else {
        val_len = (cfg->eval_tokens ? cfg->eval_tokens : 4096u) + ctx + 2u;
        val = (uint8_t *)malloc(val_len);
        if (!val) goto fail;
        wizd_fill_corpus(val, val_len,
                         cfg->seed ^ UINT64_C(0x0F1E2D3C4B5A6978));
    }
    if (train_len <= prompt_len + max_traj + 1u || val_len <= ctx + 1u) {
        goto fail;
    }

    if (wubu_init(&student, &mcfg, cfg->seed) != 0) goto fail;
    student_live = true;
    if (wubu_init(&teacher, &mcfg, cfg->seed ^ UINT64_C(0x5E1F7EAC4B1D9023)) != 0) {
        goto fail;
    }
    teacher_live = true;
    double c = wizd_curvature(&student, &dcfg);

    WizdEvalSingle ev;
    memset(&ev, 0, sizeof(ev));
    if (wizd_eval_single(&student, val, val_len, cfg->eval_tokens,
                         cfg->eval_stride, &ev) != 0) goto fail;
    report->initial_bpc = ev.bpc;

    double worst_bn2 = 0.0;
    if (cfg->ce_warmup_steps > 0u) {
        double warm_bn2 = 0.0;
        if (wizd_train_plain(&student, train, train_len, &dcfg,
                             (uint32_t)cfg->ce_warmup_steps, cfg->batch_size,
                             cfg->warmup_lr > 0.0 ? cfg->warmup_lr : cfg->lr_max,
                             c, &warm_bn2) != 0) goto fail;
        if (warm_bn2 > worst_bn2) worst_bn2 = warm_bn2;
    }

    memset(&ev, 0, sizeof(ev));
    if (wizd_eval_single(&student, val, val_len, cfg->eval_tokens,
                         cfg->eval_stride, &ev) != 0) goto fail;
    report->baseline_bpc = ev.bpc;

    const size_t n = student.n_params;
    const uint32_t V = student.cfg.vocab_size;
    const size_t traj_stride = max_traj + 1u;
    double *grad = (double *)calloc(n, sizeof(double));
    double *traj_grad = (double *)calloc(n, sizeof(double));
    double *am = (double *)calloc(n, sizeof(double));
    double *av = (double *)calloc(n, sizeof(double));
    double *scores = (double *)calloc(cfg->batch_size, sizeof(double));
    double *adv = (double *)calloc(cfg->batch_size, sizeof(double));
    double *weights = (double *)calloc(cfg->batch_size, sizeof(double));
    size_t *traj_lens = (size_t *)calloc(cfg->batch_size, sizeof(size_t));
    size_t *traj_offs = (size_t *)calloc(cfg->batch_size, sizeof(size_t));
    uint8_t *trajs = (uint8_t *)malloc((size_t)cfg->batch_size * traj_stride);
    uint8_t *work_seq = (uint8_t *)malloc(ctx + 2u);
    uint8_t *student_seq = (uint8_t *)malloc(ctx + 2u);
    uint8_t *teacher_seq = (uint8_t *)malloc(ctx + 2u);
    uint8_t *student_view = (uint8_t *)malloc(ctx + 2u);
    uint8_t *teacher_view = (uint8_t *)malloc(ctx + 2u + feedback_len);
    float *student_all = (float *)malloc(ctx * (size_t)V * sizeof(float));
    float *teacher_all = (float *)malloc(ctx * (size_t)V * sizeof(float));
    float *target = (float *)malloc(ctx * (size_t)V * sizeof(float));
    float *scratch = NULL;
    size_t scratch_cap = 0u;
    const size_t consensus_k = cfg->consensus_samples > 1u
        ? (size_t)cfg->consensus_samples : 0u;
    uint8_t *tutor_seq = consensus_k ? (uint8_t *)malloc(ctx + 2u) : NULL;
    uint8_t *tutor_answers = consensus_k
        ? (uint8_t *)malloc(consensus_k * max_traj) : NULL;
    size_t *tutor_lens = consensus_k
        ? (size_t *)calloc(consensus_k, sizeof(size_t)) : NULL;
    const uint8_t **tutor_ptrs = consensus_k
        ? (const uint8_t **)calloc(consensus_k, sizeof(uint8_t *)) : NULL;
    bool consensus_alloc_ok = !consensus_k ||
        (tutor_seq && tutor_answers && tutor_lens && tutor_ptrs);
    bool allocated = grad && traj_grad && am && av && scores && adv && weights &&
                     traj_lens && traj_offs && trajs && work_seq && student_seq &&
                     teacher_seq && student_view && teacher_view &&
                     student_all && teacher_all && target && consensus_alloc_ok;
    if (!allocated) {
        rc = -1;
        goto cleanup_loop;
    }

    uint64_t rng = cfg->seed ^ UINT64_C(0x5D1F7C3A9B204E61);
    uint64_t consensus_rng = wubu_splitmix64(
        cfg->seed ^ UINT64_C(0x9C6E3B7A1D5F2048));
    uint64_t adapt_rng = wubu_splitmix64(
        cfg->seed ^ UINT64_C(0x3E7A1C5B9D204F86));
    uint64_t adam_t = 0u;
    size_t steps_completed = 0u;
    double kl_sum = 0.0;
    size_t kl_count = 0u;
    double adapt_nll_before_sum = 0.0;
    double adapt_nll_after_sum = 0.0;
    size_t adapt_nll_calls = 0u;
    double score_sum = 0.0;
    double adv_sum = 0.0;
    double w_sum = 0.0;
    double adv_min = 0.0, adv_max = 0.0, w_min = 0.0, w_max = 0.0;
    size_t adv_count = 0u, w_count = 0u;
    double student_oracle_nll_sum = 0.0;
    double teacher_oracle_nll_sum = 0.0;
    size_t oracle_nll_count = 0u;
    size_t gate_kept = 0u;
    size_t gate_skipped = 0u;
    bool views_checked = false;

    for (size_t s = 0u; s < cfg->distill_steps && rc == 0; s++) {
        steps_completed++;
        memset(grad, 0, n * sizeof(double));
        memcpy(teacher.params, student.params, n * sizeof(float));

        /* Privileged teacher adaptation runs on the frozen teacher copy only,
         * using its own deterministic RNG stream, before any target rows are
         * constructed.  The student snapshot is read-only here. */
        if (cfg->teacher_adapt_steps > 0u) {
            WuBuWizardTeacherAdaptReport ar;
            int arc = wubu_wizard_teacher_adapt(
                cfg, &teacher, &student, train, train_len, prompt_len,
                max_traj, cfg->batch_size, &adapt_rng, &ar);
            if (arc != 0) { rc = -1; break; }
            report->teacher_adapt_ran = true;
            report->teacher_adapt_calls++;
            if (ar.accepted) report->teacher_adapt_calls_accepted++;
            report->teacher_adapt_updates_attempted += ar.attempted_updates;
            report->teacher_adapt_updates_accepted += ar.accepted_updates;
            report->teacher_adapt_updates_rejected += ar.rejected_updates;
            adapt_nll_before_sum += ar.nll_before;
            adapt_nll_after_sum += ar.nll_after;
            adapt_nll_calls++;
        }

        size_t accepted = 0u;
        for (uint32_t b = 0u; b < cfg->batch_size; b++) {
            report->trajectories_total++;
            size_t max_off = train_len - prompt_len - max_traj - 1u;
            size_t off = (size_t)(wizd_next_u64(&rng) % (uint64_t)(max_off + 1u));
            const uint8_t *prompt = train + off;
            const uint8_t *oracle = train + off + prompt_len;

            /* Fail closed on a tainted prompt before any sampling: the
             * externally supplied prompt bytes must never carry the
             * privileged marker, independent of whether a sampled trajectory
             * is later accepted. */
            for (size_t i = 0u; i < prompt_len; i++) {
                if (prompt[i] == cfg->privileged_marker) {
                    report->feedback_leak_count++;
                    rc = -1;
                    break;
                }
            }
            if (rc != 0) break;

            memcpy(work_seq, prompt, prompt_len);
            uint8_t *traj = trajs + (size_t)b * traj_stride;
            size_t tlen = 0u;
            bool hit_cap = true;
            for (size_t g = 0u; g < max_traj; g++) {
                uint8_t tok = 0u;
                if (wizd_sample_next(&student, work_seq, prompt_len + g,
                                     cfg->sample_temperature, &rng, &tok) != 0) {
                    rc = -1;
                    break;
                }
                work_seq[prompt_len + g] = tok;
                traj[tlen++] = tok;
                if (tok == cfg->outcome_terminator) {
                    hit_cap = false;
                    break;
                }
            }
            if (rc != 0) break;

            WuBuWizardTrajectoryVerdict v =
                wubu_wizard_self_teacher_classify_trajectory(cfg, traj, tlen,
                                                             hit_cap);
            if (v == WUBU_WIZARD_TRAJECTORY_TRUNCATED) {
                report->truncated_rejected++;
                continue;
            }
            if (v != WUBU_WIZARD_TRAJECTORY_ACCEPTED) {
                report->reasoning_only_rejected++;
                continue;
            }
            double sc = wubu_wizard_self_teacher_outcome_score(
                traj, tlen, oracle, max_traj);
            if (!isfinite(sc)) { rc = -1; break; }
            scores[accepted] = sc;
            traj_lens[accepted] = tlen;
            traj_offs[accepted] = off;
            memcpy(trajs + accepted * traj_stride, traj, tlen);
            accepted++;
            report->trajectories_accepted++;
        }
        if (rc != 0) break;
        if (accepted == 0u) continue;

        double mean = 0.0;
        for (size_t i = 0u; i < accepted; i++) mean += scores[i];
        mean /= (double)accepted;
        double var = 0.0;
        for (size_t i = 0u; i < accepted; i++) {
            double d = scores[i] - mean;
            var += d * d;
        }
        var /= (double)accepted;
        double stdv = sqrt(var);
        if (!(stdv >= cfg->advantage_eps)) stdv = cfg->advantage_eps;
        for (size_t i = 0u; i < accepted; i++) {
            adv[i] = (accepted > 1u) ? (scores[i] - mean) / stdv : 0.0;
            double w = 0.0;
            if (wubu_wizard_self_teacher_outcome_weight(cfg, adv[i], &w) != 0) {
                rc = -1;
                break;
            }
            weights[i] = w;
            score_sum += scores[i];
            adv_sum += adv[i];
            w_sum += w;
            if (adv_count == 0u) {
                adv_min = adv_max = adv[i];
            } else {
                if (adv[i] < adv_min) adv_min = adv[i];
                if (adv[i] > adv_max) adv_max = adv[i];
            }
            adv_count++;
            if (w_count == 0u) {
                w_min = w_max = w;
            } else {
                if (w < w_min) w_min = w;
                if (w > w_max) w_max = w;
            }
            w_count++;
        }
        if (rc != 0) break;

        double step_bn2 = 0.0;
        size_t step_kept = 0u;
        for (size_t k = 0u; k < accepted && rc == 0; k++) {
            const uint8_t *prompt = train + traj_offs[k];
            const uint8_t *oracle = prompt + prompt_len;
            const uint8_t *traj = trajs + k * traj_stride;
            size_t tlen = traj_lens[k];
            size_t L = prompt_len + tlen;

            WuBuWizardFeedbackIsolation iso = WUBU_WIZARD_FEEDBACK_ISOLATED;
            uint64_t sd = 0u, td = 0u;
            size_t sv_len = 0u, tv_len = 0u;
            if (wubu_wizard_self_teacher_build_views(
                    cfg, prompt, prompt_len, oracle, feedback_len,
                    student_view, ctx + 2u, &sv_len,
                    teacher_view, ctx + 2u + feedback_len, &tv_len,
                    &sd, &td, &iso) != 0) {
                rc = -1;
                break;
            }
            if (!views_checked) {
                report->student_view_digest = sd;
                report->teacher_view_digest = td;
                views_checked = true;
            }
            if (iso != WUBU_WIZARD_FEEDBACK_ISOLATED) {
                report->feedback_leak_count++;
                rc = -1;
                break;
            }
            memcpy(student_seq, student_view, prompt_len);
            memcpy(student_seq + prompt_len, traj, tlen);
            /* Guard: the externally supplied bytes of the student view (the
             * prompt) must never contain the privileged marker.  The bytes
             * after it are sampled by the student itself and the marker is an
             * ordinary vocabulary symbol, so a coincidental match there is
             * not a privileged-feedback leak. */
            for (size_t i = 0u; i < prompt_len; i++) {
                if (student_seq[i] == cfg->privileged_marker) {
                    report->feedback_leak_count++;
                    rc = -1;
                    break;
                }
            }
            if (rc != 0) break;
            memcpy(teacher_seq, teacher_view, 1u + feedback_len + prompt_len);
            memcpy(teacher_seq + 1u + feedback_len + prompt_len, traj, tlen);
            size_t TL = 1u + feedback_len + L;
            if (TL > ctx) { rc = -1; break; }

            /* Consensus gate: sample k independent tutor rollouts from the
             * privileged view and keep the question only when the modal
             * answer reaches the configured agreement threshold. */
            bool consensus_ok = true;
            if (consensus_k > 0u) {
                size_t prefix_len = 1u + feedback_len + prompt_len;
                for (size_t r = 0u; r < consensus_k; r++) {
                    memcpy(tutor_seq, teacher_view, prefix_len);
                    uint8_t *ans = tutor_answers + r * max_traj;
                    size_t rlen = 0u;
                    bool hit_cap = true;
                    for (size_t g = 0u; g < max_traj; g++) {
                        uint8_t tok = 0u;
                        if (wizd_sample_next(&teacher, tutor_seq, prefix_len + g,
                                             cfg->sample_temperature,
                                             &consensus_rng, &tok) != 0) {
                            rc = -1;
                            break;
                        }
                        tutor_seq[prefix_len + g] = tok;
                        if (tok == cfg->outcome_terminator) {
                            hit_cap = false;
                            break;
                        }
                        ans[rlen++] = tok;
                    }
                    if (rc != 0) break;
                    tutor_lens[r] = 0u;
                    tutor_ptrs[r] = ans;
                    if (hit_cap || rlen < (size_t)cfg->min_outcome_tokens) {
                        continue;
                    }
                    bool all_ws = true;
                    for (size_t z = 0u; z < rlen; z++) {
                        uint8_t t = ans[z];
                        if (t != (uint8_t)' ' && t != (uint8_t)'\n' &&
                            t != (uint8_t)'\t' && t != (uint8_t)'\r') {
                            all_ws = false;
                            break;
                        }
                    }
                    if (!all_ws) tutor_lens[r] = rlen;
                }
                if (rc != 0) break;
                size_t modal = 0u;
                consensus_ok = wubu_wizard_self_teacher_consensus_gate(
                    cfg, tutor_ptrs, tutor_lens, consensus_k, &modal);
                report->consensus_questions_total++;
                if (consensus_ok) {
                    report->consensus_questions_passed++;
                    report->consensus_positions_passed += tlen;
                } else {
                    report->consensus_questions_rejected++;
                    report->consensus_positions_rejected += tlen;
                }
            }

            if (wubu_seq_logits_all(&student, student_seq, L,
                                    wizd_loops(&student), student_all) != 0) {
                rc = -1;
                break;
            }
            if (wubu_seq_logits_all(&teacher, teacher_seq, TL,
                                    wizd_loops(&teacher), teacher_all) != 0) {
                rc = -1;
                break;
            }
            size_t traj_kept = 0u;
            for (size_t j = 0u; j < L; j++) {
                float *row = target + j * (size_t)V;
                const float *srow = student_all + j * (size_t)V;
                if (j + 1u < prompt_len || j + 1u >= L) {
                    memcpy(row, srow, (size_t)V * sizeof(float));
                } else {
                    size_t tj = 1u + feedback_len + j;
                    const float *trow = teacher_all + tj * (size_t)V;
                    uint8_t oracle_byte = oracle[j + 1u - prompt_len];
                    double sn = wizd_row_nll_nats(srow, V, oracle_byte);
                    double tn = wizd_row_nll_nats(trow, V, oracle_byte);
                    bool finite_nll = isfinite(sn) && isfinite(tn);
                    if (finite_nll) {
                        student_oracle_nll_sum += sn;
                        teacher_oracle_nll_sum += tn;
                        oracle_nll_count++;
                    }
                    /* Teacher-quality gate: an undisciplined KL target that
                     * pulls toward a privileged distribution which is worse
                     * than the student's on the oracle byte only adds drift.
                     * Keep the teacher row only where it demonstrably wins and
                     * only when the tutor rollouts agreed on the answer.  The
                     * optional compatibility gate additionally requires the
                     * full-vocabulary KL step to reduce the oracle-byte CE. */
                    bool compat_ok = true;
                    if (cfg->teacher_gate_compatibility != 0u) {
                        compat_ok = finite_nll &&
                            wubu_wizard_self_teacher_target_compatible(
                                srow, trow, V, oracle_byte, cfg->temperature);
                    }
                    if (consensus_ok && compat_ok &&
                        wubu_wizard_self_teacher_gate_position(cfg, sn, tn)) {
                        if (cfg->teacher_target_oracle != 0u) {
                            if (!wubu_wizard_self_teacher_oracle_target_row(
                                    row, V, oracle_byte, cfg->temperature,
                                    cfg->oracle_target_gap)) {
                                rc = -1;
                                break;
                            }
                        } else {
                            memcpy(row, trow, (size_t)V * sizeof(float));
                        }
                        gate_kept++;
                        traj_kept++;
                    } else {
                        memcpy(row, srow, (size_t)V * sizeof(float));
                        if (finite_nll) gate_skipped++;
                    }
                }
            }
            if (cfg->distill_empty_step_noop != 0u && traj_kept == 0u) continue;
            step_kept += traj_kept;
            double bn2 = 0.0;
            double kl = 0.0;
            memset(traj_grad, 0, n * sizeof(double));
            double loss = wubu_seq_distill_target_grad(
                &student, student_seq, L, wizd_loops(&student), target,
                cfg->temperature, traj_grad, &bn2, &scratch, &scratch_cap, &kl);
            if (!isfinite(loss) || !isfinite(bn2) || !isfinite(kl)) {
                report->nan_inf_count++;
                rc = -1;
                break;
            }
            if (bn2 > step_bn2) step_bn2 = bn2;
            for (size_t i = 0u; i < n; i++) grad[i] += weights[k] * traj_grad[i];
            kl_sum += kl;
            kl_count++;
        }
        if (rc != 0) break;
        if (cfg->distill_empty_step_noop != 0u && step_kept == 0u) {
            report->distill_steps_skipped_empty++;
            continue;
        }

        double inv = 1.0 / (double)accepted;
        for (size_t i = 0u; i < n; i++) grad[i] *= inv;
        double lr = wubu_lr_warmup_cosine((int)s, (int)cfg->lr_warmup_steps,
                                          (int)cfg->distill_steps,
                                          cfg->lr_max, cfg->lr_min);
        double bn2_after = 0.0;
        int s_rc = wizd_adam_step(&student, grad, am, av, &adam_t, lr,
                                  cfg->adam_beta1, cfg->adam_beta2,
                                  cfg->adam_eps, cfg->weight_decay,
                                  cfg->grad_clip, c, cfg->bn2_max,
                                  &bn2_after);
        if (s_rc < 0) { rc = -1; break; }
        if (bn2_after > step_bn2) step_bn2 = bn2_after;
        double emb_bn2 = wizd_embedding_max_bn2(&student, c);
        if (!(emb_bn2 >= 0.0) || !(emb_bn2 < cfg->bn2_max)) { rc = -1; break; }
        if (emb_bn2 > step_bn2) step_bn2 = emb_bn2;
        if (step_bn2 > worst_bn2) worst_bn2 = step_bn2;
    }

    report->steps_run = steps_completed;
    report->mean_kl = kl_count ? kl_sum / (double)kl_count : 0.0;
    report->outcome_score_mean = adv_count ? score_sum / (double)adv_count : 0.0;
    report->outcome_advantage_mean = adv_count ? adv_sum / (double)adv_count : 0.0;
    report->outcome_advantage_min = adv_count ? adv_min : 0.0;
    report->outcome_advantage_max = adv_count ? adv_max : 0.0;
    report->outcome_weight_mean = w_count ? w_sum / (double)w_count : 0.0;
    report->outcome_weight_min = w_count ? w_min : 0.0;
    report->outcome_weight_max = w_count ? w_max : 0.0;
    report->student_oracle_nll = oracle_nll_count
        ? student_oracle_nll_sum / (double)oracle_nll_count : 0.0;
    report->teacher_oracle_nll = oracle_nll_count
        ? teacher_oracle_nll_sum / (double)oracle_nll_count : 0.0;
    report->oracle_nll_positions = oracle_nll_count;
    report->teacher_gate_positions_kept = gate_kept;
    report->teacher_gate_positions_skipped = gate_skipped;
    report->teacher_adapt_nll_before = adapt_nll_calls
        ? adapt_nll_before_sum / (double)adapt_nll_calls : 0.0;
    report->teacher_adapt_nll_after = adapt_nll_calls
        ? adapt_nll_after_sum / (double)adapt_nll_calls : 0.0;
    report->max_bn2 = worst_bn2;
    report->feedback_isolated = (views_checked && report->feedback_leak_count == 0u);

    if (rc == 0) {
        memset(&ev, 0, sizeof(ev));
        if (wizd_eval_single(&student, val, val_len, cfg->eval_tokens,
                             cfg->eval_stride, &ev) != 0) {
            rc = -1;
        } else {
            report->student_bpc = ev.bpc;
            report->bpc_gain = report->baseline_bpc - report->student_bpc;
        }
    }

    if (rc == 0 && cfg->save_path && cfg->save_path[0]) {
        if (wubu_save(&student, cfg->save_path, false) != 0) rc = -1;
    }

    /* Matched zero-kept control: rerun the exact warmup + optimizer schedule
     * with the teacher gate suppressed (an unreachable margin keeps no
     * position, so every target row is the student's own distribution and
     * mean KL is 0).  Comparing it with the baseline and with the gated run
     * separates non-distillation drift from gate distillation instead of
     * folding both into one bpc_gain number. */
    if (cfg->drift_control && rc == 0) {
        double control_bpc = NAN;
        if (report->teacher_gate_positions_kept == 0u) {
            control_bpc = report->student_bpc;
        } else {
            WuBuWizardSelfTeacherConfig ccfg = *cfg;
            ccfg.drift_control = false;
            ccfg.teacher_gate_margin = 1.0e9;
            ccfg.min_bpc_gain = -1.0e300;
            ccfg.save_path = NULL;
            WuBuWizardSelfTeacherReport control;
            memset(&control, 0, sizeof(control));
            (void)wubu_wizard_self_teacher_run(&ccfg, &control);
            control_bpc = control.student_bpc;
        }
        if (isfinite(control_bpc)) {
            report->control_bpc = control_bpc;
            report->drift_gain = report->baseline_bpc - control_bpc;
            report->distill_gain = control_bpc - report->student_bpc;
            report->drift_control_ran = true;
        }
    }

    bool ok = rc == 0 &&
              isfinite(report->initial_bpc) &&
              isfinite(report->baseline_bpc) &&
              isfinite(report->student_bpc) &&
              isfinite(report->bpc_gain) &&
              (!cfg->drift_control ||
               (report->drift_control_ran && isfinite(report->control_bpc) &&
                isfinite(report->drift_gain) &&
                isfinite(report->distill_gain))) &&
              isfinite(report->mean_kl) &&
              isfinite(report->max_bn2) &&
              isfinite(report->outcome_weight_mean) &&
              isfinite(report->outcome_weight_min) &&
              isfinite(report->outcome_weight_max) &&
              isfinite(report->student_oracle_nll) &&
              isfinite(report->teacher_oracle_nll) &&
              report->nan_inf_count == 0u &&
              report->feedback_leak_count == 0u &&
              report->feedback_isolated &&
              report->trajectories_accepted > 0u &&
              report->trajectories_accepted + report->truncated_rejected +
                  report->reasoning_only_rejected == report->trajectories_total &&
              report->oracle_nll_positions > 0u &&
              report->teacher_gate_positions_kept +
                  report->teacher_gate_positions_skipped ==
                  report->oracle_nll_positions &&
              report->teacher_gate_positions_kept > 0u &&
              report->teacher_adapt_updates_attempted ==
                  report->teacher_adapt_updates_accepted +
                  report->teacher_adapt_updates_rejected &&
              (cfg->teacher_adapt_steps == 0u ||
               (report->teacher_adapt_ran &&
                isfinite(report->teacher_adapt_nll_before) &&
                isfinite(report->teacher_adapt_nll_after))) &&
              report->max_bn2 <= cfg->bn2_max &&
              report->bpc_gain >= cfg->min_bpc_gain;
    report->status = ok ? 0 : -1;
    rc = ok ? 0 : -1;

cleanup_loop:
    free(grad);
    free(traj_grad);
    free(am);
    free(av);
    free(scores);
    free(adv);
    free(weights);
    free(traj_lens);
    free(traj_offs);
    free(trajs);
    free(work_seq);
    free(student_seq);
    free(teacher_seq);
    free(student_view);
    free(teacher_view);
    free(student_all);
    free(teacher_all);
    free(target);
    free(scratch);
    free(tutor_seq);
    free(tutor_answers);
    free(tutor_lens);
    free(tutor_ptrs);
    goto cleanup;

fail:
    rc = -1;
cleanup:
    if (student_live) wubu_free(&student);
    if (teacher_live) wubu_free(&teacher);
    free(train);
    free(val);
    return rc;
}

/* ------------------------------------------------------------------------- *
 * JSON report
 * ------------------------------------------------------------------------- */

static const char *wizd_bool(bool v)
{
    return v ? "true" : "false";
}

static void wizd_json_num(FILE *f, const char *key, double v)
{
    if (!isfinite(v)) {
        fprintf(f, "\"%s\":\"non-finite\"", key);
    } else {
        fprintf(f, "\"%s\":%.10g", key, v);
    }
}

int wubu_wizard_distill_write_report(const WuBuWizardDistillConfig *cfg,
                                     const WuBuWizardDistillReport *report,
                                     const char *path)
{
    if (!cfg || !report) return -1;
    FILE *f = path && path[0] ? fopen(path, "w") : stdout;
    if (!f) return -1;

    const WuBuWizardDistillFixtures *fx = &report->fixtures;
    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"wubu.wizard_distill.report/1\",\n");
    fprintf(f, "  \"passed\": %s,\n", wizd_bool(report->status == 0));
    fprintf(f, "  \"config\": {\n");
    fprintf(f, "    \"n_donors\": %zu,\n", cfg->n_donors);
    fprintf(f, "    \"eval_tokens\": %zu,\n", cfg->eval_tokens);
    fprintf(f, "    \"min_bpc_gain\": %.10g,\n", cfg->min_bpc_gain);
    fprintf(f, "    \"max_bpc_gap\": %.10g,\n", cfg->max_bpc_gap);
    fprintf(f, "    \"min_teacher_agreement\": %.10g,\n", cfg->min_teacher_agreement);
    fprintf(f, "    \"min_cont_accuracy\": %.10g,\n", cfg->min_cont_accuracy);
    fprintf(f, "    \"max_merge_bpc_delta\": %.10g,\n", cfg->max_merge_bpc_delta);
    fprintf(f, "    \"bn2_max\": %.10g,\n", cfg->bn2_max);
    fprintf(f, "    \"max_sniff_regress_pp\": %.10g,\n", cfg->max_sniff_regress_pp);
    fprintf(f, "    \"distill_rollback_bpc_tol\": %.10g,\n",
            cfg->distill_rollback_bpc_tol);
    fprintf(f, "    \"teacher_ensemble\": %zu,\n", report->teacher_ensemble);
    fprintf(f, "    \"blend_mode\": %u,\n", report->blend_mode);
    fprintf(f, "    \"blend_normalize\": %u\n", report->blend_normalize);
    fprintf(f, "  },\n");
    fprintf(f, "  \"metrics\": {\n");
    wizd_json_num(f, "base_bpc", report->base_bpc); fprintf(f, ",\n");
    wizd_json_num(f, "merge_bpc", report->merge_bpc); fprintf(f, ",\n");
    wizd_json_num(f, "student_bpc", report->student_bpc); fprintf(f, ",\n");
    wizd_json_num(f, "teacher_bpc", report->teacher_bpc); fprintf(f, ",\n");
    wizd_json_num(f, "bpc_gain", report->bpc_gain); fprintf(f, ",\n");
    wizd_json_num(f, "bpc_gap", report->bpc_gap); fprintf(f, ",\n");
    wizd_json_num(f, "merge_bpc_delta", report->merge_bpc_delta); fprintf(f, ",\n");
    wizd_json_num(f, "teacher_agreement", report->teacher_agreement); fprintf(f, ",\n");
    wizd_json_num(f, "cont_accuracy", report->cont_accuracy); fprintf(f, ",\n");
    fprintf(f, "    \"cont_accuracy_kind\": \"teacher_continuation_argmax_agreement\",\n");
    wizd_json_num(f, "max_bn2", report->max_bn2); fprintf(f, ",\n");
    wizd_json_num(f, "mean_kl", report->mean_kl); fprintf(f, ",\n");
    wizd_json_num(f, "geo_loss", report->geo_loss); fprintf(f, ",\n");
    wizd_json_num(f, "final_train_loss", report->final_train_loss); fprintf(f, ",\n");
    fprintf(f, "    \"eval_tokens\": %zu,\n", report->eval_tokens);
    fprintf(f, "    \"eval_windows\": %zu,\n", report->eval_windows);
    fprintf(f, "    \"steps_run\": %zu,\n", report->steps_run);
    fprintf(f, "    \"donors_absorbed\": %zu,\n", report->donors_absorbed);
    fprintf(f, "    \"graft_accepted\": %zu,\n", report->graft_accepted);
    fprintf(f, "    \"graft_rejected\": %zu,\n", report->graft_rejected);
    fprintf(f, "    \"nan_inf_count\": %llu,\n",
            (unsigned long long)report->nan_inf_count);
    fprintf(f, "    \"teacher_ensemble\": %zu,\n", report->teacher_ensemble);
    fprintf(f, "    \"blend_mode\": %u,\n", report->blend_mode);
    fprintf(f, "    \"blend_normalize\": %u,\n", report->blend_normalize);
    fprintf(f, "    \"rollback_triggered\": %s,\n",
            wizd_bool(report->rollback_triggered));
    fprintf(f, "    \"rollback_restored\": %s,\n",
            wizd_bool(report->rollback_restored));
    fprintf(f, "    \"rollback_bytes_differ\": %llu,\n",
            (unsigned long long)report->rollback_bytes_differ);
    fprintf(f, "    \"distill_rollback_triggered\": %s,\n",
            wizd_bool(report->distill_rollback_triggered));
    fprintf(f, "    \"distill_rollback_restored\": %s,\n",
            wizd_bool(report->distill_rollback_restored));
    fprintf(f, "    \"distill_rollback_bytes_differ\": %llu,\n",
            (unsigned long long)report->distill_rollback_bytes_differ);
    wizd_json_num(f, "distill_bpc_delta", report->distill_bpc_delta);
    fprintf(f, ",\n");
    wizd_json_num(f, "distill_pre_rollback_bpc",
                  report->distill_pre_rollback_bpc);
    fprintf(f, "\n");
    fprintf(f, "  },\n");
    fprintf(f, "  \"sniff\": {\n");
    fprintf(f, "    \"before\": {\"D10\": %.10g, \"D11\": %.10g, \"D12\": %.10g},\n",
            report->sniff_before[0], report->sniff_before[1],
            report->sniff_before[2]);
    fprintf(f, "    \"after\": {\"D10\": %.10g, \"D11\": %.10g, \"D12\": %.10g},\n",
            report->sniff_after[0], report->sniff_after[1],
            report->sniff_after[2]);
    fprintf(f, "    \"max_regress_pp\": %.10g\n", report->sniff_max_regress_pp);
    fprintf(f, "  },\n");
    fprintf(f, "  \"fixtures\": {\n");
    fprintf(f, "    \"bf16_roundtrip_ok\": %s,\n", wizd_bool(fx->bf16_roundtrip_ok));
    fprintf(f, "    \"f16_roundtrip_ok\": %s,\n", wizd_bool(fx->f16_roundtrip_ok));
    fprintf(f, "    \"wrong_shape_rejected\": %s,\n",
            wizd_bool(fx->wrong_shape_rejected));
    fprintf(f, "    \"nan_logit_rejected\": %s,\n",
            wizd_bool(fx->nan_logit_rejected));
    fprintf(f, "    \"missing_shard_rejected\": %s,\n",
            wizd_bool(fx->missing_shard_rejected));
    fprintf(f, "    \"poisoned_rollback_triggered\": %s,\n",
            wizd_bool(fx->poisoned_rollback_triggered));
    fprintf(f, "    \"poisoned_rollback_restored\": %s,\n",
            wizd_bool(fx->poisoned_rollback_restored));
    fprintf(f, "    \"poisoned_rollback_bytes_differ\": %llu,\n",
            (unsigned long long)fx->poisoned_rollback_bytes_differ);
    fprintf(f, "    \"planted_rollback_triggered\": %s,\n",
            wizd_bool(fx->planted_rollback_triggered));
    fprintf(f, "    \"planted_rollback_restored\": %s,\n",
            wizd_bool(fx->planted_rollback_restored));
    fprintf(f, "    \"planted_rollback_bytes_differ\": %llu,\n",
            (unsigned long long)fx->planted_rollback_bytes_differ);
    fprintf(f, "    \"planted_geo_absorption_exercised\": %s,\n",
            wizd_bool(fx->planted_geo_absorption_exercised));
    fprintf(f, "    \"planted_pre_rollback_regressed\": %s\n",
            wizd_bool(fx->planted_pre_rollback_regressed));
    fprintf(f, "  }\n");
    fprintf(f, "}\n");

    if (f != stdout && fclose(f) != 0) return -1;
    return 0;
}

int wubu_wizard_self_teacher_write_report(
    const WuBuWizardSelfTeacherConfig *cfg,
    const WuBuWizardSelfTeacherReport *report,
    const char *path)
{
    if (!cfg || !report) return -1;
    FILE *f = path && path[0] ? fopen(path, "w") : stdout;
    if (!f) return -1;

    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"wubu.wizard_self_teacher.report/1\",\n");
    fprintf(f, "  \"passed\": %s,\n", wizd_bool(report->status == 0));
    fprintf(f, "  \"config\": {\n");
    fprintf(f, "    \"distill_steps\": %zu,\n", cfg->distill_steps);
    fprintf(f, "    \"ce_warmup_steps\": %zu,\n", cfg->ce_warmup_steps);
    fprintf(f, "    \"lr_warmup_steps\": %zu,\n", cfg->lr_warmup_steps);
    fprintf(f, "    \"batch_size\": %u,\n", cfg->batch_size);
    fprintf(f, "    \"max_trajectory_tokens\": %u,\n", cfg->max_trajectory_tokens);
    fprintf(f, "    \"min_outcome_tokens\": %u,\n", cfg->min_outcome_tokens);
    fprintf(f, "    \"feedback_tokens\": %u,\n", cfg->feedback_tokens);
    fprintf(f, "    \"warmup_lr\": %.10g,\n", cfg->warmup_lr);
    fprintf(f, "    \"outcome_weight_base\": %.10g,\n", cfg->outcome_weight_base);
    fprintf(f, "    \"outcome_weight_scale\": %.10g,\n", cfg->outcome_weight_scale);
    fprintf(f, "    \"outcome_weight_min\": %.10g,\n", cfg->outcome_weight_min);
    fprintf(f, "    \"outcome_weight_max\": %.10g,\n", cfg->outcome_weight_max);
    fprintf(f, "    \"teacher_gate_margin\": %.10g,\n", cfg->teacher_gate_margin);
    fprintf(f, "    \"teacher_gate_compatibility\": %u,\n",
            cfg->teacher_gate_compatibility);
    fprintf(f, "    \"distill_empty_step_noop\": %u,\n",
            cfg->distill_empty_step_noop);
    fprintf(f, "    \"teacher_target_oracle\": %u,\n",
            cfg->teacher_target_oracle);
    fprintf(f, "    \"oracle_target_gap\": %.10g,\n",
            cfg->oracle_target_gap);
    fprintf(f, "    \"consensus_samples\": %u,\n", cfg->consensus_samples);
    fprintf(f, "    \"consensus_threshold\": %.10g,\n", cfg->consensus_threshold);
    fprintf(f, "    \"teacher_adapt_steps\": %u,\n", cfg->teacher_adapt_steps);
    fprintf(f, "    \"teacher_adapt_lr\": %.10g,\n", cfg->teacher_adapt_lr);
    fprintf(f, "    \"teacher_adapt_kl_weight\": %.10g,\n",
            cfg->teacher_adapt_kl_weight);
    fprintf(f, "    \"drift_control\": %s,\n", wizd_bool(cfg->drift_control));
    fprintf(f, "    \"min_bpc_gain\": %.10g,\n", cfg->min_bpc_gain);
    fprintf(f, "    \"bn2_max\": %.10g,\n", cfg->bn2_max);
    fprintf(f, "    \"eval_tokens\": %zu,\n", cfg->eval_tokens);
    fprintf(f, "    \"seed\": %llu\n", (unsigned long long)cfg->seed);
    fprintf(f, "  },\n");
    fprintf(f, "  \"metrics\": {\n");
    wizd_json_num(f, "initial_bpc", report->initial_bpc); fprintf(f, ",\n");
    wizd_json_num(f, "baseline_bpc", report->baseline_bpc); fprintf(f, ",\n");
    wizd_json_num(f, "student_bpc", report->student_bpc); fprintf(f, ",\n");
    wizd_json_num(f, "bpc_gain", report->bpc_gain); fprintf(f, ",\n");
    wizd_json_num(f, "control_bpc", report->control_bpc); fprintf(f, ",\n");
    wizd_json_num(f, "drift_gain", report->drift_gain); fprintf(f, ",\n");
    wizd_json_num(f, "distill_gain", report->distill_gain); fprintf(f, ",\n");
    fprintf(f, "    \"drift_control_ran\": %s,\n",
            wizd_bool(report->drift_control_ran));
    wizd_json_num(f, "mean_kl", report->mean_kl); fprintf(f, ",\n");
    wizd_json_num(f, "max_bn2", report->max_bn2); fprintf(f, ",\n");
    wizd_json_num(f, "outcome_score_mean", report->outcome_score_mean); fprintf(f, ",\n");
    wizd_json_num(f, "outcome_advantage_mean", report->outcome_advantage_mean); fprintf(f, ",\n");
    wizd_json_num(f, "outcome_advantage_min", report->outcome_advantage_min); fprintf(f, ",\n");
    wizd_json_num(f, "outcome_advantage_max", report->outcome_advantage_max); fprintf(f, ",\n");
    wizd_json_num(f, "outcome_weight_mean", report->outcome_weight_mean); fprintf(f, ",\n");
    wizd_json_num(f, "outcome_weight_min", report->outcome_weight_min); fprintf(f, ",\n");
    wizd_json_num(f, "outcome_weight_max", report->outcome_weight_max); fprintf(f, ",\n");
    wizd_json_num(f, "student_oracle_nll", report->student_oracle_nll); fprintf(f, ",\n");
    wizd_json_num(f, "teacher_oracle_nll", report->teacher_oracle_nll); fprintf(f, ",\n");
    fprintf(f, "    \"oracle_nll_positions\": %zu,\n", report->oracle_nll_positions);
    fprintf(f, "    \"teacher_gate_positions_kept\": %zu,\n",
            report->teacher_gate_positions_kept);
    fprintf(f, "    \"teacher_gate_positions_skipped\": %zu,\n",
            report->teacher_gate_positions_skipped);
    fprintf(f, "    \"distill_steps_skipped_empty\": %zu,\n",
            report->distill_steps_skipped_empty);
    fprintf(f, "    \"consensus_questions_total\": %zu,\n",
            report->consensus_questions_total);
    fprintf(f, "    \"consensus_questions_passed\": %zu,\n",
            report->consensus_questions_passed);
    fprintf(f, "    \"consensus_questions_rejected\": %zu,\n",
            report->consensus_questions_rejected);
    fprintf(f, "    \"consensus_positions_passed\": %zu,\n",
            report->consensus_positions_passed);
    fprintf(f, "    \"consensus_positions_rejected\": %zu,\n",
            report->consensus_positions_rejected);
    fprintf(f, "    \"teacher_adapt_ran\": %s,\n",
            wizd_bool(report->teacher_adapt_ran));
    fprintf(f, "    \"teacher_adapt_calls\": %zu,\n",
            report->teacher_adapt_calls);
    fprintf(f, "    \"teacher_adapt_calls_accepted\": %zu,\n",
            report->teacher_adapt_calls_accepted);
    fprintf(f, "    \"teacher_adapt_updates_attempted\": %zu,\n",
            report->teacher_adapt_updates_attempted);
    fprintf(f, "    \"teacher_adapt_updates_accepted\": %zu,\n",
            report->teacher_adapt_updates_accepted);
    fprintf(f, "    \"teacher_adapt_updates_rejected\": %zu,\n",
            report->teacher_adapt_updates_rejected);
    wizd_json_num(f, "teacher_adapt_nll_before",
                  report->teacher_adapt_nll_before);
    fprintf(f, ",\n");
    wizd_json_num(f, "teacher_adapt_nll_after",
                  report->teacher_adapt_nll_after);
    fprintf(f, ",\n");
    fprintf(f, "    \"steps_run\": %zu,\n", report->steps_run);
    fprintf(f, "    \"trajectories_total\": %zu,\n", report->trajectories_total);
    fprintf(f, "    \"trajectories_accepted\": %zu,\n", report->trajectories_accepted);
    fprintf(f, "    \"truncated_rejected\": %zu,\n", report->truncated_rejected);
    fprintf(f, "    \"reasoning_only_rejected\": %zu,\n",
            report->reasoning_only_rejected);
    fprintf(f, "    \"feedback_leak_count\": %llu,\n",
            (unsigned long long)report->feedback_leak_count);
    fprintf(f, "    \"feedback_isolated\": %s,\n",
            wizd_bool(report->feedback_isolated));
    fprintf(f, "    \"student_view_digest\": \"%016llx\",\n",
            (unsigned long long)report->student_view_digest);
    fprintf(f, "    \"teacher_view_digest\": \"%016llx\",\n",
            (unsigned long long)report->teacher_view_digest);
    fprintf(f, "    \"nan_inf_count\": %llu\n",
            (unsigned long long)report->nan_inf_count);
    fprintf(f, "  }\n");
    fprintf(f, "}\n");

    if (f != stdout && fclose(f) != 0) return -1;
    return 0;
}

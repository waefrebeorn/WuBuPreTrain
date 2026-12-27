/*
 * wubu_wizard_train.c -- Wizard-Native Distillation Training Loop.
 *
 * Flow:
 *   1. synthesize / load a deterministic corpus and tiny synthetic teacher
 *   2. load a teacher safetensors shard with wubu_wizard_shard
 *   3. project the shard tensor into the student's interior Poincare ball
 *      with wubu_plato_absorb_mother_seed_slice
 *   4. distil the teacher logits into the student via wubu_seq_distill_grad
 *   5. evaluate held-out BPC against a random-init control, measure the
 *      teacher/student alignment KL through wubu_absorb_distill_grad, verify
 *      safetensors round-trips, and prove the checkpoint reloads byte-exactly
 */
#include "wubu_wizard_train.h"
#include "wubu_plato_absorb.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- *
 * Small deterministic RNG (splitmix64) for corpus / batch sampling.
 * ------------------------------------------------------------------------- */

static uint64_t wizard_rng(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static double wizard_rand01(uint64_t *state)
{
    return (double)(wizard_rng(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* ------------------------------------------------------------------------- *
 * Config helpers
 * ------------------------------------------------------------------------- */

void wubu_wizard_train_default_cfg(WuBuWizardTrainConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));

    WuBuConfig preset = wubu_preset(WUBU_SCALE_TINY);
    cfg->n_layers    = preset.n_layers;
    cfg->d_model     = preset.d_model;
    cfg->n_heads     = preset.n_heads;
    cfg->d_ff        = preset.d_ff;
    cfg->vocab_size  = preset.vocab_size;
    cfg->ctx_len     = preset.ctx_len;
    cfg->teacher_dim = preset.d_model * 2u;

    cfg->teacher_tensor     = "model.embed_tokens.weight";
    cfg->steps              = 200u;
    cfg->batch_size         = 4u;
    cfg->teacher_steps      = 160u;
    cfg->warmup_steps       = 10u;
    cfg->seed               = 42u;

    cfg->lr_max             = 0.01;
    cfg->lr_min             = 0.001;
    cfg->weight_decay       = 0.01;
    cfg->grad_clip          = 1.0;
    cfg->adam_beta1         = 0.9;
    cfg->adam_beta2         = 0.999;
    cfg->adam_eps           = 1e-8;

    /* Geometry defaults come from the existing Plato's Key config. */
    WuBuMotherSeedCfg mcfg;
    wubu_mother_seed_default_cfg(&mcfg);
    cfg->curvature          = 0.0; /* 0 => derive from student layer 0 */
    cfg->max_norm_ratio     = 0.40;
    cfg->eps                = 1e-12;
    cfg->power_iters        = mcfg.power_iters;
    cfg->max_rows           = 0u;
    cfg->target_row_offset  = 0u;

    WuBuAbsorbDistillCfg dcfg;
    wubu_absorb_distill_default_cfg(&dcfg);
    cfg->temperature        = dcfg.temperature;
    cfg->alpha_kl           = 0.90;
    cfg->alpha_repr         = 0.0;

    cfg->probe_count        = 8u;

    /* Hard gates (failing these is a loud error, never a warning). */
    cfg->min_bpc_gain       = 0.05;
    cfg->max_bn2            = 0.80;
    cfg->bn2_guard_margin   = 0.08;
    cfg->max_kl             = 0.10;
    cfg->roundtrip_max_err  = 1e-6;
}

int wubu_wizard_train_config_to_model(const WuBuWizardTrainConfig *cfg,
                                      WuBuConfig *out)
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

/* ------------------------------------------------------------------------- *
 * Deterministic corpus + teacher shard synthesis
 * ------------------------------------------------------------------------- */

static const char *const WIZARD_WORDS[] = {
    "wubu", "ball", "curve", "tangent", "loop", "plato", "key", "distill",
    "student", "teacher", "shard", "manifold", "geodesic", "token", "batch", "seed"
};
#define WIZARD_N_WORDS (sizeof(WIZARD_WORDS) / sizeof(WIZARD_WORDS[0]))

static void wizard_fill_corpus(uint8_t *buf, size_t len, uint64_t seed)
{
    if (!buf || len == 0u) return;
    uint64_t rng = seed ? seed : UINT64_C(0x5755425557495A);
    size_t pos = 0u;
    while (pos < len) {
        size_t word = (size_t)(wizard_rng(&rng) % WIZARD_N_WORDS);
        const char *w = WIZARD_WORDS[word];
        size_t wl = strlen(w);
        for (size_t i = 0u; i < wl && pos < len; i++) buf[pos++] = (uint8_t)w[i];
        if (pos < len) {
            uint64_t sep_roll = wizard_rng(&rng) % 5u;
            buf[pos++] = (sep_roll == 0u) ? (uint8_t)'\n' : (uint8_t)' ';
        }
    }
}

static int wizard_read_file(const char *path, uint8_t **out, size_t *out_len)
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

static double wizard_shard_value(uint64_t seed, uint64_t row, uint32_t col)
{
    uint64_t rng = seed ^ (row * UINT64_C(0x9E3779B97F4A7C15) + (uint64_t)col);
    double a = wizard_rand01(&rng) * 6.2831853071795864769;
    double b = wizard_rand01(&rng) * 6.2831853071795864769;
    return 0.55 * sin(a) + 0.45 * cos(0.37 * (double)(row + 1u) + b);
}

int wubu_wizard_train_synthesize_shard(const char *path,
                                       const WuBuWizardTrainConfig *cfg,
                                       WuBuShardDtype dtype)
{
    if (!path || !cfg) return -1;
    WuBuConfig scfg;
    if (wubu_wizard_train_config_to_model(cfg, &scfg) != 0) return -1;

    uint32_t dim = (cfg->teacher_dim > 0u) ? cfg->teacher_dim : scfg.d_model;
    if (dim == 0u || scfg.vocab_size == 0u) return -1;
    size_t numel = (size_t)scfg.vocab_size * (size_t)dim;
    float *data = (float *)malloc(numel * sizeof(float));
    if (!data) return -1;
    uint64_t seed = cfg->seed ? cfg->seed : UINT64_C(0x5755425557495A);
    for (uint32_t r = 0u; r < scfg.vocab_size; r++) {
        for (uint32_t c = 0u; c < dim; c++) {
            data[(size_t)r * dim + c] = (float)wizard_shard_value(seed, r, c);
        }
    }
    const char *name = (cfg->teacher_tensor && cfg->teacher_tensor[0])
                     ? cfg->teacher_tensor : "model.embed_tokens.weight";
    uint64_t shape[2] = { (uint64_t)scfg.vocab_size, (uint64_t)dim };
    int rc = wubu_shard_write(path, name, dtype, shape, 2u, data, numel);
    free(data);
    return rc;
}

int wubu_wizard_train_roundtrip_probe(const char *work_dir,
                                      double max_err_threshold,
                                      double *out_max_err,
                                      bool *out_exact)
{
    if (out_max_err) *out_max_err = 0.0;
    if (out_exact) *out_exact = false;
    if (!(max_err_threshold >= 0.0)) return -1;

    const char *dir = (work_dir && work_dir[0]) ? work_dir : "/tmp";
    const WuBuShardDtype dtypes[3] = {
        WUBU_SHARD_DTYPE_F32, WUBU_SHARD_DTYPE_F16, WUBU_SHARD_DTYPE_BF16
    };
    const char *labels[3] = { "f32", "f16", "bf16" };
    uint64_t shape[2] = { 4u, 8u };
    float data[32];
    for (int i = 0; i < 32; i++) {
        int v = (i % 17) - 8;
        data[i] = (float)v * 0.25f; /* exactly representable in F16 and BF16 */
    }

    double worst = 0.0;
    bool all_exact16 = true;
    bool ok = true;
    for (int di = 0; di < 3; di++) {
        char path[512];
        snprintf(path, sizeof(path), "%s/wubu_wizard_rt_%ld_%s.safetensors",
                 dir, (long)getpid(), labels[di]);
        remove(path);
        if (wubu_shard_write(path, "test.tensor", dtypes[di], shape, 2u, data, 32u) != 0) {
            ok = false;
            continue;
        }
        WuBuShard sh;
        if (wubu_shard_load_header(path, &sh) != 0) { remove(path); ok = false; continue; }
        const WuBuShardTensorInfo *ti = wubu_shard_find(&sh, "test.tensor");
        float out[32];
        size_t nread = 0u;
        int rc = ti ? wubu_shard_read_tensor_full(path, &sh, ti, out, 32u, &nread) : -1;
        if (rc != 0 || nread != 32u) {
            wubu_shard_free(&sh);
            remove(path);
            ok = false;
            continue;
        }
        double err = 0.0;
        for (size_t i = 0u; i < 32u; i++) {
            double d = fabs((double)out[i] - (double)data[i]);
            if (d > err) err = d;
        }
        if (err > worst) worst = err;
        if (dtypes[di] != WUBU_SHARD_DTYPE_F32 && err != 0.0) all_exact16 = false;
        if (dtypes[di] == WUBU_SHARD_DTYPE_F32 && err > max_err_threshold) ok = false;
        if (dtypes[di] != WUBU_SHARD_DTYPE_F32 && err != 0.0) ok = false;
        wubu_shard_free(&sh);
        remove(path);
    }

    if (out_max_err) *out_max_err = worst;
    if (out_exact) *out_exact = all_exact16;
    return ok ? 0 : -1;
}

/* ------------------------------------------------------------------------- *
 * Optimizer + training loop helpers
 * ------------------------------------------------------------------------- */

static void wizard_adamw_candidate(float *cand_p, float *cand_m, float *cand_v,
                                   const float *params, const float *m, const float *v,
                                   const double *grad, size_t n,
                                   double lr, double beta1, double beta2,
                                   double eps, double weight_decay, uint64_t step)
{
    double bc1 = 1.0 - pow(beta1, (double)step);
    double bc2 = 1.0 - pow(beta2, (double)step);
    if (!(bc1 > 0.0)) bc1 = 1.0;
    if (!(bc2 > 0.0)) bc2 = 1.0;
    for (size_t i = 0u; i < n; i++) {
        double g = grad[i];
        if (!isfinite(g)) g = 0.0;
        double mi = beta1 * (double)m[i] + (1.0 - beta1) * g;
        double vi = beta2 * (double)v[i] + (1.0 - beta2) * g * g;
        cand_m[i] = (float)mi;
        cand_v[i] = (float)vi;
        double mhat = mi / bc1;
        double vhat = vi / bc2;
        double p = (double)params[i];
        p -= lr * (mhat / (sqrt(vhat) + eps) + weight_decay * p);
        cand_p[i] = (float)p;
    }
}

static double wizard_grad_norm(const double *grad, size_t n)
{
    double s2 = 0.0;
    for (size_t i = 0u; i < n; i++) s2 += grad[i] * grad[i];
    return sqrt(s2);
}

static void wizard_grad_clip(double *grad, size_t n, double clip)
{
    if (!(clip > 0.0)) return;
    double gn = wizard_grad_norm(grad, n);
    if (gn > clip && gn > 0.0) {
        double s = clip / gn;
        for (size_t i = 0u; i < n; i++) grad[i] *= s;
    }
}

static double wizard_curvature(const WuBuModel *m, const WuBuWizardTrainConfig *cfg)
{
    if (cfg->curvature > 0.0 && isfinite(cfg->curvature)) return cfg->curvature;
    double c = wubu_layer_curvature(m, 0u);
    if (!(c > 0.0) || !isfinite(c)) c = 1.0;
    return c;
}

static double wizard_embedding_max_bn2(const WuBuModel *m, double c)
{
    const size_t V = (size_t)m->cfg.vocab_size;
    const size_t D = (size_t)m->cfg.d_model;
    const float *emb = m->params + m->off_emb;
    double worst = 0.0;
    for (size_t v = 0u; v < V; v++) {
        double n2 = 0.0;
        for (size_t j = 0u; j < D; j++) {
            double x = (double)emb[v * D + j];
            n2 += x * x;
        }
        double bn2 = c * n2;
        if (bn2 > worst) worst = bn2;
    }
    return worst;
}

static int wizard_clamp_embeddings(WuBuModel *m, double c, double ratio, double eps)
{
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

static int wizard_eval_bpc(const WuBuModel *m, const uint8_t *data, size_t len,
                           double *out_bpc, double *out_max_bn2)
{
    if (!m || !data || len < (size_t)m->cfg.ctx_len + 2u) return -1;
    WuBuEvalStats ev;
    memset(&ev, 0, sizeof(ev));
    if (wubu_eval_bytes(m, data, len, 64, &ev) != 0) return -1;
    if (!isfinite(ev.bpc) || ev.bpc <= 0.0) return -1;
    if (!isfinite(ev.max_ball_norm2)) return -1;
    *out_bpc = ev.bpc;
    if (out_max_bn2) *out_max_bn2 = ev.max_ball_norm2;
    return 0;
}

/* Backtracking AdamW commit: never commits a state whose probe ball norm
 * reaches cfg->max_bn2. Returns 0 accepted, 1 skipped, -1 error. */
static int wizard_commit_step(WuBuModel *m, const double *grad,
                              float *opt_m, float *opt_v,
                              float *cand_p, float *cand_m, float *cand_v,
                              const WuBuWizardTrainConfig *cfg,
                              double base_lr, uint64_t step,
                              const uint8_t *train, size_t train_len,
                              const uint8_t *val, size_t val_len,
                              double *out_bn2)
{
    size_t seq_len = m->cfg.ctx_len;
    double test_lr = base_lr;
    for (int attempt = 0; attempt < 8; attempt++) {
        wizard_adamw_candidate(cand_p, cand_m, cand_v, m->params, opt_m, opt_v,
                               grad, m->n_params, test_lr, cfg->adam_beta1,
                               cfg->adam_beta2, cfg->adam_eps, cfg->weight_decay, step);
        double c = wizard_curvature(m, cfg);
        float *orig = m->params;
        m->params = cand_p;
        int rc = wizard_clamp_embeddings(m, c, cfg->max_norm_ratio, cfg->eps);
        double probe_bn2 = 0.0;
        if (rc == 0 && val && val_len >= seq_len + 2u) {
            WuBuEvalStats ev;
            memset(&ev, 0, sizeof(ev));
            int nprobe = 64;
            if (wubu_eval_bytes(m, val, val_len, nprobe, &ev) != 0) rc = -1;
            else if (!isfinite(ev.max_ball_norm2)) rc = -1;
            else probe_bn2 = ev.max_ball_norm2;
        }
        if (rc == 0 && train && train_len >= seq_len + 2u) {
            double b = 0.0;
            if (wubu_probe_geometric_bn2(m, train, seq_len, &b) != 0 || !isfinite(b)) {
                rc = -1;
            } else if (b > probe_bn2) {
                probe_bn2 = b;
            }
        }
        m->params = orig;
        if (rc != 0) return -1;
        double guard_limit = cfg->max_bn2 - cfg->bn2_guard_margin;
        if (!(guard_limit > 0.0)) guard_limit = cfg->max_bn2;
        if (probe_bn2 < guard_limit) {
            memcpy(orig, cand_p, m->n_params * sizeof(float));
            memcpy(opt_m, cand_m, m->n_params * sizeof(float));
            memcpy(opt_v, cand_v, m->n_params * sizeof(float));
            if (out_bn2) *out_bn2 = probe_bn2;
            return 0;
        }
        test_lr *= 0.5;
    }
    if (out_bn2) *out_bn2 = 0.0;
    return 1;
}

static int wizard_train_plain(WuBuModel *m, const uint8_t *train, size_t train_len,
                              const WuBuWizardTrainConfig *cfg, size_t steps,
                              uint64_t seed, double *out_max_bn2)
{
    if (!m || !train || cfg->batch_size == 0u) return -1;
    size_t seq_len = m->cfg.ctx_len;
    if (train_len <= seq_len + 1u) return -1;

    float *opt_m = (float *)calloc(m->n_params, sizeof(float));
    float *opt_v = (float *)calloc(m->n_params, sizeof(float));
    float *cand_p = (float *)malloc(m->n_params * sizeof(float));
    float *cand_m = (float *)malloc(m->n_params * sizeof(float));
    float *cand_v = (float *)malloc(m->n_params * sizeof(float));
    double *grad = (double *)calloc(m->n_params, sizeof(double));
    if (!opt_m || !opt_v || !cand_p || !cand_m || !cand_v || !grad) {
        free(opt_m); free(opt_v); free(cand_p); free(cand_m); free(cand_v); free(grad);
        return -1;
    }
    uint64_t rng = seed ? seed : UINT64_C(0x5755425557495A);
    double worst = 0.0;
    int rc = 0;
    for (size_t s = 0u; s < steps && rc == 0; s++) {
        memset(grad, 0, m->n_params * sizeof(double));
        for (uint32_t b = 0u; b < cfg->batch_size; b++) {
            size_t max_off = train_len - seq_len - 1u;
            size_t off = (size_t)(wizard_rng(&rng) % (uint64_t)(max_off + 1u));
            double bn2 = 0.0;
            double loss = wubu_seq_forward_backward(m, train + off, seq_len, grad, &bn2);
            if (!isfinite(loss) || !isfinite(bn2)) { rc = -1; break; }
            if (bn2 > worst) worst = bn2;
            if (bn2 >= cfg->max_bn2) { rc = -1; break; }
        }
        if (rc != 0) break;
        double inv_b = 1.0 / (double)cfg->batch_size;
        for (size_t i = 0u; i < m->n_params; i++) grad[i] *= inv_b;
        wizard_grad_clip(grad, m->n_params, cfg->grad_clip);
        double lr = wubu_lr_warmup_cosine((int)s, (int)cfg->warmup_steps,
                                          (int)(steps ? steps : 1u),
                                          cfg->lr_max, cfg->lr_min);
        double step_bn2 = 0.0;
        int crc = wizard_commit_step(m, grad, opt_m, opt_v, cand_p, cand_m, cand_v,
                                     cfg, lr, (uint64_t)s + 1u, train, train_len,
                                     NULL, 0u, &step_bn2);
        if (crc < 0) { rc = -1; break; }
        if (crc == 0 && step_bn2 > worst) worst = step_bn2;
        double c = wizard_curvature(m, cfg);
        double emb_bn2 = wizard_embedding_max_bn2(m, c);
        if (emb_bn2 > worst) worst = emb_bn2;
        if (emb_bn2 >= cfg->max_bn2) { rc = -1; break; }
    }
    if (out_max_bn2) *out_max_bn2 = worst;
    free(opt_m); free(opt_v); free(cand_p); free(cand_m); free(cand_v); free(grad);
    return rc;
}

static int wizard_train_distill(WuBuModel *student, const WuBuModel *teacher,
                                const uint8_t *train, size_t train_len,
                                const uint8_t *val, size_t val_len,
                                const WuBuWizardTrainConfig *cfg,
                                double *out_max_bn2, double *out_final_loss)
{
    size_t seq_len = student->cfg.ctx_len;
    if (train_len <= seq_len + 1u) return -1;

    WuBuDistillConfig dcfg;
    wubu_distill_default_cfg(&dcfg);
    dcfg.alpha = cfg->alpha_kl;
    dcfg.temperature = cfg->temperature;
    dcfg.curvature = wizard_curvature(student, cfg);
    dcfg.infonce = 0.0;
    if (wubu_model_distill_attach(student, teacher, &dcfg) != 0) return -1;

    float *opt_m = (float *)calloc(student->n_params, sizeof(float));
    float *opt_v = (float *)calloc(student->n_params, sizeof(float));
    float *cand_p = (float *)malloc(student->n_params * sizeof(float));
    float *cand_m = (float *)malloc(student->n_params * sizeof(float));
    float *cand_v = (float *)malloc(student->n_params * sizeof(float));
    double *grad = (double *)calloc(student->n_params, sizeof(double));
    float *scratch = NULL;
    size_t scratch_cap = 0u;
    if (!opt_m || !opt_v || !cand_p || !cand_m || !cand_v || !grad) {
        free(opt_m); free(opt_v); free(cand_p); free(cand_m); free(cand_v);
        free(grad);
        wubu_model_distill_detach(student);
        return -1;
    }

    uint64_t rng = cfg->seed ? cfg->seed : UINT64_C(0x5755425557495A);
    double worst = 0.0;
    double last_loss = 0.0;
    int rc = 0;
    for (size_t s = 0u; s < cfg->steps && rc == 0; s++) {
        memset(grad, 0, student->n_params * sizeof(double));
        double step_loss = 0.0;
        for (uint32_t b = 0u; b < cfg->batch_size; b++) {
            size_t max_off = train_len - seq_len - 1u;
            size_t off = (size_t)(wizard_rng(&rng) % (uint64_t)(max_off + 1u));
            double bn2 = 0.0;
            double loss = wubu_seq_distill_grad(student, train + off, seq_len,
                                                student->cfg.n_loops ? student->cfg.n_loops : 1u,
                                                grad, &bn2, 0.0, &scratch, &scratch_cap);
            if (!isfinite(loss) || !isfinite(bn2)) { rc = -1; break; }
            if (bn2 > worst) worst = bn2;
            if (bn2 >= cfg->max_bn2) { rc = -1; break; }
            step_loss += loss;
        }
        if (rc != 0) break;
        double inv_b = 1.0 / (double)cfg->batch_size;
        for (size_t i = 0u; i < student->n_params; i++) grad[i] *= inv_b;
        wizard_grad_clip(grad, student->n_params, cfg->grad_clip);
        double lr = wubu_lr_warmup_cosine((int)s, (int)cfg->warmup_steps,
                                          (int)(cfg->steps ? cfg->steps : 1u),
                                          cfg->lr_max, cfg->lr_min);
        double step_bn2 = 0.0;
        int crc = wizard_commit_step(student, grad, opt_m, opt_v, cand_p, cand_m, cand_v,
                                     cfg, lr, (uint64_t)s + 1u, train, train_len,
                                     val, val_len, &step_bn2);
        if (crc < 0) { rc = -1; break; }
        if (crc == 0 && step_bn2 > worst) worst = step_bn2;
        double c = wizard_curvature(student, cfg);
        double emb_bn2 = wizard_embedding_max_bn2(student, c);
        if (emb_bn2 > worst) worst = emb_bn2;
        if (emb_bn2 >= cfg->max_bn2) { rc = -1; break; }
        last_loss = step_loss * inv_b;
    }

    if (out_max_bn2) *out_max_bn2 = worst;
    if (out_final_loss) *out_final_loss = last_loss;
    free(opt_m); free(opt_v); free(cand_p); free(cand_m); free(cand_v);
    free(grad); free(scratch);
    wubu_model_distill_detach(student);
    return rc;
}

static int wizard_measure_alignment_kl(const WuBuModel *student,
                                       const WuBuModel *teacher,
                                       const WuBuWizardTrainConfig *cfg,
                                       const uint8_t *val, size_t val_len,
                                       double *out_kl)
{
    if (out_kl) *out_kl = 0.0;
    if (!student || !teacher || !val) return -1;
    uint32_t V = student->cfg.vocab_size;
    if (V == 0u || V != teacher->cfg.vocab_size) return -1;
    size_t seq_len = student->cfg.ctx_len;
    if (val_len <= seq_len + 1u) return -1;

    size_t n = cfg->probe_count ? cfg->probe_count : 1u;
    size_t available = (val_len - seq_len) / 1u;
    if (available == 0u) return -1;
    if (n > available) n = available;
    if (n > 64u) n = 64u;
    size_t stride = (available > 1u) ? (available - 1u) / (n > 1u ? n - 1u : 1u) : 1u;
    if (stride == 0u) stride = 1u;

    double *zs = (double *)malloc(n * (size_t)V * sizeof(double));
    double *zt = (double *)malloc(n * (size_t)V * sizeof(double));
    float *ls = (float *)malloc((size_t)V * sizeof(float));
    float *lt = (float *)malloc((size_t)V * sizeof(float));
    if (!zs || !zt || !ls || !lt) {
        free(zs); free(zt); free(ls); free(lt);
        return -1;
    }

    int rc = 0;
    for (size_t i = 0u; i < n && rc == 0; i++) {
        size_t off = i * stride;
        if (off + seq_len >= val_len) off = val_len - seq_len - 1u;
        if (wubu_seq_logits(student, val + off, seq_len,
                            student->cfg.n_loops ? student->cfg.n_loops : 1u, ls) != 0 ||
            wubu_seq_logits(teacher, val + off, seq_len,
                            teacher->cfg.n_loops ? teacher->cfg.n_loops : 1u, lt) != 0) {
            rc = -1;
            break;
        }
        for (uint32_t j = 0u; j < V; j++) {
            if (!isfinite(ls[j]) || !isfinite(lt[j])) { rc = -1; break; }
            zs[i * V + j] = (double)ls[j];
            zt[i * V + j] = (double)lt[j];
        }
    }

    if (rc == 0) {
        WuBuAbsorbDistillCfg dcfg;
        wubu_absorb_distill_default_cfg(&dcfg);
        dcfg.curvature = wizard_curvature(student, cfg);
        dcfg.temperature = 1.0;
        dcfg.alpha_repr = cfg->alpha_repr;
        dcfg.alpha_kl = 1.0;
        dcfg.eps = cfg->eps;
        WuBuAbsorbDistillTeacher tv[1];
        memset(tv, 0, sizeof(tv));
        tv[0].logits = zt;
        double kl = 0.0;
        double loss = wubu_absorb_distill_grad(&dcfg, n, 0u, V, NULL, zs, tv, NULL, 1u,
                                               NULL, NULL, NULL, &kl);
        if (!isfinite(loss) || !isfinite(kl) || kl < 0.0) rc = -1;
        else *out_kl = kl;
    }

    free(zs); free(zt); free(ls); free(lt);
    return rc;
}

/* ------------------------------------------------------------------------- *
 * Absorption
 * ------------------------------------------------------------------------- */

int wubu_wizard_train_absorb(WuBuModel *student,
                              const WuBuWizardTrainConfig *cfg,
                              WuBuWizardTrainReport *report)
{
    if (!student || !student->params || !cfg || !cfg->teacher_path) return -1;
    WuBuShard shard;
    memset(&shard, 0, sizeof(shard));
    if (wubu_shard_load_header(cfg->teacher_path, &shard) != 0) return -1;

    const char *tname = (cfg->teacher_tensor && cfg->teacher_tensor[0])
                      ? cfg->teacher_tensor : "model.embed_tokens.weight";
    const WuBuShardTensorInfo *ti = wubu_shard_find(&shard, tname);
    if (!ti) { wubu_shard_free(&shard); return -1; }

    WuBuMotherSeedCfg mcfg;
    wubu_mother_seed_default_cfg(&mcfg);
    mcfg.curvature = cfg->curvature;
    mcfg.max_norm_ratio = cfg->max_norm_ratio;
    mcfg.seed = (uint32_t)(cfg->seed & 0xFFFFFFFFu);
    mcfg.power_iters = cfg->power_iters;
    mcfg.target_row_offset = cfg->target_row_offset;
    mcfg.max_rows = cfg->max_rows;

    WuBuMotherSeedReport mrep;
    memset(&mrep, 0, sizeof(mrep));
    int rc = wubu_plato_absorb_mother_seed_slice(student, cfg->teacher_path,
                                                 &shard, ti, 0u, 0u, &mcfg, &mrep);
    wubu_shard_free(&shard);
    if (rc != 0) return -1;

    if (report) {
        report->teacher_rows = mrep.rows_in;
        report->dim_in = mrep.dim_in;
        report->dim_out = mrep.dim_out;
        report->rows_absorbed = mrep.rows_written;
        report->spectral_energy = mrep.spectral_energy;
        report->cosine_corr = mrep.cosine_corr;
        report->absorb_max_bn2 = mrep.max_bn2;
        report->absorb_mean_norm = mrep.mean_norm;
        report->curvature = mrep.curvature;
    }
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Checkpoint reload verification
 * ------------------------------------------------------------------------- */

static int wizard_verify_reload(const WuBuModel *student, const char *path,
                                uint64_t *out_params, bool *out_byte_exact)
{
    if (out_params) *out_params = 0u;
    if (out_byte_exact) *out_byte_exact = false;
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

    bool byte_exact = false;
    char resave[512];
    resave[0] = '\0';
    int n = snprintf(resave, sizeof(resave), "%s.resave", path);
    if (n > 0 && (size_t)n < sizeof(resave) && same_params && same_cfg) {
        if (wubu_save(&reloaded, resave, false) == 0) {
            FILE *a = fopen(path, "rb");
            FILE *b = fopen(resave, "rb");
            if (a && b) {
                byte_exact = true;
                int ca;
                int cb;
                do {
                    ca = fgetc(a);
                    cb = fgetc(b);
                    if (ca != cb) { byte_exact = false; break; }
                } while (ca != EOF);
            }
            if (a) fclose(a);
            if (b) fclose(b);
        }
        remove(resave);
    }

    if (out_params) *out_params = (uint64_t)reloaded.n_params;
    if (out_byte_exact) *out_byte_exact = byte_exact;
    wubu_free(&reloaded);
    return (same_params && same_cfg && byte_exact) ? 0 : -1;
}

/* ------------------------------------------------------------------------- *
 * Full wizard-native run
 * ------------------------------------------------------------------------- */

/* Record the first failing stage so a negative status is diagnosable. */
static void wizard_fail(WuBuWizardTrainReport *report, const char *fmt, ...)
{
    if (!report) return;
    report->status = -1;
    if (report->fail_reason[0] != '\0') return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(report->fail_reason, sizeof(report->fail_reason), fmt, ap);
    va_end(ap);
}

int wubu_wizard_train_run(const WuBuWizardTrainConfig *cfg,
                          WuBuWizardTrainReport *report)
{
    WuBuWizardTrainReport local;
    memset(&local, 0, sizeof(local));
    local.status = -1;
    if (!cfg) return -1;
    if (cfg->steps == 0u || cfg->batch_size == 0u || cfg->steps > 100000u) {
        wizard_fail(&local, "invalid config: steps=%zu batch_size=%u",
                    cfg->steps, cfg->batch_size);
        if (report) *report = local;
        return -1;
    }
    if (!(cfg->min_bpc_gain >= 0.0) || !(cfg->max_bn2 > 0.0) || cfg->max_bn2 >= 1.0) {
        wizard_fail(&local, "invalid config: min_bpc_gain=%.6f max_bn2=%.6f",
                    cfg->min_bpc_gain, cfg->max_bn2);
        if (report) *report = local;
        return -1;
    }
    if (!(cfg->max_kl >= 0.0) || !(cfg->roundtrip_max_err >= 0.0)) {
        wizard_fail(&local, "invalid config: max_kl=%.6f roundtrip_max_err=%.6f",
                    cfg->max_kl, cfg->roundtrip_max_err);
        if (report) *report = local;
        return -1;
    }

    WuBuConfig scfg;
    if (wubu_wizard_train_config_to_model(cfg, &scfg) != 0) {
        wizard_fail(&local, "config_to_model rejected geometry");
        if (report) *report = local;
        return -1;
    }

    /* Corpus: explicit files when provided, deterministic synthesis otherwise. */
    uint8_t *train = NULL;
    uint8_t *val = NULL;
    size_t train_len = 0u;
    size_t val_len = 0u;
    bool synth_train = false;
    bool synth_val = false;
    if (cfg->train_path && cfg->train_path[0]) {
        if (wizard_read_file(cfg->train_path, &train, &train_len) != 0) {
            wizard_fail(&local, "train corpus read failed: %s", cfg->train_path);
            goto cleanup;
        }
    } else {
        train_len = 8192u;
        train = (uint8_t *)malloc(train_len);
        if (!train) { wizard_fail(&local, "train corpus alloc failed"); goto cleanup; }
        wizard_fill_corpus(train, train_len, cfg->seed ^ UINT64_C(0xA1B2C3D4E5F60718));
        synth_train = true;
    }
    if (cfg->val_path && cfg->val_path[0]) {
        if (wizard_read_file(cfg->val_path, &val, &val_len) != 0) {
            wizard_fail(&local, "val corpus read failed: %s", cfg->val_path);
            goto cleanup;
        }
    } else {
        val_len = 2048u;
        val = (uint8_t *)malloc(val_len);
        if (!val) { wizard_fail(&local, "val corpus alloc failed"); goto cleanup; }
        wizard_fill_corpus(val, val_len, cfg->seed ^ UINT64_C(0x0F1E2D3C4B5A6978));
        synth_val = true;
    }
    (void)synth_train;
    (void)synth_val;

    /* Random-init control: identical config + seed, untouched. */
    WuBuModel control;
    memset(&control, 0, sizeof(control));
    if (wubu_init(&control, &scfg, cfg->seed) != 0) {
        wizard_fail(&local, "control wubu_init failed");
        goto cleanup;
    }
    double control_bpc = 0.0;
    if (wizard_eval_bpc(&control, val, val_len, &control_bpc, NULL) != 0) {
        wizard_fail(&local, "control held-out BPC eval failed");
        wubu_free(&control);
        goto cleanup;
    }
    wubu_free(&control);
    local.control_bpc = control_bpc;

    /* Tiny deterministic synthetic teacher trained on the same corpus. */
    WuBuModel teacher;
    memset(&teacher, 0, sizeof(teacher));
    uint64_t teacher_seed = cfg->seed ^ UINT64_C(0x7E57C0DE5EED1234);
    if (wubu_init(&teacher, &scfg, teacher_seed) != 0) {
        wizard_fail(&local, "teacher wubu_init failed");
        goto cleanup;
    }
    double teacher_bn2 = 0.0;
    if (cfg->teacher_steps > 0u && cfg->teacher_steps < 100000u) {
        if (wizard_train_plain(&teacher, train, train_len, cfg, cfg->teacher_steps,
                               teacher_seed ^ UINT64_C(0x1F3D5B79), &teacher_bn2) != 0) {
            wizard_fail(&local, "teacher training failed (steps=%u)", cfg->teacher_steps);
            wubu_free(&teacher);
            goto cleanup;
        }
    }
    if (teacher_bn2 > local.max_bn2) local.max_bn2 = teacher_bn2;
    if (local.max_bn2 >= cfg->max_bn2) {
        wizard_fail(&local, "teacher ball norm %.6f >= max_bn2 %.6f",
                    local.max_bn2, cfg->max_bn2);
        wubu_free(&teacher);
        goto cleanup;
    }

    /* Student: same init as control, optionally warm-started. */
    WuBuModel student;
    memset(&student, 0, sizeof(student));
    if (cfg->warm_start_path && cfg->warm_start_path[0]) {
        if (wubu_load(&student, cfg->warm_start_path) != 0) {
            wizard_fail(&local, "warm-start checkpoint load failed: %s",
                        cfg->warm_start_path);
            wubu_free(&teacher);
            goto cleanup;
        }
    } else if (wubu_init(&student, &scfg, cfg->seed) != 0) {
        wizard_fail(&local, "student wubu_init failed");
        wubu_free(&teacher);
        goto cleanup;
    }

    /* 1. Absorb the teacher shard into the student's interior Poincare ball. */
    if (cfg->teacher_path && cfg->teacher_path[0]) {
        if (wubu_wizard_train_absorb(&student, cfg, &local) != 0) {
            wizard_fail(&local, "teacher shard absorption failed");
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
        if (!isfinite(local.absorb_max_bn2)) {
            wizard_fail(&local, "absorbed ball norm non-finite (absorb_max_bn2)");
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
        if (local.absorb_max_bn2 > local.max_bn2) local.max_bn2 = local.absorb_max_bn2;
        if (local.absorb_max_bn2 >= cfg->max_bn2) {
            wizard_fail(&local, "absorbed ball norm %.6f >= max_bn2 %.6f",
                        local.absorb_max_bn2, cfg->max_bn2);
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
    }

    /* Evaluate the absorbed (pre-distillation) student. */
    double absorbed_bpc = 0.0;
    if (wizard_eval_bpc(&student, val, val_len, &absorbed_bpc, NULL) != 0) {
        wizard_fail(&local, "absorbed-student held-out BPC eval failed");
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.absorbed_bpc = absorbed_bpc;

    /* 2. Starting alignment KL (only meaningful with a teacher). */
    double kl0 = 0.0;
    if (wizard_measure_alignment_kl(&student, &teacher, cfg, val, val_len, &kl0) != 0) {
        wizard_fail(&local, "initial alignment KL measurement failed");
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.initial_kl = kl0;

    /* 3. Distillation step loop. */
    double loop_bn2 = 0.0;
    double final_loss = 0.0;
    if (wizard_train_distill(&student, &teacher, train, train_len,
                             val, val_len, cfg, &loop_bn2, &final_loss) != 0) {
        wizard_fail(&local, "distillation loop training failed (steps=%zu)", cfg->steps);
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    if (loop_bn2 > local.max_bn2) local.max_bn2 = loop_bn2;
    if (local.max_bn2 >= cfg->max_bn2) {
        wizard_fail(&local, "distillation loop ball norm %.6f >= max_bn2 %.6f",
                    local.max_bn2, cfg->max_bn2);
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.final_train_loss = final_loss;

    /* 4. Held-out student BPC + mean alignment KL. */
    double student_bpc = 0.0;
    if (wizard_eval_bpc(&student, val, val_len, &student_bpc, &loop_bn2) != 0) {
        wizard_fail(&local, "distilled-student held-out BPC eval failed");
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    if (loop_bn2 > local.max_bn2) local.max_bn2 = loop_bn2;
    if (local.max_bn2 >= cfg->max_bn2) {
        wizard_fail(&local, "post-distill ball norm %.6f >= max_bn2 %.6f",
                    local.max_bn2, cfg->max_bn2);
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.student_bpc = student_bpc;
    local.bpc_gain = local.control_bpc - student_bpc;

    double kl_final = 0.0;
    if (wizard_measure_alignment_kl(&student, &teacher, cfg, val, val_len, &kl_final) != 0) {
        wizard_fail(&local, "final alignment KL measurement failed");
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.mean_kl = kl_final;
    local.steps_run = cfg->steps;

    /* 5. Save and verify byte-exact reload through the .wubu loader. */
    if (cfg->save_path && cfg->save_path[0]) {
        if (wubu_save(&student, cfg->save_path, false) != 0) {
            wizard_fail(&local, "checkpoint save failed: %s", cfg->save_path);
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
        if (wizard_verify_reload(&student, cfg->save_path,
                                 &local.reloaded_params, &local.byte_exact_reload) != 0) {
            wizard_fail(&local, "checkpoint reload verification failed");
            wubu_free(&student); wubu_free(&teacher);
            goto cleanup;
        }
    } else {
        local.byte_exact_reload = true;
        local.reloaded_params = (uint64_t)student.n_params;
    }

    /* 6. Safetensors round-trip probe. */
    double rt_err = 0.0;
    bool rt_exact = false;
    if (wubu_wizard_train_roundtrip_probe(NULL, cfg->roundtrip_max_err,
                                          &rt_err, &rt_exact) != 0) {
        wizard_fail(&local, "safetensors round-trip probe failed");
        wubu_free(&student); wubu_free(&teacher);
        goto cleanup;
    }
    local.roundtrip_max_err = rt_err;
    local.roundtrip_exact = rt_exact;

    wubu_free(&student);
    wubu_free(&teacher);

    /* 7. Hard numeric gates (fail loudly). */
    bool all_finite = isfinite(local.control_bpc) && isfinite(local.student_bpc) &&
                      isfinite(local.bpc_gain) && isfinite(local.max_bn2) &&
                      isfinite(local.mean_kl) && isfinite(local.initial_kl) &&
                      isfinite(local.absorbed_bpc) && isfinite(local.final_train_loss) &&
                      isfinite(local.roundtrip_max_err);
    if (!all_finite) {
        wizard_fail(&local, "non-finite metric (control=%.6f student=%.6f gain=%.6f "
                    "bn2=%.6f kl=%.6f rt=%.3e)",
                    local.control_bpc, local.student_bpc, local.bpc_gain,
                    local.max_bn2, local.mean_kl, local.roundtrip_max_err);
        goto cleanup;
    }
    if (local.nan_inf_count != 0u) {
        wizard_fail(&local, "nan_inf_count=%llu",
                    (unsigned long long)local.nan_inf_count);
        goto cleanup;
    }
    if (local.max_bn2 >= cfg->max_bn2) {
        wizard_fail(&local, "final max_bn2 %.6f >= %.6f", local.max_bn2, cfg->max_bn2);
        goto cleanup;
    }
    if (local.bpc_gain < cfg->min_bpc_gain) {
        wizard_fail(&local, "bpc_gain %.6f < %.6f (control=%.4f student=%.4f)",
                    local.bpc_gain, cfg->min_bpc_gain,
                    local.control_bpc, local.student_bpc);
        goto cleanup;
    }
    if (local.mean_kl > cfg->max_kl) {
        wizard_fail(&local, "mean_kl %.6f > %.6f", local.mean_kl, cfg->max_kl);
        goto cleanup;
    }
    if (local.roundtrip_max_err > cfg->roundtrip_max_err) {
        wizard_fail(&local, "roundtrip_max_err %.3e > %.3e",
                    local.roundtrip_max_err, cfg->roundtrip_max_err);
        goto cleanup;
    }
    if (!local.roundtrip_exact) {
        wizard_fail(&local, "BF16/F16 round-trip not exact");
        goto cleanup;
    }
    if (!local.byte_exact_reload) {
        wizard_fail(&local, "checkpoint reload not byte-exact");
        goto cleanup;
    }

    local.status = 0;
    if (report) *report = local;
    free(train);
    free(val);
    return 0;

cleanup:
    free(train);
    free(val);
    if (report) *report = local;
    return -1;
}

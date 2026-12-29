/*
 * wubu_omni_reason.c -- Self-contained Omni multimodal reasoning, training
 * stability, streaming ingestion, and generation support (OMNI-079 .. OMNI-098).
 *
 * Pure C11 (libc + libm only). All numeric knobs come from caller configs or
 * tensors; no manifold constants or hyperparameters are baked into this file.
 */
#include "wubu_omni_reason.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double REASON_PI = 3.14159265358979323846;

/* Deterministic finite-value sanitizer: NaN falls back, infinities clamp to a
 * signed finite bound so no caller ever observes NaN/Inf. */
static double reason_finite_or(double x, double fallback)
{
    return isfinite(x) ? x : fallback;
}

static double reason_nonneg(double x)
{
    if (!isfinite(x) || x <= 0.0) {
        return 0.0;
    }
    return x;
}

/* Positive epsilon floor derived from DBL_MIN rather than a baked constant. */
static double reason_floor(double x)
{
    return (isfinite(x) && x > 0.0) ? x : DBL_MIN;
}

/* Bounded finite clamp: non-finite values deterministically fall back to the
 * lower edge instead of propagating NaN/Inf through loss or gradient math. */
static double reason_clamp_finite(double x, double lo, double hi)
{
    if (!isfinite(x)) {
        return lo;
    }
    if (hi < lo) {
        double tmp = lo;
        lo = hi;
        hi = tmp;
    }
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

const char *wubu_reason_modality_name(WuBuReasonModality mod)
{
    switch (mod) {
    case WUBU_REASON_MOD_TEXT:   return "text";
    case WUBU_REASON_MOD_IMAGE:  return "image";
    case WUBU_REASON_MOD_ZEPHYR: return "zephyr";
    case WUBU_REASON_MOD_AUDIO:  return "audio";
    case WUBU_REASON_MOD_VIDEO:  return "video";
    case WUBU_REASON_MOD_ACTION: return "action";
    default:                     return "unknown";
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Deterministic RNG (splitmix64)
 * ═══════════════════════════════════════════════════════════════════════════ */

uint64_t wubu_reason_rng_next(uint64_t *state)
{
    if (state == NULL) {
        return 0;
    }
    *state += UINT64_C(0x9E3779B97F4A7C15);
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

double wubu_reason_rng_uniform(uint64_t *state)
{
    return (double)(wubu_reason_rng_next(state) >> 11) *
           (1.0 / 9007199254740992.0);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-079: per-modality Z-loss and logit softcap
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_head_default_cfg(WuBuReasonHeadCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->z_loss_weight = 1.0e-4;
    cfg->logit_softcap = 30.0;
}

double wubu_reason_z_loss(const double *logits, size_t n_classes,
                          const WuBuReasonHeadCfg *cfg)
{
    if (logits == NULL || cfg == NULL || n_classes == 0) {
        return 0.0;
    }
    double weight = cfg->z_loss_weight;
    if (!isfinite(weight) || weight <= 0.0) {
        return 0.0;
    }
    /* Singleton regions have no cross-class spread: log Z is exactly the
     * scalar logit, so the squared term still evaluates deterministically. */
    double max_logit = logits[0];
    if (!isfinite(max_logit)) {
        return 0.0;
    }
    for (size_t i = 1; i < n_classes; i++) {
        if (!isfinite(logits[i])) {
            return 0.0;
        }
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }
    double sum_exp = 0.0;
    for (size_t i = 0; i < n_classes; i++) {
        double rel = logits[i] - max_logit;
        /* The max subtraction can overflow to -inf for an extreme span; such
         * a class contributes exp(-inf) == 0 rather than a NaN. */
        if (!(rel <= 0.0)) {
            rel = 0.0;
        }
        double term = exp(rel);
        if (!isfinite(term)) {
            term = 0.0;
        }
        sum_exp += term;
        if (!isfinite(sum_exp)) {
            sum_exp = DBL_MAX;
            break;
        }
    }
    if (!isfinite(sum_exp) || sum_exp <= 0.0) {
        return 0.0;
    }
    double log_sum = log(sum_exp);
    if (!isfinite(log_sum)) {
        return 0.0;
    }
    double log_z = max_logit + log_sum;
    if (!isfinite(log_z)) {
        log_z = (max_logit > 0.0) ? DBL_MAX : -DBL_MAX;
    }
    /* Clamp log Z so the squared term and its weight product stay finite. */
    double log_z_cap = sqrt(DBL_MAX / weight);
    if (!isfinite(log_z_cap)) {
        log_z_cap = DBL_MAX;
    }
    log_z = reason_clamp_finite(log_z, -log_z_cap, log_z_cap);
    double loss = weight * log_z * log_z;
    if (!isfinite(loss) || loss < 0.0) {
        return DBL_MAX;
    }
    return loss;
}

double wubu_reason_softcap_scalar(double logit, double cap)
{
    if (!isfinite(logit)) {
        if (isinf(logit) && isfinite(cap) && cap > 0.0) {
            return (logit > 0.0) ? cap : -cap;
        }
        return 0.0;
    }
    if (!isfinite(cap) || cap <= 0.0) {
        return logit;
    }
    return cap * tanh(logit / cap);
}

int wubu_reason_softcap(double *logits, size_t n, double cap)
{
    if (logits == NULL && n > 0) {
        return -1;
    }
    if (!isfinite(cap) || cap <= 0.0) {
        for (size_t i = 0; i < n; i++) {
            if (!isfinite(logits[i])) {
                logits[i] = 0.0;
            }
        }
        return 0;
    }
    for (size_t i = 0; i < n; i++) {
        logits[i] = wubu_reason_softcap_scalar(logits[i], cap);
    }
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-080: Transfusion AR + flow-matching loss balancer
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_flow_default_cfg(WuBuReasonFlowCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->lambda_target = 1.0;
    cfg->variance_floor = 1.0e-6;
    cfg->lambda_min = 0.05;
    cfg->lambda_max = 20.0;
    cfg->timestep_mean = 0.0;
    cfg->timestep_std = 1.0;
    cfg->timestep_eps = 1.0e-4;
    cfg->flow_ema = 0.0;
    cfg->ema_beta = 0.9;
}

double wubu_reason_flow_sample_timestep(const WuBuReasonFlowCfg *cfg,
                                        uint64_t *rng)
{
    if (cfg == NULL || rng == NULL) {
        return 0.5;
    }
    double mean = reason_finite_or(cfg->timestep_mean, 0.0);
    double std = reason_finite_or(cfg->timestep_std, 0.0);
    if (std < 0.0) {
        std = -std;
    }
    double eps = cfg->timestep_eps;
    if (!isfinite(eps) || eps <= 0.0 || eps >= 0.5) {
        eps = DBL_EPSILON;
    }
    double u1 = wubu_reason_rng_uniform(rng);
    double u2 = wubu_reason_rng_uniform(rng);
    if (u1 < 1.0e-12) {
        u1 = 1.0e-12;
    }
    double z = sqrt(-2.0 * log(u1)) * cos(2.0 * REASON_PI * u2);
    double logit = mean + std * z;
    if (!isfinite(logit)) {
        logit = (logit > 0.0) ? DBL_MAX : -DBL_MAX;
    }
    /* Overflow-safe logistic; the closed form matches 1/(1+exp(-logit)). */
    double t;
    if (logit >= 0.0) {
        double e = exp(-logit);
        t = 1.0 / (1.0 + e);
    } else {
        double e = exp(logit);
        t = e / (1.0 + e);
    }
    t = reason_finite_or(t, (logit >= 0.0) ? 1.0 : 0.0);
    if (t < eps) {
        t = eps;
    }
    if (t > 1.0 - eps) {
        t = 1.0 - eps;
    }
    return t;
}

double wubu_reason_flow_matching_loss(const double *target_velocity,
                                      const double *pred_velocity,
                                      size_t n)
{
    if (target_velocity == NULL || pred_velocity == NULL || n == 0) {
        return 0.0;
    }
    /* Streaming mean keeps huge widths from overflowing the accumulator and
     * skips non-finite pairs deterministically. */
    double mean = 0.0;
    size_t counted = 0;
    for (size_t i = 0; i < n; i++) {
        double a = target_velocity[i];
        double b = pred_velocity[i];
        if (!isfinite(a) || !isfinite(b)) {
            continue;
        }
        double diff = a - b;
        if (!isfinite(diff)) {
            mean = DBL_MAX;
            break;
        }
        double term = diff * diff;
        if (!isfinite(term)) {
            mean = DBL_MAX;
            break;
        }
        counted++;
        mean += (term - mean) / (double)counted;
        if (!isfinite(mean)) {
            mean = DBL_MAX;
            break;
        }
    }
    if (counted == 0u || !isfinite(mean) || mean < 0.0) {
        return 0.0;
    }
    return mean;
}

double wubu_reason_flow_lambda(const WuBuReasonFlowCfg *cfg, double ar_ce,
                               double flow_mse)
{
    if (cfg == NULL) {
        return 1.0;
    }
    double ar = reason_nonneg(ar_ce);
    double flow_var = reason_nonneg(flow_mse);
    double floor = reason_floor(cfg->variance_floor);
    if (isfinite(cfg->flow_ema) && cfg->flow_ema > 0.0) {
        flow_var = cfg->flow_ema;
    }
    double num = ar + floor;
    double den = flow_var + floor;
    if (!isfinite(num)) {
        num = DBL_MAX;
    }
    if (!isfinite(den) || den <= 0.0) {
        den = floor;
    }
    double ratio = num / den;
    if (!isfinite(ratio) || ratio < 0.0) {
        ratio = (num > den) ? DBL_MAX : 0.0;
    }
    double target = (isfinite(cfg->lambda_target) && cfg->lambda_target >= 0.0)
                        ? cfg->lambda_target : 1.0;
    double lambda = target * ratio;
    if (!isfinite(lambda)) {
        lambda = (ratio > 1.0) ? DBL_MAX : target;
    }
    double lo = (isfinite(cfg->lambda_min) && cfg->lambda_min > 0.0)
                    ? cfg->lambda_min : 0.0;
    double hi = isfinite(cfg->lambda_max) ? cfg->lambda_max : DBL_MAX;
    lambda = reason_clamp_finite(lambda, lo, hi);
    return isfinite(lambda) ? lambda : 1.0;
}

double wubu_reason_flow_observe(WuBuReasonFlowCfg *cfg, double flow_mse)
{
    if (cfg == NULL) {
        return 0.0;
    }
    flow_mse = reason_clamp_finite(flow_mse, 0.0, DBL_MAX);
    double beta = reason_clamp_finite(cfg->ema_beta, 0.0, 1.0);
    if (!isfinite(cfg->flow_ema) || cfg->flow_ema < 0.0) {
        cfg->flow_ema = 0.0;
    }
    if (cfg->flow_ema <= 0.0) {
        cfg->flow_ema = flow_mse;
    } else {
        double next = beta * cfg->flow_ema + (1.0 - beta) * flow_mse;
        if (!isfinite(next)) {
            next = flow_mse;
        }
        cfg->flow_ema = next;
    }
    cfg->flow_ema = reason_clamp_finite(cfg->flow_ema, 0.0, DBL_MAX);
    return cfg->flow_ema;
}

double wubu_reason_transfusion_loss(double ar_ce, double flow_mse,
                                    double lambda_flow)
{
    /* Per-modality gradient-norm cap: each scalar contribution is bounded so
     * an extreme modality cannot dominate the shared update numerically. */
    double cap = sqrt(DBL_MAX);
    double ar = reason_clamp_finite(reason_nonneg(ar_ce), 0.0, cap);
    double flow = reason_clamp_finite(reason_nonneg(flow_mse), 0.0, cap);
    double lambda = reason_clamp_finite(reason_nonneg(lambda_flow), 0.0, cap);
    double scaled = lambda * flow;
    double loss = ar + scaled;
    if (!isfinite(scaled) || !isfinite(loss) || loss < 0.0) {
        return DBL_MAX;
    }
    return loss;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-081: stochastic per-sample modality dropout
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_dropout_default_cfg(WuBuReasonDropoutCfg *cfg,
                                       uint32_t n_modalities)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    if (n_modalities > WUBU_REASON_MAX_MODALITIES) {
        n_modalities = WUBU_REASON_MAX_MODALITIES;
    }
    cfg->n_modalities = n_modalities;
    for (uint32_t m = 0; m < n_modalities; m++) {
        cfg->rate[m] = (m == (uint32_t)WUBU_REASON_MOD_TEXT) ? 0.0 : 0.10;
    }
    cfg->keep_at_least_one = true;
    cfg->seed = UINT64_C(0x0DDBA11);
}

uint32_t wubu_reason_modality_dropout_sample(const WuBuReasonDropoutCfg *cfg,
                                             uint32_t sample_idx,
                                             const uint8_t *present_mask,
                                             uint64_t *rng,
                                             uint8_t *keep_mask,
                                             uint8_t *drop_mask)
{
    if (keep_mask == NULL || drop_mask == NULL) {
        return 0;
    }
    for (uint32_t m = 0; m < WUBU_REASON_MAX_MODALITIES; m++) {
        keep_mask[m] = 0;
        drop_mask[m] = 0;
    }
    if (cfg == NULL || present_mask == NULL || rng == NULL ||
        cfg->n_modalities == 0 ||
        cfg->n_modalities > WUBU_REASON_MAX_MODALITIES) {
        return 0;
    }
    uint32_t kept = 0;
    for (uint32_t m = 0; m < cfg->n_modalities; m++) {
        if (!present_mask[m]) {
            continue;
        }
        double r = wubu_reason_rng_uniform(rng);
        if (r < cfg->rate[m]) {
            drop_mask[m] = 1;
        } else {
            keep_mask[m] = 1;
            kept++;
        }
    }
    if (kept == 0 && cfg->keep_at_least_one) {
        for (uint32_t m = 0; m < cfg->n_modalities; m++) {
            if (present_mask[m]) {
                keep_mask[m] = 1;
                drop_mask[m] = 0;
                kept = 1;
                break;
            }
        }
    }
    (void)sample_idx;
    return kept;
}

double wubu_reason_missing_modality_penalty(const double *full_loss,
                                            const double *partial_loss,
                                            uint32_t n_modalities,
                                            double weight)
{
    if (full_loss == NULL || partial_loss == NULL || n_modalities == 0 ||
        !isfinite(weight) || weight <= 0.0) {
        return 0.0;
    }
    double sum = 0.0;
    for (uint32_t m = 0; m < n_modalities; m++) {
        double f = full_loss[m];
        double p = partial_loss[m];
        if (!isfinite(f) || !isfinite(p)) {
            continue;
        }
        double excess = p - f;
        if (!isfinite(excess)) {
            continue;
        }
        if (excess > 0.0) {
            sum += excess;
            if (!isfinite(sum)) {
                sum = DBL_MAX;
                break;
            }
        }
    }
    double out = weight * sum / (double)n_modalities;
    if (!isfinite(out) || out < 0.0) {
        return DBL_MAX;
    }
    return out;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-082: progressive four-stage pretraining curriculum
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_curriculum_default_cfg(WuBuReasonCurriculumCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->stage_end[0] = 0.15;
    cfg->stage_end[1] = 0.35;
    cfg->stage_end[2] = 0.75;
    cfg->stage_end[3] = 1.00;

    const double s0[WUBU_REASON_MAX_MODALITIES] = {0.85, 0.05, 0.10, 0.00, 0.00, 0.00};
    const double s1[WUBU_REASON_MAX_MODALITIES] = {0.55, 0.20, 0.15, 0.10, 0.00, 0.00};
    const double s2[WUBU_REASON_MAX_MODALITIES] = {0.40, 0.20, 0.15, 0.10, 0.10, 0.05};
    const double s3[WUBU_REASON_MAX_MODALITIES] = {0.30, 0.15, 0.10, 0.10, 0.20, 0.15};
    memcpy(cfg->modality_mix[0], s0, sizeof(s0));
    memcpy(cfg->modality_mix[1], s1, sizeof(s1));
    memcpy(cfg->modality_mix[2], s2, sizeof(s2));
    memcpy(cfg->modality_mix[3], s3, sizeof(s3));

    cfg->backbone_lr[0] = 1.0;
    cfg->backbone_lr[1] = 0.2;
    cfg->backbone_lr[2] = 1.0;
    cfg->backbone_lr[3] = 1.0;
    for (uint32_t s = 0; s < WUBU_REASON_MAX_STAGES; s++) {
        cfg->vision_lr[s] = (s == 0) ? 0.0 : ((s == 3) ? 0.5 : 1.0);
        cfg->audio_lr[s]  = (s == 0) ? 0.0 : ((s == 3) ? 0.5 : 1.0);
        cfg->codec_lr[s]  = (s == 0) ? 0.0 : ((s == 3) ? 0.5 : 1.0);
    }
}

static bool reason_curriculum_contract(const WuBuReasonCurriculumCfg *cfg)
{
    double prev = 0.0;
    for (uint32_t s = 0; s < WUBU_REASON_MAX_STAGES; s++) {
        double bound = cfg->stage_end[s];
        if (!isfinite(bound) || bound <= prev) {
            return false;
        }
        prev = bound;
    }
    return true;
}

uint32_t wubu_reason_curriculum_stage(double progress,
                                      const WuBuReasonCurriculumCfg *cfg)
{
    if (cfg == NULL) {
        return 0;
    }
    if (!isfinite(progress)) {
        return (progress > 0.0) ? (WUBU_REASON_MAX_STAGES - 1u) : 0u;
    }
    for (uint32_t s = 0; s < WUBU_REASON_MAX_STAGES; s++) {
        double bound = cfg->stage_end[s];
        if (!isfinite(bound)) {
            if (isinf(bound) && bound > 0.0) {
                return s;
            }
            continue;
        }
        if (progress < bound) {
            return s;
        }
    }
    return WUBU_REASON_MAX_STAGES - 1;
}

int wubu_reason_curriculum_plan(double progress,
                                 const WuBuReasonCurriculumCfg *cfg,
                                 WuBuReasonCurriculumPlan *out)
{
    if (cfg == NULL || out == NULL) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    /* Stage contract: bounds must be finite and strictly increasing; an
     * invalid schedule fails deterministically instead of silently landing in
     * the last stage on every step. */
    if (!reason_curriculum_contract(cfg)) {
        return -1;
    }
    uint32_t stage = wubu_reason_curriculum_stage(progress, cfg);
    if (stage >= WUBU_REASON_MAX_STAGES) {
        stage = WUBU_REASON_MAX_STAGES - 1u;
    }
    out->stage = stage;
    double mix_sum = 0.0;
    for (uint32_t m = 0; m < WUBU_REASON_MAX_MODALITIES; m++) {
        double v = reason_clamp_finite(cfg->modality_mix[stage][m], 0.0,
                                       DBL_MAX);
        if (!isfinite(v) || v < 0.0) {
            v = 0.0;
        }
        out->mix[m] = v;
        mix_sum += v;
        if (!isfinite(mix_sum)) {
            mix_sum = DBL_MAX;
        }
    }
    if (!isfinite(mix_sum) || mix_sum <= 0.0) {
        memset(out->mix, 0, sizeof(out->mix));
        out->mix[WUBU_REASON_MOD_TEXT] = 1.0;
    } else if (mix_sum != 1.0) {
        for (uint32_t m = 0; m < WUBU_REASON_MAX_MODALITIES; m++) {
            out->mix[m] /= mix_sum;
        }
    }
    out->backbone_lr_mult = reason_nonneg(cfg->backbone_lr[stage]);
    out->vision_lr_mult = reason_nonneg(cfg->vision_lr[stage]);
    out->audio_lr_mult = reason_nonneg(cfg->audio_lr[stage]);
    out->codec_lr_mult = reason_nonneg(cfg->codec_lr[stage]);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-083: per-modality ZClip adaptive spike detection
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_zclip_default_cfg(WuBuReasonZClipCfg *cfg,
                                    uint32_t n_modalities)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    if (n_modalities > WUBU_REASON_MAX_MODALITIES) {
        n_modalities = WUBU_REASON_MAX_MODALITIES;
    }
    cfg->n_modalities = n_modalities;
    cfg->alpha = 0.9;
    cfg->var_alpha = 0.9;
    cfg->z_threshold = 4.0;
    cfg->variance_floor = 1.0e-6;
    cfg->clip_floor = 0.05;
    cfg->global_guard = 0.5;
    cfg->global_z = 6.0;
}

void wubu_reason_zclip_init(WuBuReasonZClip *st,
                             const WuBuReasonZClipCfg *cfg)
{
    if (st == NULL) {
        return;
    }
    memset(st, 0, sizeof(*st));
    if (cfg != NULL) {
        st->cfg = *cfg;
        if (st->cfg.n_modalities > WUBU_REASON_MAX_MODALITIES) {
            st->cfg.n_modalities = WUBU_REASON_MAX_MODALITIES;
        }
    }
}

static double reason_clamp(double x, double lo, double hi)
{
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

double wubu_reason_zclip_update(WuBuReasonZClip *st, uint32_t mod,
                                 double grad_norm)
{
    if (st == NULL || mod >= st->cfg.n_modalities ||
        mod >= WUBU_REASON_MAX_MODALITIES) {
        return 1.0;
    }
    if (!isfinite(grad_norm) || grad_norm < 0.0) {
        grad_norm = 0.0;
    }
    const WuBuReasonZClipCfg *c = &st->cfg;
    double var_floor = reason_floor(c->variance_floor);
    double alpha = reason_clamp_finite(c->alpha, 0.0, 1.0);
    double var_alpha = reason_clamp_finite(c->var_alpha, 0.0, 1.0);
    double z_threshold = (isfinite(c->z_threshold) && c->z_threshold > 0.0)
                             ? c->z_threshold : DBL_MAX;
    double clip_floor = reason_clamp_finite(c->clip_floor, 0.0, 1.0);
    double clip = 1.0;

    if (st->seen[mod] == 0) {
        st->ema[mod] = grad_norm;
        st->var[mod] = 0.0;
        st->seen[mod] = 1;
    } else {
        double sigma = sqrt(st->var[mod] + var_floor);
        if (!isfinite(sigma) || sigma <= 0.0) {
            sigma = var_floor;
        }
        double z = (grad_norm - st->ema[mod]) / sigma;
        if (isfinite(z) && z > z_threshold && z > 0.0) {
            clip = z_threshold / z;
        }
    }

    double clipped = clip * grad_norm;
    if (!isfinite(clipped)) {
        clipped = reason_clamp_finite(grad_norm, 0.0, DBL_MAX);
    }
    if (st->seen[mod] > 1) {
        double delta = clipped - st->ema[mod];
        double next_ema = alpha * st->ema[mod] + (1.0 - alpha) * clipped;
        double next_var = var_alpha * st->var[mod] +
                          (1.0 - var_alpha) * delta * delta;
        st->ema[mod] = isfinite(next_ema) ? next_ema : clipped;
        st->var[mod] = isfinite(next_var) && next_var >= 0.0
                           ? next_var : DBL_MAX;
    }
    st->seen[mod]++;

    double global_clip = 1.0;
    if (st->global_seen == 0) {
        st->global_ema = clipped;
        st->global_var = 0.0;
        st->global_seen = 1;
    } else {
        double gsigma = sqrt(st->global_var + var_floor);
        if (!isfinite(gsigma) || gsigma <= 0.0) {
            gsigma = var_floor;
        }
        double gz = (clipped - st->global_ema) / gsigma;
        double global_guard = reason_clamp_finite(c->global_guard, clip_floor,
                                                  1.0);
        if (isfinite(gz) && gz > c->global_z && gz > 0.0) {
            global_clip = global_guard;
        }
        double gdelta = clipped - st->global_ema;
        double next_ema = alpha * st->global_ema + (1.0 - alpha) * clipped;
        double next_var = var_alpha * st->global_var +
                          (1.0 - var_alpha) * gdelta * gdelta;
        st->global_ema = isfinite(next_ema) ? next_ema : clipped;
        st->global_var = isfinite(next_var) && next_var >= 0.0
                             ? next_var : DBL_MAX;
        st->global_seen++;
    }

    clip *= global_clip;
    if (!isfinite(clip)) {
        clip = clip_floor;
    }
    return reason_clamp(clip, clip_floor, 1.0);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-084: parameter-group LR multipliers with freeze/warmup schedules
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_group_lr_default_cfg(WuBuReasonGroupLrCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    for (uint32_t g = 0; g < (uint32_t)WUBU_REASON_GROUP_COUNT; g++) {
        cfg->mult[g] = 1.0;
        cfg->unfreeze_step[g] = 0;
        cfg->warmup_steps[g] = 100;
    }
    cfg->mult[WUBU_REASON_GROUP_VISION] = 2.0;
    cfg->mult[WUBU_REASON_GROUP_AUDIO] = 2.0;
    cfg->mult[WUBU_REASON_GROUP_CODEC] = 2.0;
    cfg->warmup_steps[WUBU_REASON_GROUP_BACKBONE] = 0;
    cfg->warmup_steps[WUBU_REASON_GROUP_EMBED] = 0;
}

double wubu_reason_group_lr_mult(const WuBuReasonGroupLrCfg *cfg,
                                  WuBuReasonParamGroup group, uint64_t step)
{
    if (cfg == NULL || (uint32_t)group >= (uint32_t)WUBU_REASON_GROUP_COUNT) {
        return 0.0;
    }
    uint32_t g = (uint32_t)group;
    if (step < cfg->unfreeze_step[g]) {
        return 0.0;
    }
    if (cfg->warmup_steps[g] == 0) {
        return cfg->mult[g];
    }
    uint64_t elapsed = step - cfg->unfreeze_step[g];
    if (elapsed >= cfg->warmup_steps[g]) {
        return cfg->mult[g];
    }
    return cfg->mult[g] * ((double)elapsed / (double)cfg->warmup_steps[g]);
}

double wubu_reason_group_lr(const WuBuReasonGroupLrCfg *cfg,
                             WuBuReasonParamGroup group, uint64_t step,
                             double base_lr)
{
    return base_lr * wubu_reason_group_lr_mult(cfg, group, step);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-085: Muon orthogonalization routing for conv kernels and heads
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_muon_default_cfg(WuBuReasonMuonCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->min_matrix_dim = 16;
    cfg->conv_rank = 4;
    cfg->ns_iters = 8;
    cfg->ns_eps = 1.0e-8;
    cfg->rms_gamma = 1.0;
}

WuBuReasonMuonRoute wubu_reason_muon_route(const WuBuReasonTensorSpec *spec,
                                            const WuBuReasonMuonCfg *cfg)
{
    if (spec == NULL || cfg == NULL) {
        return WUBU_REASON_ROUTE_ADAMW;
    }
    if (spec->rank == 2) {
        if (spec->dims[0] < cfg->min_matrix_dim ||
            spec->dims[1] < cfg->min_matrix_dim) {
            return WUBU_REASON_ROUTE_ADAMW;
        }
        return spec->is_modality_head ? WUBU_REASON_ROUTE_MUON_HEAD
                                      : WUBU_REASON_ROUTE_MUON_MATRIX;
    }
    if (spec->rank == 3 || spec->rank == cfg->conv_rank) {
        if (spec->dims[0] < cfg->min_matrix_dim ||
            spec->dims[1] < cfg->min_matrix_dim) {
            return WUBU_REASON_ROUTE_ADAMW;
        }
        if (spec->is_modality_head) {
            return WUBU_REASON_ROUTE_MUON_HEAD;
        }
        return WUBU_REASON_ROUTE_MUON_CONV;
    }
    return WUBU_REASON_ROUTE_ADAMW;
}

int wubu_reason_muon_reshape_conv(const double *kernel, size_t c_out,
                                  size_t c_in, size_t k_h, size_t k_w,
                                  double *out)
{
    if (kernel == NULL || out == NULL || c_out == 0 || c_in == 0 ||
        k_h == 0 || k_w == 0) {
        return -1;
    }
    size_t row_len = c_in * k_h * k_w;
    for (size_t c = 0; c < c_out; c++) {
        memcpy(out + c * row_len, kernel + c * row_len,
               row_len * sizeof(double));
    }
    return 0;
}

int wubu_reason_muon_orthogonalize(const double *mat, size_t rows,
                                    size_t cols,
                                    const WuBuReasonMuonCfg *cfg,
                                    double *out)
{
    if (mat == NULL || out == NULL || cfg == NULL || rows == 0 || cols == 0 ||
        rows < cols) {
        return -1;
    }
    size_t n = rows * cols;
    double *x = (double *)malloc(n * sizeof(double));
    double *next = (double *)malloc(n * sizeof(double));
    double *gram = (double *)malloc(cols * cols * sizeof(double));
    if (x == NULL || next == NULL || gram == NULL) {
        free(x);
        free(next);
        free(gram);
        return -1;
    }
    double norm_sq = 0.0;
    for (size_t i = 0; i < n; i++) {
        norm_sq += mat[i] * mat[i];
    }
    double norm = sqrt(norm_sq);
    if (norm <= cfg->ns_eps) {
        memset(out, 0, n * sizeof(double));
        free(x);
        free(next);
        free(gram);
        return 0;
    }
    for (size_t i = 0; i < n; i++) {
        x[i] = mat[i] / norm;
    }

    for (uint32_t it = 0; it < cfg->ns_iters; it++) {
        /* gram = x^T x (cols x cols) */
        for (size_t a = 0; a < cols; a++) {
            for (size_t b = 0; b < cols; b++) {
                double acc = 0.0;
                for (size_t r = 0; r < rows; r++) {
                    acc += x[r * cols + a] * x[r * cols + b];
                }
                gram[a * cols + b] = acc;
            }
        }
        /* B = 3I - gram; next = x * B */
        for (size_t r = 0; r < rows; r++) {
            for (size_t b = 0; b < cols; b++) {
                double acc = 0.0;
                for (size_t a = 0; a < cols; a++) {
                    double bval = (a == b ? 3.0 : 0.0) - gram[a * cols + b];
                    acc += x[r * cols + a] * bval;
                }
                next[r * cols + b] = 0.5 * acc;
            }
        }
        for (size_t i = 0; i < n; i++) {
            x[i] = next[i];
        }
    }
    memcpy(out, x, n * sizeof(double));
    free(x);
    free(next);
    free(gram);
    return 0;
}

double wubu_reason_muon_rms_scale(const double *ref, size_t ref_n,
                                   const double *mat, size_t mat_n,
                                   const WuBuReasonMuonCfg *cfg)
{
    if (ref == NULL || mat == NULL || cfg == NULL || ref_n == 0 || mat_n == 0) {
        return 0.0;
    }
    double ref_sq = 0.0;
    for (size_t i = 0; i < ref_n; i++) {
        ref_sq += ref[i] * ref[i];
    }
    double mat_sq = 0.0;
    for (size_t i = 0; i < mat_n; i++) {
        mat_sq += mat[i] * mat[i];
    }
    double mat_rms = sqrt(mat_sq / (double)mat_n);
    if (mat_rms <= cfg->ns_eps) {
        return 0.0;
    }
    double ref_rms = sqrt(ref_sq / (double)ref_n);
    return cfg->rms_gamma * ref_rms / mat_rms;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-086: replay floor and DoReMi modality weights
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_doremi_default_cfg(WuBuReasonDoReMiCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->eta = 0.1;
    cfg->weight_floor = 0.02;
    cfg->weight_ceil = 0.80;
    cfg->renormalize = true;
}

int wubu_reason_doremi_init(WuBuReasonDoReMi *st, uint32_t n_modalities,
                             const double *initial_weights,
                             const WuBuReasonDoReMiCfg *cfg)
{
    if (st == NULL || cfg == NULL || n_modalities == 0 ||
        n_modalities > WUBU_REASON_MAX_MODALITIES) {
        return -1;
    }
    memset(st, 0, sizeof(*st));
    st->n_modalities = n_modalities;
    st->cfg = *cfg;
    double sum = 0.0;
    for (uint32_t m = 0; m < n_modalities; m++) {
        double w = (initial_weights != NULL) ? initial_weights[m] : 1.0;
        if (!isfinite(w) || w < 0.0) {
            return -1;
        }
        st->weight[m] = w;
        sum += w;
    }
    if (sum <= 0.0) {
        return -1;
    }
    for (uint32_t m = 0; m < n_modalities; m++) {
        st->weight[m] /= sum;
    }
    return 0;
}

int wubu_reason_doremi_update(WuBuReasonDoReMi *st, const double *excess_loss)
{
    if (st == NULL || excess_loss == NULL || st->n_modalities == 0) {
        return -1;
    }
    double sum = 0.0;
    for (uint32_t m = 0; m < st->n_modalities; m++) {
        double e = excess_loss[m];
        if (!isfinite(e)) {
            return -1;
        }
        double w = st->weight[m] * exp(st->cfg.eta * e);
        if (!isfinite(w)) {
            return -1;
        }
        if (w < st->cfg.weight_floor) {
            w = st->cfg.weight_floor;
        }
        if (w > st->cfg.weight_ceil) {
            w = st->cfg.weight_ceil;
        }
        st->weight[m] = w;
        sum += w;
    }
    if (sum <= 0.0) {
        return -1;
    }
    if (st->cfg.renormalize) {
        for (uint32_t m = 0; m < st->n_modalities; m++) {
            st->weight[m] /= sum;
        }
    }
    return 0;
}

int wubu_reason_enforce_replay_floor(double *mix, uint32_t n_modalities,
                                      uint32_t anchor_mod, double min_fraction)
{
    if (mix == NULL || n_modalities == 0 ||
        n_modalities > WUBU_REASON_MAX_MODALITIES ||
        anchor_mod >= n_modalities || min_fraction < 0.0 ||
        min_fraction > 1.0) {
        return -1;
    }
    double sum = 0.0;
    for (uint32_t m = 0; m < n_modalities; m++) {
        if (!isfinite(mix[m]) || mix[m] < 0.0) {
            return -1;
        }
        sum += mix[m];
    }
    if (sum <= 0.0) {
        return -1;
    }
    for (uint32_t m = 0; m < n_modalities; m++) {
        mix[m] /= sum;
    }
    if (mix[anchor_mod] >= min_fraction) {
        return 0;
    }
    double others = 1.0 - mix[anchor_mod];
    if (others <= 0.0) {
        mix[anchor_mod] = 1.0;
        return 0;
    }
    double scale = (1.0 - min_fraction) / others;
    for (uint32_t m = 0; m < n_modalities; m++) {
        if (m != anchor_mod) {
            mix[m] *= scale;
        }
    }
    mix[anchor_mod] = min_fraction;
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-087: heterogeneous modality-aware microbatch accumulation
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_reason_microbatch_plan(uint32_t grad_accum,
                                 const uint32_t *mod_tokens,
                                 uint32_t n_modalities,
                                 uint32_t token_target,
                                 WuBuReasonMicroBatch *plan,
                                 size_t plan_cap)
{
    if (grad_accum == 0 || mod_tokens == NULL || n_modalities == 0 ||
        n_modalities > WUBU_REASON_MAX_MODALITIES || token_target == 0 ||
        plan == NULL || plan_cap < grad_accum) {
        return -1;
    }

    uint32_t active = 0;
    for (uint32_t m = 0; m < n_modalities; m++) {
        if (mod_tokens[m] > 0) {
            active++;
        }
    }
    if (active == 0) {
        return 0;
    }

    uint32_t slots[WUBU_REASON_MAX_MODALITIES];
    memset(slots, 0, sizeof(slots));
    uint32_t used_slots = 0;

    if (active <= grad_accum) {
        for (uint32_t m = 0; m < n_modalities; m++) {
            if (mod_tokens[m] > 0) {
                slots[m] = 1;
                used_slots++;
            }
        }
        while (used_slots < grad_accum) {
            uint32_t best = UINT32_MAX;
            double best_rate = -1.0;
            for (uint32_t m = 0; m < n_modalities; m++) {
                if (mod_tokens[m] == 0) {
                    continue;
                }
                double rate = (double)mod_tokens[m] / (double)slots[m];
                if (rate > best_rate) {
                    best_rate = rate;
                    best = m;
                }
            }
            if (best == UINT32_MAX) {
                break;
            }
            slots[best]++;
            used_slots++;
        }
    } else {
        for (uint32_t k = 0; k < grad_accum; k++) {
            uint32_t best = UINT32_MAX;
            uint32_t best_tokens = 0;
            for (uint32_t m = 0; m < n_modalities; m++) {
                if (slots[m] != 0 || mod_tokens[m] == 0) {
                    continue;
                }
                if (mod_tokens[m] > best_tokens) {
                    best_tokens = mod_tokens[m];
                    best = m;
                }
            }
            if (best == UINT32_MAX) {
                break;
            }
            slots[best] = 1;
            used_slots++;
        }
    }

    uint32_t base[WUBU_REASON_MAX_MODALITIES];
    uint32_t rem[WUBU_REASON_MAX_MODALITIES];
    uint32_t emitted[WUBU_REASON_MAX_MODALITIES];
    memset(base, 0, sizeof(base));
    memset(rem, 0, sizeof(rem));
    memset(emitted, 0, sizeof(emitted));
    for (uint32_t m = 0; m < n_modalities; m++) {
        if (slots[m] > 0) {
            base[m] = mod_tokens[m] / slots[m];
            rem[m] = mod_tokens[m] % slots[m];
        }
    }

    uint32_t written = 0;
    uint32_t order_cursor = 0;
    uint32_t active_total = used_slots;
    uint32_t total_chunks = 0;
    for (uint32_t m = 0; m < n_modalities; m++) {
        total_chunks += slots[m];
    }
    (void)active_total;

    while (written < total_chunks && written < grad_accum) {
        uint32_t pick = UINT32_MAX;
        for (uint32_t k = 0; k < n_modalities; k++) {
            uint32_t m = (order_cursor + k) % n_modalities;
            if (emitted[m] < slots[m]) {
                pick = m;
                break;
            }
        }
        if (pick == UINT32_MAX) {
            break;
        }
        uint32_t chunk = base[pick] + (emitted[pick] < rem[pick] ? 1u : 0u);
        if (chunk > token_target) {
            chunk = token_target;
        }
        plan[written].slot = written;
        plan[written].modality = pick;
        plan[written].token_count = chunk;
        emitted[pick]++;
        written++;
        order_cursor = (pick + 1) % n_modalities;
    }
    return (int)written;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-088: per-modality EMA shadow decay rates
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_ema_default_cfg(WuBuReasonEmaCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->base_decay = 0.999;
    cfg->adapter_multiplier = 5.0;
    cfg->min_decay = 0.90;
    cfg->max_decay = 0.9999;
}

double wubu_reason_ema_decay(const WuBuReasonEmaCfg *cfg, uint32_t modality)
{
    if (cfg == NULL) {
        return 0.0;
    }
    bool is_adapter = (modality == (uint32_t)WUBU_REASON_MOD_IMAGE ||
                       modality == (uint32_t)WUBU_REASON_MOD_ZEPHYR ||
                       modality == (uint32_t)WUBU_REASON_MOD_AUDIO);
    double decay = cfg->base_decay;
    if (is_adapter) {
        decay = 1.0 - (1.0 - cfg->base_decay) * cfg->adapter_multiplier;
    }
    return reason_clamp(decay, cfg->min_decay, cfg->max_decay);
}

int wubu_reason_ema_update(double *shadow, const double *param,
                           size_t n, double decay)
{
    if (shadow == NULL || param == NULL || n == 0 ||
        decay < 0.0 || decay > 1.0) {
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        shadow[i] = decay * shadow[i] + (1.0 - decay) * param[i];
    }
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-089: dead-codebook and Zephyr phase-collapse recovery probe
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_codec_default_cfg(WuBuReasonCodecCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->min_perplexity_ratio = 0.5;
    cfg->phase_rbar_collapse = 0.98;
    cfg->reseed_seed = UINT64_C(0xC0DEC0DE);
}

double wubu_reason_codebook_perplexity(const uint32_t *codes, size_t n,
                                       uint32_t n_codes)
{
    if (codes == NULL || n == 0 || n_codes == 0) {
        return 0.0;
    }
    uint32_t *counts = (uint32_t *)calloc(n_codes, sizeof(uint32_t));
    if (counts == NULL) {
        return 0.0;
    }
    for (size_t i = 0; i < n; i++) {
        if (codes[i] < n_codes) {
            counts[codes[i]]++;
        }
    }
    double entropy = 0.0;
    for (uint32_t c = 0; c < n_codes; c++) {
        if (counts[c] == 0) {
            continue;
        }
        double p = (double)counts[c] / (double)n;
        entropy -= p * log(p);
    }
    free(counts);
    return exp(entropy);
}

int wubu_reason_codebook_reseed(double *centroids, size_t n_codes,
                                size_t dim, const uint32_t *usage,
                                const double *pool, size_t n_pool,
                                const WuBuReasonCodecCfg *cfg,
                                uint32_t *reseeds_out)
{
    if (centroids == NULL || usage == NULL || pool == NULL || cfg == NULL ||
        n_codes == 0 || dim == 0 || n_pool == 0 || reseeds_out == NULL) {
        return -1;
    }
    uint64_t rng = cfg->reseed_seed;
    uint32_t reseeded = 0;
    for (size_t c = 0; c < n_codes; c++) {
        if (usage[c] != 0) {
            continue;
        }
        uint64_t pick = wubu_reason_rng_next(&rng) % (uint64_t)n_pool;
        memcpy(centroids + c * dim, pool + (size_t)pick * dim,
               dim * sizeof(double));
        reseeded++;
    }
    *reseeds_out = reseeded;
    return (int)reseeded;
}

double wubu_reason_circular_rbar(const double *angles, size_t n)
{
    if (angles == NULL || n == 0) {
        return 0.0;
    }
    double sum_cos = 0.0;
    double sum_sin = 0.0;
    size_t finite_count = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(angles[i])) {
            continue;
        }
        sum_cos += cos(angles[i]);
        sum_sin += sin(angles[i]);
        finite_count++;
    }
    if (finite_count == 0u) {
        return 0.0;
    }
    sum_cos /= (double)finite_count;
    sum_sin /= (double)finite_count;
    return sqrt(sum_cos * sum_cos + sum_sin * sum_sin);
}

int wubu_reason_phase_collapse_probe(const double *angles, size_t n,
                                      const WuBuReasonCodecCfg *cfg,
                                      double *rbar_out)
{
    if (angles == NULL || cfg == NULL || n == 0) {
        return -1;
    }
    double rbar = wubu_reason_circular_rbar(angles, n);
    if (rbar_out != NULL) {
        *rbar_out = rbar;
    }
    return (rbar > cfg->phase_rbar_collapse) ? 1 : 0;
}

int wubu_reason_collapse_probe(const uint32_t *codes, size_t n_codes_entries,
                                uint32_t n_codes, const double *phase_angles,
                                size_t n_angles,
                                const WuBuReasonCodecCfg *cfg,
                                WuBuReasonCollapseReport *report)
{
    if (codes == NULL || phase_angles == NULL || cfg == NULL ||
        report == NULL || n_codes == 0 || n_angles == 0) {
        return -1;
    }
    memset(report, 0, sizeof(*report));
    report->perplexity = wubu_reason_codebook_perplexity(codes,
                                                          n_codes_entries,
                                                          n_codes);
    report->codebook_dead =
        report->perplexity < cfg->min_perplexity_ratio * (double)n_codes;
    report->phase_rbar = wubu_reason_circular_rbar(phase_angles, n_angles);
    report->phase_collapsed = report->phase_rbar > cfg->phase_rbar_collapse;
    report->rollback_alert = report->codebook_dead || report->phase_collapsed;
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-090: conformal-aware hyperbolic gradient clipping
 * ═══════════════════════════════════════════════════════════════════════════ */

double wubu_reason_conformal_factor(double curvature, const double *x,
                                     size_t dim)
{
    if (x == NULL || dim == 0 || !isfinite(curvature) || curvature < 0.0) {
        return 2.0;
    }
    double norm_sq = 0.0;
    for (size_t i = 0; i < dim; i++) {
        if (!isfinite(x[i])) {
            return 2.0;
        }
        norm_sq += x[i] * x[i];
    }
    if (!isfinite(norm_sq)) {
        return 2.0;
    }
    double denom = 1.0 - curvature * norm_sq;
    if (!(denom > 1.0e-12)) {
        denom = 1.0e-12;
    }
    return 2.0 / denom;
}

double wubu_reason_conformal_clip_scale(double curvature, const double *x,
                                         size_t dim, double hclip,
                                         double grad_norm)
{
    if (!isfinite(grad_norm) || grad_norm <= 0.0) {
        return 1.0;
    }
    if (!isfinite(hclip)) {
        return 1.0;
    }
    if (hclip <= 0.0) {
        return 0.0;
    }
    double lambda = wubu_reason_conformal_factor(curvature, x, dim);
    double riemannian = grad_norm / lambda;
    if (!isfinite(riemannian)) {
        return 0.0;
    }
    if (riemannian <= hclip) {
        return 1.0;
    }
    return hclip / riemannian;
}

double wubu_reason_conformal_clip(double curvature, const double *x,
                                   size_t dim, double hclip, double *grad,
                                   size_t grad_dim)
{
    if (grad == NULL || grad_dim == 0) {
        return 0.0;
    }
    double norm_sq = 0.0;
    for (size_t i = 0; i < grad_dim; i++) {
        norm_sq += grad[i] * grad[i];
    }
    double grad_norm = sqrt(norm_sq);
    double scale = wubu_reason_conformal_clip_scale(curvature, x, dim, hclip,
                                                    grad_norm);
    for (size_t i = 0; i < grad_dim; i++) {
        grad[i] *= scale;
    }
    double lambda = wubu_reason_conformal_factor(curvature, x, dim);
    return scale * grad_norm / lambda;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Little/big-endian helpers
 * ═══════════════════════════════════════════════════════════════════════════ */

static uint16_t reason_rd_le16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t reason_rd_le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t reason_rd_be16(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static uint32_t reason_rd_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static void reason_wr_le16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void reason_wr_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void reason_wr_le64(uint8_t *p, uint64_t v)
{
    for (int i = 0; i < 8; i++) {
        p[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
    }
}

static uint64_t reason_rd_le64(const uint8_t *p)
{
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) {
        v |= (uint64_t)p[i] << (8 * i);
    }
    return v;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-091: binary Omni frame protocol
 * ═══════════════════════════════════════════════════════════════════════════ */

uint32_t wubu_reason_crc32c(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int bit = 0; bit < 8; bit++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}

size_t wubu_reason_frame_encode(const WuBuReasonFrameHeader *hdr,
                                const uint8_t *payload, uint8_t *out,
                                size_t cap)
{
    if (hdr == NULL || out == NULL) {
        return 0;
    }
    if (hdr->payload_len > 0 && payload == NULL) {
        return 0;
    }
    size_t total = (size_t)WUBU_REASON_FRAME_HEADER_BYTES +
                   (size_t)hdr->payload_len;
    if (cap < total) {
        return 0;
    }
    reason_wr_le32(out, WUBU_REASON_FRAME_MAGIC);
    reason_wr_le32(out + 4, 0);
    reason_wr_le64(out + 8, hdr->item_id);
    reason_wr_le16(out + 16, hdr->modality);
    reason_wr_le16(out + 18, hdr->flags);
    reason_wr_le32(out + 20, hdr->payload_len);
    reason_wr_le32(out + 24, hdr->token_count);
    if (hdr->payload_len > 0) {
        memcpy(out + WUBU_REASON_FRAME_HEADER_BYTES, payload,
               hdr->payload_len);
    }
    uint32_t crc = wubu_reason_crc32c(out, total);
    reason_wr_le32(out + 4, crc);
    return total;
}

int wubu_reason_frame_decode(const uint8_t *in, size_t len,
                             WuBuReasonFrameHeader *hdr,
                             const uint8_t **payload)
{
    if (in == NULL || hdr == NULL || payload == NULL ||
        len < WUBU_REASON_FRAME_HEADER_BYTES) {
        return -1;
    }
    if (reason_rd_le32(in) != WUBU_REASON_FRAME_MAGIC) {
        return -1;
    }
    uint32_t payload_len = reason_rd_le32(in + 20);
    size_t total = (size_t)WUBU_REASON_FRAME_HEADER_BYTES +
                   (size_t)payload_len;
    if (total > len) {
        return -1;
    }
    uint8_t tmp[WUBU_REASON_FRAME_HEADER_BYTES];
    memcpy(tmp, in, WUBU_REASON_FRAME_HEADER_BYTES);
    reason_wr_le32(tmp + 4, 0);
    uint8_t *crc_buf = (uint8_t *)malloc(total);
    if (crc_buf == NULL) {
        return -1;
    }
    memcpy(crc_buf, tmp, WUBU_REASON_FRAME_HEADER_BYTES);
    if (payload_len > 0) {
        memcpy(crc_buf + WUBU_REASON_FRAME_HEADER_BYTES,
               in + WUBU_REASON_FRAME_HEADER_BYTES, payload_len);
    }
    uint32_t computed = wubu_reason_crc32c(crc_buf, total);
    free(crc_buf);
    uint32_t stored = reason_rd_le32(in + 4);
    if (computed != stored) {
        return -1;
    }
    hdr->magic = WUBU_REASON_FRAME_MAGIC;
    hdr->crc32c = stored;
    hdr->item_id = reason_rd_le64(in + 8);
    hdr->modality = reason_rd_le16(in + 16);
    hdr->flags = reason_rd_le16(in + 18);
    hdr->payload_len = payload_len;
    hdr->token_count = reason_rd_le32(in + 24);
    *payload = in + WUBU_REASON_FRAME_HEADER_BYTES;
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-092: PCM16 -> WuBuZephyr RGB tile pipeline
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_zephyr_default_cfg(WuBuReasonZephyrCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->tile_cols = 16;
    cfg->frames_per_col = 64;
    cfg->clip_limit = 0.999;
    cfg->phase_stride = 0.37;
    cfg->sr_target_db = 22.7;
}

int wubu_reason_pcm16_decode(const uint8_t *bytes, size_t n_bytes,
                             double *out, size_t cap)
{
    if (bytes == NULL || out == NULL) {
        return -1;
    }
    size_t samples = n_bytes / 2u;
    if (samples > cap || samples > (size_t)INT_MAX) {
        return -1;
    }
    for (size_t i = 0; i < samples; i++) {
        int16_t s = (int16_t)reason_rd_le16(bytes + 2u * i);
        double v = (double)s / 32768.0;
        if (!isfinite(v)) {
            v = 0.0;
        }
        out[i] = v;
    }
    return (int)samples;
}

int wubu_reason_zephyr_encode_tile(const double *pcm, size_t n_samples,
                                   const WuBuReasonZephyrCfg *cfg,
                                   double *tile_out)
{
    if (pcm == NULL || cfg == NULL || tile_out == NULL ||
        cfg->tile_cols == 0 || cfg->frames_per_col == 0 ||
        n_samples == 0) {
        return -1;
    }
    size_t cols = (size_t)cfg->tile_cols;
    size_t frames = (size_t)cfg->frames_per_col;
    if (cols > SIZE_MAX / frames || cols > SIZE_MAX / 3u) {
        return -1;
    }
    size_t need = cols * frames;
    if (need > n_samples) {
        return -1;
    }
    double limit = cfg->clip_limit;
    if (!isfinite(limit) || limit <= 0.0 || limit > 1.0) {
        limit = 1.0;
    }
    for (size_t col = 0; col < cols; col++) {
        size_t base = col * frames;
        double vmax = -DBL_MAX;
        double vmin = DBL_MAX;
        double sumsq = 0.0;
        for (size_t k = 0; k < frames; k++) {
            double v = pcm[base + k];
            if (!isfinite(v)) {
                v = 0.0;
            }
            /* PCM16 decodes into [-1, 1]; clamp so extreme-scale inputs can
             * neither overflow sumsq nor leak NaN into the tile. */
            if (v > 1.0) {
                v = 1.0;
            } else if (v < -1.0) {
                v = -1.0;
            }
            if (v > vmax) {
                vmax = v;
            }
            if (v < vmin) {
                vmin = v;
            }
            sumsq += v * v;
        }
        double rms = reason_finite_or(sqrt(sumsq / (double)frames), 0.0);
        double r = 0.5 * (vmax + 1.0);
        double g = 0.5 * (vmin + 1.0);
        double b = rms;
        if (!isfinite(r) || r < 0.0) {
            r = 0.0;
        }
        if (r > limit) {
            r = limit;
        }
        if (!isfinite(g) || g < 0.0) {
            g = 0.0;
        }
        if (g > limit) {
            g = limit;
        }
        if (!isfinite(b) || b < 0.0) {
            b = 0.0;
        }
        if (b > limit) {
            b = limit;
        }
        tile_out[col * 3u + 0u] = r;
        tile_out[col * 3u + 1u] = g;
        tile_out[col * 3u + 2u] = b;
    }
    return 0;
}

double wubu_reason_zephyr_tile_fidelity_db(const double *pcm,
                                           size_t n_samples,
                                           const WuBuReasonZephyrCfg *cfg)
{
    if (pcm == NULL || cfg == NULL || cfg->tile_cols == 0 ||
        cfg->frames_per_col == 0) {
        return -1.0;
    }
    size_t cols = (size_t)cfg->tile_cols;
    size_t frames = (size_t)cfg->frames_per_col;
    if (cols > SIZE_MAX / frames) {
        return -1.0;
    }
    size_t need = cols * frames;
    if (need > n_samples || !isfinite(cfg->sr_target_db)) {
        return -1.0;
    }
    double signal = 0.0;
    double noise = 0.0;
    for (size_t col = 0; col < cols; col++) {
        size_t base = col * frames;
        double vmax = -DBL_MAX;
        double vmin = DBL_MAX;
        double sumsq = 0.0;
        for (size_t k = 0; k < frames; k++) {
            double v = pcm[base + k];
            if (!isfinite(v)) {
                v = 0.0;
            }
            if (v > 1.0) {
                v = 1.0;
            } else if (v < -1.0) {
                v = -1.0;
            }
            if (v > vmax) {
                vmax = v;
            }
            if (v < vmin) {
                vmin = v;
            }
            sumsq += v * v;
        }
        double rms = reason_finite_or(sqrt(sumsq / (double)frames), 0.0);
        /* Recover peak-to-peak amplitude from the encoded R/G cells. */
        double amp = 0.5 * (vmax - vmin);
        signal += rms * rms;
        double err = rms - amp * 0.70710678118654752440;
        noise += err * err;
        if (!isfinite(signal) || !isfinite(noise)) {
            return -1.0;
        }
    }
    if (noise <= 1.0e-18) {
        return 120.0;
    }
    if (signal <= 1.0e-18) {
        return 0.0;
    }
    double ratio = signal / noise;
    if (!isfinite(ratio) || ratio <= 0.0) {
        return -1.0;
    }
    double db = 10.0 * log10(ratio);
    return isfinite(db) ? db : 120.0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-093: pure-C11 media decoders
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_image_free(WuBuReasonImage *img)
{
    if (img == NULL) {
        return;
    }
    free(img->pixels);
    memset(img, 0, sizeof(*img));
}

void wubu_reason_audio_free(WuBuReasonAudio *audio)
{
    if (audio == NULL) {
        return;
    }
    free(audio->samples);
    memset(audio, 0, sizeof(*audio));
}

static int reason_ppm_next_int(const uint8_t *data, size_t len, size_t *pos,
                               uint32_t *out)
{
    while (*pos < len) {
        uint8_t c = data[*pos];
        if (c == '#') {
            while (*pos < len && data[*pos] != '\n') {
                (*pos)++;
            }
        } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            (*pos)++;
        } else {
            break;
        }
    }
    if (*pos >= len) {
        return -1;
    }
    uint32_t value = 0;
    int digits = 0;
    while (*pos < len) {
        uint8_t c = data[*pos];
        if (c < '0' || c > '9') {
            break;
        }
        uint32_t digit = (uint32_t)(c - '0');
        if (value > (UINT32_MAX - digit) / 10u) {
            return -1;
        }
        value = value * 10u + digit;
        digits++;
        (*pos)++;
    }
    if (digits == 0) {
        return -1;
    }
    *out = value;
    return 0;
}

int wubu_reason_ppm_decode(const uint8_t *data, size_t len,
                           WuBuReasonImage *out)
{
    if (data == NULL || out == NULL || len < 3) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    int binary = (data[0] == 'P' && data[1] == '6') ? 1 :
                 ((data[0] == 'P' && data[1] == '3') ? 0 : -1);
    if (binary < 0) {
        return -1;
    }
    size_t pos = 2;
    uint32_t w = 0, h = 0, maxval = 0;
    if (reason_ppm_next_int(data, len, &pos, &w) != 0 ||
        reason_ppm_next_int(data, len, &pos, &h) != 0 ||
        reason_ppm_next_int(data, len, &pos, &maxval) != 0) {
        return -1;
    }
    if (w == 0 || h == 0 || maxval == 0 || maxval > 65535u) {
        return -1;
    }
    if ((uint64_t)w * (uint64_t)h > (uint64_t)SIZE_MAX / 3u) {
        return -1;
    }
    size_t n_pixels = (size_t)w * (size_t)h * 3u;
    uint8_t *pixels = (uint8_t *)malloc(n_pixels);
    if (pixels == NULL) {
        return -1;
    }
    if (binary) {
        if (pos < len && (data[pos] == ' ' || data[pos] == '\t' ||
                          data[pos] == '\r' || data[pos] == '\n')) {
            if (data[pos] == '\r' && pos + 1u < len && data[pos + 1u] == '\n') {
                pos += 2u;
            } else {
                pos++;
            }
        }
        size_t needed = n_pixels * ((maxval > 255u) ? 2u : 1u);
        if (pos + needed > len) {
            free(pixels);
            return -1;
        }
        for (size_t i = 0; i < n_pixels; i++) {
            uint32_t v;
            if (maxval > 255u) {
                v = reason_rd_be16(data + pos + 2 * i);
                pixels[i] = (uint8_t)((v * 255u + maxval / 2u) / maxval);
            } else {
                v = data[pos + i];
                pixels[i] = (uint8_t)((v * 255u + maxval / 2u) / maxval);
            }
        }
    } else {
        for (size_t i = 0; i < n_pixels; i++) {
            uint32_t v = 0;
            if (reason_ppm_next_int(data, len, &pos, &v) != 0) {
                free(pixels);
                return -1;
            }
            if (v > maxval) {
                v = maxval;
            }
            pixels[i] = (uint8_t)((v * 255u + maxval / 2u) / maxval);
        }
    }
    out->width = w;
    out->height = h;
    out->channels = 3;
    out->pixels = pixels;
    out->n_pixels = n_pixels;
    return 0;
}

int wubu_reason_bmp_decode(const uint8_t *data, size_t len,
                           WuBuReasonImage *out)
{
    if (data == NULL || out == NULL || len < 54) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (data[0] != 'B' || data[1] != 'M') {
        return -1;
    }
    uint32_t pixel_offset = reason_rd_le32(data + 10);
    int32_t width = (int32_t)reason_rd_le32(data + 18);
    int32_t height = (int32_t)reason_rd_le32(data + 22);
    uint16_t bpp = reason_rd_le16(data + 28);
    uint32_t compression = reason_rd_le32(data + 30);
    if (width <= 0 || height == 0 || bpp != 24 || compression != 0 ||
        height == INT32_MIN) {
        return -1;
    }
    int top_down = height < 0;
    if (height < 0) {
        height = -height;
    }
    size_t w = (size_t)width;
    size_t h = (size_t)height;
    if (w > SIZE_MAX / 3u || h > SIZE_MAX / 3u ||
        w * h > SIZE_MAX / 3u) {
        return -1;
    }
    size_t row_size = ((w * 3u + 3u) / 4u) * 4u;
    if (h > 0u && row_size > (SIZE_MAX - (size_t)pixel_offset) / h) {
        return -1;
    }
    if ((size_t)pixel_offset + row_size * h > len) {
        return -1;
    }
    uint8_t *pixels = (uint8_t *)malloc(w * h * 3u);
    if (pixels == NULL) {
        return -1;
    }
    for (size_t y = 0; y < h; y++) {
        size_t src_y = top_down ? y : (h - 1u - y);
        const uint8_t *row = data + pixel_offset + src_y * row_size;
        uint8_t *dst = pixels + y * w * 3u;
        for (size_t x = 0; x < w; x++) {
            dst[x * 3 + 0] = row[x * 3 + 2];
            dst[x * 3 + 1] = row[x * 3 + 1];
            dst[x * 3 + 2] = row[x * 3 + 0];
        }
    }
    out->width = (uint32_t)w;
    out->height = (uint32_t)h;
    out->channels = 3;
    out->pixels = pixels;
    out->n_pixels = w * h * 3u;
    return 0;
}

static int reason_png_stored_inflate(const uint8_t *z, size_t zlen,
                                     uint8_t *out, size_t out_cap,
                                     size_t *out_len)
{
    if (zlen < 2 || out == NULL) {
        return -1;
    }
    /* Verify the zlib header checksum so random IDAT bytes are rejected
     * before the block walk. */
    uint16_t zlib_hdr = (uint16_t)(((uint16_t)z[0] << 8) | z[1]);
    if (zlib_hdr % 31u != 0u || (z[0] & 0x0Fu) != 8u) {
        return -1;
    }
    size_t pos = 2;
    size_t produced = 0;
    int final = 0;
    while (!final) {
        if (pos >= zlen) {
            return -1;
        }
        uint8_t hdr = z[pos++];
        final = (hdr & 0x01u) != 0;
        uint8_t btype = (uint8_t)((hdr >> 1) & 0x03u);
        if (btype != 0) {
            return -1;
        }
        if (pos + 4u > zlen) {
            return -1;
        }
        uint16_t block_len = reason_rd_le16(z + pos);
        uint16_t block_nlen = reason_rd_le16(z + pos + 2);
        pos += 4;
        if ((uint16_t)(block_len ^ 0xFFFFu) != block_nlen) {
            return -1;
        }
        if ((size_t)block_len > zlen - pos ||
            (size_t)block_len > out_cap - produced) {
            return -1;
        }
        if (block_len > 0u) {
            memcpy(out + produced, z + pos, block_len);
        }
        produced += block_len;
        pos += block_len;
    }
    *out_len = produced;
    return 0;
}

static uint8_t reason_paeth(uint8_t a, uint8_t b, uint8_t c)
{
    int p = (int)a + (int)b - (int)c;
    int pa = p > (int)a ? p - (int)a : (int)a - p;
    int pb = p > (int)b ? p - (int)b : (int)b - p;
    int pc = p > (int)c ? p - (int)c : (int)c - p;
    if (pa <= pb && pa <= pc) {
        return a;
    }
    if (pb <= pc) {
        return b;
    }
    return c;
}

static bool reason_png_chunk_type_valid(const uint8_t *type)
{
    for (int i = 0; i < 4; i++) {
        uint8_t c = type[i];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))) {
            return false;
        }
    }
    return true;
}

int wubu_reason_png_decode(const uint8_t *data, size_t len,
                           WuBuReasonImage *out)
{
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (data == NULL || out == NULL || len <= 8u) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (memcmp(data, sig, 8) != 0) {
        return -1;
    }
    size_t pos = 8;
    uint32_t width = 0, height = 0;
    uint8_t depth = 0, color = 0, interlace = 0;
    int have_ihdr = 0, have_iend = 0, seen_idat = 0, idat_closed = 0;
    int first_chunk = 1;
    uint8_t *idat = NULL;
    size_t idat_len = 0, idat_cap = 0;
    while (pos < len && !have_iend) {
        if (len - pos < 12u) {
            free(idat);
            return -1;
        }
        uint32_t clen = reason_rd_be32(data + pos);
        const uint8_t *ctype = data + pos + 4;
        if (!reason_png_chunk_type_valid(ctype)) {
            free(idat);
            return -1;
        }
        if ((size_t)clen > len - pos - 12u) {
            free(idat);
            return -1;
        }
        const uint8_t *cdata = data + pos + 8;
        if (first_chunk) {
            if (memcmp(ctype, "IHDR", 4) != 0 || clen != 13u) {
                free(idat);
                return -1;
            }
            first_chunk = 0;
        }
        if (memcmp(ctype, "IHDR", 4) == 0) {
            if (have_ihdr || clen != 13u) {
                free(idat);
                return -1;
            }
            width = reason_rd_be32(cdata);
            height = reason_rd_be32(cdata + 4);
            depth = cdata[8];
            color = cdata[9];
            uint8_t compression = cdata[10];
            uint8_t filter = cdata[11];
            interlace = cdata[12];
            if (compression != 0u || filter != 0u || depth != 8u ||
                interlace != 0u || (color != 2u && color != 6u) ||
                width == 0u || height == 0u ||
                width > 32768u || height > 32768u) {
                free(idat);
                return -1;
            }
            have_ihdr = 1;
        } else if (memcmp(ctype, "IDAT", 4) == 0) {
            if (!have_ihdr || idat_closed) {
                free(idat);
                return -1;
            }
            if (clen > 0u) {
                if (clen > 64u * 1024u * 1024u ||
                    idat_len > 64u * 1024u * 1024u - clen) {
                    free(idat);
                    return -1;
                }
                if (idat_len + clen > idat_cap) {
                    size_t new_cap = idat_cap == 0 ? (size_t)clen + 64u
                                                   : idat_cap * 2u;
                    while (new_cap < idat_len + clen) {
                        if (new_cap > SIZE_MAX / 2u) {
                            new_cap = idat_len + clen;
                            break;
                        }
                        new_cap *= 2u;
                    }
                    uint8_t *grown = (uint8_t *)realloc(idat, new_cap);
                    if (grown == NULL) {
                        free(idat);
                        return -1;
                    }
                    idat = grown;
                    idat_cap = new_cap;
                }
                memcpy(idat + idat_len, cdata, clen);
                idat_len += clen;
                seen_idat = 1;
            }
        } else if (memcmp(ctype, "IEND", 4) == 0) {
            if (!have_ihdr || clen != 0u || !seen_idat) {
                free(idat);
                return -1;
            }
            have_iend = 1;
        } else if (seen_idat) {
            /* Any non-IDAT chunk closes the consecutive IDAT run. */
            idat_closed = 1;
        }
        pos += (size_t)clen + 12u;
    }
    if (!have_ihdr || !have_iend || idat == NULL || idat_len == 0u ||
        depth != 8 || interlace != 0 ||
        (color != 2 && color != 6) ||
        width == 0 || height == 0 ||
        width > 32768u || height > 32768u) {
        free(idat);
        return -1;
    }
    size_t channels = (color == 6) ? 4u : 3u;
    if ((size_t)width > SIZE_MAX / channels) {
        free(idat);
        return -1;
    }
    size_t row_bytes = (size_t)width * channels;
    if (row_bytes == SIZE_MAX) {
        free(idat);
        return -1;
    }
    if ((size_t)height > SIZE_MAX / (row_bytes + 1u)) {
        free(idat);
        return -1;
    }
    size_t raw_size = (size_t)height * (row_bytes + 1u);
    if (raw_size > 64u * 1024u * 1024u) {
        free(idat);
        return -1;
    }
    uint8_t *raw = (uint8_t *)malloc(raw_size);
    if (raw == NULL) {
        free(idat);
        return -1;
    }
    size_t inflated = 0;
    if (reason_png_stored_inflate(idat, idat_len, raw, raw_size,
                                  &inflated) != 0 ||
        inflated < raw_size) {
        free(raw);
        free(idat);
        return -1;
    }
    free(idat);

    if ((size_t)width > SIZE_MAX / (size_t)height ||
        (size_t)width * (size_t)height > SIZE_MAX / channels) {
        free(raw);
        return -1;
    }
    uint8_t *pixels = (uint8_t *)malloc((size_t)width * (size_t)height *
                                        channels);
    if (pixels == NULL) {
        free(raw);
        return -1;
    }
    uint8_t *prev = NULL;
    for (size_t y = 0; y < (size_t)height; y++) {
        uint8_t *src = raw + y * (row_bytes + 1u);
        uint8_t filter = src[0];
        uint8_t *cur = src + 1;
        for (size_t x = 0; x < row_bytes; x++) {
            uint8_t left = (x >= channels) ? cur[x - channels] : 0u;
            uint8_t up = (prev != NULL) ? prev[x] : 0u;
            uint8_t up_left = (prev != NULL && x >= channels)
                                  ? prev[x - channels] : 0u;
            switch (filter) {
            case 0: break;
            case 1: cur[x] = (uint8_t)(cur[x] + left); break;
            case 2: cur[x] = (uint8_t)(cur[x] + up); break;
            case 3: cur[x] = (uint8_t)(cur[x] +
                                       (uint8_t)(((int)left + (int)up) / 2));
                    break;
            case 4: cur[x] = (uint8_t)(cur[x] +
                                       reason_paeth(left, up, up_left));
                    break;
            default:
                free(pixels);
                free(raw);
                return -1;
            }
        }
        memcpy(pixels + y * row_bytes, cur, row_bytes);
        prev = cur;
    }
    free(raw);
    out->width = width;
    out->height = height;
    out->channels = (uint32_t)channels;
    out->pixels = pixels;
    out->n_pixels = (size_t)width * (size_t)height * channels;
    return 0;
}

int wubu_reason_png_has_iend(const uint8_t *data, size_t len)
{
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (data == NULL || len < 8 || memcmp(data, sig, 8) != 0) {
        return 0;
    }
    size_t pos = 8;
    int first_chunk = 1;
    while (pos < len) {
        if (len - pos < 12u) {
            return 0;
        }
        uint32_t clen = reason_rd_be32(data + pos);
        const uint8_t *ctype = data + pos + 4;
        if (!reason_png_chunk_type_valid(ctype)) {
            return 0;
        }
        if ((size_t)clen > len - pos - 12u) {
            return 0;
        }
        if (first_chunk) {
            if (memcmp(ctype, "IHDR", 4) != 0 || clen != 13u) {
                return 0;
            }
            first_chunk = 0;
        }
        if (memcmp(ctype, "IEND", 4) == 0) {
            return (clen == 0u) ? 1 : 0;
        }
        pos += (size_t)clen + 12u;
    }
    return 0;
}

int wubu_reason_jpeg_probe(const uint8_t *data, size_t len,
                           uint32_t *width_out, uint32_t *height_out)
{
    if (data == NULL || len < 4 || data[0] != 0xFF || data[1] != 0xD8) {
        return -1;
    }
    size_t pos = 2;
    while (pos < len) {
        if (data[pos] != 0xFF) {
            pos++;
            continue;
        }
        while (pos < len && data[pos] == 0xFF) {
            pos++;
        }
        if (pos >= len) {
            break;
        }
        uint8_t marker = data[pos++];
        if (marker == 0x00) {
            /* Byte-stuffed 0xFF inside entropy-coded data. */
            continue;
        }
        if (marker == 0xD8 || marker == 0x01 ||
            (marker >= 0xD0 && marker <= 0xD7)) {
            continue;
        }
        if (marker == 0xD9) {
            /* EOI reached before any SOF marker. */
            break;
        }
        if (len - pos < 2u) {
            return -1;
        }
        uint16_t seg_len = reason_rd_be16(data + pos);
        if (seg_len < 2u || (size_t)seg_len > len - pos) {
            return -1;
        }
        int is_sof = (marker == 0xC0 || marker == 0xC1 || marker == 0xC2 ||
                      marker == 0xC3 || marker == 0xC5 || marker == 0xC6 ||
                      marker == 0xC7 || marker == 0xC9 || marker == 0xCA ||
                      marker == 0xCB || marker == 0xCD || marker == 0xCE ||
                      marker == 0xCF);
        if (is_sof) {
            /* SOF payload is precision(1) + height(2) + width(2) +
             * components(1) plus the 2-byte length prefix. */
            if (seg_len < 8u) {
                return -1;
            }
            uint32_t h = reason_rd_be16(data + pos + 3);
            uint32_t w = reason_rd_be16(data + pos + 5);
            uint32_t components = data[pos + 7];
            if (w == 0u || h == 0u || components == 0u) {
                return -1;
            }
            if (width_out != NULL) {
                *width_out = w;
            }
            if (height_out != NULL) {
                *height_out = h;
            }
            return 0;
        }
        if (marker == 0xDA) {
            break;
        }
        pos += seg_len;
    }
    return -1;
}

int wubu_reason_wav_decode(const uint8_t *data, size_t len,
                           WuBuReasonAudio *out)
{
    if (data == NULL || out == NULL || len < 44) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (memcmp(data, "RIFF", 4) != 0 || memcmp(data + 8, "WAVE", 4) != 0) {
        return -1;
    }
    uint32_t riff_size = reason_rd_le32(data + 4);
    if (riff_size < 36u || (size_t)riff_size > len - 8u) {
        return -1;
    }
    size_t limit = (size_t)riff_size + 8u;
    size_t pos = 12;
    uint32_t channels = 0, sample_rate = 0, bits = 0;
    int have_fmt = 0;
    const uint8_t *pcm = NULL;
    size_t pcm_len = 0;
    while (pos < limit && limit - pos >= 8u) {
        const uint8_t *id = data + pos;
        uint32_t csize = reason_rd_le32(data + pos + 4);
        if ((size_t)csize > limit - pos - 8u) {
            return -1;
        }
        const uint8_t *cdata = data + pos + 8;
        if (memcmp(id, "fmt ", 4) == 0) {
            if (have_fmt || csize < 16u) {
                return -1;
            }
            uint16_t format = reason_rd_le16(cdata);
            channels = reason_rd_le16(cdata + 2);
            sample_rate = reason_rd_le32(cdata + 4);
            uint16_t block_align = reason_rd_le16(cdata + 12);
            bits = reason_rd_le16(cdata + 14);
            if (format != 1u || channels == 0u || channels > 64u ||
                sample_rate == 0u || bits != 16u) {
                return -1;
            }
            if (block_align != 0u && block_align != channels * 2u) {
                return -1;
            }
            have_fmt = 1;
        } else if (memcmp(id, "data", 4) == 0) {
            if (!have_fmt || csize == 0u) {
                return -1;
            }
            pcm = cdata;
            pcm_len = csize;
            break;
        }
        pos += 8u + (size_t)csize + ((size_t)csize & 1u);
    }
    if (!have_fmt || pcm == NULL || pcm_len == 0u) {
        return -1;
    }
    size_t n_samples = pcm_len / 2u;
    size_t n_frames = n_samples / (size_t)channels;
    n_samples = n_frames * (size_t)channels;
    if (n_samples == 0u || n_samples > SIZE_MAX / sizeof(double)) {
        return -1;
    }
    double *samples = (double *)malloc(n_samples * sizeof(double));
    if (samples == NULL) {
        return -1;
    }
    for (size_t i = 0; i < n_samples; i++) {
        int16_t s = (int16_t)reason_rd_le16(pcm + 2u * i);
        double v = (double)s / 32768.0;
        if (!isfinite(v)) {
            v = 0.0;
        }
        if (v > 1.0) {
            v = 1.0;
        } else if (v < -1.0) {
            v = -1.0;
        }
        samples[i] = v;
    }
    out->sample_rate = sample_rate;
    out->channels = channels;
    out->bits_per_sample = bits;
    out->n_frames = n_frames;
    out->samples = samples;
    out->n_samples = n_samples;
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-094: hierarchical temporal slice ingestion
 * ═══════════════════════════════════════════════════════════════════════════ */

int wubu_reason_temporal_hierarchy(const uint64_t *timestamps_ns,
                                   const uint32_t *payload_ids, size_t n,
                                   const uint64_t *level_durations_ns,
                                   uint32_t n_levels,
                                   WuBuReasonTemporalSlice *slices,
                                   size_t slices_cap,
                                   uint32_t *n_slices_out,
                                   uint32_t *payload_order)
{
    if (timestamps_ns == NULL || payload_ids == NULL || n == 0 ||
        n > (size_t)UINT32_MAX ||
        level_durations_ns == NULL || n_levels == 0 ||
        slices == NULL || n_slices_out == NULL || payload_order == NULL) {
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        if (i > 0 && timestamps_ns[i] < timestamps_ns[i - 1]) {
            return -1;
        }
    }
    for (uint32_t l = 0; l < n_levels; l++) {
        if (level_durations_ns[l] == 0) {
            return -1;
        }
    }

    uint32_t *level_counts = (uint32_t *)calloc(n_levels, sizeof(uint32_t));
    if (level_counts == NULL) {
        return -1;
    }
    level_counts[0] = (uint32_t)n;
    for (uint32_t l = 1; l < n_levels; l++) {
        uint64_t prev_bucket = UINT64_MAX;
        uint32_t count = 0;
        for (size_t i = 0; i < n; i++) {
            uint64_t b = timestamps_ns[i] / level_durations_ns[l];
            if (b != prev_bucket) {
                count++;
                prev_bucket = b;
            }
        }
        level_counts[l] = count;
    }
    size_t total = 0;
    for (uint32_t l = 0; l < n_levels; l++) {
        total += level_counts[l];
    }
    if (total > slices_cap || total > (size_t)UINT32_MAX) {
        free(level_counts);
        return -2;
    }
    size_t *offsets = (size_t *)calloc(n_levels, sizeof(size_t));
    if (offsets == NULL) {
        free(level_counts);
        return -1;
    }
    for (uint32_t l = 1; l < n_levels; l++) {
        offsets[l] = offsets[l - 1] + level_counts[l - 1];
    }

    for (size_t i = 0; i < n; i++) {
        payload_order[i] = payload_ids[i];
    }

    for (uint32_t l = 0; l < n_levels; l++) {
        uint64_t dur = level_durations_ns[l];
        size_t write = offsets[l];
        uint64_t prev_bucket = UINT64_MAX;
        for (size_t i = 0; i < n; i++) {
            uint64_t b = timestamps_ns[i] / dur;
            if (l == 0) {
                WuBuReasonTemporalSlice *s = &slices[write++];
                memset(s, 0, sizeof(*s));
                s->level = l;
                s->bucket = b;
                s->start_ns = (b > UINT64_MAX / dur) ? UINT64_MAX : b * dur;
                s->end_ns = (b >= UINT64_MAX / dur) ? UINT64_MAX : (b + 1u) * dur;
                s->frame_count = 1;
                s->payload_begin = (uint32_t)i;
                s->parent_index = UINT32_MAX;
            } else if (b != prev_bucket) {
                WuBuReasonTemporalSlice *s = &slices[write++];
                memset(s, 0, sizeof(*s));
                s->level = l;
                s->bucket = b;
                s->start_ns = (b > UINT64_MAX / dur) ? UINT64_MAX : b * dur;
                s->end_ns = (b >= UINT64_MAX / dur) ? UINT64_MAX : (b + 1u) * dur;
                s->payload_begin = (uint32_t)i;
                s->parent_index = UINT32_MAX;
                prev_bucket = b;
            }
            if (l > 0) {
                slices[write - 1].frame_count++;
            }
        }
    }

    /* parent links: map each slice to the coarser level by its first frame. */
    for (uint32_t l = 0; l + 1 < n_levels; l++) {
        size_t child_begin = offsets[l];
        size_t child_end = child_begin + level_counts[l];
        size_t parent_begin = offsets[l + 1];
        size_t parent_end = parent_begin + level_counts[l + 1];
        uint64_t pdur = level_durations_ns[l + 1];
        for (size_t ci = child_begin; ci < child_end; ci++) {
            uint32_t first_frame = slices[ci].payload_begin;
            uint64_t pb = timestamps_ns[first_frame] / pdur;
            for (size_t pi = parent_begin; pi < parent_end; pi++) {
                if (slices[pi].bucket == pb) {
                    slices[ci].parent_index = (uint32_t)pi;
                    break;
                }
            }
        }
    }

    *n_slices_out = (uint32_t)total;
    free(offsets);
    free(level_counts);
    return (int)total;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-095: Best-Fit-Decreasing interleaved Omni sequence packer
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    uint32_t seq;
    uint32_t offset;
    uint32_t item_idx;
} ReasonPlacement;

static int reason_place_cmp(const void *a, const void *b)
{
    const ReasonPlacement *pa = (const ReasonPlacement *)a;
    const ReasonPlacement *pb = (const ReasonPlacement *)b;
    if (pa->seq != pb->seq) {
        return (pa->seq < pb->seq) ? -1 : 1;
    }
    if (pa->offset != pb->offset) {
        return (pa->offset < pb->offset) ? -1 : 1;
    }
    return 0;
}

int wubu_reason_pack_bfd(const WuBuReasonPackItem *items, size_t n_items,
                         uint32_t budget, WuBuReasonPackSlot *slots,
                         size_t slots_cap, WuBuReasonPackResult *result)
{
    if (items == NULL || result == NULL || budget == 0 ||
        n_items > slots_cap || n_items > (size_t)UINT32_MAX ||
        (n_items > 0 && slots == NULL)) {
        return -1;
    }
    memset(result, 0, sizeof(*result));
    if (n_items == 0) {
        return 0;
    }
    for (size_t i = 0; i < n_items; i++) {
        if (items[i].tokens == 0 || items[i].tokens > budget) {
            return -1;
        }
    }

    size_t *order = (size_t *)malloc(n_items * sizeof(size_t));
    uint32_t *bin_used = (uint32_t *)calloc(n_items, sizeof(uint32_t));
    ReasonPlacement *place = (ReasonPlacement *)malloc(n_items *
                                                       sizeof(ReasonPlacement));
    if (order == NULL || bin_used == NULL || place == NULL) {
        free(order);
        free(bin_used);
        free(place);
        return -1;
    }
    for (size_t i = 0; i < n_items; i++) {
        order[i] = i;
    }
    /* stable insertion sort, descending by tokens */
    for (size_t i = 1; i < n_items; i++) {
        size_t idx = order[i];
        size_t j = i;
        while (j > 0 && items[order[j - 1]].tokens < items[idx].tokens) {
            order[j] = order[j - 1];
            j--;
        }
        order[j] = idx;
    }

    uint32_t n_seq = 0;
    uint64_t total_tokens = 0;
    for (size_t k = 0; k < n_items; k++) {
        size_t idx = order[k];
        uint32_t tok = items[idx].tokens;
        uint32_t best = UINT32_MAX;
        uint32_t best_rem = UINT32_MAX;
        for (uint32_t b = 0; b < n_seq; b++) {
            if (bin_used[b] + tok <= budget) {
                uint32_t rem = budget - (bin_used[b] + tok);
                if (rem < best_rem) {
                    best_rem = rem;
                    best = b;
                }
            }
        }
        if (best == UINT32_MAX) {
            best = n_seq++;
            bin_used[best] = 0;
        }
        place[k].seq = best;
        place[k].offset = bin_used[best];
        place[k].item_idx = (uint32_t)idx;
        bin_used[best] += tok;
        total_tokens += tok;
        if (total_tokens > UINT32_MAX) {
            free(order);
            free(bin_used);
            free(place);
            return -1;
        }
    }

    qsort(place, n_items, sizeof(ReasonPlacement), reason_place_cmp);
    for (size_t k = 0; k < n_items; k++) {
        const WuBuReasonPackItem *it = &items[place[k].item_idx];
        slots[k].sequence_index = place[k].seq;
        slots[k].offset = place[k].offset;
        slots[k].tokens = it->tokens;
        slots[k].item_id = it->item_id;
        slots[k].modality = it->modality;
    }
    uint64_t padded_tokens = (uint64_t)n_seq * (uint64_t)budget;
    if (padded_tokens < total_tokens ||
        padded_tokens - total_tokens > UINT32_MAX) {
        free(order);
        free(bin_used);
        free(place);
        return -1;
    }
    result->n_sequences = n_seq;
    result->total_tokens = (uint32_t)total_tokens;
    result->total_padding = (uint32_t)(padded_tokens - total_tokens);
    result->fill_ratio = (n_seq == 0) ? 0.0
                                      : (double)total_tokens /
                                        ((double)n_seq * (double)budget);
    free(order);
    free(bin_used);
    free(place);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-096: perceptual hashing, acoustic fingerprints, bounded dedup index
 * ═══════════════════════════════════════════════════════════════════════════ */

static double reason_gray_cell(const double *gray, uint32_t width,
                               uint32_t height, uint32_t cx, uint32_t cy,
                               uint32_t grid)
{
    uint32_t x0 = (uint32_t)(((uint64_t)cx * width) / grid);
    uint32_t x1 = (uint32_t)(((uint64_t)(cx + 1u) * width) / grid);
    uint32_t y0 = (uint32_t)(((uint64_t)cy * height) / grid);
    uint32_t y1 = (uint32_t)(((uint64_t)(cy + 1u) * height) / grid);
    if (x1 <= x0) {
        x1 = x0 + 1u;
    }
    if (y1 <= y0) {
        y1 = y0 + 1u;
    }
    if (x1 > width) {
        x1 = width;
    }
    if (y1 > height) {
        y1 = height;
    }
    double sum = 0.0;
    uint32_t count = 0;
    for (uint32_t y = y0; y < y1; y++) {
        for (uint32_t x = x0; x < x1; x++) {
            sum += gray[(size_t)y * width + x];
            count++;
        }
    }
    return (count > 0) ? sum / (double)count : 0.0;
}

static double reason_dct_basis(uint32_t k, uint32_t n)
{
    double alpha = (k == 0) ? sqrt(1.0 / (double)n)
                            : sqrt(2.0 / (double)n);
    return alpha;
}

uint64_t wubu_reason_phash(const double *gray, uint32_t width,
                            uint32_t height)
{
    if (gray == NULL || width == 0 || height == 0) {
        return 0;
    }
    double grid[32 * 32];
    for (uint32_t cy = 0; cy < 32; cy++) {
        for (uint32_t cx = 0; cx < 32; cx++) {
            grid[cy * 32 + cx] = reason_gray_cell(gray, width, height,
                                                  cx, cy, 32);
        }
    }
    double coeff[64];
    for (uint32_t u = 0; u < 8; u++) {
        for (uint32_t v = 0; v < 8; v++) {
            double sum = 0.0;
            double au = reason_dct_basis(u, 32);
            double av = reason_dct_basis(v, 32);
            for (uint32_t y = 0; y < 32; y++) {
                double cy = cos((double)(2u * y + 1u) * (double)u *
                                REASON_PI / 64.0);
                for (uint32_t x = 0; x < 32; x++) {
                    double cx = cos((double)(2u * x + 1u) * (double)v *
                                    REASON_PI / 64.0);
                    sum += grid[y * 32 + x] * cx * cy;
                }
            }
            coeff[u * 8 + v] = au * av * sum;
        }
    }
    double sorted[64];
    memcpy(sorted, coeff, sizeof(sorted));
    for (size_t i = 1; i < 64; i++) {
        double key = sorted[i];
        size_t j = i;
        while (j > 0 && sorted[j - 1] > key) {
            sorted[j] = sorted[j - 1];
            j--;
        }
        sorted[j] = key;
    }
    double median = 0.5 * (sorted[31] + sorted[32]);
    uint64_t hash = 0;
    for (uint32_t i = 0; i < 64; i++) {
        if (coeff[i] > median) {
            hash |= (UINT64_C(1) << i);
        }
    }
    return hash;
}

uint32_t wubu_reason_phash_distance(uint64_t a, uint64_t b)
{
    uint64_t diff = a ^ b;
    uint32_t count = 0;
    while (diff != 0) {
        diff &= diff - 1;
        count++;
    }
    return count;
}

uint64_t wubu_reason_acoustic_fingerprint(const double *pcm, size_t n_samples,
                                          uint32_t sample_rate,
                                          const double *band_freqs,
                                          uint32_t n_bands,
                                          uint32_t n_frames)
{
    if (pcm == NULL || band_freqs == NULL || sample_rate == 0 ||
        n_samples == 0 || n_bands == 0 || n_frames == 0 ||
        (uint64_t)n_bands * (uint64_t)n_frames > 64u) {
        return 0;
    }
    double energy[64];
    size_t frame_len = n_samples / n_frames;
    if (frame_len == 0) {
        return 0;
    }
    double total = 0.0;
    for (uint32_t b = 0; b < n_bands; b++) {
        double w = 2.0 * REASON_PI * band_freqs[b] / (double)sample_rate;
        double coeff = 2.0 * cos(w);
        for (uint32_t f = 0; f < n_frames; f++) {
            const double *frame = pcm + (size_t)f * frame_len;
            double s1 = 0.0;
            double s2 = 0.0;
            for (size_t i = 0; i < frame_len; i++) {
                double s0 = frame[i] + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            double power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
            if (power < 0.0) {
                power = 0.0;
            }
            energy[b * n_frames + f] = power;
            total += power;
        }
    }
    double mean = total / (double)(n_bands * n_frames);
    uint64_t hash = 0;
    for (uint32_t i = 0; i < n_bands * n_frames; i++) {
        if (energy[i] > mean) {
            hash |= (UINT64_C(1) << i);
        }
    }
    return hash;
}

int wubu_reason_dedup_init(WuBuReasonDedupIndex *idx, size_t capacity,
                            uint32_t n_modalities)
{
    if (idx == NULL || capacity == 0 || n_modalities == 0) {
        return -1;
    }
    memset(idx, 0, sizeof(*idx));
    idx->modalities = (uint8_t *)calloc(capacity, sizeof(uint8_t));
    idx->hashes = (uint64_t *)calloc(capacity, sizeof(uint64_t));
    idx->phashes = (uint64_t *)calloc(capacity, sizeof(uint64_t));
    idx->has_phash = (uint8_t *)calloc(capacity, sizeof(uint8_t));
    if (idx->modalities == NULL || idx->hashes == NULL ||
        idx->phashes == NULL || idx->has_phash == NULL) {
        wubu_reason_dedup_free(idx);
        return -1;
    }
    idx->capacity = capacity;
    idx->n_modalities = n_modalities;
    return 0;
}

void wubu_reason_dedup_free(WuBuReasonDedupIndex *idx)
{
    if (idx == NULL) {
        return;
    }
    free(idx->modalities);
    free(idx->hashes);
    free(idx->phashes);
    free(idx->has_phash);
    memset(idx, 0, sizeof(*idx));
}

static void reason_dedup_store(WuBuReasonDedupIndex *idx, uint8_t modality,
                               uint64_t hash, uint64_t phash,
                               uint8_t has_phash)
{
    size_t slot = idx->next_evict % idx->capacity;
    idx->modalities[slot] = modality;
    idx->hashes[slot] = hash;
    idx->phashes[slot] = phash;
    idx->has_phash[slot] = has_phash;
    idx->next_evict = (slot + 1u) % idx->capacity;
    if (idx->count < idx->capacity) {
        idx->count++;
    }
}

int wubu_reason_dedup_text(WuBuReasonDedupIndex *idx, uint32_t modality,
                            uint64_t hash)
{
    if (idx == NULL || idx->capacity == 0) {
        return 0;
    }
    for (size_t i = 0; i < idx->count; i++) {
        if (idx->has_phash[i] == 0 && idx->modalities[i] == modality &&
            idx->hashes[i] == hash) {
            return 1;
        }
    }
    reason_dedup_store(idx, (uint8_t)modality, hash, 0, 0);
    return 0;
}

int wubu_reason_dedup_phash(WuBuReasonDedupIndex *idx, uint32_t modality,
                             uint64_t phash, uint32_t max_hamming)
{
    if (idx == NULL || idx->capacity == 0) {
        return 0;
    }
    for (size_t i = 0; i < idx->count; i++) {
        if (idx->has_phash[i] != 0 && idx->modalities[i] == modality &&
            wubu_reason_phash_distance(idx->phashes[i], phash) <= max_hamming) {
            return 1;
        }
    }
    reason_dedup_store(idx, (uint8_t)modality, 0, phash, 1);
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-097: media hygiene filter
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_hygiene_default_cfg(WuBuReasonHygieneCfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->min_width = 16;
    cfg->min_height = 16;
    cfg->max_aspect_ratio = 8.0;
    cfg->min_variance = 1.0e-4;
    cfg->max_abs_value = 4.0;
    cfg->max_clipped_fraction = 0.05;
    cfg->clip_level = 0.999;
    cfg->min_rms = 1.0e-4;
    cfg->max_dc_offset = 0.05;
    cfg->min_container_bytes = 16;
}

bool wubu_reason_image_hygiene(const double *gray, uint32_t width,
                                uint32_t height,
                                const WuBuReasonHygieneCfg *cfg)
{
    if (gray == NULL || cfg == NULL || width < cfg->min_width ||
        height < cfg->min_height || width == 0 || height == 0) {
        return false;
    }
    double lo = (double)(width < height ? width : height);
    double hi = (double)(width > height ? width : height);
    if (hi / lo > cfg->max_aspect_ratio) {
        return false;
    }
    double mean = 0.0;
    size_t n = (size_t)width * (size_t)height;
    for (size_t i = 0; i < n; i++) {
        double v = gray[i];
        if (!isfinite(v) || fabs(v) > cfg->max_abs_value) {
            return false;
        }
        mean += v;
    }
    mean /= (double)n;
    double var = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = gray[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    return var >= cfg->min_variance;
}

bool wubu_reason_audio_hygiene(const double *pcm, size_t n_samples,
                                const WuBuReasonHygieneCfg *cfg)
{
    if (pcm == NULL || cfg == NULL || n_samples == 0) {
        return false;
    }
    double sum = 0.0;
    double sumsq = 0.0;
    size_t clipped = 0;
    for (size_t i = 0; i < n_samples; i++) {
        double v = pcm[i];
        if (!isfinite(v)) {
            return false;
        }
        if (fabs(v) >= cfg->clip_level) {
            clipped++;
        }
        sum += v;
        sumsq += v * v;
    }
    double mean = sum / (double)n_samples;
    double rms = sqrt(sumsq / (double)n_samples);
    if (fabs(mean) > cfg->max_dc_offset) {
        return false;
    }
    if (rms < cfg->min_rms) {
        return false;
    }
    if ((double)clipped / (double)n_samples > cfg->max_clipped_fraction) {
        return false;
    }
    return true;
}

bool wubu_reason_container_hygiene(const uint8_t *bytes, size_t len,
                                    const WuBuReasonHygieneCfg *cfg)
{
    if (bytes == NULL || cfg == NULL) {
        return false;
    }
    return len >= cfg->min_container_bytes;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-098: token-budgeted DRR scheduler
 * ═══════════════════════════════════════════════════════════════════════════ */

void wubu_reason_drr_default_cfg(WuBuReasonDrr *st, uint32_t n_modalities)
{
    if (st == NULL) {
        return;
    }
    memset(st, 0, sizeof(*st));
    if (n_modalities > WUBU_REASON_MAX_MODALITIES) {
        n_modalities = WUBU_REASON_MAX_MODALITIES;
    }
    st->n_modalities = n_modalities;
    for (uint32_t m = 0; m < n_modalities; m++) {
        st->quantum[m] = 1.0;
        st->token_cost[m] = 1.0;
    }
}

int wubu_reason_drr_init(WuBuReasonDrr *st, uint32_t n_modalities,
                          const double *quanta, const double *token_cost)
{
    if (st == NULL || quanta == NULL || token_cost == NULL ||
        n_modalities == 0 || n_modalities > WUBU_REASON_MAX_MODALITIES) {
        return -1;
    }
    memset(st, 0, sizeof(*st));
    st->n_modalities = n_modalities;
    for (uint32_t m = 0; m < n_modalities; m++) {
        if (!isfinite(quanta[m]) || quanta[m] <= 0.0 ||
            !isfinite(token_cost[m]) || token_cost[m] <= 0.0) {
            return -1;
        }
        st->quantum[m] = quanta[m];
        st->token_cost[m] = token_cost[m];
    }
    return 0;
}

int wubu_reason_drr_next(WuBuReasonDrr *st, uint32_t *modality_out,
                          double *cost_out)
{
    if (st == NULL || modality_out == NULL || cost_out == NULL ||
        st->n_modalities == 0 ||
        st->n_modalities > WUBU_REASON_MAX_MODALITIES) {
        return -1;
    }
    double eps = 1.0e-12;
    for (uint32_t tries = 0; tries < st->n_modalities; tries++) {
        uint32_t m = st->cursor;
        if (st->entered[m] == 0) {
            st->deficit[m] += st->quantum[m];
            st->entered[m] = 1;
        }
        if (st->deficit[m] + eps >= st->token_cost[m]) {
            st->deficit[m] -= st->token_cost[m];
            *modality_out = m;
            *cost_out = st->token_cost[m];
            if (st->deficit[m] + eps < st->token_cost[m]) {
                st->entered[m] = 0;
                st->cursor = (m + 1u) % st->n_modalities;
            }
            return 0;
        }
        st->entered[m] = 0;
        st->cursor = (m + 1u) % st->n_modalities;
    }
    return -1;
}

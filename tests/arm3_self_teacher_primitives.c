#define _POSIX_C_SOURCE 200809L

#include "arm3_self_teacher_primitives.h"

#include "wubu_wizard_distill.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool arm3_finite(double value)
{
    return isfinite(value);
}

bool wubu_arm3_position_oracle_better(const WuBuArm3PositionScore *score)
{
    if (!score) return false;
    if (!arm3_finite(score->student_nll) || !arm3_finite(score->teacher_nll) ||
        !arm3_finite(score->teacher_gate_margin)) {
        return false;
    }
    if (score->student_nll < 0.0 || score->teacher_nll < 0.0 ||
        score->teacher_gate_margin < 0.0) {
        return false;
    }
    WuBuWizardSelfTeacherConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.teacher_gate_margin = score->teacher_gate_margin;
    return wubu_wizard_self_teacher_gate_position(&cfg, score->student_nll,
                                                  score->teacher_nll);
}

int wubu_arm3_keep_oracle_better_positions(const WuBuArm3PositionScore *scores,
                                           size_t count,
                                           int32_t *out_indices,
                                           size_t out_cap,
                                           size_t *out_count)
{
    if (!out_count) return WUBU_ARM3_ERR_ARG;
    *out_count = 0u;
    if (count > 0u && !scores) return WUBU_ARM3_ERR_ARG;
    if (count > 0u && !out_indices) return WUBU_ARM3_ERR_ARG;
    size_t kept = 0u;
    for (size_t i = 0u; i < count; i++) {
        if (!wubu_arm3_position_oracle_better(&scores[i])) continue;
        if (kept >= out_cap) return WUBU_ARM3_ERR_BUFFER;
        out_indices[kept++] = (int32_t)i;
    }
    *out_count = kept;
    return WUBU_ARM3_OK;
}

int wubu_arm3_teacher_quality_gate(const WuBuArm3PositionScore *scores,
                                   size_t count,
                                   double min_improvement,
                                   double min_keep_fraction,
                                   WuBuArm3TeacherQuality *out)
{
    if (!out) return WUBU_ARM3_ERR_ARG;
    memset(out, 0, sizeof(*out));
    out->min_improvement = min_improvement;
    out->min_keep_fraction = min_keep_fraction;
    if (!arm3_finite(min_improvement) || !arm3_finite(min_keep_fraction) ||
        min_improvement < 0.0 || min_keep_fraction < 0.0 || min_keep_fraction > 1.0) {
        return WUBU_ARM3_ERR_ARG;
    }
    if (count == 0u || !scores) {
        out->passed = false;
        return WUBU_ARM3_ERR_TEACHER_QUALITY;
    }
    size_t kept = 0u;
    double sum_student = 0.0;
    double sum_teacher = 0.0;
    double sum_improvement = 0.0;
    for (size_t i = 0u; i < count; i++) {
        if (!arm3_finite(scores[i].student_nll) || !arm3_finite(scores[i].teacher_nll) ||
            !arm3_finite(scores[i].teacher_gate_margin)) {
            out->passed = false;
            return WUBU_ARM3_ERR_NONFINITE;
        }
        sum_student += scores[i].student_nll;
        sum_teacher += scores[i].teacher_nll;
        sum_improvement += scores[i].student_nll - scores[i].teacher_nll;
        if (wubu_arm3_position_oracle_better(&scores[i])) kept++;
    }
    out->positions = count;
    out->kept = kept;
    out->mean_student_nll = sum_student / (double)count;
    out->mean_teacher_nll = sum_teacher / (double)count;
    out->mean_improvement = sum_improvement / (double)count;
    double keep_fraction = (double)kept / (double)count;
    out->passed = (kept > 0u) && (keep_fraction >= min_keep_fraction) &&
                  (out->mean_improvement >= min_improvement);
    return out->passed ? WUBU_ARM3_OK : WUBU_ARM3_ERR_TEACHER_QUALITY;
}

int wubu_arm3_compose_mix(const WuBuArm3MixConfig *cfg, WuBuArm3MixReport *out)
{
    if (!out) return WUBU_ARM3_ERR_ARG;
    memset(out, 0, sizeof(*out));
    if (!cfg) return WUBU_ARM3_ERR_ARG;
    if (!arm3_finite(cfg->real_floor) || !arm3_finite(cfg->max_synthetic_fraction)) {
        return WUBU_ARM3_ERR_NONFINITE;
    }
    if (cfg->real_floor < 0.0 || cfg->real_floor > 1.0 ||
        cfg->max_synthetic_fraction < 0.0 || cfg->max_synthetic_fraction > 1.0) {
        return WUBU_ARM3_ERR_ARG;
    }
    if (cfg->real_tokens == 0u && cfg->synthetic_tokens == 0u) {
        return WUBU_ARM3_ERR_ARG;
    }
    size_t total = cfg->real_tokens + cfg->synthetic_tokens;
    if (total < cfg->real_tokens || total < cfg->synthetic_tokens) {
        return WUBU_ARM3_ERR_ARG;
    }
    out->total_tokens = total;
    out->effective_real = cfg->real_tokens;
    out->effective_synthetic = cfg->synthetic_tokens;
    double real_fraction = (double)cfg->real_tokens / (double)total;
    out->synthetic_fraction = (double)cfg->synthetic_tokens / (double)total;
    out->floor_ok = real_fraction + 1e-12 >= cfg->real_floor;
    out->fraction_ok = out->synthetic_fraction <= cfg->max_synthetic_fraction + 1e-12;
    out->valid = out->floor_ok && out->fraction_ok;
    if (!out->floor_ok) return WUBU_ARM3_ERR_FLOOR;
    if (!out->fraction_ok) return WUBU_ARM3_ERR_SYNTH_FRACTION;
    return WUBU_ARM3_OK;
}

static uint64_t arm3_hash_ngram(const uint8_t *p, uint32_t order)
{
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0u; i < order; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

int wubu_arm3_collapse_detect(const uint8_t *data, size_t len,
                              const WuBuArm3CollapseConfig *cfg,
                              WuBuArm3CollapseReport *out)
{
    if (!out) return WUBU_ARM3_ERR_ARG;
    memset(out, 0, sizeof(*out));
    if (!cfg) return WUBU_ARM3_ERR_ARG;
    if (!arm3_finite(cfg->min_unique_bigram_ratio) ||
        !arm3_finite(cfg->max_repeated_ngram_ratio) ||
        !arm3_finite(cfg->min_byte_entropy)) {
        return WUBU_ARM3_ERR_NONFINITE;
    }
    if (cfg->ngram_order < 2u || cfg->min_tokens == 0u ||
        cfg->min_unique_bigram_ratio < 0.0 || cfg->min_unique_bigram_ratio > 1.0 ||
        cfg->max_repeated_ngram_ratio < 0.0 || cfg->max_repeated_ngram_ratio > 1.0 ||
        cfg->min_byte_entropy < 0.0) {
        return WUBU_ARM3_ERR_ARG;
    }
    out->tokens = len;
    if (!data || len < cfg->min_tokens) {
        out->collapsed = true;
        return WUBU_ARM3_ERR_COLLAPSE;
    }

    uint64_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (size_t i = 0u; i < len; i++) counts[data[i]]++;
    double entropy = 0.0;
    for (size_t i = 0u; i < 256u; i++) {
        if (counts[i] == 0u) continue;
        double p = (double)counts[i] / (double)len;
        entropy -= p * log2(p);
    }
    out->byte_entropy = entropy;

    uint8_t bigram_seen[65536];
    memset(bigram_seen, 0, sizeof(bigram_seen));
    size_t unique_bigrams = 0u;
    for (size_t i = 0u; i + 1u < len; i++) {
        uint32_t key = ((uint32_t)data[i] << 8) | (uint32_t)data[i + 1u];
        if (!bigram_seen[key]) {
            bigram_seen[key] = 1u;
            unique_bigrams++;
        }
    }
    out->unique_bigram_ratio = (len > 1u)
        ? (double)unique_bigrams / (double)(len - 1u) : 0.0;

    uint32_t order = cfg->ngram_order;
    while (order > 1u && (size_t)order > len) order--;
    size_t positions = (len >= (size_t)order) ? (len - (size_t)order + 1u) : 0u;
    if (order < 2u || positions == 0u) {
        out->repeated_ngram_ratio = 1.0;
    } else {
        size_t cap = 1u;
        while (cap < positions * 4u && cap < (1u << 24)) cap <<= 1;
        uint64_t *keys = (uint64_t *)calloc(cap, sizeof(uint64_t));
        if (!keys) {
            out->collapsed = true;
            return WUBU_ARM3_ERR_BUFFER;
        }
        size_t repeats = 0u;
        for (size_t i = 0u; i < positions; i++) {
            uint64_t key = arm3_hash_ngram(data + i, order);
            size_t slot = (size_t)key & (cap - 1u);
            bool found = false;
            for (size_t probe = 0u; probe < cap; probe++) {
                size_t idx = (slot + probe) & (cap - 1u);
                if (keys[idx] == 0u) {
                    keys[idx] = key;
                    break;
                }
                if (keys[idx] == key) {
                    found = true;
                    break;
                }
            }
            if (found) repeats++;
        }
        free(keys);
        out->repeated_ngram_ratio = (double)repeats / (double)positions;
    }

    out->collapsed = (out->unique_bigram_ratio < cfg->min_unique_bigram_ratio) ||
                     (out->repeated_ngram_ratio > cfg->max_repeated_ngram_ratio) ||
                     (out->byte_entropy < cfg->min_byte_entropy);
    return out->collapsed ? WUBU_ARM3_ERR_COLLAPSE : WUBU_ARM3_OK;
}

int wubu_arm3_ledger_decide(const WuBuArm3LedgerInput *in, WuBuArm3Ledger *out)
{
    if (!out) return WUBU_ARM3_ERR_ARG;
    memset(out, 0, sizeof(*out));
    if (!in) return WUBU_ARM3_ERR_ARG;
    if (!arm3_finite(in->max_teacher_student_ratio) ||
        in->max_teacher_student_ratio <= 0.0) {
        snprintf(out->reason, sizeof(out->reason), "invalid_input");
        return WUBU_ARM3_ERR_NONFINITE;
    }
    if (in->student_steps == 0u) {
        snprintf(out->reason, sizeof(out->reason), "invalid_input");
        return WUBU_ARM3_ERR_ARG;
    }
    double ratio = (double)in->teacher_steps / (double)in->student_steps;
    if (!arm3_finite(ratio)) {
        snprintf(out->reason, sizeof(out->reason), "invalid_input");
        return WUBU_ARM3_ERR_NONFINITE;
    }
    out->teacher_student_ratio = ratio;
    out->teacher_reuse_count = in->teacher_reuse_count;
    out->generation_calls = in->generation_calls;
    out->rollout_reuse_calls = in->rollout_reuse_calls;
    out->total_inference_calls = in->generation_calls + in->rollout_reuse_calls +
                                 in->rollout_reuse_inference_calls;

    if (in->teacher_steps == 0u || in->teacher_reuse_count == 0u) {
        snprintf(out->reason, sizeof(out->reason), "teacher_not_reused");
    } else if (!in->teacher_quality_passed) {
        snprintf(out->reason, sizeof(out->reason), "teacher_quality_failed");
    } else if (!in->collapse_ok) {
        snprintf(out->reason, sizeof(out->reason), "collapse_detected");
    } else if (!in->synthetic_mix_ok) {
        snprintf(out->reason, sizeof(out->reason), "synthetic_mix_invalid");
    } else if (ratio > in->max_teacher_student_ratio) {
        snprintf(out->reason, sizeof(out->reason), "compute_split_unfavorable");
    } else {
        out->distillation_chosen = true;
        snprintf(out->reason, sizeof(out->reason), "chosen");
    }
    return WUBU_ARM3_OK;
}

static bool arm3_rollout_selected(const WuBuArm3Rollout *rollout,
                                  double min_pass_rate,
                                  double min_mean_logp)
{
    if (!rollout) return false;
    if (!arm3_finite(rollout->pass_rate) || !arm3_finite(rollout->mean_logp)) {
        return false;
    }
    return (rollout->pass_rate >= min_pass_rate) &&
           (rollout->mean_logp >= min_mean_logp);
}

static int arm3_rollout_select_impl(const WuBuArm3Rollout *rollouts,
                                    size_t count,
                                    double min_pass_rate,
                                    double min_mean_logp,
                                    uint8_t *out_selected,
                                    size_t out_cap,
                                    WuBuArm3RolloutReuse *out,
                                    bool reuse)
{
    if (!out) return WUBU_ARM3_ERR_ARG;
    memset(out, 0, sizeof(*out));
    if (!arm3_finite(min_pass_rate) || !arm3_finite(min_mean_logp)) {
        return WUBU_ARM3_ERR_NONFINITE;
    }
    if (count > 0u && !rollouts) return WUBU_ARM3_ERR_ARG;
    if (count > out_cap) return WUBU_ARM3_ERR_BUFFER;
    if (count > 0u && !out_selected) return WUBU_ARM3_ERR_ARG;
    size_t selected = 0u;
    size_t oracle_matches = 0u;
    for (size_t i = 0u; i < count; i++) {
        if (!arm3_finite(rollouts[i].pass_rate) ||
            !arm3_finite(rollouts[i].mean_logp)) {
            return WUBU_ARM3_ERR_NONFINITE;
        }
        bool pick;
        if (reuse) {
            pick = arm3_rollout_selected(&rollouts[i], min_pass_rate, min_mean_logp);
        } else {
            pick = (rollouts[i].mean_logp >= min_mean_logp) &&
                   (rollouts[i].pass_rate >= min_pass_rate);
        }
        out_selected[i] = pick ? 1u : 0u;
        if (pick) selected++;
        if ((pick ? 1u : 0u) == (rollouts[i].is_oracle ? 1u : 0u)) {
            oracle_matches++;
        }
    }
    out->rows = count;
    out->selected = selected;
    out->oracle_matches = oracle_matches;
    out->accuracy = count ? (double)oracle_matches / (double)count : 0.0;
    out->canonical_accuracy = out->accuracy;
    out->extra_inference_calls = 0u;
    return WUBU_ARM3_OK;
}

int wubu_arm3_rollout_reuse_select(const WuBuArm3Rollout *rollouts,
                                   size_t count,
                                   double min_pass_rate,
                                   double min_mean_logp,
                                   uint8_t *out_selected,
                                   size_t out_cap,
                                   WuBuArm3RolloutReuse *out)
{
    return arm3_rollout_select_impl(rollouts, count, min_pass_rate, min_mean_logp,
                                    out_selected, out_cap, out, true);
}

int wubu_arm3_canonical_distill_select(const WuBuArm3Rollout *rollouts,
                                       size_t count,
                                       double min_pass_rate,
                                       double min_mean_logp,
                                       uint8_t *out_selected,
                                       size_t out_cap,
                                       WuBuArm3RolloutReuse *out)
{
    return arm3_rollout_select_impl(rollouts, count, min_pass_rate, min_mean_logp,
                                    out_selected, out_cap, out, false);
}

int wubu_arm3_rollout_reuse_gate(const WuBuArm3Rollout *rollouts,
                                 size_t count,
                                 double min_pass_rate,
                                 double min_mean_logp,
                                 double min_accuracy,
                                 WuBuArm3RolloutReuse *out)
{
    if (!out) return WUBU_ARM3_ERR_ARG;
    if (!arm3_finite(min_accuracy) || min_accuracy < 0.0 || min_accuracy > 1.0) {
        return WUBU_ARM3_ERR_ARG;
    }
    if (count == 0u || !rollouts) {
        memset(out, 0, sizeof(*out));
        return WUBU_ARM3_ERR_ARG;
    }
    uint8_t *reuse_sel = (uint8_t *)calloc(count, sizeof(uint8_t));
    uint8_t *canon_sel = (uint8_t *)calloc(count, sizeof(uint8_t));
    if (!reuse_sel || !canon_sel) {
        free(reuse_sel);
        free(canon_sel);
        return WUBU_ARM3_ERR_BUFFER;
    }
    WuBuArm3RolloutReuse reuse_rep;
    WuBuArm3RolloutReuse canon_rep;
    int rc1 = wubu_arm3_rollout_reuse_select(rollouts, count, min_pass_rate,
                                             min_mean_logp, reuse_sel, count,
                                             &reuse_rep);
    int rc2 = wubu_arm3_canonical_distill_select(rollouts, count, min_pass_rate,
                                                 min_mean_logp, canon_sel, count,
                                                 &canon_rep);
    if (rc1 != WUBU_ARM3_OK || rc2 != WUBU_ARM3_OK) {
        free(reuse_sel);
        free(canon_sel);
        *out = reuse_rep;
        out->passed = false;
        return (rc1 != WUBU_ARM3_OK) ? rc1 : rc2;
    }
    size_t agreements = 0u;
    for (size_t i = 0u; i < count; i++) {
        if (reuse_sel[i] == canon_sel[i]) agreements++;
    }
    *out = reuse_rep;
    out->agreements = agreements;
    out->accuracy = (double)agreements / (double)count;
    out->canonical_accuracy = canon_rep.accuracy;
    out->extra_inference_calls = reuse_rep.extra_inference_calls +
                                 canon_rep.extra_inference_calls;
    out->passed = (agreements == count) &&
                  (out->accuracy + 1e-12 >= min_accuracy) &&
                  (out->extra_inference_calls == 0u);
    free(reuse_sel);
    free(canon_sel);
    return out->passed ? WUBU_ARM3_OK : WUBU_ARM3_ERR_ARG;
}

static int arm3_push_arg(WuBuArm3Argv *argv, const char *arg)
{
    if (!argv || !arg) return WUBU_ARM3_ERR_ARG;
    size_t len = strlen(arg);
    if (len == 0u || len >= WUBU_ARM3_MAX_ARG_LEN) return WUBU_ARM3_ERR_ARG;
    if (argv->argc >= WUBU_ARM3_MAX_ARGS) return WUBU_ARM3_ERR_BUFFER;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)arg[i];
        if (c == '\n' || c == '\r' || c == '\t' || c == '\0') {
            return WUBU_ARM3_ERR_FORBIDDEN;
        }
    }
    memcpy(argv->storage[argv->argc], arg, len + 1u);
    argv->argv[argv->argc] = argv->storage[argv->argc];
    argv->argc++;
    return WUBU_ARM3_OK;
}

int wubu_arm3_build_train_argv(const WuBuArm3TrainSpec *spec, WuBuArm3Argv *out)
{
    if (!out) return WUBU_ARM3_ERR_ARG;
    memset(out, 0, sizeof(*out));
    if (!spec) return WUBU_ARM3_ERR_ARG;
    if (!spec->binary || !spec->binary[0] ||
        !spec->train_path || !spec->train_path[0] ||
        !spec->val_path || !spec->val_path[0] ||
        !spec->scale || !spec->scale[0] ||
        !spec->save_path || !spec->save_path[0]) {
        return WUBU_ARM3_ERR_ARG;
    }
    if (spec->steps == 0u || spec->batch == 0u || spec->workers == 0u) {
        return WUBU_ARM3_ERR_ARG;
    }
    if (spec->resume_path && spec->resume_path[0] && !spec->allow_resume) {
        return WUBU_ARM3_ERR_FORBIDDEN;
    }

    char buf[64];
    int rc = arm3_push_arg(out, spec->binary);
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, "--train");
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, spec->train_path);
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, "--val");
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, spec->val_path);
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, "--scale");
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, spec->scale);
    if (rc != WUBU_ARM3_OK) return rc;
    snprintf(buf, sizeof(buf), "%llu", (unsigned long long)spec->seed);
    rc = arm3_push_arg(out, "--seed");
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, buf);
    if (rc != WUBU_ARM3_OK) return rc;
    snprintf(buf, sizeof(buf), "%u", spec->steps);
    rc = arm3_push_arg(out, "--steps");
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, buf);
    if (rc != WUBU_ARM3_OK) return rc;
    snprintf(buf, sizeof(buf), "%u", spec->batch);
    rc = arm3_push_arg(out, "--batch");
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, buf);
    if (rc != WUBU_ARM3_OK) return rc;
    snprintf(buf, sizeof(buf), "%u", spec->workers);
    rc = arm3_push_arg(out, "--workers");
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, buf);
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, "--save");
    if (rc != WUBU_ARM3_OK) return rc;
    rc = arm3_push_arg(out, spec->save_path);
    if (rc != WUBU_ARM3_OK) return rc;
    if (spec->resume_path && spec->resume_path[0]) {
        rc = arm3_push_arg(out, "--resume");
        if (rc != WUBU_ARM3_OK) return rc;
        rc = arm3_push_arg(out, spec->resume_path);
        if (rc != WUBU_ARM3_OK) return rc;
    }
    out->argv[out->argc] = NULL;
    return WUBU_ARM3_OK;
}

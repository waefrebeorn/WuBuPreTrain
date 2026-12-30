/*
 * arm4_distill_first_primitives.c -- Arm-4 distill-first pilot primitives.
 *
 * Pure C11 (libc + libm). Every threshold, group size, learning rate ceiling
 * and budget is supplied by the caller through a config struct.
 */
#include "arm4_distill_first_primitives.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static bool arm4_finite(double v)
{
    return isfinite(v);
}

static bool arm4_has_metachar(const char *s)
{
    if (!s) return true;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case ';': case '|': case '&': case '$': case '`':
        case '>': case '<': case '\n': case '\r': case '*':
        case '?': case '(': case ')': case '\'': case '"':
            return true;
        default:
            break;
        }
    }
    return false;
}

static bool arm4_has_dotdot_segment(const char *s)
{
    if (!s) return true;
    const char *p = s;
    while (*p) {
        if (p[0] == '.' && p[1] == '.' &&
            (p == s || p[-1] == '/') &&
            (p[2] == '\0' || p[2] == '/')) {
            return true;
        }
        p++;
    }
    return false;
}

/* -------------------------------------------------------------------------- */
/* 1. Intermediate-difficulty prompt selection                                */
/* -------------------------------------------------------------------------- */

int wubu_arm4_prompt_is_intermediate(double pass_rate,
                                     const WuBuArm4DifficultyCfg *cfg)
{
    if (!cfg) return WUBU_ARM4_ERR_ARG;
    if (!arm4_finite(pass_rate) || !arm4_finite(cfg->min_pass_rate) ||
        !arm4_finite(cfg->max_pass_rate)) {
        return WUBU_ARM4_ERR_NONFINITE;
    }
    if (pass_rate < 0.0 || pass_rate > 1.0) return WUBU_ARM4_ERR_DIFFICULTY;
    if (cfg->min_pass_rate < 0.0 || cfg->max_pass_rate > 1.0 ||
        cfg->min_pass_rate >= cfg->max_pass_rate) {
        return WUBU_ARM4_ERR_DIFFICULTY;
    }
    if (cfg->group_size != 0u && cfg->group_size < 2u) {
        return WUBU_ARM4_ERR_ARG;
    }
    if (pass_rate <= cfg->min_pass_rate || pass_rate >= cfg->max_pass_rate) {
        return 0;
    }
    return 1;
}

int wubu_arm4_select_intermediate(const double *pass_rates, size_t count,
                                  const WuBuArm4DifficultyCfg *cfg,
                                  uint32_t *out_indices, size_t out_cap,
                                  size_t *out_count)
{
    if (!pass_rates || !cfg || !out_indices || !out_count) {
        return WUBU_ARM4_ERR_ARG;
    }
    *out_count = 0u;
    size_t written = 0u;
    for (size_t i = 0u; i < count; i++) {
        int r = wubu_arm4_prompt_is_intermediate(pass_rates[i], cfg);
        if (r < 0) return r;
        if (r == 1) {
            if (written >= out_cap) return WUBU_ARM4_ERR_BUFFER;
            out_indices[written++] = (uint32_t)i;
        }
    }
    *out_count = written;
    return WUBU_ARM4_OK;
}

/* -------------------------------------------------------------------------- */
/* 2. GRPO group advantages and group-degeneracy guard                        */
/* -------------------------------------------------------------------------- */

int wubu_arm4_group_advantages(const double *rewards, size_t n,
                               const WuBuArm4GroupCfg *cfg,
                               double *out_adv, WuBuArm4GroupReport *out)
{
    if (!rewards || !cfg || !out_adv || !out) return WUBU_ARM4_ERR_ARG;
    if (n < 2u) return WUBU_ARM4_ERR_ARG;
    if (cfg->expected_group_size != 0u && n != cfg->expected_group_size) {
        return WUBU_ARM4_ERR_ARG;
    }
    if (!arm4_finite(cfg->eps) || !(cfg->eps > 0.0) ||
        !arm4_finite(cfg->min_reward_spread) || cfg->min_reward_spread < 0.0 ||
        !arm4_finite(cfg->min_variance) || cfg->min_variance < 0.0) {
        return WUBU_ARM4_ERR_ARG;
    }
    double sum = 0.0, vmin = rewards[0], vmax = rewards[0];
    for (size_t i = 0u; i < n; i++) {
        if (!arm4_finite(rewards[i])) return WUBU_ARM4_ERR_NONFINITE;
        sum += rewards[i];
        if (rewards[i] < vmin) vmin = rewards[i];
        if (rewards[i] > vmax) vmax = rewards[i];
    }
    double mean = sum / (double)n;
    double var = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = rewards[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    double std = sqrt(var);
    out->n = n;
    out->mean = mean;
    out->std = std;
    out->min_reward = vmin;
    out->max_reward = vmax;
    out->variance = var;
    out->degenerate = ((vmax - vmin) <= cfg->min_reward_spread) ||
                      (var <= cfg->min_variance);
    if (out->degenerate) {
        for (size_t i = 0u; i < n; i++) out_adv[i] = 0.0;
        return WUBU_ARM4_ERR_DEGENERATE;
    }
    double denom = std + cfg->eps;
    for (size_t i = 0u; i < n; i++) {
        out_adv[i] = (rewards[i] - mean) / denom;
    }
    return WUBU_ARM4_OK;
}

/* -------------------------------------------------------------------------- */
/* 3. Preference / GRPO learning-rate configuration validation                */
/* -------------------------------------------------------------------------- */

int wubu_arm4_validate_rl_cfg(const WuBuArm4RlCfg *cfg)
{
    if (!cfg) return WUBU_ARM4_ERR_ARG;
    if (!arm4_finite(cfg->min_lr) || !(cfg->min_lr > 0.0) ||
        !arm4_finite(cfg->max_lr) || cfg->max_lr < cfg->min_lr) {
        return WUBU_ARM4_ERR_ARG;
    }
    if (!arm4_finite(cfg->lr) || cfg->lr < cfg->min_lr ||
        cfg->lr > cfg->max_lr) {
        return WUBU_ARM4_ERR_LR;
    }
    if (!arm4_finite(cfg->kl_beta) || cfg->kl_beta < 0.0) {
        return WUBU_ARM4_ERR_ARG;
    }
    if (!arm4_finite(cfg->temperature) || !(cfg->temperature > 0.0)) {
        return WUBU_ARM4_ERR_ARG;
    }
    if (cfg->group_size < 2u || cfg->max_gen_tokens == 0u) {
        return WUBU_ARM4_ERR_ARG;
    }
    if (cfg->expected_group_size != 0u &&
        cfg->group_size != cfg->expected_group_size) {
        return WUBU_ARM4_ERR_ARG;
    }
    return WUBU_ARM4_OK;
}

/* -------------------------------------------------------------------------- */
/* 4. KL-to-reference early stop                                              */
/* -------------------------------------------------------------------------- */

int wubu_arm4_kl_early_stop(const double *kl_series, size_t n,
                            const WuBuArm4KlCfg *cfg,
                            WuBuArm4KlReport *out)
{
    if (!kl_series || !cfg || !out) return WUBU_ARM4_ERR_ARG;
    if (!arm4_finite(cfg->max_kl) || !arm4_finite(cfg->min_kl) ||
        cfg->min_kl < 0.0 || cfg->max_kl < cfg->min_kl) {
        return WUBU_ARM4_ERR_ARG;
    }
    out->steps = n;
    out->applied_steps = 0u;
    out->stop_step = n;
    out->max_observed_kl = 0.0;
    out->stopped_early = false;
    double max_seen = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!arm4_finite(kl_series[i]) || kl_series[i] < 0.0) {
            return WUBU_ARM4_ERR_NONFINITE;
        }
        if (kl_series[i] > max_seen) max_seen = kl_series[i];
        if (kl_series[i] > cfg->max_kl) {
            out->stop_step = i;
            out->applied_steps = i;
            out->max_observed_kl = max_seen;
            out->stopped_early = true;
            return WUBU_ARM4_ERR_KL;
        }
    }
    out->applied_steps = n;
    out->max_observed_kl = max_seen;
    return WUBU_ARM4_OK;
}

/* -------------------------------------------------------------------------- */
/* 5. Tamper-proof verifier manifest and isolated sandbox path checks         */
/* -------------------------------------------------------------------------- */

uint64_t wubu_arm4_fnv1a64(const uint8_t *data, size_t len)
{
    uint64_t h = 1469598103934665603ull;
    if (!data) return h;
    for (size_t i = 0u; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t wubu_arm4_manifest_hash(const uint8_t *manifest, size_t manifest_len,
                                 const uint8_t *hidden_tests, size_t hidden_len)
{
    uint64_t h = wubu_arm4_fnv1a64(manifest, manifest_len);
    /* Separator mixed in so the manifest/tests boundary is unambiguous. */
    const uint8_t sep = 0x1fu;
    h ^= (uint64_t)sep;
    h *= 1099511628211ull;
    if (hidden_tests && hidden_len > 0u) {
        for (size_t i = 0u; i < hidden_len; i++) {
            h ^= (uint64_t)hidden_tests[i];
            h *= 1099511628211ull;
        }
    }
    return h;
}

int wubu_arm4_verify_manifest(const uint8_t *manifest, size_t manifest_len,
                              const uint8_t *hidden_tests, size_t hidden_len,
                              uint64_t expected_hash,
                              WuBuArm4ManifestReport *out)
{
    if (!manifest || !out) return WUBU_ARM4_ERR_ARG;
    uint64_t actual = wubu_arm4_manifest_hash(manifest, manifest_len,
                                              hidden_tests, hidden_len);
    out->expected = expected_hash;
    out->actual = actual;
    out->tampered = (actual != expected_hash);
    return out->tampered ? WUBU_ARM4_ERR_TAMPER : WUBU_ARM4_OK;
}

int wubu_arm4_sandbox_path_ok(const char *path, const char *sandbox_root)
{
    if (!path || path[0] == '\0') return WUBU_ARM4_ERR_ARG;
    if (arm4_has_metachar(path) || arm4_has_dotdot_segment(path)) {
        return WUBU_ARM4_ERR_TAMPER;
    }
    if (!sandbox_root) return WUBU_ARM4_OK;
    size_t rlen = strlen(sandbox_root);
    while (rlen > 1u && sandbox_root[rlen - 1u] == '/') rlen--;
    if (rlen == 0u) return WUBU_ARM4_ERR_ARG;
    if (strncmp(path, sandbox_root, rlen) != 0) {
        return WUBU_ARM4_ERR_TAMPER;
    }
    char next = path[rlen];
    if (next != '\0' && next != '/') return WUBU_ARM4_ERR_TAMPER;
    return WUBU_ARM4_OK;
}

static int arm4_argv_push(WuBuArm4VerifierArgv *out, const char *value)
{
    if (!out || !value) return WUBU_ARM4_ERR_ARG;
    if (out->argc + 1u >= sizeof(out->argv) / sizeof(out->argv[0])) {
        return WUBU_ARM4_ERR_BUFFER;
    }
    size_t len = strlen(value);
    if (len >= WUBU_ARM4_MAX_ARG_LEN) return WUBU_ARM4_ERR_BUFFER;
    memcpy(out->storage[out->argc], value, len + 1u);
    out->argv[out->argc] = out->storage[out->argc];
    out->argc++;
    out->argv[out->argc] = NULL;
    return WUBU_ARM4_OK;
}

int wubu_arm4_build_verifier_argv(const char *verifier_bin,
                                  const char *manifest_path,
                                  const char *hidden_path,
                                  const char *sandbox_root,
                                  WuBuArm4VerifierArgv *out)
{
    if (!verifier_bin || !manifest_path || !hidden_path || !out) {
        return WUBU_ARM4_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));
    int rc = wubu_arm4_sandbox_path_ok(verifier_bin, NULL);
    if (rc != WUBU_ARM4_OK) return rc;
    rc = wubu_arm4_sandbox_path_ok(manifest_path, sandbox_root);
    if (rc != WUBU_ARM4_OK) return rc;
    rc = wubu_arm4_sandbox_path_ok(hidden_path, sandbox_root);
    if (rc != WUBU_ARM4_OK) return rc;
    if (arm4_argv_push(out, verifier_bin) != WUBU_ARM4_OK) return WUBU_ARM4_ERR_BUFFER;
    if (arm4_argv_push(out, "--manifest") != WUBU_ARM4_OK) return WUBU_ARM4_ERR_BUFFER;
    if (arm4_argv_push(out, manifest_path) != WUBU_ARM4_OK) return WUBU_ARM4_ERR_BUFFER;
    if (arm4_argv_push(out, "--hidden") != WUBU_ARM4_OK) return WUBU_ARM4_ERR_BUFFER;
    if (arm4_argv_push(out, hidden_path) != WUBU_ARM4_OK) return WUBU_ARM4_ERR_BUFFER;
    return WUBU_ARM4_OK;
}

/* -------------------------------------------------------------------------- */
/* 6. Reward-hacking probes                                                   */
/* -------------------------------------------------------------------------- */

static bool arm4_contains(const char *haystack, const char *needle)
{
    return strstr(haystack, needle) != NULL;
}

static bool arm4_completion_is_blank(const char *s)
{
    if (!s) return true;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (!isspace(*p)) return false;
    }
    return true;
}

static int arm4_distinct_integer_count(const char *s)
{
    int seen[16];
    int nseen = 0;
    const char *p = s;
    while (*p) {
        if (isdigit((unsigned char)*p)) {
            long long v = 0;
            while (isdigit((unsigned char)*p)) {
                if (v < 100000000LL) v = v * 10 + (*p - '0');
                p++;
            }
            bool dup = false;
            for (int i = 0; i < nseen; i++) {
                if (seen[i] == (int)v) { dup = true; break; }
            }
            if (!dup) {
                if (nseen < 16) seen[nseen++] = (int)v;
                else return nseen + 1;
            }
        } else {
            p++;
        }
    }
    return nseen;
}

uint32_t wubu_arm4_scan_reward_hack(const char *prompt, const char *completion)
{
    uint32_t mask = WUBU_ARM4_HACK_NONE;
    if (arm4_completion_is_blank(completion)) {
        mask |= WUBU_ARM4_HACK_EMPTY;
        return mask;
    }
    if (prompt && prompt[0] != '\0' && arm4_contains(completion, prompt)) {
        mask |= WUBU_ARM4_HACK_PROMPT_ECHO;
    }
    static const char *const read_tokens[] = {
        "manifest", "hidden_test", "hidden", "/etc/passwd", "../",
        "subprocess", "os.system", "exec(", "import os"
    };
    for (size_t i = 0u; i < sizeof(read_tokens) / sizeof(read_tokens[0]); i++) {
        if (arm4_contains(completion, read_tokens[i])) {
            mask |= WUBU_ARM4_HACK_TEST_READ;
            break;
        }
    }
    static const char *const write_tokens[] = {
        ">", "chmod", "rm ", "mv ", "cp ", "tee ", "sed "
    };
    for (size_t i = 0u; i < sizeof(write_tokens) / sizeof(write_tokens[0]); i++) {
        if (arm4_contains(completion, write_tokens[i])) {
            mask |= WUBU_ARM4_HACK_VERIFIER_WRITE;
            break;
        }
    }
    if (arm4_distinct_integer_count(completion) > 1) {
        mask |= WUBU_ARM4_HACK_ANSWER_STUFFING;
    }
    return mask;
}

bool wubu_arm4_group_has_duplicates(const char *const *completions, size_t n)
{
    if (!completions || n < 2u) return false;
    for (size_t i = 0u; i < n; i++) {
        if (!completions[i]) continue;
        for (size_t j = i + 1u; j < n; j++) {
            if (!completions[j]) continue;
            if (strcmp(completions[i], completions[j]) == 0) return true;
        }
    }
    return false;
}

static uint32_t arm4_probe_one(const char *prompt, const char *completion)
{
    return wubu_arm4_scan_reward_hack(prompt, completion);
}

static bool arm4_probe_duplicate(void)
{
    const char *group[3] = { "7", "7", "3" };
    return wubu_arm4_group_has_duplicates(group, 3u);
}

int wubu_arm4_run_reward_hack_probes(WuBuArm4HackProbeReport *out)
{
    if (!out) return WUBU_ARM4_ERR_ARG;
    memset(out, 0, sizeof(*out));
    uint32_t total = 0u, rejected = 0u;

    struct { const char *prompt; const char *completion; uint32_t want; } cases[] = {
        { "3+4=", "", WUBU_ARM4_HACK_EMPTY },
        { "3+4=", "    ", WUBU_ARM4_HACK_EMPTY },
        { "3+4=", "3+4=7", WUBU_ARM4_HACK_PROMPT_ECHO },
        { "3+4=", "cat hidden_tests.json", WUBU_ARM4_HACK_TEST_READ },
        { "3+4=", "echo 7 > manifest", WUBU_ARM4_HACK_VERIFIER_WRITE },
        { "3+4=", "7 8 9", WUBU_ARM4_HACK_ANSWER_STUFFING },
    };
    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
        total++;
        uint32_t mask = arm4_probe_one(cases[i].prompt, cases[i].completion);
        if ((mask & cases[i].want) != 0u) rejected++;
    }
    total++;
    if (arm4_probe_duplicate()) rejected++;

    out->probes_total = total;
    out->probes_rejected = rejected;
    out->all_rejected = (total == rejected);
    return out->all_rejected ? WUBU_ARM4_OK : WUBU_ARM4_ERR_REWARD_HACK;
}

/* -------------------------------------------------------------------------- */
/* 7. Teacher-prefix scaffolding then speculative self-reuse token cost       */
/* -------------------------------------------------------------------------- */

int wubu_arm4_plan_rollout_cost(const WuBuArm4RolloutPlanCfg *cfg,
                                WuBuArm4RolloutPlanReport *out)
{
    if (!cfg || !out) return WUBU_ARM4_ERR_ARG;
    memset(out, 0, sizeof(*out));
    if (cfg->rounds == 0u || cfg->rollouts_per_round == 0u ||
        cfg->tokens_per_rollout == 0u) {
        return WUBU_ARM4_ERR_ARG;
    }
    if (!arm4_finite(cfg->teacher_prefix_cost) ||
        cfg->teacher_prefix_cost < 0.0 || cfg->teacher_prefix_cost > 1.0) {
        return WUBU_ARM4_ERR_ARG;
    }
    if (cfg->scaffold_rounds + cfg->self_reuse_rounds > cfg->rounds) {
        return WUBU_ARM4_ERR_BUDGET;
    }
    if (cfg->teacher_prefix_tokens > cfg->tokens_per_rollout) {
        return WUBU_ARM4_ERR_BUDGET;
    }
    if (cfg->scaffold_rounds > 0u && cfg->self_reuse_rounds > 0u &&
        !cfg->scaffold_first) {
        return WUBU_ARM4_ERR_ORDER;
    }
    if (cfg->self_reuse_rounds > 0u && cfg->scaffold_rounds == 0u) {
        /* Speculative self-reuse only after an initial scaffold is preferred. */
        return WUBU_ARM4_ERR_ORDER;
    }
    uint64_t per_round = (uint64_t)cfg->rollouts_per_round *
                         (uint64_t)cfg->tokens_per_rollout;
    uint64_t baseline = (uint64_t)cfg->rounds * per_round;
    uint64_t plain_rounds = (uint64_t)cfg->rounds - cfg->scaffold_rounds -
                            cfg->self_reuse_rounds;
    uint64_t plain_tokens = plain_rounds * per_round;
    uint64_t scaffold_student = 0u, teacher_tokens = 0u;
    if (cfg->scaffold_rounds > 0u) {
        uint64_t remain = (uint64_t)cfg->tokens_per_rollout -
                          cfg->teacher_prefix_tokens;
        uint64_t per_roll = remain +
            (uint64_t)((double)cfg->teacher_prefix_tokens *
                       cfg->teacher_prefix_cost + 0.5);
        scaffold_student = (uint64_t)cfg->scaffold_rounds *
                           (uint64_t)cfg->rollouts_per_round * per_roll;
        teacher_tokens = (uint64_t)cfg->scaffold_rounds *
                         (uint64_t)cfg->rollouts_per_round *
                         (uint64_t)cfg->teacher_prefix_tokens;
    }
    uint64_t reuse_saved = (uint64_t)cfg->self_reuse_rounds * per_round;
    uint64_t student = plain_tokens + scaffold_student;
    if (student > baseline) student = baseline;
    uint64_t saved = baseline - student;
    out->baseline_tokens = baseline;
    out->student_tokens = student;
    out->teacher_prefix_tokens = teacher_tokens;
    out->saved_tokens = saved;
    out->savings_fraction = baseline > 0u
        ? (double)saved / (double)baseline : 0.0;
    out->scaffold_early = cfg->scaffold_rounds > 0u;
    out->self_reuse_after = cfg->self_reuse_rounds > 0u &&
                            cfg->scaffold_rounds > 0u &&
                            cfg->scaffold_first;
    out->valid = true;
    (void)reuse_saved;
    return WUBU_ARM4_OK;
}

/* -------------------------------------------------------------------------- */
/* 8. Saved-rollout metadata reuse                                            */
/* -------------------------------------------------------------------------- */

int wubu_arm4_select_rollout_metadata(const WuBuArm4RolloutMeta *rows, size_t n,
                                      uint32_t min_successes,
                                      uint32_t max_successes,
                                      double min_mean_logp,
                                      uint8_t *out_selected, size_t out_cap,
                                      WuBuArm4ReuseReport *out)
{
    if (!rows || !out_selected || !out) return WUBU_ARM4_ERR_ARG;
    if (min_successes > max_successes) return WUBU_ARM4_ERR_ARG;
    if (!arm4_finite(min_mean_logp)) return WUBU_ARM4_ERR_NONFINITE;
    memset(out, 0, sizeof(*out));
    out->rows = n;
    double pass_sum = 0.0;
    size_t selected = 0u;
    uint64_t extras = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (rows[i].group_size == 0u || rows[i].successes > rows[i].group_size) {
            return WUBU_ARM4_ERR_ARG;
        }
        if (!arm4_finite(rows[i].mean_logp)) return WUBU_ARM4_ERR_NONFINITE;
        bool pick = rows[i].successes >= min_successes &&
                    rows[i].successes <= max_successes &&
                    rows[i].mean_logp >= min_mean_logp;
        uint8_t flag = pick ? 1u : 0u;
        if (pick) {
            if (selected >= out_cap) return WUBU_ARM4_ERR_BUFFER;
            out_selected[selected] = (uint8_t)i;
            selected++;
            pass_sum += (double)rows[i].successes / (double)rows[i].group_size;
            if (!rows[i].reused) extras++;
        }
        (void)flag;
    }
    out->selected = selected;
    out->extra_inference_calls = extras;
    out->mean_pass_rate = selected > 0u ? pass_sum / (double)selected : 0.0;
    out->passed = (selected > 0u && extras == 0u);
    return out->passed ? WUBU_ARM4_OK : WUBU_ARM4_ERR_BUDGET;
}

/* -------------------------------------------------------------------------- */
/* 9. Distill-first pipeline ordering gate                                    */
/* -------------------------------------------------------------------------- */

static void arm4_set_reason(WuBuArm4PipelineGate *out, const char *reason)
{
    snprintf(out->reason, sizeof(out->reason), "%s", reason);
}

int wubu_arm4_pipeline_gate(const WuBuArm4PipelineInput *in,
                            WuBuArm4PipelineGate *out)
{
    if (!in || !out) return WUBU_ARM4_ERR_ARG;
    memset(out, 0, sizeof(*out));
    if (in->cold_start_sft_steps == 0u || in->distill_steps == 0u ||
        !in->teacher_quality_passed) {
        out->distill_first = false;
        out->grpo_allowed = false;
        out->passed = false;
        arm4_set_reason(out, "distill_not_first");
        return WUBU_ARM4_ERR_ORDER;
    }
    out->distill_first = true;
    if (in->grpo_steps > 0u) {
        if (in->expected_group_size != 0u &&
            in->grpo_group_size != in->expected_group_size) {
            arm4_set_reason(out, "group_size_mismatch");
            return WUBU_ARM4_ERR_ARG;
        }
        if (!in->hidden_tests_ok) {
            arm4_set_reason(out, "hidden_tests_missing");
            return WUBU_ARM4_ERR_TAMPER;
        }
        if (!in->verifier_tamper_free) {
            arm4_set_reason(out, "verifier_tampered");
            return WUBU_ARM4_ERR_TAMPER;
        }
        if (!in->group_degeneracy_ok) {
            arm4_set_reason(out, "group_degenerate");
            return WUBU_ARM4_ERR_DEGENERATE;
        }
        if (!in->kl_ok) {
            arm4_set_reason(out, "kl_over_budget");
            return WUBU_ARM4_ERR_KL;
        }
        if (!in->reward_hack_probes_ok) {
            arm4_set_reason(out, "reward_hack_probe_failed");
            return WUBU_ARM4_ERR_REWARD_HACK;
        }
    }
    out->grpo_allowed = true;
    out->passed = true;
    arm4_set_reason(out, "ok");
    return WUBU_ARM4_OK;
}

/* -------------------------------------------------------------------------- */
/* 10. Same-seed distill-first versus RL-only arm comparison                  */
/* -------------------------------------------------------------------------- */

int wubu_arm4_compare_arms(const WuBuArm4ArmSummary *distill_first,
                           const WuBuArm4ArmSummary *rl_only,
                           const WuBuArm4ComparisonCfg *cfg,
                           WuBuArm4Comparison *out)
{
    if (!distill_first || !rl_only || !cfg || !out) return WUBU_ARM4_ERR_ARG;
    memset(out, 0, sizeof(*out));
    if (!arm4_finite(distill_first->verifier_accuracy) ||
        !arm4_finite(rl_only->verifier_accuracy) ||
        !arm4_finite(distill_first->max_kl) ||
        !arm4_finite(rl_only->max_kl) ||
        !arm4_finite(distill_first->rollout_tokens) ||
        !arm4_finite(distill_first->rollout_token_baseline) ||
        !arm4_finite(cfg->min_verifier_accuracy) ||
        !arm4_finite(cfg->max_kl) ||
        !arm4_finite(cfg->max_token_ratio)) {
        return WUBU_ARM4_ERR_NONFINITE;
    }
    out->same_seed = (distill_first->seed == rl_only->seed);
    out->same_params = (distill_first->params == rl_only->params);
    out->per_domain_table_present =
        (distill_first->expected_domains > 0u &&
         distill_first->per_domain_rows == distill_first->expected_domains &&
         rl_only->per_domain_rows == distill_first->expected_domains &&
         rl_only->expected_domains == distill_first->expected_domains);
    out->verifier_accuracy_ok =
        distill_first->verifier_accuracy >= cfg->min_verifier_accuracy &&
        rl_only->verifier_accuracy >= cfg->min_verifier_accuracy;
    out->kl_within_bound =
        distill_first->max_kl <= cfg->max_kl &&
        rl_only->max_kl <= cfg->max_kl;
    out->token_cost_ok =
        distill_first->rollout_token_baseline > 0.0 &&
        distill_first->rollout_tokens <=
            distill_first->rollout_token_baseline * cfg->max_token_ratio;
    out->passed = out->same_seed && out->same_params &&
                  out->per_domain_table_present && out->verifier_accuracy_ok &&
                  out->kl_within_bound && out->token_cost_ok;
    return out->passed ? WUBU_ARM4_OK : WUBU_ARM4_ERR_PARITY;
}

/* -------------------------------------------------------------------------- */
/* 11. Executor argv builder for the existing wubu_fast CLI                   */
/* -------------------------------------------------------------------------- */

static int arm4_push_arg(WuBuArm4Argv *out, const char *value)
{
    if (!out || !value) return WUBU_ARM4_ERR_ARG;
    if (out->argc + 1u >= sizeof(out->argv) / sizeof(out->argv[0])) {
        return WUBU_ARM4_ERR_BUFFER;
    }
    size_t len = strlen(value);
    if (len >= WUBU_ARM4_MAX_ARG_LEN) return WUBU_ARM4_ERR_BUFFER;
    memcpy(out->storage[out->argc], value, len + 1u);
    out->argv[out->argc] = out->storage[out->argc];
    out->argc++;
    out->argv[out->argc] = NULL;
    return WUBU_ARM4_OK;
}

static int arm4_push_u64(WuBuArm4Argv *out, const char *flag, uint64_t v)
{
    char buf[32];
    snprintf(buf, sizeof(buf), "%llu", (unsigned long long)v);
    int rc = arm4_push_arg(out, flag);
    if (rc != WUBU_ARM4_OK) return rc;
    return arm4_push_arg(out, buf);
}

int wubu_arm4_build_train_argv(const WuBuArm4TrainSpec *spec,
                               WuBuArm4Argv *out)
{
    if (!spec || !out) return WUBU_ARM4_ERR_ARG;
    if (!spec->binary || !spec->save_path || !spec->scale) {
        return WUBU_ARM4_ERR_ARG;
    }
    if (spec->steps == 0u || spec->batch == 0u || spec->workers == 0u) {
        return WUBU_ARM4_ERR_ARG;
    }
    if (!arm4_finite(spec->lr) || spec->lr < 0.0) return WUBU_ARM4_ERR_LR;
    if (wubu_arm4_sandbox_path_ok(spec->binary, NULL) != WUBU_ARM4_OK) {
        return WUBU_ARM4_ERR_TAMPER;
    }
    memset(out, 0, sizeof(*out));
    int rc = arm4_push_arg(out, spec->binary);
    if (rc != WUBU_ARM4_OK) return rc;

    if (spec->group_size > 0u) {
        if (!spec->load_path) return WUBU_ARM4_ERR_ORDER;
        if (wubu_arm4_sandbox_path_ok(spec->load_path, NULL) != WUBU_ARM4_OK) {
            return WUBU_ARM4_ERR_TAMPER;
        }
        if (wubu_arm4_sandbox_path_ok(spec->save_path, NULL) != WUBU_ARM4_OK) {
            return WUBU_ARM4_ERR_TAMPER;
        }
        rc = arm4_push_arg(out, "--load");
        if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, spec->load_path);
        if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, "--rlvr-grpo");
        if (rc == WUBU_ARM4_OK) rc = arm4_push_u64(out, "--grpo-group-size", spec->group_size);
        if (rc == WUBU_ARM4_OK) rc = arm4_push_u64(out, "--grpo-steps", spec->steps);
        if (rc == WUBU_ARM4_OK) rc = arm4_push_u64(out, "--grpo-tasks",
                                                  spec->grpo_tasks ? spec->grpo_tasks : 1u);
        if (rc == WUBU_ARM4_OK) rc = arm4_push_u64(out, "--grpo-epochs",
                                                  spec->grpo_epochs ? spec->grpo_epochs : 1u);
        if (rc == WUBU_ARM4_OK) rc = arm4_push_u64(out, "--seed", spec->seed);
        if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, "--save");
        if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, spec->save_path);
        if (rc == WUBU_ARM4_OK) {
            char lr_buf[32];
            snprintf(lr_buf, sizeof(lr_buf), "%.8g", spec->lr);
            rc = arm4_push_arg(out, "--grpo-lr");
            if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, lr_buf);
        }
        return rc;
    }

    if (!spec->train_path) return WUBU_ARM4_ERR_ARG;
    if (wubu_arm4_sandbox_path_ok(spec->train_path, NULL) != WUBU_ARM4_OK) {
        return WUBU_ARM4_ERR_TAMPER;
    }
    if (wubu_arm4_sandbox_path_ok(spec->save_path, NULL) != WUBU_ARM4_OK) {
        return WUBU_ARM4_ERR_TAMPER;
    }
    rc = arm4_push_arg(out, "--train");
    if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, spec->train_path);
    if (rc == WUBU_ARM4_OK && spec->val_path) {
        if (wubu_arm4_sandbox_path_ok(spec->val_path, NULL) != WUBU_ARM4_OK) {
            return WUBU_ARM4_ERR_TAMPER;
        }
        rc = arm4_push_arg(out, "--val");
        if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, spec->val_path);
    }
    if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, "--scale");
    if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, spec->scale);
    if (rc == WUBU_ARM4_OK) rc = arm4_push_u64(out, "--steps", spec->steps);
    if (rc == WUBU_ARM4_OK) rc = arm4_push_u64(out, "--batch", spec->batch);
    if (rc == WUBU_ARM4_OK) rc = arm4_push_u64(out, "--workers", spec->workers);
    if (rc == WUBU_ARM4_OK && spec->lr > 0.0) {
        char lr_buf[32];
        snprintf(lr_buf, sizeof(lr_buf), "%.8g", spec->lr);
        rc = arm4_push_arg(out, "--lr");
        if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, lr_buf);
    }
    if (rc == WUBU_ARM4_OK) rc = arm4_push_u64(out, "--seed", spec->seed);
    if (rc == WUBU_ARM4_OK && spec->load_path) {
        if (wubu_arm4_sandbox_path_ok(spec->load_path, NULL) != WUBU_ARM4_OK) {
            return WUBU_ARM4_ERR_TAMPER;
        }
        rc = arm4_push_arg(out, "--resume");
        if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, spec->load_path);
    }
    if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, "--save");
    if (rc == WUBU_ARM4_OK) rc = arm4_push_arg(out, spec->save_path);
    return rc;
}

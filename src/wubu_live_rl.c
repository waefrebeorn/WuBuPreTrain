/*
 * wubu_live_rl.c -- Live verifiable RL post-training loop over held-out math,
 *                   code and OS-shell tasks with exact verifier rewards.
 *
 * Reuses the existing WuBu primitives rather than forking them:
 *   - wubu_sym_eval()          exact integer verifier for math + code tasks
 *   - wubu_os_tool_eval()      WuBuOS trapped tool evaluator for OS tasks
 *   - wubu_rlvr_group_advantages()  group-normalised GRPO advantages
 *   - wubu_seq_logits() / wubu_seq_last_token_loss_grad()  live model policy
 *
 * Every tuning knob is carried by WuBuLiveRlCfg / WuBuLiveRlSuiteCfg.
 */
#include "wubu_live_rl.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ==========================================================================
 * Deterministic RNG + small numeric helpers
 * ========================================================================== */

static uint64_t live_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double live_uniform01(uint64_t *state)
{
    uint64_t x = live_splitmix64(state) >> 11;
    return (double)x * (1.0 / 9007199254740992.0);
}

static uint64_t live_mix3(uint64_t a, uint64_t b, uint64_t c)
{
    uint64_t h = 1469598103934665603ull;
    h ^= a; h *= 1099511628211ull;
    h ^= b; h *= 1099511628211ull;
    h ^= c; h *= 1099511628211ull;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return h;
}

static bool live_eval_expr(const char *expr, int64_t *out)
{
    WuBuSymResult sr;
    memset(&sr, 0, sizeof(sr));
    if (!expr || wubu_sym_eval(expr, strlen(expr), &sr) != 0 || !sr.valid) return false;
    if (out) *out = sr.value;
    return true;
}

static bool live_os_eval(const char *expr, int64_t *out)
{
    WuBuOSToolResult tr;
    memset(&tr, 0, sizeof(tr));
    if (!expr) return false;
    if (wubu_os_tool_eval(NULL, expr, strlen(expr), &tr) != WUBU_OS_OK || !tr.valid)
        return false;
    if (out) *out = tr.value;
    return true;
}

static bool live_format_digits(int64_t value, char *buf, size_t cap, uint32_t *n_out)
{
    if (value < 0 || !buf || cap == 0u) return false;
    int n = snprintf(buf, cap, "%lld", (long long)value);
    if (n <= 0 || (size_t)n >= cap) return false;
    if (n_out) *n_out = (uint32_t)n;
    return true;
}

/* ==========================================================================
 * Deterministic task generation (one generator per domain)
 * ========================================================================== */

static bool live_gen_math(const WuBuLiveRlSuiteCfg *cfg, uint64_t seed,
                          uint32_t attempt, WuBuLiveRlTask *out)
{
    uint64_t h = live_mix3(seed, 0x4D415448ull, attempt);
    uint32_t a = 1u + (uint32_t)(h % cfg->operand_max);
    uint32_t b = 1u + (uint32_t)((h >> 17) % cfg->operand_max);
    uint32_t c = 1u + (uint32_t)((h >> 33) % cfg->operand_max);
    uint32_t d = 1u + (uint32_t)((h >> 47) % cfg->operand_max);
    uint32_t kind = (uint32_t)((h >> 9) % 6u);
    char expr[WUBU_LIVE_RL_EXPR_MAX];
    switch (kind) {
    case 0u: snprintf(expr, sizeof(expr), "%u+%u", a, b); break;
    case 1u: snprintf(expr, sizeof(expr), "%u-%u",
                      (unsigned)(a >= b ? a : b), (unsigned)(a >= b ? b : a)); break;
    case 2u: snprintf(expr, sizeof(expr), "%u*%u", a, b); break;
    case 3u: snprintf(expr, sizeof(expr), "%u+%u*%u", a, b % 5u + 1u, c % 5u + 1u); break;
    case 4u: snprintf(expr, sizeof(expr), "(%u+%u)*%u", a, b, c % 4u + 1u); break;
    default: snprintf(expr, sizeof(expr), "min(%u,%u)+max(%u,%u)", a, b, c, d); break;
    }
    int64_t expected = 0;
    if (!live_eval_expr(expr, &expected) || expected < 0) return false;
    char digits[WUBU_LIVE_RL_DIGITS_MAX + 1u];
    uint32_t nd = 0;
    if (!live_format_digits(expected, digits, sizeof(digits), &nd)) return false;
    if (nd == 0u || nd > cfg->max_digits) return false;

    memset(out, 0, sizeof(*out));
    out->domain = WUBU_LIVE_RL_DOMAIN_MATH;
    out->expected = expected;
    out->n_digits = nd;
    memcpy(out->digits, digits, nd + 1u);
    memcpy(out->expr, expr, strlen(expr) + 1u);
    snprintf(out->prompt, sizeof(out->prompt), "math:%s=", expr);
    return true;
}

static bool live_gen_code(const WuBuLiveRlSuiteCfg *cfg, uint64_t seed,
                          uint32_t attempt, WuBuLiveRlTask *out)
{
    uint64_t h = live_mix3(seed, 0x434F4445ull, attempt);
    uint32_t x = 1u + (uint32_t)(h % cfg->operand_max);
    uint32_t y = 1u + (uint32_t)((h >> 17) % cfg->operand_max);
    uint32_t kind = (uint32_t)((h >> 9) % 5u);
    const char *body = NULL;
    char expr[WUBU_LIVE_RL_EXPR_MAX];
    switch (kind) {
    case 0u: body = "x*y+2";    snprintf(expr, sizeof(expr), "%u*%u+2", x, y); break;
    case 1u: body = "x+y*3";    snprintf(expr, sizeof(expr), "%u+%u*3", x, y); break;
    case 2u: body = "x*x-y";    snprintf(expr, sizeof(expr), "%u*%u-%u", x, x, y); break;
    case 3u: body = "(x+y)*2";  snprintf(expr, sizeof(expr), "(%u+%u)*2", x, y); break;
    default: body = "max(x,y)-min(x,y)";
             snprintf(expr, sizeof(expr), "max(%u,%u)-min(%u,%u)", x, y, x, y); break;
    }
    int64_t expected = 0;
    if (!live_eval_expr(expr, &expected) || expected < 0) return false;
    char digits[WUBU_LIVE_RL_DIGITS_MAX + 1u];
    uint32_t nd = 0;
    if (!live_format_digits(expected, digits, sizeof(digits), &nd)) return false;
    if (nd == 0u || nd > cfg->max_digits) return false;

    memset(out, 0, sizeof(*out));
    out->domain = WUBU_LIVE_RL_DOMAIN_CODE;
    out->expected = expected;
    out->n_digits = nd;
    memcpy(out->digits, digits, nd + 1u);
    memcpy(out->expr, expr, strlen(expr) + 1u);
    snprintf(out->prompt, sizeof(out->prompt), "code:%u,%u:%s=", x, y, body);
    return true;
}

static bool live_gen_os(const WuBuLiveRlSuiteCfg *cfg, uint64_t seed,
                        uint32_t attempt, WuBuLiveRlTask *out)
{
    uint64_t h = live_mix3(seed, 0x4F53484Cull, attempt);
    uint32_t a = 1u + (uint32_t)(h % cfg->operand_max);
    uint32_t b = 1u + (uint32_t)((h >> 17) % cfg->operand_max);
    uint32_t c = 1u + (uint32_t)((h >> 33) % cfg->operand_max);
    uint32_t kind = (uint32_t)((h >> 9) % 4u);
    char expr[WUBU_LIVE_RL_EXPR_MAX];
    switch (kind) {
    case 0u: snprintf(expr, sizeof(expr), "%u+%u*%u", a, b, c); break;
    case 1u: snprintf(expr, sizeof(expr), "min(%u,%u)+max(%u,%u)", a, b, a, c); break;
    case 2u: snprintf(expr, sizeof(expr), "gcd(%u,%u)+%u", a, b, c); break;
    default: snprintf(expr, sizeof(expr), "(%u+%u)*%u", a, b,
                      (unsigned)(c % 4u + 1u)); break;
    }
    int64_t expected = 0;
    if (!live_os_eval(expr, &expected) || expected < 0) return false;
    char digits[WUBU_LIVE_RL_DIGITS_MAX + 1u];
    uint32_t nd = 0;
    if (!live_format_digits(expected, digits, sizeof(digits), &nd)) return false;
    if (nd == 0u || nd > cfg->max_digits) return false;

    memset(out, 0, sizeof(*out));
    out->domain = WUBU_LIVE_RL_DOMAIN_OS;
    out->expected = expected;
    out->n_digits = nd;
    memcpy(out->digits, digits, nd + 1u);
    memcpy(out->expr, expr, strlen(expr) + 1u);
    snprintf(out->prompt, sizeof(out->prompt), "os:%s=", expr);
    return true;
}

typedef bool (*LiveGenFn)(const WuBuLiveRlSuiteCfg *, uint64_t, uint32_t,
                          WuBuLiveRlTask *);

static const LiveGenFn LIVE_GENERATORS[WUBU_LIVE_RL_DOMAINS] = {
    live_gen_math, live_gen_code, live_gen_os
};

static bool live_prompt_used(const WuBuLiveRlTask *tasks, size_t n,
                             const char *prompt)
{
    for (size_t i = 0u; i < n; i++) {
        if (strcmp(tasks[i].prompt, prompt) == 0) return true;
    }
    return false;
}

void wubu_live_rl_default_suite_cfg(WuBuLiveRlSuiteCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->train_per_domain = 16u;
    cfg->heldout_per_domain = 8u;
    cfg->operand_max = 9u;
    cfg->max_digits = 2u;
    cfg->train_seed = 0x4C52545241494E31ull;
    cfg->heldout_seed = 0x4C5254484F4C4431ull;
}

int wubu_live_rl_suite_build(const WuBuLiveRlSuiteCfg *cfg, WuBuLiveRlSuite *out)
{
    if (!cfg || !out) return WUBU_LIVE_RL_ERR_ARG;
    memset(out, 0, sizeof(*out));
    if (cfg->operand_max == 0u || cfg->max_digits == 0u ||
        cfg->max_digits > WUBU_LIVE_RL_DIGITS_MAX) return WUBU_LIVE_RL_ERR_ARG;
    size_t n_train = (size_t)cfg->train_per_domain * WUBU_LIVE_RL_DOMAINS;
    size_t n_held = (size_t)cfg->heldout_per_domain * WUBU_LIVE_RL_DOMAINS;
    if (n_train == 0u || n_held == 0u || n_train > WUBU_LIVE_RL_TASKS_MAX ||
        n_held > WUBU_LIVE_RL_TASKS_MAX) return WUBU_LIVE_RL_ERR_ARG;

    out->train = (WuBuLiveRlTask *)calloc(n_train, sizeof(WuBuLiveRlTask));
    out->held = (WuBuLiveRlTask *)calloc(n_held, sizeof(WuBuLiveRlTask));
    if (!out->train || !out->held) {
        wubu_live_rl_suite_free(out);
        return WUBU_LIVE_RL_ERR_NOMEM;
    }

    const uint32_t max_attempts = 200000u;
    size_t tr = 0u;
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_DOMAINS; d++) {
        for (uint32_t i = 0u; i < cfg->train_per_domain; i++) {
            WuBuLiveRlTask t;
            bool ok = false;
            for (uint32_t attempt = 0u; attempt < max_attempts; attempt++) {
                if (!LIVE_GENERATORS[d](cfg, cfg->train_seed,
                                        (uint32_t)(i * max_attempts + attempt), &t))
                    continue;
                if (live_prompt_used(out->train, tr, t.prompt)) continue;
                ok = true;
                break;
            }
            if (!ok) {
                wubu_live_rl_suite_free(out);
                return WUBU_LIVE_RL_ERR_VERIFIER;
            }
            t.id = (uint32_t)tr;
            t.held_out = false;
            out->train[tr++] = t;
            out->domain_train[d]++;
        }
    }

    size_t he = 0u;
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_DOMAINS; d++) {
        for (uint32_t i = 0u; i < cfg->heldout_per_domain; i++) {
            WuBuLiveRlTask t;
            bool ok = false;
            for (uint32_t attempt = 0u; attempt < max_attempts; attempt++) {
                uint32_t idx = (uint32_t)(i * max_attempts + attempt);
                if (!LIVE_GENERATORS[d](cfg, cfg->heldout_seed, idx, &t)) continue;
                if (live_prompt_used(out->train, tr, t.prompt)) continue;
                if (live_prompt_used(out->held, he, t.prompt)) continue;
                ok = true;
                break;
            }
            if (!ok) {
                wubu_live_rl_suite_free(out);
                return WUBU_LIVE_RL_ERR_VERIFIER;
            }
            t.id = (uint32_t)he;
            t.held_out = true;
            out->held[he++] = t;
            out->domain_held[d]++;
        }
    }

    out->n_train = tr;
    out->n_held = he;
    out->overlap = 0u;
    for (size_t i = 0u; i < out->n_held; i++) {
        if (live_prompt_used(out->train, out->n_train, out->held[i].prompt))
            out->overlap++;
    }
    return WUBU_LIVE_RL_OK;
}

void wubu_live_rl_suite_free(WuBuLiveRlSuite *suite)
{
    if (!suite) return;
    free(suite->train);
    free(suite->held);
    memset(suite, 0, sizeof(*suite));
}

/* ==========================================================================
 * Exact verifier (completion parser + per-domain exact recomputation)
 * ========================================================================== */

static bool live_parse_answer(const char *completion, int64_t *out)
{
    if (!completion || !out) return false;
    const char *p = completion;
    while (*p != '\0' && isspace((unsigned char)*p)) p++;
    const char *tag = strstr(p, "<answer>");
    if (tag) p = tag + 8;
    if (strncmp(p, "return", 6u) == 0 && !isalnum((unsigned char)p[6])) p += 6;
    while (*p != '\0' && isspace((unsigned char)*p)) p++;

    bool neg = false;
    if (*p == '+' || *p == '-') { neg = (*p == '-'); p++; }
    if (!isdigit((unsigned char)*p)) return false;
    uint64_t acc = 0u;
    while (isdigit((unsigned char)*p)) {
        uint64_t d = (uint64_t)(*p - '0');
        if (acc > (UINT64_MAX - d) / 10u) return false;
        acc = acc * 10u + d;
        p++;
    }
    while (*p != '\0' && isspace((unsigned char)*p)) p++;
    if (*p == ';') { p++; while (*p != '\0' && isspace((unsigned char)*p)) p++; }
    if (strncmp(p, "</answer>", 9u) == 0) {
        p += 9;
        while (*p != '\0' && isspace((unsigned char)*p)) p++;
    }
    if (*p != '\0') return false;
    if (neg) {
        if (acc > (uint64_t)INT64_MAX + 1u) return false;
        *out = (acc == (uint64_t)INT64_MAX + 1u) ? INT64_MIN : -(int64_t)acc;
    } else {
        if (acc > (uint64_t)INT64_MAX) return false;
        *out = (int64_t)acc;
    }
    return true;
}

static double live_digit_shape(int64_t answer, const WuBuLiveRlTask *task)
{
    if (!task || task->n_digits == 0u || task->n_digits > WUBU_LIVE_RL_DIGITS_MAX)
        return 0.0;
    if (answer < 0) return 0.0;
    char tmp[32];
    int len = snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)answer);
    if (len <= 0 || (uint32_t)len > task->n_digits) return 0.0;
    uint32_t pad = task->n_digits - (uint32_t)len;
    uint32_t matches = 0u;
    for (uint32_t i = 0u; i < task->n_digits; i++) {
        char c = (i < pad) ? '0' : tmp[i - pad];
        if (c == task->digits[i]) matches++;
    }
    return (double)matches / (double)task->n_digits;
}

int wubu_live_rl_verify(const WuBuLiveRlTask *task, const char *completion,
                        double *out_reward, double *out_exact,
                        double *out_shape, int64_t *out_answer)
{
    if (!task || !completion) return WUBU_LIVE_RL_ERR_ARG;
    if (out_reward) *out_reward = 0.0;
    if (out_exact) *out_exact = 0.0;
    if (out_shape) *out_shape = 0.0;
    if (out_answer) *out_answer = 0;

    int64_t answer = 0;
    bool parsed = live_parse_answer(completion, &answer);
    bool verified = false;
    switch (task->domain) {
    case WUBU_LIVE_RL_DOMAIN_MATH:
    case WUBU_LIVE_RL_DOMAIN_CODE: {
        int64_t ev = 0;
        verified = live_eval_expr(task->expr, &ev) && ev == task->expected;
        break;
    }
    case WUBU_LIVE_RL_DOMAIN_OS: {
        int64_t ev = 0;
        verified = live_os_eval(task->expr, &ev) && ev == task->expected;
        break;
    }
    default:
        return WUBU_LIVE_RL_ERR_ARG;
    }
    if (!verified) return WUBU_LIVE_RL_ERR_VERIFIER;

    double exact = (parsed && answer == task->expected) ? 1.0 : 0.0;
    double shape = parsed ? live_digit_shape(answer, task) : 0.0;
    if (out_reward) *out_reward = exact;
    if (out_exact) *out_exact = exact;
    if (out_shape) *out_shape = shape;
    if (out_answer) *out_answer = parsed ? answer : 0;
    return WUBU_LIVE_RL_OK;
}

/* ==========================================================================
 * Policy helpers: digit softmax, greedy decode, rollout sampling
 * ========================================================================== */

static void live_digit_probs(const float *logits, double probs[WUBU_LIVE_RL_ACTION_VOCAB])
{
    double mx = (double)logits[(unsigned char)'0'];
    for (uint32_t d = 1u; d < WUBU_LIVE_RL_ACTION_VOCAB; d++) {
        double v = (double)logits[(unsigned char)('0' + d)];
        if (v > mx) mx = v;
    }
    double sum = 0.0;
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_ACTION_VOCAB; d++) {
        double e = exp((double)logits[(unsigned char)('0' + d)] - mx);
        probs[d] = e;
        sum += e;
    }
    double inv = (sum > 1e-300) ? (1.0 / sum) : 1.0;
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_ACTION_VOCAB; d++) probs[d] *= inv;
}

static uint32_t live_active_loops(const WuBuModel *m)
{
    uint32_t loops = (m && m->cfg.n_loops > 0u) ? (uint32_t)m->cfg.n_loops : 1u;
    return loops;
}

static int live_greedy_completion(const WuBuModel *m, const WuBuLiveRlTask *task,
                                  char *out, size_t cap)
{
    if (!m || !task || !out || cap == 0u) return -1;
    if (task->n_digits == 0u || task->n_digits >= cap) return -1;
    size_t plen = strlen(task->prompt);
    if (plen == 0u || plen + task->n_digits >= WUBU_LIVE_RL_PROMPT_MAX +
        WUBU_LIVE_RL_DIGITS_MAX) return -1;

    uint8_t toks[WUBU_LIVE_RL_PROMPT_MAX + WUBU_LIVE_RL_DIGITS_MAX];
    memcpy(toks, task->prompt, plen);
    const uint32_t loops = live_active_loops(m);
    for (uint32_t j = 0u; j < task->n_digits; j++) {
        float logits[WUBU_MODEL_VOCAB];
        if (wubu_seq_logits(m, toks, plen + j, loops, logits) != 0) return -1;
        uint32_t best = 0u;
        double bestv = (double)logits[(unsigned char)'0'];
        for (uint32_t d = 1u; d < WUBU_LIVE_RL_ACTION_VOCAB; d++) {
            double v = (double)logits[(unsigned char)('0' + d)];
            if (v > bestv) { bestv = v; best = d; }
        }
        toks[plen + j] = (uint8_t)('0' + best);
        out[j] = (char)('0' + best);
    }
    out[task->n_digits] = '\0';
    return 0;
}

int wubu_live_rl_evaluate(const WuBuModel *m, const WuBuLiveRlTask *tasks,
                          size_t n_tasks, WuBuLiveRlEval *out)
{
    if (!m || !tasks || !out) return WUBU_LIVE_RL_ERR_ARG;
    memset(out, 0, sizeof(*out));
    out->finite = 1;
    char completion[WUBU_LIVE_RL_DIGITS_MAX + 1u];
    for (size_t i = 0u; i < n_tasks; i++) {
        const WuBuLiveRlTask *t = &tasks[i];
        if (t->domain >= WUBU_LIVE_RL_DOMAINS) return WUBU_LIVE_RL_ERR_ARG;
        double reward = 0.0, exact = 0.0, shape = 0.0;
        int64_t answer = 0;
        if (live_greedy_completion(m, t, completion, sizeof(completion)) != 0) {
            out->finite = 0;
            return WUBU_LIVE_RL_ERR_VERIFIER;
        }
        if (wubu_live_rl_verify(t, completion, &reward, &exact, &shape, &answer) !=
            WUBU_LIVE_RL_OK) {
            out->finite = 0;
            return WUBU_LIVE_RL_ERR_VERIFIER;
        }
        out->n_tasks++;
        out->total[t->domain]++;
        if (exact >= 0.5) {
            out->n_exact++;
            out->exact[t->domain]++;
        }
    }
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_DOMAINS; d++) {
        if (out->total[d] > 0u)
            out->accuracy[d] = (double)out->exact[d] / (double)out->total[d];
        if (!isfinite(out->accuracy[d])) out->finite = 0;
    }
    out->overall_accuracy = (out->n_tasks > 0u)
        ? (double)out->n_exact / (double)out->n_tasks : 0.0;
    if (!isfinite(out->overall_accuracy)) out->finite = 0;
    return WUBU_LIVE_RL_OK;
}

typedef struct {
    uint32_t n_digits;
    uint8_t  digits[WUBU_LIVE_RL_DIGITS_MAX];
    double   logp[WUBU_LIVE_RL_DIGITS_MAX];
    double   reward;
    double   exact;
    double   digit_exact[WUBU_LIVE_RL_DIGITS_MAX];
} LiveRollout;

static int live_sample_rollout(const WuBuModel *m, const WuBuLiveRlTask *task,
                               double dense_weight, uint64_t *rng,
                               LiveRollout *out)
{
    if (!m || !task || !rng || !out) return -1;
    if (task->n_digits == 0u || task->n_digits > WUBU_LIVE_RL_DIGITS_MAX) return -1;
    size_t plen = strlen(task->prompt);
    uint8_t toks[WUBU_LIVE_RL_PROMPT_MAX + WUBU_LIVE_RL_DIGITS_MAX];
    if (plen == 0u || plen + task->n_digits >= sizeof(toks)) return -1;
    memcpy(toks, task->prompt, plen);
    memset(out, 0, sizeof(*out));
    out->n_digits = task->n_digits;

    const uint32_t loops = live_active_loops(m);
    for (uint32_t j = 0u; j < task->n_digits; j++) {
        float logits[WUBU_MODEL_VOCAB];
        if (wubu_seq_logits(m, toks, plen + j, loops, logits) != 0) return -1;
        double probs[WUBU_LIVE_RL_ACTION_VOCAB];
        live_digit_probs(logits, probs);
        double u = live_uniform01(rng);
        uint32_t a = WUBU_LIVE_RL_ACTION_VOCAB - 1u;
        double acc = 0.0;
        for (uint32_t d = 0u; d < WUBU_LIVE_RL_ACTION_VOCAB; d++) {
            acc += probs[d];
            if (u < acc) { a = d; break; }
        }
        out->digits[j] = (uint8_t)a;
        out->logp[j] = log((probs[a] > 1e-300) ? probs[a] : 1e-300);
        toks[plen + j] = (uint8_t)('0' + a);
    }

    char completion[WUBU_LIVE_RL_DIGITS_MAX + 1u];
    for (uint32_t j = 0u; j < task->n_digits; j++)
        completion[j] = (char)('0' + out->digits[j]);
    completion[task->n_digits] = '\0';

    double reward = 0.0, exact = 0.0, shape = 0.0;
    int64_t answer = 0;
    if (wubu_live_rl_verify(task, completion, &reward, &exact, &shape, &answer) !=
        WUBU_LIVE_RL_OK) return -1;
    out->exact = exact;
    out->reward = reward + dense_weight * shape;
    for (uint32_t j = 0u; j < task->n_digits; j++) {
        out->digit_exact[j] =
            (out->digits[j] == (uint8_t)(task->digits[j] - '0')) ? 1.0 : 0.0;
    }
    if (!isfinite(out->reward)) return -1;
    return 0;
}

/* ==========================================================================
 * AdamW update with global gradient clip
 * ========================================================================== */

static int live_all_finite(const WuBuModel *m)
{
    if (!m || !m->params) return 0;
    for (size_t i = 0u; i < m->n_params; i++) {
        if (!isfinite((double)m->params[i])) return 0;
    }
    return 1;
}

static int live_adamw_step(WuBuModel *m, const double *grad,
                           const WuBuLiveRlCfg *cfg, double *out_gnorm)
{
    if (!m || !grad || !cfg) return -1;
    double gnorm = 0.0;
    for (size_t i = 0u; i < m->n_params; i++) gnorm += grad[i] * grad[i];
    gnorm = sqrt(gnorm);
    if (out_gnorm) *out_gnorm = gnorm;
    if (!isfinite(gnorm)) return -1;

    double scale = 1.0;
    if (cfg->grad_clip > 0.0 && gnorm > cfg->grad_clip) scale = cfg->grad_clip / gnorm;

    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) return -1;

    m->step += 1u;
    const double b1 = cfg->adam_beta1;
    const double b2 = cfg->adam_beta2;
    const double eps = cfg->adam_eps;
    const double bc1 = 1.0 - pow(b1, (double)m->step);
    const double bc2 = 1.0 - pow(b2, (double)m->step);
    for (size_t i = 0u; i < m->n_params; i++) {
        double g = grad[i] * scale;
        double mv = b1 * (double)m->opt_m[i] + (1.0 - b1) * g;
        double vv = b2 * (double)m->opt_v[i] + (1.0 - b2) * g * g;
        m->opt_m[i] = (float)mv;
        m->opt_v[i] = (float)vv;
        double mh = mv / (bc1 > 1e-30 ? bc1 : 1.0);
        double vh = vv / (bc2 > 1e-30 ? bc2 : 1.0);
        double upd = cfg->lr * mh / (sqrt(vh) + eps);
        double np = (double)m->params[i] - upd;
        if (!isfinite(np)) return -1;
        m->params[i] = (float)np;
    }
    return live_all_finite(m) ? 0 : -1;
}

/* ==========================================================================
 * Snapshots (params + AdamW moments + step counter)
 * ========================================================================== */

typedef struct {
    float   *params;
    float   *opt_m;
    float   *opt_v;
    uint64_t step;
} LiveSnapshot;

static void live_snapshot_free(LiveSnapshot *s)
{
    if (!s) return;
    free(s->params);
    free(s->opt_m);
    free(s->opt_v);
    memset(s, 0, sizeof(*s));
}

static int live_snapshot_take(const WuBuModel *m, LiveSnapshot *s)
{
    if (!m || !s) return -1;
    memset(s, 0, sizeof(*s));
    s->params = (float *)malloc(m->n_params * sizeof(float));
    if (!s->params) return -1;
    memcpy(s->params, m->params, m->n_params * sizeof(float));
    if (m->opt_m) {
        s->opt_m = (float *)malloc(m->n_params * sizeof(float));
        if (!s->opt_m) { live_snapshot_free(s); return -1; }
        memcpy(s->opt_m, m->opt_m, m->n_params * sizeof(float));
    }
    if (m->opt_v) {
        s->opt_v = (float *)malloc(m->n_params * sizeof(float));
        if (!s->opt_v) { live_snapshot_free(s); return -1; }
        memcpy(s->opt_v, m->opt_v, m->n_params * sizeof(float));
    }
    s->step = m->step;
    return 0;
}

static int live_snapshot_refresh(const WuBuModel *m, LiveSnapshot *s)
{
    if (!m || !s || !s->params) return -1;
    memcpy(s->params, m->params, m->n_params * sizeof(float));
    if (s->opt_m) {
        if (!m->opt_m) { free(s->opt_m); s->opt_m = NULL; }
        else memcpy(s->opt_m, m->opt_m, m->n_params * sizeof(float));
    }
    if (!s->opt_m && m->opt_m) {
        s->opt_m = (float *)malloc(m->n_params * sizeof(float));
        if (!s->opt_m) return -1;
        memcpy(s->opt_m, m->opt_m, m->n_params * sizeof(float));
    }
    if (s->opt_v) {
        if (!m->opt_v) { free(s->opt_v); s->opt_v = NULL; }
        else memcpy(s->opt_v, m->opt_v, m->n_params * sizeof(float));
    }
    if (!s->opt_v && m->opt_v) {
        s->opt_v = (float *)malloc(m->n_params * sizeof(float));
        if (!s->opt_v) return -1;
        memcpy(s->opt_v, m->opt_v, m->n_params * sizeof(float));
    }
    s->step = m->step;
    return 0;
}

static void live_snapshot_restore(WuBuModel *m, const LiveSnapshot *s)
{
    if (!m || !s || !s->params) return;
    memcpy(m->params, s->params, m->n_params * sizeof(float));
    if (s->opt_m) {
        if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
        if (m->opt_m) memcpy(m->opt_m, s->opt_m, m->n_params * sizeof(float));
    }
    if (s->opt_v) {
        if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
        if (m->opt_v) memcpy(m->opt_v, s->opt_v, m->n_params * sizeof(float));
    }
    m->step = s->step;
}

int wubu_live_rl_guard_regression(WuBuModel *m, const float *best_params,
                                  size_t n_params, double acc_best,
                                  double acc_now, double max_drop_pp)
{
    if (!m || !best_params || n_params != m->n_params) return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(acc_best) || !isfinite(acc_now) ||
        !isfinite(max_drop_pp) || max_drop_pp < 0.0) return WUBU_LIVE_RL_ERR_ARG;
    if (acc_now < acc_best - max_drop_pp / 100.0) {
        memcpy(m->params, best_params, n_params * sizeof(float));
        return 1;
    }
    return 0;
}

/* ==========================================================================
 * Config
 * ========================================================================== */

void wubu_live_rl_default_cfg(WuBuLiveRlCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    wubu_live_rl_default_suite_cfg(&cfg->suite);
    cfg->group_size = 4u;
    cfg->steps = 24u;
    cfg->tasks_per_step = 2u;
    cfg->ppo_epochs = 2u;
    cfg->eval_every = 8u;
    cfg->domain_mask = (1u << WUBU_LIVE_RL_DOMAINS) - 1u;
    cfg->lr = 0.0005;
    cfg->beta = 0.02;
    cfg->clip_eps = 0.2;
    cfg->advantage_eps = 1e-6;
    cfg->grad_clip = 1.0;
    cfg->dense_weight = 0.25;
    cfg->max_bn2 = 1.0;
    cfg->max_kl = 5.0;
    cfg->max_drop_pp = 5.0;
    cfg->adam_beta1 = 0.9;
    cfg->adam_beta2 = 0.999;
    cfg->adam_eps = 1e-8;
    cfg->seed = 0x4C495645524C3031ull;
}

int wubu_live_rl_validate_cfg(const WuBuLiveRlCfg *cfg)
{
    if (!cfg) return WUBU_LIVE_RL_ERR_ARG;
    if (cfg->group_size < 2u || cfg->group_size > 1024u) return WUBU_LIVE_RL_ERR_ARG;
    if (cfg->steps == 0u || cfg->tasks_per_step == 0u) return WUBU_LIVE_RL_ERR_ARG;
    if (cfg->ppo_epochs == 0u || cfg->eval_every == 0u) return WUBU_LIVE_RL_ERR_ARG;
    if (cfg->domain_mask == 0u ||
        (cfg->domain_mask & ~((1u << WUBU_LIVE_RL_DOMAINS) - 1u)) != 0u)
        return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->lr) || cfg->lr <= 0.0) return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->beta) || cfg->beta < 0.0) return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->clip_eps) || cfg->clip_eps < 0.0 || cfg->clip_eps >= 1.0)
        return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->advantage_eps) || cfg->advantage_eps < 0.0)
        return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->grad_clip) || cfg->grad_clip < 0.0) return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->dense_weight) || cfg->dense_weight < 0.0)
        return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->max_bn2) || cfg->max_bn2 <= 0.0) return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->max_kl) || cfg->max_kl < 0.0) return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->max_drop_pp) || cfg->max_drop_pp < 0.0)
        return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->adam_beta1) || cfg->adam_beta1 <= 0.0 || cfg->adam_beta1 >= 1.0)
        return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->adam_beta2) || cfg->adam_beta2 <= 0.0 || cfg->adam_beta2 >= 1.0)
        return WUBU_LIVE_RL_ERR_ARG;
    if (!isfinite(cfg->adam_eps) || cfg->adam_eps <= 0.0) return WUBU_LIVE_RL_ERR_ARG;
    return WUBU_LIVE_RL_OK;
}

/* PPO/GRPO ratio and k3 KL are defined over the digit-restricted policy
 * p_digit = softmax over '0'..'9'.  wubu_seq_last_token_loss_grad() returns
 * the gradient of the full-vocabulary cross-entropy, which also pulls on the
 * digit renormaliser Z = sum_d p_full('0' + d):
 *   -log p_digit(a) = -log p_full(a) + log Z
 *   grad(-log p_digit(a)) = grad(-log p_full(a))
 *                         - sum_d p_digit(d) * grad(-log p_full(d))
 * Without the renormalisation correction the update is scaled by Z (tiny for
 * byte-vocabulary models) and leaks probability mass onto non-digit tokens. */
static int live_digit_policy_grad(const WuBuModel *m, uint8_t *toks,
                                  size_t prefix_len, uint32_t action,
                                  const double *p_digit,
                                  double *grad_out, double *grad_tmp,
                                  double *out_max_bn2)
{
    if (!m || !toks || !p_digit || !grad_out || !grad_tmp) return -1;
    const size_t n_params = m->n_params;
    memset(grad_out, 0, n_params * sizeof(double));
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_ACTION_VOCAB; d++) {
        const double weight = (d == action ? 1.0 : 0.0) - p_digit[d];
        if (fabs(weight) < 1e-15) continue;
        toks[prefix_len] = (uint8_t)('0' + d);
        memset(grad_tmp, 0, n_params * sizeof(double));
        double bn2 = 0.0;
        (void)wubu_seq_last_token_loss_grad(m, toks, prefix_len + 1u,
                                            grad_tmp, &bn2);
        if (out_max_bn2 && bn2 > *out_max_bn2) *out_max_bn2 = bn2;
        for (size_t k = 0u; k < n_params; k++) {
            if (!isfinite(grad_tmp[k])) return -1;
            grad_out[k] += weight * grad_tmp[k];
        }
    }
    toks[prefix_len] = (uint8_t)('0' + action);
    return 0;
}

int wubu_live_rl_digit_policy_grad(const WuBuModel *m, const uint8_t *tokens,
                                   size_t prefix_len, uint32_t action,
                                   double *grad_out, double *out_max_bn2)
{
    if (!m || !tokens || !grad_out || m->n_params == 0u) return WUBU_LIVE_RL_ERR_ARG;
    if (action >= WUBU_LIVE_RL_ACTION_VOCAB || prefix_len == 0u ||
        prefix_len >= WUBU_LIVE_RL_PROMPT_MAX) return WUBU_LIVE_RL_ERR_ARG;
    uint8_t toks[WUBU_LIVE_RL_PROMPT_MAX + WUBU_LIVE_RL_DIGITS_MAX];
    memcpy(toks, tokens, prefix_len);
    toks[prefix_len] = (uint8_t)('0' + action);
    float logits[WUBU_MODEL_VOCAB];
    if (wubu_seq_logits(m, toks, prefix_len, live_active_loops(m), logits) != 0)
        return WUBU_LIVE_RL_ERR_VERIFIER;
    double p_digit[WUBU_LIVE_RL_ACTION_VOCAB];
    live_digit_probs(logits, p_digit);
    double *tmp = (double *)malloc(m->n_params * sizeof(double));
    if (!tmp) return WUBU_LIVE_RL_ERR_NOMEM;
    int rc = live_digit_policy_grad(m, toks, prefix_len, action, p_digit,
                                    grad_out, tmp, out_max_bn2);
    free(tmp);
    return rc == 0 ? WUBU_LIVE_RL_OK : WUBU_LIVE_RL_ERR_VERIFIER;
}

/* ==========================================================================
 * Live GRPO/RLVR policy update for a single task group
 * ========================================================================== */

static int live_task_update(WuBuModel *m, const WuBuModel *ref,
                            const WuBuLiveRlTask *task,
                            LiveRollout *rollouts, uint32_t group,
                            const double *pos_adv, const WuBuLiveRlCfg *cfg,
                            double *grad_total, double *grad_one,
                            double *grad_mix,
                            double *sum_loss, double *sum_kl, uint64_t *kl_terms,
                            double *max_kl, double *max_bn2, double *last_gnorm)
{
    const size_t n_params = m->n_params;
    const uint32_t epochs = cfg->ppo_epochs;
    const size_t plen = strlen(task->prompt);
    uint8_t toks[WUBU_LIVE_RL_PROMPT_MAX + WUBU_LIVE_RL_DIGITS_MAX];
    if (plen == 0u || plen + task->n_digits >= sizeof(toks)) return -1;
    const uint32_t loops = live_active_loops(m);
    const double inv_g = 1.0 / (double)group;
    const double lo = 1.0 - cfg->clip_eps;
    const double hi = 1.0 + cfg->clip_eps;

    for (uint32_t ep = 0u; ep < epochs; ep++) {
        memset(grad_total, 0, n_params * sizeof(double));
        double surr_ep = 0.0, kl_ep = 0.0;
        for (uint32_t i = 0u; i < group; i++) {
            memcpy(toks, task->prompt, plen);
            for (uint32_t j = 0u; j < task->n_digits; j++) {
                double adv_i = pos_adv[j * group + i];
                float logits[WUBU_MODEL_VOCAB];
                float rlogits[WUBU_MODEL_VOCAB];
                if (wubu_seq_logits(m, toks, plen + j, loops, logits) != 0) return -1;
                if (wubu_seq_logits(ref, toks, plen + j, loops, rlogits) != 0) return -1;
                double p[WUBU_LIVE_RL_ACTION_VOCAB];
                double q[WUBU_LIVE_RL_ACTION_VOCAB];
                live_digit_probs(logits, p);
                live_digit_probs(rlogits, q);
                uint32_t a = rollouts[i].digits[j];
                double lp_new = log((p[a] > 1e-300) ? p[a] : 1e-300);
                double ratio = exp(lp_new - rollouts[i].logp[j]);
                if (!isfinite(ratio)) return -1;
                double clipped = ratio < lo ? lo : (ratio > hi ? hi : ratio);
                double surr;
                bool clip_active;
                if (adv_i >= 0.0) {
                    surr = (ratio * adv_i < clipped * adv_i)
                         ? ratio * adv_i : clipped * adv_i;
                    clip_active = (ratio > hi);
                } else {
                    surr = (ratio * adv_i < clipped * adv_i)
                         ? ratio * adv_i : clipped * adv_i;
                    clip_active = (ratio < lo);
                }
                double rho_eff = clip_active ? 0.0 : ratio;
                double qa = (q[a] > 1e-300) ? q[a] : 1e-300;
                double pa = (p[a] > 1e-300) ? p[a] : 1e-300;
                double kl_ratio = qa / pa;
                double kl_i = kl_ratio - log(kl_ratio) - 1.0;
                if (kl_i < 0.0) kl_i = 0.0;
                if (!isfinite(kl_i)) return -1;
                surr_ep += inv_g * surr;
                kl_ep += inv_g * kl_i;
                (*kl_terms)++;

                double coef = adv_i * rho_eff - cfg->beta * (1.0 - kl_ratio);
                if (fabs(coef) > 1e-12) {
                    if (live_digit_policy_grad(m, toks, plen + j, a, p,
                                               grad_one, grad_mix,
                                               max_bn2) != 0)
                        return -1;
                    for (size_t k = 0u; k < n_params; k++)
                        grad_total[k] += coef * grad_one[k];
                }
                /* Keep the sampled prefix byte for the next token position. */
                toks[plen + j] = (uint8_t)('0' + rollouts[i].digits[j]);
            }
        }
        *sum_loss += -surr_ep + cfg->beta * kl_ep;
        *sum_kl += kl_ep;
        if (kl_ep > *max_kl) *max_kl = kl_ep;
        if (!isfinite(kl_ep) || !isfinite(surr_ep)) return -1;
        if (kl_ep > cfg->max_kl) return WUBU_LIVE_RL_ERR_UNSTABLE;
        if (live_adamw_step(m, grad_total, cfg, last_gnorm) != 0) return -1;
        if (*max_bn2 > cfg->max_bn2) return WUBU_LIVE_RL_ERR_UNSTABLE;
    }
    return WUBU_LIVE_RL_OK;
}

/* ==========================================================================
 * Live GRPO / RLVR training loop
 * ========================================================================== */

static double live_masked_accuracy(const WuBuLiveRlEval *ev, uint32_t mask)
{
    size_t n = 0u, exact = 0u;
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_DOMAINS; d++) {
        if ((mask & (1u << d)) == 0u) continue;
        n += ev->total[d];
        exact += ev->exact[d];
    }
    return (n > 0u) ? (double)exact / (double)n : 0.0;
}

int wubu_live_rl_train(WuBuModel *m, const WuBuLiveRlCfg *cfg,
                       WuBuLiveRlStats *out)
{
    if (!m || !cfg || !out) return WUBU_LIVE_RL_ERR_ARG;
    int vrc = wubu_live_rl_validate_cfg(cfg);
    if (vrc != WUBU_LIVE_RL_OK) return vrc;
    memset(out, 0, sizeof(*out));
    if (m->n_params == 0u || !m->params) return WUBU_LIVE_RL_ERR_ARG;

    WuBuLiveRlSuite suite;
    memset(&suite, 0, sizeof(suite));
    if (wubu_live_rl_suite_build(&cfg->suite, &suite) != WUBU_LIVE_RL_OK)
        return WUBU_LIVE_RL_ERR_VERIFIER;

    WuBuLiveRlEval ev_before;
    if (wubu_live_rl_evaluate(m, suite.held, suite.n_held, &ev_before) !=
        WUBU_LIVE_RL_OK) {
        wubu_live_rl_suite_free(&suite);
        return WUBU_LIVE_RL_ERR_VERIFIER;
    }
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_DOMAINS; d++)
        out->heldout_before[d] = ev_before.accuracy[d];
    out->heldout_overall_before = live_masked_accuracy(&ev_before, cfg->domain_mask);
    double best_acc = out->heldout_overall_before;

    LiveSnapshot origin, best;
    memset(&origin, 0, sizeof(origin));
    memset(&best, 0, sizeof(best));
    if (live_snapshot_take(m, &origin) != 0 ||
        live_snapshot_take(m, &best) != 0) {
        live_snapshot_free(&origin);
        live_snapshot_free(&best);
        wubu_live_rl_suite_free(&suite);
        return WUBU_LIVE_RL_ERR_NOMEM;
    }

    const size_t G = (size_t)cfg->group_size;
    const size_t POS_CAP = G * (size_t)WUBU_LIVE_RL_DIGITS_MAX;
    LiveRollout *rollouts = (LiveRollout *)calloc(G, sizeof(LiveRollout));
    double *pos_rewards = (double *)calloc(POS_CAP, sizeof(double));
    double *pos_adv = (double *)calloc(POS_CAP, sizeof(double));
    double *grad_total = (double *)calloc(m->n_params, sizeof(double));
    double *grad_one = (double *)calloc(m->n_params, sizeof(double));
    double *grad_mix = (double *)calloc(m->n_params, sizeof(double));
    float *ref_copy = (float *)malloc(m->n_params * sizeof(float));
    if (!rollouts || !pos_rewards || !pos_adv ||
        !grad_total || !grad_one || !grad_mix || !ref_copy) {
        free(rollouts); free(pos_rewards); free(pos_adv);
        free(grad_total); free(grad_one); free(grad_mix); free(ref_copy);
        live_snapshot_free(&origin); live_snapshot_free(&best);
        wubu_live_rl_suite_free(&suite);
        return WUBU_LIVE_RL_ERR_NOMEM;
    }
    memcpy(ref_copy, m->params, m->n_params * sizeof(float));
    WuBuModel ref = *m;
    ref.params = ref_copy;
    ref.borrowed_params = true;
    ref.opt_m = NULL;
    ref.opt_v = NULL;
    ref.opt_muon = NULL;
    ref.ema_params = NULL;

    uint64_t rng = cfg->seed ? cfg->seed : 1ull;
    double sum_loss = 0.0, sum_kl = 0.0, max_kl = 0.0, max_bn2 = 0.0;
    double last_gnorm = 0.0;
    uint64_t kl_terms = 0u;
    uint32_t steps_done = 0u;
    bool unstable = false;

    for (uint32_t s = 0u; s < cfg->steps && !unstable; s++) {
        for (uint32_t t = 0u; t < cfg->tasks_per_step && !unstable; t++) {
            const WuBuLiveRlTask *task = NULL;
            for (size_t k = 0u; k < suite.n_train; k++) {
                size_t idx = ((size_t)s * cfg->tasks_per_step + t + k) %
                             suite.n_train;
                if ((cfg->domain_mask & (1u << suite.train[idx].domain)) == 0u)
                    continue;
                task = &suite.train[idx];
                break;
            }
            if (!task) { unstable = true; break; }

            int src = 0;
            for (size_t i = 0u; i < G; i++) {
                if (live_sample_rollout(m, task, cfg->dense_weight, &rng,
                                        &rollouts[i]) != 0) { src = -1; break; }
            }
            if (src != 0) { unstable = true; break; }
            for (uint32_t j = 0u; j < task->n_digits; j++) {
                for (size_t i = 0u; i < G; i++)
                    pos_rewards[j * G + i] = rollouts[i].digit_exact[j];
                if (wubu_rlvr_group_advantages(&pos_rewards[j * G], G,
                                               cfg->advantage_eps,
                                               &pos_adv[j * G]) != 0) {
                    unstable = true;
                    break;
                }
            }
            if (unstable) break;
            out->tasks_used++;
            out->rollouts += (uint32_t)G;

            int urc = live_task_update(m, &ref, task, rollouts, (uint32_t)G,
                                       pos_adv, cfg, grad_total, grad_one,
                                       grad_mix,
                                       &sum_loss, &sum_kl, &kl_terms,
                                       &max_kl, &max_bn2, &last_gnorm);
            if (urc == WUBU_LIVE_RL_ERR_UNSTABLE) { unstable = true; break; }
            if (urc != WUBU_LIVE_RL_OK) { unstable = true; break; }
            if (!live_all_finite(m)) { unstable = true; break; }
        }
        if (unstable) break;
        steps_done = s + 1u;

        bool do_eval = ((steps_done % cfg->eval_every) == 0u) ||
                       (steps_done == cfg->steps);
        if (do_eval) {
            WuBuLiveRlEval ev_now;
            if (wubu_live_rl_evaluate(m, suite.held, suite.n_held, &ev_now) !=
                WUBU_LIVE_RL_OK) { unstable = true; break; }
            double acc_now = live_masked_accuracy(&ev_now, cfg->domain_mask);
            if (!isfinite(acc_now)) { unstable = true; break; }
            int grc = wubu_live_rl_guard_regression(
                m, best.params, m->n_params, best_acc, acc_now, cfg->max_drop_pp);
            if (grc == 1) {
                /* Regression: best snapshot already copied back into m. Restore
                 * the matching AdamW moments as well. */
                live_snapshot_restore(m, &best);
                out->rollbacks++;
                break;
            }
            if (grc < 0) { unstable = true; break; }
            if (acc_now > best_acc) {
                best_acc = acc_now;
                if (live_snapshot_refresh(m, &best) != 0) {
                    unstable = true;
                    break;
                }
            }
        }
    }

    if (unstable) {
        live_snapshot_restore(m, &best);
        out->rollbacks++;
    }

    WuBuLiveRlEval ev_after;
    if (wubu_live_rl_evaluate(m, suite.held, suite.n_held, &ev_after) !=
        WUBU_LIVE_RL_OK) {
        free(rollouts); free(pos_rewards); free(pos_adv);
        free(grad_total); free(grad_one); free(grad_mix); free(ref_copy);
        live_snapshot_free(&origin); live_snapshot_free(&best);
        wubu_live_rl_suite_free(&suite);
        return WUBU_LIVE_RL_ERR_VERIFIER;
    }
    for (uint32_t d = 0u; d < WUBU_LIVE_RL_DOMAINS; d++)
        out->heldout_after[d] = ev_after.accuracy[d];
    out->heldout_overall_after = live_masked_accuracy(&ev_after, cfg->domain_mask);

    out->steps_done = steps_done;
    out->mean_loss = (kl_terms > 0u) ? (sum_loss / (double)kl_terms) : 0.0;
    out->mean_kl = (kl_terms > 0u) ? (sum_kl / (double)kl_terms) : 0.0;
    out->max_kl = max_kl;
    out->max_bn2 = max_bn2;
    out->last_grad_norm = last_gnorm;
    uint64_t changed = 0u;
    for (size_t i = 0u; i < m->n_params; i++) {
        if (origin.params[i] != m->params[i]) changed++;
    }
    out->params_changed = changed;
    out->finite = live_all_finite(m) && ev_after.finite &&
                  isfinite(out->mean_loss) && isfinite(out->mean_kl) &&
                  isfinite(out->max_kl) && isfinite(out->max_bn2) &&
                  isfinite(out->heldout_overall_before) &&
                  isfinite(out->heldout_overall_after);

    free(rollouts);
    free(pos_rewards);
    free(pos_adv);
    free(grad_total);
    free(grad_one);
    free(grad_mix);
    free(ref_copy);
    live_snapshot_free(&origin);
    live_snapshot_free(&best);
    wubu_live_rl_suite_free(&suite);
    return WUBU_LIVE_RL_OK;
}

/* ==========================================================================
 * Atomic report writer + checkpoint save
 * ========================================================================== */

int wubu_live_rl_write_report(const char *path, const WuBuLiveRlCfg *cfg,
                              const WuBuLiveRlStats *stats)
{
    if (!path || path[0] == '\0' || !cfg || !stats) return WUBU_LIVE_RL_ERR_ARG;
    size_t plen = strlen(path);
    char *tmp = (char *)malloc(plen + 16u);
    if (!tmp) return WUBU_LIVE_RL_ERR_NOMEM;
    snprintf(tmp, plen + 16u, "%s.tmp", path);
    FILE *fp = fopen(tmp, "w");
    if (!fp) { free(tmp); return WUBU_LIVE_RL_ERR_ARG; }

    fprintf(fp,
            "{\"schema\":\"wubu.live_rl.report/1\","
            "\"config\":{\"steps\":%u,\"group_size\":%u,\"tasks_per_step\":%u,"
            "\"ppo_epochs\":%u,\"lr\":%.8f,\"beta\":%.8f,\"clip_eps\":%.8f,"
            "\"max_bn2\":%.8f,\"max_kl\":%.8f,\"max_drop_pp\":%.8f,"
            "\"domain_mask\":%u,\"seed\":%llu},"
            "\"metrics\":{\"steps_done\":%u,\"tasks_used\":%u,\"rollouts\":%u,"
            "\"rollbacks\":%u,\"params_changed\":%llu,\"mean_loss\":%.8f,"
            "\"mean_kl\":%.8f,\"max_kl\":%.8f,\"max_bn2\":%.8f,"
            "\"last_grad_norm\":%.8f,\"finite\":%s},"
            "\"heldout\":{\"overall_before\":%.8f,\"overall_after\":%.8f,"
            "\"math_before\":%.8f,\"math_after\":%.8f,"
            "\"code_before\":%.8f,\"code_after\":%.8f,"
            "\"os_before\":%.8f,\"os_after\":%.8f}}\n",
            cfg->steps, cfg->group_size, cfg->tasks_per_step, cfg->ppo_epochs,
            cfg->lr, cfg->beta, cfg->clip_eps, cfg->max_bn2, cfg->max_kl,
            cfg->max_drop_pp, cfg->domain_mask, (unsigned long long)cfg->seed,
            stats->steps_done, stats->tasks_used, stats->rollouts,
            stats->rollbacks, (unsigned long long)stats->params_changed,
            stats->mean_loss, stats->mean_kl, stats->max_kl, stats->max_bn2,
            stats->last_grad_norm, stats->finite ? "true" : "false",
            stats->heldout_overall_before, stats->heldout_overall_after,
            stats->heldout_before[WUBU_LIVE_RL_DOMAIN_MATH],
            stats->heldout_after[WUBU_LIVE_RL_DOMAIN_MATH],
            stats->heldout_before[WUBU_LIVE_RL_DOMAIN_CODE],
            stats->heldout_after[WUBU_LIVE_RL_DOMAIN_CODE],
            stats->heldout_before[WUBU_LIVE_RL_DOMAIN_OS],
            stats->heldout_after[WUBU_LIVE_RL_DOMAIN_OS]);
    if (fclose(fp) != 0) { remove(tmp); free(tmp); return WUBU_LIVE_RL_ERR_ARG; }
    if (rename(tmp, path) != 0) {
        remove(tmp);
        free(tmp);
        return WUBU_LIVE_RL_ERR_ARG;
    }
    free(tmp);
    return WUBU_LIVE_RL_OK;
}

int wubu_live_rl_save_checkpoint(const WuBuModel *m, const char *path,
                                 bool include_opt_state)
{
    if (!m || !path || path[0] == '\0') return WUBU_LIVE_RL_ERR_ARG;
    size_t plen = strlen(path);
    char *tmp = (char *)malloc(plen + 16u);
    if (!tmp) return WUBU_LIVE_RL_ERR_NOMEM;
    snprintf(tmp, plen + 16u, "%s.tmp", path);
    int rc = wubu_save(m, tmp, include_opt_state);
    if (rc != 0) { remove(tmp); free(tmp); return WUBU_LIVE_RL_ERR_ARG; }
    if (rename(tmp, path) != 0) {
        remove(tmp);
        free(tmp);
        return WUBU_LIVE_RL_ERR_ARG;
    }
    free(tmp);
    return WUBU_LIVE_RL_OK;
}

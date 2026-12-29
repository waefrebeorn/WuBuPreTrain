/*
 * wubu_rl_curriculum.c -- deterministic procedural verifiable curriculum for
 *                          D10 / D11 / D12.
 */
#include "wubu_rl_curriculum.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubu_rlvr.h"

/* ==========================================================================
 * Deterministic splitmix64 RNG (matches scripts/wubu_rl_curriculum.py)
 * ========================================================================== */

static uint64_t rlcur_mix(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static uint32_t rlcur_range(uint64_t *state, uint32_t lo, uint32_t hi)
{
    if (hi <= lo) return lo;
    uint64_t span = (uint64_t)(hi - lo) + 1u;
    return lo + (uint32_t)(rlcur_mix(state) % span);
}

/* ==========================================================================
 * Config
 * ========================================================================== */

void wubu_rl_curriculum_default_cfg(WuBuRlCurriculumCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->seed = UINT64_C(0x574255524C435552);
    cfg->n_items = 32u;
    cfg->family_mask = WUBU_RL_CURRICULUM_FAMILY_BIT(WUBU_RL_CURRICULUM_D10) |
                       WUBU_RL_CURRICULUM_FAMILY_BIT(WUBU_RL_CURRICULUM_D11) |
                       WUBU_RL_CURRICULUM_FAMILY_BIT(WUBU_RL_CURRICULUM_D12);
    cfg->value_max = 9u;
    cfg->hint_mode = 1u;
    cfg->dedupe = true;
}

static int rlcur_cfg_valid(const WuBuRlCurriculumCfg *cfg)
{
    if (!cfg) return 0;
    if (cfg->family_mask == 0u) return 0;
    if (cfg->family_mask & ~0x7u) return 0;
    if (cfg->value_max == 0u || cfg->value_max > 32u) return 0;
    if (cfg->n_items == 0u || cfg->n_items > WUBU_RL_CURRICULUM_ITEMS_MAX)
        return 0;
    return 1;
}

const char *wubu_rl_curriculum_family_name(uint32_t family)
{
    switch (family) {
    case WUBU_RL_CURRICULUM_D10: return "d10";
    case WUBU_RL_CURRICULUM_D11: return "d11";
    case WUBU_RL_CURRICULUM_D12: return "d12";
    default: return "unknown";
    }
}

/* ==========================================================================
 * Prompt de-duplication helper
 * ========================================================================== */

static bool rlcur_prompt_seen(const WuBuRlCurriculumItem *items, size_t n,
                              const char *prompt)
{
    for (size_t i = 0u; i < n; i++) {
        if (strcmp(items[i].prompt, prompt) == 0) return true;
    }
    return false;
}

static void rlcur_append(char *dst, size_t cap, const char *src)
{
    if (!dst || cap == 0u || !src) return;
    size_t used = strlen(dst);
    if (used >= cap - 1u) return;
    size_t room = cap - used - 1u;
    size_t len = strlen(src);
    if (len > room) len = room;
    memcpy(dst + used, src, len);
    dst[used + len] = '\0';
}

/* ==========================================================================
 * Arithmetic expression builders (all reproduced by wubu_sym_eval)
 * ========================================================================== */

typedef struct {
    int64_t a, b, m, gold;
    uint32_t op; /* 0 add, 1 sub, 2 mul, 3 mod */
} RlcurArith;

static int rlcur_make_arith(uint64_t *rng, uint32_t vmax, uint32_t op,
                            RlcurArith *out)
{
    for (uint32_t attempt = 0u; attempt < 256u; attempt++) {
        uint32_t a = rlcur_range(rng, 0u, vmax);
        uint32_t b = rlcur_range(rng, 0u, vmax);
        uint32_t m = rlcur_range(rng, 2u, vmax > 2u ? vmax : 2u);
        int64_t gold = 0;
        switch (op) {
        case 0u: gold = (int64_t)a + (int64_t)b; break;
        case 1u: gold = (int64_t)a - (int64_t)b; break;
        case 2u: gold = (int64_t)a * (int64_t)b; break;
        default: gold = (int64_t)(((uint64_t)a * (uint64_t)b) % (uint64_t)m);
                 break;
        }
        if (gold < 0 || gold > (int64_t)vmax) continue;
        out->a = (int64_t)a;
        out->b = (int64_t)b;
        out->m = (int64_t)m;
        out->gold = gold;
        out->op = op;
        return 0;
    }
    return -1;
}

static void rlcur_arith_expr(const RlcurArith *ar, char *buf, size_t cap)
{
    switch (ar->op) {
    case 0u: snprintf(buf, cap, "%lld+%lld", (long long)ar->a, (long long)ar->b); break;
    case 1u: snprintf(buf, cap, "%lld-%lld", (long long)ar->a, (long long)ar->b); break;
    case 2u: snprintf(buf, cap, "%lld*%lld", (long long)ar->a, (long long)ar->b); break;
    default: snprintf(buf, cap, "(%lld*%lld)%%%lld", (long long)ar->a,
                      (long long)ar->b, (long long)ar->m);
             break;
    }
}

/* ==========================================================================
 * Family generators
 * ========================================================================== */

static int rlcur_fill_d10(uint64_t *rng, const WuBuRlCurriculumCfg *cfg,
                          WuBuRlCurriculumItem *item)
{
    uint32_t op = rlcur_range(rng, 0u, 3u);
    RlcurArith ar;
    if (rlcur_make_arith(rng, cfg->value_max, op, &ar) != 0) return -1;
    item->family = WUBU_RL_CURRICULUM_D10;
    item->kind = WUBU_RL_KIND_D10_ADD + op;
    item->expected = ar.gold;
    rlcur_arith_expr(&ar, item->verify_expr, sizeof(item->verify_expr));
    char base[WUBU_RL_CURRICULUM_PROMPT_MAX];
    if (op == 0u) snprintf(base, sizeof(base), "What is %lld+%lld? ",
                           (long long)ar.a, (long long)ar.b);
    else if (op == 1u) snprintf(base, sizeof(base), "What is %lld-%lld? ",
                                (long long)ar.a, (long long)ar.b);
    else if (op == 2u) snprintf(base, sizeof(base), "What is %lld*%lld? ",
                                (long long)ar.a, (long long)ar.b);
    else snprintf(base, sizeof(base), "What is (%lld*%lld) mod %lld? ",
                  (long long)ar.a, (long long)ar.b, (long long)ar.m);
    if (cfg->hint_mode) {
        uint32_t span = cfg->value_max + 1u;
        uint32_t delta = rlcur_range(rng, 1u, cfg->value_max);
        int64_t hint = (item->expected + (int64_t)delta) % (int64_t)span;
        if (hint == item->expected) hint = (hint + 1) % (int64_t)span;
        item->hint = hint;
        item->has_hint = true;
        snprintf(item->prompt, sizeof(item->prompt), "%s", base);
        char hint_buf[64];
        snprintf(hint_buf, sizeof(hint_buf), "Hint: the answer is %lld. ",
                 (long long)hint);
        rlcur_append(item->prompt, sizeof(item->prompt), hint_buf);
    } else {
        item->hint = 0;
        item->has_hint = false;
        snprintf(item->prompt, sizeof(item->prompt), "%s", base);
    }
    return 0;
}

static int rlcur_fill_d11(uint64_t *rng, const WuBuRlCurriculumCfg *cfg,
                          uint32_t slot, WuBuRlCurriculumItem *item)
{
    uint32_t kind = slot % 4u;
    item->family = WUBU_RL_CURRICULUM_D11;
    item->has_hint = false;
    item->hint = 0;
    if (kind == 0u) {
        RlcurArith ar;
        if (rlcur_make_arith(rng, cfg->value_max, 0u, &ar) != 0) return -1;
        item->kind = WUBU_RL_KIND_D11_ARITH;
        item->expected = ar.gold;
        rlcur_arith_expr(&ar, item->verify_expr, sizeof(item->verify_expr));
        snprintf(item->prompt, sizeof(item->prompt), "Compute %lld+%lld. ",
                 (long long)ar.a, (long long)ar.b);
        return 0;
    }
    if (kind == 1u) {
        for (uint32_t attempt = 0u; attempt < 256u; attempt++) {
            uint32_t x = rlcur_range(rng, 0u, cfg->value_max);
            uint32_t a = rlcur_range(rng, 1u, cfg->value_max);
            uint32_t b = rlcur_range(rng, 0u, cfg->value_max);
            int64_t c = (int64_t)a * (int64_t)x + (int64_t)b;
            if (c < 0 || c > 81) continue;
            item->kind = WUBU_RL_KIND_D11_ALGEBRA;
            item->expected = (int64_t)x;
            snprintf(item->verify_expr, sizeof(item->verify_expr),
                     "(%lld-%lld)/%lld", (long long)c, (long long)b,
                     (long long)a);
            snprintf(item->prompt, sizeof(item->prompt),
                     "Solve %lldx+%lld=%lld. ", (long long)a, (long long)b,
                     (long long)c);
            return 0;
        }
        return -1;
    }
    if (kind == 2u) {
        for (uint32_t attempt = 0u; attempt < 256u; attempt++) {
            uint32_t n = rlcur_range(rng, 1u, cfg->value_max);
            uint32_t step = rlcur_range(rng, 1u, cfg->value_max);
            int64_t total = (int64_t)step * ((int64_t)n * ((int64_t)n - 1) / 2);
            if (total < 0 || total > (int64_t)cfg->value_max) continue;
            item->kind = WUBU_RL_KIND_D11_TRACE;
            item->expected = total;
            snprintf(item->verify_expr, sizeof(item->verify_expr),
                     "%lld*(%lld*(%lld-1)/2)", (long long)step, (long long)n,
                     (long long)n);
            snprintf(item->prompt, sizeof(item->prompt),
                     "Trace result of step*sum(0..%lld-1) with step %lld: ",
                     (long long)n, (long long)step);
            return 0;
        }
        return -1;
    }
    RlcurArith ar;
    if (rlcur_make_arith(rng, cfg->value_max, 3u, &ar) != 0) return -1;
    item->kind = WUBU_RL_KIND_D11_MODULAR;
    item->expected = ar.gold;
    rlcur_arith_expr(&ar, item->verify_expr, sizeof(item->verify_expr));
    snprintf(item->prompt, sizeof(item->prompt),
             "What is (%lld*%lld) mod %lld? ", (long long)ar.a,
             (long long)ar.b, (long long)ar.m);
    return 0;
}

/* Emits one complete bidirectional pair; returns 2 (both written) or 0.
 * A D12 item is never emitted as a lone half-pair: reversal training needs
 * both directions, so a capacity that cannot hold the pair yields nothing. */
static int rlcur_fill_d12_pair(uint64_t *rng, const WuBuRlCurriculumCfg *cfg,
                               uint32_t pair_seq, WuBuRlCurriculumItem *item,
                               size_t capacity)
{
    if (capacity < 2u) return 0;
    uint64_t base_seed = cfg->seed;
    item->family = WUBU_RL_CURRICULUM_D12;
    item->has_hint = false;
    item->hint = 0;
    if ((pair_seq % 2u) == 0u) {
        int64_t a = 0, b = 0, c = 0;
        int found = 0;
        for (uint32_t attempt = 0u; attempt < 256u; attempt++) {
            int64_t x = (int64_t)rlcur_range(rng, 1u, cfg->value_max);
            int64_t y = (int64_t)rlcur_range(rng, 0u, cfg->value_max);
            if (x + y <= (int64_t)cfg->value_max) {
                a = x; b = y; c = x + y; found = 1; break;
            }
        }
        if (!found) return 0;
        snprintf(item->pair_id, sizeof(item->pair_id), "rev_%llu_%u",
                 (unsigned long long)base_seed, pair_seq);
        item->reverse = false;
        item->kind = WUBU_RL_KIND_D12_REVERSAL_FORWARD;
        item->expected = c;
        snprintf(item->verify_expr, sizeof(item->verify_expr), "%lld+%lld",
                 (long long)a, (long long)b);
        snprintf(item->prompt, sizeof(item->prompt),
                 "Fact: %lld+%lld=%lld. Fill the blank: %lld+%lld=? ",
                 (long long)a, (long long)b, (long long)c,
                 (long long)a, (long long)b);
        WuBuRlCurriculumItem *rev = item + 1;
        memset(rev, 0, sizeof(*rev));
        rev->family = WUBU_RL_CURRICULUM_D12;
        rev->kind = WUBU_RL_KIND_D12_REVERSAL_REVERSE;
        rev->seed = cfg->seed;
        rev->reverse = true;
        rev->has_hint = false;
        rev->expected = a;
        snprintf(rev->pair_id, sizeof(rev->pair_id), "%s", item->pair_id);
        snprintf(rev->verify_expr, sizeof(rev->verify_expr), "%lld-%lld",
                 (long long)c, (long long)b);
        snprintf(rev->prompt, sizeof(rev->prompt),
                 "Fact: %lld+%lld=%lld. Fill the blank: %lld-%lld=? ",
                 (long long)a, (long long)b, (long long)c,
                 (long long)c, (long long)b);
        return 2;
    }
    int64_t oldv = 0, delta = 0, newv = 0;
    int found = 0;
    for (uint32_t attempt = 0u; attempt < 256u; attempt++) {
        int64_t o = (int64_t)rlcur_range(rng, 0u, cfg->value_max);
        int64_t d = (int64_t)rlcur_range(rng, 1u, cfg->value_max);
        if (o + d <= (int64_t)cfg->value_max) {
            oldv = o; delta = d; newv = o + d; found = 1; break;
        }
    }
    if (!found) return 0;
    snprintf(item->pair_id, sizeof(item->pair_id), "rev_%llu_%u",
             (unsigned long long)base_seed, pair_seq);
    item->reverse = false;
    item->kind = WUBU_RL_KIND_D12_CONSTRAINT_FORWARD;
    item->expected = newv;
    snprintf(item->verify_expr, sizeof(item->verify_expr), "%lld+%lld",
             (long long)oldv, (long long)delta);
    snprintf(item->prompt, sizeof(item->prompt),
             "Rule: limit=%lld. Revision: add %lld. New limit=? ",
             (long long)oldv, (long long)delta);
    WuBuRlCurriculumItem *rev = item + 1;
    memset(rev, 0, sizeof(*rev));
    rev->family = WUBU_RL_CURRICULUM_D12;
    rev->kind = WUBU_RL_KIND_D12_CONSTRAINT_REVERSE;
    rev->seed = cfg->seed;
    rev->reverse = true;
    rev->has_hint = false;
    rev->expected = oldv;
    snprintf(rev->pair_id, sizeof(rev->pair_id), "%s", item->pair_id);
    snprintf(rev->verify_expr, sizeof(rev->verify_expr), "%lld-%lld",
             (long long)newv, (long long)delta);
    snprintf(rev->prompt, sizeof(rev->prompt),
             "Rule: limit=%lld after adding %lld. Original limit=? ",
             (long long)newv, (long long)delta);
    return 2;
}

/* ==========================================================================
 * Build
 * ========================================================================== */

static int rlcur_build_excluding(const WuBuRlCurriculumCfg *cfg,
                                 WuBuRlCurriculumItem *out, size_t cap,
                                 size_t *out_n,
                                 const WuBuRlCurriculumItem *exclude,
                                 size_t exclude_n)
{
    if (!rlcur_cfg_valid(cfg) || !out || !out_n || cap == 0u) return -1;
    memset(out, 0, cap * sizeof(*out));
    uint32_t enabled[3];
    uint32_t n_enabled = 0u;
    for (uint32_t f = 0u; f < 3u; f++) {
        if (cfg->family_mask & WUBU_RL_CURRICULUM_FAMILY_BIT(f))
            enabled[n_enabled++] = f;
    }
    if (n_enabled == 0u) return -1;

    uint64_t rng = cfg->seed;
    size_t n = 0u;
    uint32_t family_cursor = 0u;
    uint32_t d11_slot = 0u;
    uint32_t pair_seq = 0u;
    size_t target = cfg->n_items;
    if (target > cap) target = cap;
    if (target > WUBU_RL_CURRICULUM_ITEMS_MAX) target = WUBU_RL_CURRICULUM_ITEMS_MAX;
    uint32_t attempts = 0u;
    uint32_t max_attempts = (uint32_t)(target * 400u + 4000u);

    while (n < target && attempts < max_attempts) {
        attempts++;
        uint32_t family = enabled[family_cursor % n_enabled];
        family_cursor++;
        WuBuRlCurriculumItem item;
        memset(&item, 0, sizeof(item));
        item.seed = cfg->seed;
        item.index = (uint32_t)n;
        if (family == WUBU_RL_CURRICULUM_D10) {
            if (rlcur_fill_d10(&rng, cfg, &item) != 0) continue;
            if (cfg->dedupe && rlcur_prompt_seen(out, n, item.prompt)) continue;
            if (exclude && rlcur_prompt_seen(exclude, exclude_n, item.prompt))
                continue;
            out[n++] = item;
        } else if (family == WUBU_RL_CURRICULUM_D11) {
            if (rlcur_fill_d11(&rng, cfg, d11_slot, &item) != 0) continue;
            d11_slot++;
            if (cfg->dedupe && rlcur_prompt_seen(out, n, item.prompt)) continue;
            if (exclude && rlcur_prompt_seen(exclude, exclude_n, item.prompt))
                continue;
            out[n++] = item;
        } else {
            size_t cap_left = target - n;
            if (cap_left < 2u) {
                /* D12 items are emitted only as complete forward/reverse
                 * pairs.  A single remaining slot cannot hold a pair; break
                 * when D12 is the only enabled family (fail closed) or let
                 * another family fill the slot. */
                if (n_enabled == 1u) break;
                continue;
            }
            WuBuRlCurriculumItem pair[2];
            memset(pair, 0, sizeof(pair));
            pair[0].seed = cfg->seed;
            pair[1].seed = cfg->seed;
            int wrote = rlcur_fill_d12_pair(&rng, cfg, pair_seq, pair, 2u);
            pair_seq++;
            if (wrote != 2) continue;
            if (cfg->dedupe && rlcur_prompt_seen(out, n, pair[0].prompt)) continue;
            if (exclude && rlcur_prompt_seen(exclude, exclude_n, pair[0].prompt))
                continue;
            if ((cfg->dedupe && rlcur_prompt_seen(out, n, pair[1].prompt)) ||
                (exclude && rlcur_prompt_seen(exclude, exclude_n, pair[1].prompt)))
                continue;
            pair[0].index = (uint32_t)n;
            out[n++] = pair[0];
            pair[1].index = (uint32_t)n;
            out[n++] = pair[1];
        }
    }
    *out_n = n;
    return (n == target) ? 0 : -1;
}

int wubu_rl_curriculum_build(const WuBuRlCurriculumCfg *cfg,
                             WuBuRlCurriculumItem *out, size_t cap,
                             size_t *out_n)
{
    return rlcur_build_excluding(cfg, out, cap, out_n, NULL, 0u);
}

int wubu_rl_curriculum_build_split(const WuBuRlCurriculumCfg *train_cfg,
                                   const WuBuRlCurriculumCfg *held_cfg,
                                   WuBuRlCurriculumItem *train, size_t train_cap,
                                   size_t *out_n_train,
                                   WuBuRlCurriculumItem *held, size_t held_cap,
                                   size_t *out_n_held,
                                   uint32_t *out_overlap)
{
    if (!train_cfg || !held_cfg || !train || !held || !out_n_train ||
        !out_n_held || !out_overlap) return -1;
    if (wubu_rl_curriculum_build(train_cfg, train, train_cap, out_n_train) != 0)
        return -1;
    if (rlcur_build_excluding(held_cfg, held, held_cap, out_n_held,
                              train, *out_n_train) != 0)
        return -1;
    uint32_t overlap = 0u;
    for (size_t i = 0u; i < *out_n_held; i++) {
        if (rlcur_prompt_seen(train, *out_n_train, held[i].prompt)) overlap++;
    }
    if (out_overlap) *out_overlap = overlap;
    return (overlap == 0u) ? 0 : -1;
}

int wubu_rl_curriculum_verify(const WuBuRlCurriculumItem *item, int64_t answer)
{
    if (!item) return -1;
    if (item->verify_expr[0] != '\0') {
        WuBuSymResult sr;
        if (wubu_sym_eval(item->verify_expr, strlen(item->verify_expr), &sr) != 0 ||
            !sr.valid || sr.value != item->expected) {
            return -1;
        }
    }
    return (answer == item->expected) ? 0 : -1;
}

/* ==========================================================================
 * JSONL writer
 * ========================================================================== */

static void rlcur_json_escape(FILE *f, const char *s)
{
    fputc('"', f);
    for (const char *p = s; p && *p; p++) {
        if (*p == '"' || *p == '\\') fputc('\\', f);
        fputc(*p, f);
    }
    fputc('"', f);
}

int wubu_rl_curriculum_write_jsonl(const char *path,
                                   const WuBuRlCurriculumCfg *cfg)
{
    if (!path || !path[0] || !rlcur_cfg_valid(cfg)) return -1;
    WuBuRlCurriculumItem *items =
        (WuBuRlCurriculumItem *)calloc(cfg->n_items, sizeof(*items));
    if (!items) return -1;
    size_t n = 0u;
    if (wubu_rl_curriculum_build(cfg, items, cfg->n_items, &n) != 0) {
        free(items);
        return -1;
    }
    FILE *f = fopen(path, "w");
    if (!f) { free(items); return -1; }
    for (size_t i = 0u; i < n; i++) {
        const WuBuRlCurriculumItem *it = &items[i];
        fprintf(f, "{\"index\":%u,\"family\":%u,\"family_name\":",
                it->index, it->family);
        rlcur_json_escape(f, wubu_rl_curriculum_family_name(it->family));
        fprintf(f, ",\"kind\":%u,\"seed\":%llu,\"expected\":%lld,",
                it->kind, (unsigned long long)it->seed,
                (long long)it->expected);
        fprintf(f, "\"has_hint\":%s,\"hint\":%lld,\"reverse\":%s,",
                it->has_hint ? "true" : "false", (long long)it->hint,
                it->reverse ? "true" : "false");
        fprintf(f, "\"pair_id\":");
        rlcur_json_escape(f, it->pair_id);
        fprintf(f, ",\"prompt\":");
        rlcur_json_escape(f, it->prompt);
        fprintf(f, ",\"verify_expr\":");
        rlcur_json_escape(f, it->verify_expr);
        fprintf(f, "}\n");
    }
    if (fclose(f) != 0) { free(items); return -1; }
    free(items);
    return 0;
}
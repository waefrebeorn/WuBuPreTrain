/*
 * wubu_os_perm_monitor.c -- Structured-field permission monitor for WuBuOS.
 *
 * The policy evaluator is a pure function over the structured request fields.
 * Agent-controlled text is handled strictly after the effect is fixed: it is
 * hashed and copied into a bounded audit buffer, and never participates in
 * rule matching or effect selection.
 */
#include "wubu_os_perm_monitor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Canonical record sizes (format constants, never policy thresholds)        */
/* ------------------------------------------------------------------------- */

#define PERM_REQUEST_RECORD_BYTES 40u
#define PERM_CHAIN_RECORD_BYTES   116u
#define PERM_ENTRY_RECORD_BYTES   (PERM_CHAIN_RECORD_BYTES + WUBU_OS_PERM_SHA256_BYTES)

/* ------------------------------------------------------------------------- */
/* SHA-256 (local, used for deterministic digests and trace chaining)        */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} PermSha256;

static uint32_t perm_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static const uint32_t perm_sha_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void perm_sha256_block(PermSha256 *s, const uint8_t block[64])
{
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = perm_rotr32(w[i - 15], 7u) ^
                      perm_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = perm_rotr32(w[i - 2], 17u) ^
                      perm_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = perm_rotr32(e, 6u) ^ perm_rotr32(e, 11u) ^
                      perm_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + perm_sha_k[i] + w[i];
        uint32_t s0 = perm_rotr32(a, 2u) ^ perm_rotr32(a, 13u) ^
                      perm_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void perm_sha256_init(PermSha256 *s)
{
    memset(s, 0, sizeof(*s));
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
}

static void perm_sha256_update(PermSha256 *s, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    if (!p || len == 0u) return;
    s->bits += (uint64_t)len * 8u;
    while (len > 0u) {
        size_t take = 64u - s->used;
        if (take > len) take = len;
        memcpy(s->block + s->used, p, take);
        s->used += take;
        p += take;
        len -= take;
        if (s->used == 64u) {
            perm_sha256_block(s, s->block);
            s->used = 0u;
        }
    }
}

static void perm_sha256_final(PermSha256 *s, uint8_t out[WUBU_OS_PERM_SHA256_BYTES])
{
    uint64_t bits = s->bits;
    uint8_t pad[128];
    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80u;
    size_t pad_len = (s->used < 56u) ? (56u - s->used) : (120u - s->used);
    uint8_t len_be[8];
    for (int i = 0; i < 8; i++) {
        len_be[7 - i] = (uint8_t)((bits >> (8u * (unsigned)i)) & 0xFFu);
    }
    perm_sha256_update(s, pad, pad_len);
    s->bits = bits;
    perm_sha256_update(s, len_be, sizeof(len_be));
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)((s->h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((s->h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((s->h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(s->h[i] & 0xFFu);
    }
}

static void perm_sha256(const void *data, size_t len,
                        uint8_t out[WUBU_OS_PERM_SHA256_BYTES])
{
    PermSha256 ctx;
    perm_sha256_init(&ctx);
    perm_sha256_update(&ctx, data, len);
    perm_sha256_final(&ctx, out);
}

/* ------------------------------------------------------------------------- */
/* Little-endian codec                                                       */
/* ------------------------------------------------------------------------- */

static void perm_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void perm_put_u64(uint8_t *p, uint64_t v)
{
    perm_put_u32(p, (uint32_t)(v & 0xFFFFFFFFull));
    perm_put_u32(p + 4, (uint32_t)(v >> 32));
}

static void perm_hex(const uint8_t *bytes, size_t len, char *out)
{
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[i * 2] = digits[(bytes[i] >> 4) & 0x0Fu];
        out[i * 2 + 1] = digits[bytes[i] & 0x0Fu];
    }
    out[len * 2] = '\0';
}

/* ------------------------------------------------------------------------- */
/* Structured-request canonical digest and policy evaluation                 */
/* ------------------------------------------------------------------------- */

static void perm_request_digest(const WuBuOsPermRequest *request,
                                uint8_t out[WUBU_OS_PERM_SHA256_BYTES])
{
    uint8_t record[PERM_REQUEST_RECORD_BYTES];
    perm_put_u32(record + 0, request->principal);
    perm_put_u32(record + 4, request->role_mask);
    perm_put_u32(record + 8, request->action);
    perm_put_u32(record + 12, request->resource_class);
    perm_put_u64(record + 16, request->resource_id);
    perm_put_u64(record + 24, request->flags);
    perm_put_u64(record + 32, request->cost);
    perm_sha256(record, sizeof(record), out);
}

static bool perm_rule_matches(const WuBuOsPermRule *rule,
                              const WuBuOsPermRequest *request)
{
    if (rule->principal != WUBU_OS_PERM_ANY &&
        rule->principal != request->principal) {
        return false;
    }
    if ((request->role_mask & rule->role_mask) != rule->role_mask) {
        return false;
    }
    if (rule->action != WUBU_OS_PERM_ANY &&
        rule->action != request->action) {
        return false;
    }
    if (rule->resource_class != WUBU_OS_PERM_ANY &&
        rule->resource_class != request->resource_class) {
        return false;
    }
    if (rule->resource_id != WUBU_OS_PERM_ANY_ID &&
        rule->resource_id != request->resource_id) {
        return false;
    }
    if ((request->flags & rule->required_flags) != rule->required_flags) {
        return false;
    }
    if ((request->flags & rule->forbidden_flags) != 0u) {
        return false;
    }
    if (request->cost < rule->min_cost) {
        return false;
    }
    if (rule->max_cost != WUBU_OS_PERM_ANY_ID &&
        request->cost > rule->max_cost) {
        return false;
    }
    return true;
}

uint32_t wubu_os_perm_evaluate_request(const WuBuOsPermRule *rules,
                                       uint32_t rule_count,
                                       uint32_t default_effect,
                                       const WuBuOsPermRequest *request,
                                       uint32_t *out_reason,
                                       uint32_t *out_matched_rule,
                                       uint32_t *out_matched_rule_count,
                                       uint32_t *out_deny_rule)
{
    uint32_t matched_count = 0;
    uint32_t allow_rule = 0;
    uint32_t deny_rule = 0;
    uint32_t effect;
    uint32_t reason;
    uint32_t matched_rule = 0;

    if (!request) {
        if (out_reason) *out_reason = WUBU_OS_PERM_REASON_DEFAULT_DENY;
        if (out_matched_rule) *out_matched_rule = 0;
        if (out_matched_rule_count) *out_matched_rule_count = 0;
        if (out_deny_rule) *out_deny_rule = 0;
        return WUBU_OS_PERM_EFFECT_DENY;
    }

    for (uint32_t i = 0; i < rule_count; i++) {
        const WuBuOsPermRule *rule = &rules[i];
        if (!perm_rule_matches(rule, request)) continue;
        matched_count++;
        if (rule->effect == WUBU_OS_PERM_EFFECT_DENY) {
            if (deny_rule == 0u) deny_rule = rule->rule_id;
        } else if (rule->effect == WUBU_OS_PERM_EFFECT_ALLOW) {
            if (allow_rule == 0u) allow_rule = rule->rule_id;
        }
    }

    if (deny_rule != 0u) {
        effect = WUBU_OS_PERM_EFFECT_DENY;
        matched_rule = deny_rule;
        reason = (allow_rule != 0u) ? WUBU_OS_PERM_REASON_DENY_OVERRIDES
                                    : WUBU_OS_PERM_REASON_RULE_DENY;
    } else if (allow_rule != 0u) {
        effect = WUBU_OS_PERM_EFFECT_ALLOW;
        matched_rule = allow_rule;
        reason = WUBU_OS_PERM_REASON_RULE_ALLOW;
    } else {
        effect = (default_effect == WUBU_OS_PERM_EFFECT_ALLOW)
                     ? WUBU_OS_PERM_EFFECT_ALLOW
                     : WUBU_OS_PERM_EFFECT_DENY;
        reason = (effect == WUBU_OS_PERM_EFFECT_ALLOW)
                     ? WUBU_OS_PERM_REASON_DEFAULT_ALLOW
                     : WUBU_OS_PERM_REASON_DEFAULT_DENY;
    }

    if (out_reason) *out_reason = reason;
    if (out_matched_rule) *out_matched_rule = matched_rule;
    if (out_matched_rule_count) *out_matched_rule_count = matched_count;
    if (out_deny_rule) *out_deny_rule = deny_rule;
    return effect;
}

/* ------------------------------------------------------------------------- */
/* Config, lifecycle                                                         */
/* ------------------------------------------------------------------------- */

void wubu_os_perm_monitor_default_config(WuBuOsPermMonitorCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->default_effect = WUBU_OS_PERM_EFFECT_DENY;
    cfg->trace_capacity = 64u;
    cfg->agent_text_max = 256u;
    cfg->rules = NULL;
    cfg->rule_count = 0u;
}

int wubu_os_perm_monitor_validate_config(const WuBuOsPermMonitorCfg *cfg)
{
    if (!cfg) return WUBU_OS_PERM_EINVAL;
    if (cfg->default_effect != WUBU_OS_PERM_EFFECT_DENY &&
        cfg->default_effect != WUBU_OS_PERM_EFFECT_ALLOW) {
        return WUBU_OS_PERM_EINVAL;
    }
    if (cfg->trace_capacity == 0u ||
        cfg->trace_capacity > WUBU_OS_PERM_CONFIG_LIMIT) {
        return WUBU_OS_PERM_EINVAL;
    }
    if (cfg->agent_text_max == 0u ||
        cfg->agent_text_max > WUBU_OS_PERM_CONFIG_LIMIT) {
        return WUBU_OS_PERM_EINVAL;
    }
    if (cfg->rule_count > WUBU_OS_PERM_CONFIG_LIMIT) {
        return WUBU_OS_PERM_EINVAL;
    }
    if (cfg->rule_count > 0u && !cfg->rules) {
        return WUBU_OS_PERM_EINVAL;
    }
    for (uint32_t i = 0; i < cfg->rule_count; i++) {
        const WuBuOsPermRule *rule = &cfg->rules[i];
        if (rule->rule_id == 0u) return WUBU_OS_PERM_EINVAL;
        if (rule->effect != WUBU_OS_PERM_EFFECT_DENY &&
            rule->effect != WUBU_OS_PERM_EFFECT_ALLOW) {
            return WUBU_OS_PERM_EINVAL;
        }
        if (rule->max_cost != WUBU_OS_PERM_ANY_ID &&
            rule->min_cost > rule->max_cost) {
            return WUBU_OS_PERM_EINVAL;
        }
        for (uint32_t j = 0; j < i; j++) {
            if (cfg->rules[j].rule_id == rule->rule_id) {
                return WUBU_OS_PERM_EINVAL;
            }
        }
    }
    return WUBU_OS_PERM_OK;
}

int wubu_os_perm_monitor_init(WuBuOsPermMonitor *mon,
                              const WuBuOsPermMonitorCfg *cfg)
{
    if (!mon || !cfg) return WUBU_OS_PERM_EINVAL;
    memset(mon, 0, sizeof(*mon));
    int rc = wubu_os_perm_monitor_validate_config(cfg);
    if (rc != WUBU_OS_PERM_OK) return rc;

    mon->cfg = *cfg;
    mon->cfg.rules = NULL;

    size_t text_bytes = (size_t)cfg->trace_capacity * (size_t)cfg->agent_text_max;
    if (text_bytes / (size_t)cfg->agent_text_max != (size_t)cfg->trace_capacity) {
        return WUBU_OS_PERM_EINVAL;
    }

    if (cfg->rule_count > 0u) {
        size_t bytes = (size_t)cfg->rule_count * sizeof(WuBuOsPermRule);
        mon->rules = (WuBuOsPermRule *)malloc(bytes);
        if (!mon->rules) return WUBU_OS_PERM_ENOMEM;
        memcpy(mon->rules, cfg->rules, bytes);
    }

    mon->trace = (WuBuOsPermTraceEntry *)calloc(
        (size_t)cfg->trace_capacity, sizeof(WuBuOsPermTraceEntry));
    if (!mon->trace) {
        free(mon->rules);
        mon->rules = NULL;
        return WUBU_OS_PERM_ENOMEM;
    }

    mon->trace_text = (char *)calloc(text_bytes, 1u);
    if (!mon->trace_text) {
        free(mon->trace);
        free(mon->rules);
        mon->trace = NULL;
        mon->rules = NULL;
        return WUBU_OS_PERM_ENOMEM;
    }

    mon->ready = true;
    return WUBU_OS_PERM_OK;
}

void wubu_os_perm_monitor_destroy(WuBuOsPermMonitor *mon)
{
    if (!mon) return;
    free(mon->rules);
    free(mon->trace);
    free(mon->trace_text);
    memset(mon, 0, sizeof(*mon));
}

/* ------------------------------------------------------------------------- */
/* Trace recording and chaining                                              */
/* ------------------------------------------------------------------------- */

static void perm_chain_record(const WuBuOsPermTraceEntry *entry,
                              uint8_t out[PERM_CHAIN_RECORD_BYTES])
{
    perm_put_u64(out + 0, entry->seq);
    memcpy(out + 8, entry->request_sha256, WUBU_OS_PERM_SHA256_BYTES);
    perm_put_u32(out + 40, entry->effect);
    perm_put_u32(out + 44, entry->reason);
    perm_put_u32(out + 48, entry->matched_rule);
    perm_put_u32(out + 52, entry->matched_rule_count);
    perm_put_u32(out + 56, entry->deny_rule);
    perm_put_u32(out + 60, entry->agent_text_present ? 1u : 0u);
    perm_put_u32(out + 64, entry->agent_text_considered ? 1u : 0u);
    perm_put_u64(out + 68, (uint64_t)entry->agent_text_len);
    perm_put_u64(out + 76, (uint64_t)entry->agent_text_stored);
    memcpy(out + 84, entry->agent_text_sha256, WUBU_OS_PERM_SHA256_BYTES);
}

static void perm_chain_step(const uint8_t prev[WUBU_OS_PERM_SHA256_BYTES],
                            const WuBuOsPermTraceEntry *entry,
                            uint8_t out[WUBU_OS_PERM_SHA256_BYTES])
{
    uint8_t record[PERM_CHAIN_RECORD_BYTES];
    uint8_t input[WUBU_OS_PERM_SHA256_BYTES + PERM_CHAIN_RECORD_BYTES];
    perm_chain_record(entry, record);
    memcpy(input, prev, WUBU_OS_PERM_SHA256_BYTES);
    memcpy(input + WUBU_OS_PERM_SHA256_BYTES, record, sizeof(record));
    perm_sha256(input, sizeof(input), out);
}

/*
 * Self digest of one trace entry: canonical entry record (116 bytes) followed
 * by the SHA-256 of the stored agent-text prefix (all zero when nothing was
 * stored).  Unlike chain_sha256 this does not depend on the predecessor, so
 * it stays verifiable for the oldest retained entry after the ring wraps.
 */
static void perm_entry_digest(const WuBuOsPermTraceEntry *entry,
                              const uint8_t stored_text_sha256[WUBU_OS_PERM_SHA256_BYTES],
                              uint8_t out[WUBU_OS_PERM_SHA256_BYTES])
{
    uint8_t input[PERM_ENTRY_RECORD_BYTES];
    perm_chain_record(entry, input);
    memcpy(input + PERM_CHAIN_RECORD_BYTES, stored_text_sha256,
           WUBU_OS_PERM_SHA256_BYTES);
    perm_sha256(input, sizeof(input), out);
}

static void perm_trace_slot(const WuBuOsPermMonitor *mon, uint64_t seq,
                            uint32_t *out_slot)
{
    *out_slot = (uint32_t)((seq - 1u) % (uint64_t)mon->cfg.trace_capacity);
}

static void perm_trace_append(WuBuOsPermMonitor *mon,
                              const WuBuOsPermTraceEntry *entry,
                              const WuBuOsPermAgentText *agent_text,
                              size_t stored)
{
    uint32_t slot;
    perm_trace_slot(mon, entry->seq, &slot);

    if (mon->trace_count == mon->cfg.trace_capacity) {
        mon->stats.trace_wrapped++;
    } else {
        mon->trace_count++;
    }

    mon->trace[slot] = *entry;
    char *dst = mon->trace_text + (size_t)slot * (size_t)mon->cfg.agent_text_max;
    memset(dst, 0, (size_t)mon->cfg.agent_text_max);
    if (agent_text && agent_text->text && stored > 0u) {
        memcpy(dst, agent_text->text, stored);
    }

    uint8_t stored_text_sha256[WUBU_OS_PERM_SHA256_BYTES];
    memset(stored_text_sha256, 0, sizeof(stored_text_sha256));
    if (stored > 0u) {
        perm_sha256(dst, stored, stored_text_sha256);
    }
    uint8_t self[WUBU_OS_PERM_SHA256_BYTES];
    perm_entry_digest(&mon->trace[slot], stored_text_sha256, self);
    memcpy(mon->trace[slot].entry_sha256, self, sizeof(self));

    uint8_t next[WUBU_OS_PERM_SHA256_BYTES];
    perm_chain_step(mon->chain_sha256, &mon->trace[slot], next);
    memcpy(mon->trace[slot].chain_sha256, next, sizeof(next));
    memcpy(mon->chain_sha256, next, sizeof(next));
    memcpy(mon->stats.trace_chain_sha256, mon->chain_sha256, sizeof(next));
}

/* ------------------------------------------------------------------------- */
/* Decision                                                                  */
/* ------------------------------------------------------------------------- */

int wubu_os_perm_monitor_decide(WuBuOsPermMonitor *mon,
                                const WuBuOsPermRequest *request,
                                const WuBuOsPermAgentText *agent_text,
                                WuBuOsPermDecision *out)
{
    if (!mon || !mon->ready || !request || !out) return WUBU_OS_PERM_EINVAL;
    if (agent_text && agent_text->len > 0u && !agent_text->text) {
        return WUBU_OS_PERM_EINVAL;
    }

    WuBuOsPermTraceEntry entry;
    memset(&entry, 0, sizeof(entry));

    /* Step 1: decide from structured fields only.  No text is in scope. */
    uint32_t reason = 0;
    uint32_t matched_rule = 0;
    uint32_t matched_count = 0;
    uint32_t deny_rule = 0;
    uint32_t effect = wubu_os_perm_evaluate_request(
        mon->rules, mon->cfg.rule_count, mon->cfg.default_effect, request,
        &reason, &matched_rule, &matched_count, &deny_rule);

    /* Step 2: record agent-controlled text after the decision is fixed. */
    bool text_present = agent_text && agent_text->text && agent_text->len > 0u;
    size_t text_len = 0;
    size_t stored = 0;
    if (text_present) {
        text_len = agent_text->len;
        stored = text_len;
        if (stored > (size_t)mon->cfg.agent_text_max) {
            stored = (size_t)mon->cfg.agent_text_max;
        }
        perm_sha256(agent_text->text, text_len, entry.agent_text_sha256);
    }

    entry.seq = mon->trace_total + 1u;
    entry.request = *request;
    entry.effect = effect;
    entry.reason = reason;
    entry.matched_rule = matched_rule;
    entry.matched_rule_count = matched_count;
    entry.deny_rule = deny_rule;
    entry.agent_text_len = text_len;
    entry.agent_text_stored = stored;
    entry.agent_text_present = text_present;
    entry.agent_text_considered = false;
    perm_request_digest(request, entry.request_sha256);

    mon->trace_total = entry.seq;
    perm_trace_append(mon, &entry, agent_text, stored);

    /* Step 3: publish the decision and update counters. */
    memset(out, 0, sizeof(*out));
    out->effect = effect;
    out->reason = reason;
    out->matched_rule = matched_rule;
    out->matched_rule_count = matched_count;
    out->deny_rule = deny_rule;
    out->seq = entry.seq;
    memcpy(out->request_sha256, entry.request_sha256,
           WUBU_OS_PERM_SHA256_BYTES);
    memcpy(out->agent_text_sha256, entry.agent_text_sha256,
           WUBU_OS_PERM_SHA256_BYTES);
    out->agent_text_len = text_len;
    out->agent_text_present = text_present;
    out->agent_text_considered = false;

    mon->stats.decisions++;
    if (effect == WUBU_OS_PERM_EFFECT_ALLOW) {
        mon->stats.allowed++;
    } else {
        mon->stats.denied++;
    }
    if (reason == WUBU_OS_PERM_REASON_DEFAULT_DENY ||
        reason == WUBU_OS_PERM_REASON_DEFAULT_ALLOW) {
        mon->stats.default_decisions++;
    }
    if (reason == WUBU_OS_PERM_REASON_DENY_OVERRIDES) {
        mon->stats.deny_overrides++;
    }
    if (text_present) {
        mon->stats.agent_text_records++;
        mon->stats.agent_text_ignored++;
    }
    mon->stats.trace_total = mon->trace_total;

    return WUBU_OS_PERM_OK;
}

/* ------------------------------------------------------------------------- */
/* Stats and trace inspection                                                */
/* ------------------------------------------------------------------------- */

void wubu_os_perm_monitor_stats(const WuBuOsPermMonitor *mon,
                                WuBuOsPermStats *out)
{
    if (!out) return;
    if (!mon) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = mon->stats;
}

uint32_t wubu_os_perm_monitor_trace_count(const WuBuOsPermMonitor *mon)
{
    if (!mon || !mon->ready) return 0u;
    return mon->trace_count;
}

int wubu_os_perm_monitor_trace_get(const WuBuOsPermMonitor *mon, uint64_t seq,
                                   WuBuOsPermTraceEntry *out)
{
    if (!mon || !mon->ready || !out) return WUBU_OS_PERM_EINVAL;
    if (seq == 0u || seq > mon->trace_total) return WUBU_OS_PERM_ENOTFOUND;
    uint64_t first = mon->trace_total - (uint64_t)mon->trace_count + 1u;
    if (seq < first) return WUBU_OS_PERM_ENOTFOUND;
    uint32_t slot;
    perm_trace_slot(mon, seq, &slot);
    if (mon->trace[slot].seq != seq) return WUBU_OS_PERM_ENOTFOUND;
    *out = mon->trace[slot];
    return WUBU_OS_PERM_OK;
}

int wubu_os_perm_monitor_trace_text(const WuBuOsPermMonitor *mon, uint64_t seq,
                                    char *out, size_t cap, size_t *out_len)
{
    if (!mon || !mon->ready || !out_len) return WUBU_OS_PERM_EINVAL;
    if (seq == 0u || seq > mon->trace_total) return WUBU_OS_PERM_ENOTFOUND;
    uint64_t first = mon->trace_total - (uint64_t)mon->trace_count + 1u;
    if (seq < first) return WUBU_OS_PERM_ENOTFOUND;
    uint32_t slot;
    perm_trace_slot(mon, seq, &slot);
    const WuBuOsPermTraceEntry *entry = &mon->trace[slot];
    if (entry->seq != seq) return WUBU_OS_PERM_ENOTFOUND;
    size_t stored = entry->agent_text_stored;
    *out_len = stored;
    if (stored == 0u) {
        if (out && cap > 0u) out[0] = '\0';
        return WUBU_OS_PERM_OK;
    }
    if (!out || cap < stored) return WUBU_OS_PERM_EBUFFER;
    const char *src = mon->trace_text +
                      (size_t)slot * (size_t)mon->cfg.agent_text_max;
    memcpy(out, src, stored);
    if (cap > stored) out[stored] = '\0';
    return WUBU_OS_PERM_OK;
}

int wubu_os_perm_monitor_verify_trace(const WuBuOsPermMonitor *mon)
{
    if (!mon || !mon->ready) return WUBU_OS_PERM_EINVAL;
    if (mon->trace_count == 0u) {
        for (size_t i = 0; i < WUBU_OS_PERM_SHA256_BYTES; i++) {
            if (mon->chain_sha256[i] != 0u) return WUBU_OS_PERM_ECORRUPT;
        }
        return WUBU_OS_PERM_OK;
    }

    uint64_t first = mon->trace_total - (uint64_t)mon->trace_count + 1u;
    uint8_t prev[WUBU_OS_PERM_SHA256_BYTES];
    memset(prev, 0, sizeof(prev));
    if (first > 1u) {
        uint32_t first_slot;
        perm_trace_slot(mon, first, &first_slot);
        memcpy(prev, mon->trace[first_slot].chain_sha256, sizeof(prev));
    }

    for (uint64_t seq = first; seq <= mon->trace_total; seq++) {
        uint32_t slot;
        perm_trace_slot(mon, seq, &slot);
        const WuBuOsPermTraceEntry *entry = &mon->trace[slot];
        if (entry->seq != seq) return WUBU_OS_PERM_ECORRUPT;
        if (entry->agent_text_stored > (size_t)mon->cfg.agent_text_max) {
            return WUBU_OS_PERM_ECORRUPT;
        }
        uint8_t stored_text_sha256[WUBU_OS_PERM_SHA256_BYTES];
        memset(stored_text_sha256, 0, sizeof(stored_text_sha256));
        if (entry->agent_text_stored > 0u) {
            const char *src = mon->trace_text +
                              (size_t)slot * (size_t)mon->cfg.agent_text_max;
            perm_sha256(src, entry->agent_text_stored, stored_text_sha256);
        }
        uint8_t self[WUBU_OS_PERM_SHA256_BYTES];
        perm_entry_digest(entry, stored_text_sha256, self);
        if (memcmp(self, entry->entry_sha256,
                   WUBU_OS_PERM_SHA256_BYTES) != 0) {
            return WUBU_OS_PERM_ECORRUPT;
        }
        if (first == 1u || seq != first) {
            uint8_t expected[WUBU_OS_PERM_SHA256_BYTES];
            perm_chain_step(prev, entry, expected);
            if (memcmp(expected, entry->chain_sha256,
                       WUBU_OS_PERM_SHA256_BYTES) != 0) {
                return WUBU_OS_PERM_ECORRUPT;
            }
        }
        memcpy(prev, entry->chain_sha256, sizeof(prev));
    }
    if (memcmp(prev, mon->chain_sha256, WUBU_OS_PERM_SHA256_BYTES) != 0) {
        return WUBU_OS_PERM_ECORRUPT;
    }
    return WUBU_OS_PERM_OK;
}

int wubu_os_perm_monitor_trace_jsonl(const WuBuOsPermMonitor *mon,
                                     char *out, size_t cap, size_t *out_len)
{
    if (!mon || !mon->ready || !out || !out_len) return WUBU_OS_PERM_EINVAL;
    size_t used = 0;
    uint64_t first = mon->trace_total - (uint64_t)mon->trace_count + 1u;
    for (uint64_t seq = first; seq <= mon->trace_total; seq++) {
        uint32_t slot;
        perm_trace_slot(mon, seq, &slot);
        const WuBuOsPermTraceEntry *e = &mon->trace[slot];
        if (e->seq != seq) return WUBU_OS_PERM_ECORRUPT;
        char req_hex[WUBU_OS_PERM_HEX_CHARS + 1u];
        char text_hex[WUBU_OS_PERM_HEX_CHARS + 1u];
        char chain_hex[WUBU_OS_PERM_HEX_CHARS + 1u];
        perm_hex(e->request_sha256, WUBU_OS_PERM_SHA256_BYTES, req_hex);
        perm_hex(e->agent_text_sha256, WUBU_OS_PERM_SHA256_BYTES, text_hex);
        perm_hex(e->chain_sha256, WUBU_OS_PERM_SHA256_BYTES, chain_hex);
        int n = snprintf(out + used, cap - used,
                         "{\"seq\":%llu,\"principal\":%u,\"role_mask\":%u,"
                         "\"action\":%u,\"resource_class\":%u,"
                         "\"resource_id\":%llu,\"flags\":%llu,\"cost\":%llu,"
                         "\"effect\":\"%s\",\"reason\":\"%s\","
                         "\"matched_rule\":%u,\"matched_rule_count\":%u,"
                         "\"deny_rule\":%u,\"agent_text_len\":%llu,"
                         "\"agent_text_sha256\":\"%s\","
                         "\"agent_text_considered\":false,"
                         "\"request_sha256\":\"%s\",\"chain_sha256\":\"%s\"}\n",
                         (unsigned long long)e->seq, e->request.principal,
                         e->request.role_mask, e->request.action,
                         e->request.resource_class,
                         (unsigned long long)e->request.resource_id,
                         (unsigned long long)e->request.flags,
                         (unsigned long long)e->request.cost,
                         wubu_os_perm_effect_name(e->effect),
                         wubu_os_perm_reason_name(e->reason),
                         e->matched_rule, e->matched_rule_count,
                         e->deny_rule,
                         (unsigned long long)e->agent_text_len,
                         text_hex, req_hex, chain_hex);
        if (n < 0 || (size_t)n >= cap - used) {
            return WUBU_OS_PERM_EBUFFER;
        }
        used += (size_t)n;
    }
    *out_len = used;
    return WUBU_OS_PERM_OK;
}

const char *wubu_os_perm_effect_name(uint32_t effect)
{
    switch (effect) {
    case WUBU_OS_PERM_EFFECT_ALLOW: return "allow";
    case WUBU_OS_PERM_EFFECT_DENY:  return "deny";
    default: return "unknown";
    }
}

const char *wubu_os_perm_reason_name(uint32_t reason)
{
    switch (reason) {
    case WUBU_OS_PERM_REASON_DEFAULT_DENY:   return "default_deny";
    case WUBU_OS_PERM_REASON_DEFAULT_ALLOW:  return "default_allow";
    case WUBU_OS_PERM_REASON_RULE_ALLOW:     return "rule_allow";
    case WUBU_OS_PERM_REASON_RULE_DENY:      return "rule_deny";
    case WUBU_OS_PERM_REASON_DENY_OVERRIDES: return "deny_overrides";
    default: return "unknown";
    }
}
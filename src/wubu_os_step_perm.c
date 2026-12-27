/*
 * wubu_os_step_perm.c -- Stepwise least-privilege tool-permission engine.
 *
 * See include/wubu_os_step_perm.h and docs/WUBUOS_STEP_PERMISSION.md.
 */
#include "wubu_os_step_perm.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ==========================================================================
 * Minimal self-contained SHA-256 (plan integrity digest)
 * ========================================================================== */

typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t  block[64];
    size_t   block_len;
} StepPermSha256;

static uint32_t rotr32(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(StepPermSha256 *ctx, const uint8_t block[64])
{
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (uint32_t i = 0; i < 16u; i++) {
        w[i] = ((uint32_t)block[i * 4u] << 24) |
               ((uint32_t)block[i * 4u + 1u] << 16) |
               ((uint32_t)block[i * 4u + 2u] << 8) |
               ((uint32_t)block[i * 4u + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; i++) {
        uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
        uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (uint32_t i = 0; i < 64u; i++) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + k[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(StepPermSha256 *ctx)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(StepPermSha256 *ctx, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    while (len > 0) {
        size_t space = 64u - ctx->block_len;
        size_t take = len < space ? len : space;
        memcpy(ctx->block + ctx->block_len, p, take);
        ctx->block_len += take;
        p += take;
        len -= take;
        if (ctx->block_len == 64u) {
            sha256_transform(ctx, ctx->block);
            ctx->block_len = 0;
            ctx->bit_count += 512u;
        }
    }
}

static void sha256_final(StepPermSha256 *ctx, uint8_t out[32])
{
    uint64_t total_bits = ctx->bit_count + (uint64_t)ctx->block_len * 8u;
    ctx->block[ctx->block_len++] = 0x80u;
    if (ctx->block_len > 56u) {
        while (ctx->block_len < 64u) ctx->block[ctx->block_len++] = 0u;
        sha256_transform(ctx, ctx->block);
        ctx->block_len = 0;
    }
    while (ctx->block_len < 56u) ctx->block[ctx->block_len++] = 0u;
    for (uint32_t i = 0; i < 8u; i++) {
        ctx->block[56u + i] = (uint8_t)(total_bits >> (56u - i * 8u));
    }
    sha256_transform(ctx, ctx->block);
    for (uint32_t i = 0; i < 8u; i++) {
        out[i * 4u] = (uint8_t)(ctx->state[i] >> 24);
        out[i * 4u + 1u] = (uint8_t)(ctx->state[i] >> 16);
        out[i * 4u + 2u] = (uint8_t)(ctx->state[i] >> 8);
        out[i * 4u + 3u] = (uint8_t)(ctx->state[i]);
    }
}

/* ==========================================================================
 * Small deterministic helpers
 * ========================================================================== */

static uint64_t fnv64_update(uint64_t hash, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint64_t)p[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static uint64_t fnv64_chain_decision(uint64_t hash,
                                     const WuBuOSStepPermDecision *d)
{
    uint64_t fields[6];
    fields[0] = d->seq;
    fields[1] = ((uint64_t)d->step << 32) | (uint64_t)d->resource;
    fields[2] = ((uint64_t)d->action << 32) | (uint64_t)(uint16_t)d->verdict;
    fields[3] = ((uint64_t)d->reason << 32) | (uint64_t)(uint32_t)d->grant_index;
    fields[4] = 0x535445505041524Du; /* "STEPPARM" */
    fields[5] = 0u;
    return fnv64_update(hash, fields, sizeof(fields));
}

static void le32_put(uint8_t *dst, uint32_t v)
{
    dst[0] = (uint8_t)(v & 0xffu);
    dst[1] = (uint8_t)((v >> 8) & 0xffu);
    dst[2] = (uint8_t)((v >> 16) & 0xffu);
    dst[3] = (uint8_t)((v >> 24) & 0xffu);
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_STEP_PERM_EJOURNAL;
        }
        if (n == 0) return WUBU_OS_STEP_PERM_EJOURNAL;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_STEP_PERM_OK;
}

/* ==========================================================================
 * Config
 * ========================================================================== */

void wubu_os_step_perm_default_cfg(WuBuOSStepPermCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_steps = 64u;
    cfg->max_grants = 1024u;
    cfg->journal_capacity = 4096u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->journal_path[0] = '\0';
}

int wubu_os_step_perm_validate_cfg(const WuBuOSStepPermCfg *cfg)
{
    if (!cfg) return WUBU_OS_STEP_PERM_EINVAL;
    if (cfg->max_steps < 1u || cfg->max_grants < 1u) {
        return WUBU_OS_STEP_PERM_EBOUND;
    }
    if (cfg->journal_capacity < 1u) return WUBU_OS_STEP_PERM_EBOUND;
    if (!memchr(cfg->journal_path, '\0', WUBU_OS_STEP_PERM_PATH_MAX)) {
        return WUBU_OS_STEP_PERM_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_STEP_PERM_EINVAL;
    }
    return WUBU_OS_STEP_PERM_OK;
}

/* ==========================================================================
 * Plan compilation, hashing and integrity
 * ========================================================================== */

static int grant_compare(const void *a, const void *b)
{
    const WuBuOSStepPermGrant *ga = (const WuBuOSStepPermGrant *)a;
    const WuBuOSStepPermGrant *gb = (const WuBuOSStepPermGrant *)b;
    if (ga->step != gb->step) return ga->step < gb->step ? -1 : 1;
    if (ga->resource != gb->resource) return ga->resource < gb->resource ? -1 : 1;
    if (ga->action != gb->action) return ga->action < gb->action ? -1 : 1;
    return 0;
}

static void plan_digest_compute(const WuBuOSStepPermPlan *plan,
                                uint8_t out[WUBU_OS_STEP_PERM_SHA256_BYTES])
{
    static const uint8_t magic[8] = {'W', 'U', 'B', 'U', 'S', 'T', 'E', 'P'};
    StepPermSha256 ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, magic, sizeof(magic));
    uint8_t buf[12];
    le32_put(buf, plan->step_count);
    le32_put(buf + 4, plan->grant_count);
    sha256_update(&ctx, buf, 8);
    for (uint32_t s = 0; s <= plan->step_count; s++) {
        le32_put(buf, plan->step_offsets ? plan->step_offsets[s] : 0u);
        sha256_update(&ctx, buf, 4);
    }
    for (uint32_t i = 0; i < plan->grant_count; i++) {
        const WuBuOSStepPermGrant *g = &plan->grants[i];
        le32_put(buf, g->step);
        le32_put(buf + 4, g->resource);
        le32_put(buf + 8, g->action);
        sha256_update(&ctx, buf, 12);
        sha256_update(&ctx, g->label, WUBU_OS_STEP_PERM_NAME_MAX);
    }
    sha256_final(&ctx, out);
}

static bool plan_structure_ok(const WuBuOSStepPermPlan *plan)
{
    if (!plan || !plan->compiled) return false;
    if (plan->step_count == 0u || plan->step_count > plan->max_steps) return false;
    if (plan->grant_count > plan->max_grants) return false;
    if (plan->grant_count > 0u && !plan->grants) return false;
    if (!plan->step_offsets) return false;
    if (plan->step_offsets[0] != 0u) return false;
    if (plan->step_offsets[plan->step_count] != plan->grant_count) return false;

    uint32_t cursor = 0u;
    for (uint32_t s = 0; s < plan->step_count; s++) {
        uint32_t slice_begin = plan->step_offsets[s];
        uint32_t slice_end = plan->step_offsets[s + 1u];
        if (slice_begin > slice_end || slice_end > plan->grant_count) return false;
        if (slice_begin != cursor) return false;
        for (uint32_t i = slice_begin; i < slice_end; i++) {
            const WuBuOSStepPermGrant *g = &plan->grants[i];
            if (g->step != s) return false;
            if (g->resource == 0u || g->action == 0u) return false;
            if (!memchr(g->label, '\0', WUBU_OS_STEP_PERM_NAME_MAX)) return false;
            if (i > slice_begin) {
                const WuBuOSStepPermGrant *prev = &plan->grants[i - 1u];
                if (prev->resource > g->resource) return false;
                if (prev->resource == g->resource && prev->action >= g->action) {
                    return false;
                }
            }
        }
        cursor = slice_end;
    }
    return cursor == plan->grant_count;
}

int wubu_os_step_perm_plan_verify(const WuBuOSStepPermPlan *plan)
{
    if (!plan) return WUBU_OS_STEP_PERM_EINVAL;
    if (!plan_structure_ok(plan)) return WUBU_OS_STEP_PERM_ETAMPER;
    uint8_t digest[WUBU_OS_STEP_PERM_SHA256_BYTES];
    plan_digest_compute(plan, digest);
    if (memcmp(digest, plan->digest, sizeof(digest)) != 0) {
        return WUBU_OS_STEP_PERM_ETAMPER;
    }
    return WUBU_OS_STEP_PERM_OK;
}

int wubu_os_step_perm_plan_compile(const WuBuOSStepPermCfg *cfg,
                                   const WuBuOSStepPermPolicySpec *spec,
                                   WuBuOSStepPermPlan *out)
{
    if (!cfg || !spec || !out) return WUBU_OS_STEP_PERM_EINVAL;
    memset(out, 0, sizeof(*out));
    int rc = wubu_os_step_perm_validate_cfg(cfg);
    if (rc != WUBU_OS_STEP_PERM_OK) return rc;
    if (spec->step_count == 0u) return WUBU_OS_STEP_PERM_EINVAL;
    if (spec->step_count > cfg->max_steps) return WUBU_OS_STEP_PERM_EBOUND;
    if (spec->grant_count > cfg->max_grants) return WUBU_OS_STEP_PERM_EBOUND;
    if (spec->grant_count > 0u && !spec->grants) return WUBU_OS_STEP_PERM_EINVAL;

    for (uint32_t i = 0; i < spec->grant_count; i++) {
        const WuBuOSStepPermGrant *g = &spec->grants[i];
        if (g->step >= spec->step_count) return WUBU_OS_STEP_PERM_EINVAL;
        if (g->resource == 0u || g->action == 0u) {
            return WUBU_OS_STEP_PERM_EWILDCARD;
        }
        if (!memchr(g->label, '\0', WUBU_OS_STEP_PERM_NAME_MAX)) {
            return WUBU_OS_STEP_PERM_EINVAL;
        }
    }

    WuBuOSStepPermGrant *grants = NULL;
    uint32_t *offsets = NULL;
    if (spec->grant_count > 0u) {
        grants = (WuBuOSStepPermGrant *)calloc(spec->grant_count, sizeof(*grants));
        if (!grants) return WUBU_OS_STEP_PERM_EBOUND;
        memcpy(grants, spec->grants, (size_t)spec->grant_count * sizeof(*grants));
        qsort(grants, spec->grant_count, sizeof(*grants), grant_compare);
        for (uint32_t i = 1u; i < spec->grant_count; i++) {
            if (grants[i].step == grants[i - 1u].step &&
                grants[i].resource == grants[i - 1u].resource &&
                grants[i].action == grants[i - 1u].action) {
                free(grants);
                return WUBU_OS_STEP_PERM_EDUP;
            }
        }
    }
    offsets = (uint32_t *)calloc((size_t)spec->step_count + 1u, sizeof(*offsets));
    if (!offsets) {
        free(grants);
        return WUBU_OS_STEP_PERM_EBOUND;
    }
    uint32_t cursor = 0u;
    for (uint32_t s = 0; s < spec->step_count; s++) {
        offsets[s] = cursor;
        while (cursor < spec->grant_count && grants[cursor].step == s) cursor++;
    }
    offsets[spec->step_count] = cursor;

    out->step_count = spec->step_count;
    out->grant_count = spec->grant_count;
    out->max_steps = cfg->max_steps;
    out->max_grants = cfg->max_grants;
    out->grants = grants;
    out->step_offsets = offsets;
    out->compiled = true;
    plan_digest_compute(out, out->digest);
    return WUBU_OS_STEP_PERM_OK;
}

void wubu_os_step_perm_plan_free(WuBuOSStepPermPlan *plan)
{
    if (!plan) return;
    free(plan->grants);
    free(plan->step_offsets);
    memset(plan, 0, sizeof(*plan));
}

static int plan_clone(const WuBuOSStepPermPlan *src, WuBuOSStepPermPlan *dst)
{
    memset(dst, 0, sizeof(*dst));
    WuBuOSStepPermGrant *grants = NULL;
    uint32_t *offsets = NULL;
    if (src->grant_count > 0u) {
        grants = (WuBuOSStepPermGrant *)calloc(src->grant_count, sizeof(*grants));
        if (!grants) return WUBU_OS_STEP_PERM_EBOUND;
        memcpy(grants, src->grants, (size_t)src->grant_count * sizeof(*grants));
    }
    offsets = (uint32_t *)calloc((size_t)src->step_count + 1u, sizeof(*offsets));
    if (!offsets) {
        free(grants);
        return WUBU_OS_STEP_PERM_EBOUND;
    }
    memcpy(offsets, src->step_offsets,
           ((size_t)src->step_count + 1u) * sizeof(*offsets));
    *dst = *src;
    dst->grants = grants;
    dst->step_offsets = offsets;
    memcpy(dst->digest, src->digest, sizeof(dst->digest));
    return WUBU_OS_STEP_PERM_OK;
}

/* ==========================================================================
 * Decision trace / journal
 * ========================================================================== */

static void trace_push(WuBuOSStepPermEngine *engine,
                       const WuBuOSStepPermDecision *decision)
{
    if (engine->trace_cap > 0u && engine->trace) {
        if (engine->trace_count < engine->trace_cap) {
            uint32_t pos = (engine->trace_head + engine->trace_count) % engine->trace_cap;
            engine->trace[pos] = *decision;
            engine->trace_count++;
        } else {
            engine->trace[engine->trace_head] = *decision;
            engine->trace_head = (engine->trace_head + 1u) % engine->trace_cap;
            engine->stats.journal_dropped++;
        }
    }
    engine->chain_digest = fnv64_chain_decision(engine->chain_digest, decision);
    engine->stats.chain_digest = engine->chain_digest;
    engine->stats.journal_records++;
}

static int journal_write_decision(WuBuOSStepPermEngine *engine,
                                  const WuBuOSStepPermDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) {
        return WUBU_OS_STEP_PERM_OK;
    }
    const char *verdict = d->verdict == WUBU_OS_STEP_PERM_VERDICT_ALLOW ? "allow" : "deny";
    char line[384];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"step\":%u,\"resource\":%u,\"action\":%u,"
                     "\"verdict\":\"%s\",\"reason\":\"%s\",\"grant\":%d,"
                     "\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq, d->step, d->resource, d->action,
                     verdict, wubu_os_step_perm_reason_name(d->reason),
                     (int)d->grant_index,
                     (unsigned long long)engine->chain_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        engine->stats.journal_write_failures++;
        return WUBU_OS_STEP_PERM_EJOURNAL;
    }
    int rc = write_all(engine->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_STEP_PERM_OK && engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) rc = WUBU_OS_STEP_PERM_EJOURNAL;
    }
    if (rc != WUBU_OS_STEP_PERM_OK) {
        engine->stats.journal_write_failures++;
        return rc;
    }
    return WUBU_OS_STEP_PERM_OK;
}

/* ==========================================================================
 * Engine lifecycle
 * ========================================================================== */

int wubu_os_step_perm_init(WuBuOSStepPermEngine *engine,
                           const WuBuOSStepPermPlan *plan,
                           const WuBuOSStepPermCfg *cfg)
{
    if (!engine || !plan || !cfg) return WUBU_OS_STEP_PERM_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
    engine->active_step = -1;
    engine->prev_step = -1;

    int rc = wubu_os_step_perm_validate_cfg(cfg);
    if (rc != WUBU_OS_STEP_PERM_OK) return rc;
    rc = wubu_os_step_perm_plan_verify(plan);
    if (rc != WUBU_OS_STEP_PERM_OK) return rc;
    rc = plan_clone(plan, &engine->plan);
    if (rc != WUBU_OS_STEP_PERM_OK) return rc;
    engine->cfg = *cfg;

    engine->trace_cap = cfg->journal_capacity;
    engine->trace = (WuBuOSStepPermDecision *)calloc(engine->trace_cap,
                                                     sizeof(*engine->trace));
    if (!engine->trace) {
        wubu_os_step_perm_destroy(engine);
        return WUBU_OS_STEP_PERM_EBOUND;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] != '\0') {
        engine->journal_fd = open(cfg->journal_path,
                                  O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (engine->journal_fd < 0) {
            wubu_os_step_perm_destroy(engine);
            return WUBU_OS_STEP_PERM_EJOURNAL;
        }
    }
    engine->chain_digest = 1469598103934665603ULL;
    engine->stats.chain_digest = engine->chain_digest;
    engine->ready = true;
    return WUBU_OS_STEP_PERM_OK;
}

void wubu_os_step_perm_destroy(WuBuOSStepPermEngine *engine)
{
    if (!engine) return;
    if (engine->journal_fd >= 0) {
        (void)close(engine->journal_fd);
        engine->journal_fd = -1;
    }
    free(engine->trace);
    wubu_os_step_perm_plan_free(&engine->plan);
    memset(engine, 0, sizeof(*engine));
    engine->active_step = -1;
    engine->prev_step = -1;
    engine->journal_fd = -1;
}

/* ==========================================================================
 * Step activation, revocation and authorization
 * ========================================================================== */

int wubu_os_step_perm_begin_step(WuBuOSStepPermEngine *engine, uint32_t step)
{
    if (!engine || !engine->ready) return WUBU_OS_STEP_PERM_EINVAL;
    int rc = wubu_os_step_perm_plan_verify(&engine->plan);
    if (rc != WUBU_OS_STEP_PERM_OK) {
        engine->stats.tamper_rejected++;
        return rc;
    }
    if (engine->step_active || step >= engine->plan.step_count ||
        step != engine->next_step) {
        engine->stats.order_violations++;
        return WUBU_OS_STEP_PERM_EORDER;
    }
    engine->step_active = true;
    engine->active_step = (int32_t)step;
    engine->next_step = step + 1u;
    engine->stats.step_activations++;
    return WUBU_OS_STEP_PERM_OK;
}

int wubu_os_step_perm_end_step(WuBuOSStepPermEngine *engine)
{
    if (!engine || !engine->ready) return WUBU_OS_STEP_PERM_EINVAL;
    int rc = wubu_os_step_perm_plan_verify(&engine->plan);
    if (rc != WUBU_OS_STEP_PERM_OK) {
        engine->stats.tamper_rejected++;
        return rc;
    }
    if (!engine->step_active) {
        engine->stats.order_violations++;
        return WUBU_OS_STEP_PERM_EORDER;
    }
    engine->prev_step = engine->active_step;
    engine->active_step = -1;
    engine->step_active = false;
    engine->stats.step_revocations++;
    return WUBU_OS_STEP_PERM_OK;
}

int wubu_os_step_perm_advance(WuBuOSStepPermEngine *engine, uint32_t next_step)
{
    if (!engine || !engine->ready) return WUBU_OS_STEP_PERM_EINVAL;
    int rc = wubu_os_step_perm_plan_verify(&engine->plan);
    if (rc != WUBU_OS_STEP_PERM_OK) {
        engine->stats.tamper_rejected++;
        return rc;
    }
    if (engine->step_active) {
        rc = wubu_os_step_perm_end_step(engine);
        if (rc != WUBU_OS_STEP_PERM_OK) return rc;
    }
    return wubu_os_step_perm_begin_step(engine, next_step);
}

static int32_t slice_find(const WuBuOSStepPermPlan *plan, uint32_t step,
                          uint32_t resource, uint32_t action)
{
    if (step >= plan->step_count) return -1;
    uint32_t begin = plan->step_offsets[step];
    uint32_t end = plan->step_offsets[step + 1u];
    for (uint32_t i = begin; i < end; i++) {
        if (plan->grants[i].resource == resource &&
            plan->grants[i].action == action) {
            return (int32_t)i;
        }
    }
    return -1;
}

static bool plan_grants_anywhere(const WuBuOSStepPermPlan *plan,
                                 uint32_t resource, uint32_t action)
{
    for (uint32_t s = 0; s < plan->step_count; s++) {
        if (slice_find(plan, s, resource, action) >= 0) return true;
    }
    return false;
}

int wubu_os_step_perm_authorize(WuBuOSStepPermEngine *engine,
                                uint32_t resource, uint32_t action,
                                WuBuOSStepPermDecision *out)
{
    if (!engine || !engine->ready) return WUBU_OS_STEP_PERM_EINVAL;

    WuBuOSStepPermDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = engine->seq;
    d.resource = resource;
    d.action = action;
    d.grant_index = -1;
    d.step = engine->active_step >= 0 ? (uint32_t)engine->active_step
             : (engine->prev_step >= 0 ? (uint32_t)engine->prev_step : 0u);
    engine->stats.checks++;

    int rc = wubu_os_step_perm_plan_verify(&engine->plan);
    if (rc != WUBU_OS_STEP_PERM_OK) {
        d.verdict = WUBU_OS_STEP_PERM_VERDICT_DENY;
        d.reason = WUBU_OS_STEP_PERM_REASON_TAMPERED;
        engine->stats.tamper_rejected++;
        engine->stats.denied++;
        trace_push(engine, &d);
        (void)journal_write_decision(engine, &d);
        engine->seq++;
        if (out) *out = d;
        return WUBU_OS_STEP_PERM_ETAMPER;
    }
    if (resource == 0u || action == 0u) {
        d.verdict = WUBU_OS_STEP_PERM_VERDICT_DENY;
        d.reason = WUBU_OS_STEP_PERM_REASON_INVALID;
        engine->stats.invalid_requests++;
        engine->stats.denied++;
        trace_push(engine, &d);
        (void)journal_write_decision(engine, &d);
        engine->seq++;
        if (out) *out = d;
        return WUBU_OS_STEP_PERM_EDENIED;
    }
    if (!engine->step_active || engine->active_step < 0) {
        d.verdict = WUBU_OS_STEP_PERM_VERDICT_DENY;
        d.reason = WUBU_OS_STEP_PERM_REASON_INACTIVE;
        engine->stats.denied++;
        trace_push(engine, &d);
        (void)journal_write_decision(engine, &d);
        engine->seq++;
        if (out) *out = d;
        return WUBU_OS_STEP_PERM_EDENIED;
    }

    uint32_t current = (uint32_t)engine->active_step;
    int32_t idx = slice_find(&engine->plan, current, resource, action);
    if (idx >= 0) {
        d.verdict = WUBU_OS_STEP_PERM_VERDICT_ALLOW;
        d.reason = WUBU_OS_STEP_PERM_REASON_IN_STEP;
        d.grant_index = idx;
        engine->stats.allowed++;
        trace_push(engine, &d);
        rc = journal_write_decision(engine, &d);
        engine->seq++;
        if (out) *out = d;
        return rc == WUBU_OS_STEP_PERM_OK ? WUBU_OS_STEP_PERM_OK
                                          : WUBU_OS_STEP_PERM_EJOURNAL;
    }

    d.verdict = WUBU_OS_STEP_PERM_VERDICT_DENY;
    if (engine->prev_step >= 0 && (uint32_t)engine->prev_step != current &&
        slice_find(&engine->plan, (uint32_t)engine->prev_step,
                   resource, action) >= 0) {
        d.reason = WUBU_OS_STEP_PERM_REASON_REVOKED;
        engine->stats.revoked_denied++;
    } else if (plan_grants_anywhere(&engine->plan, resource, action)) {
        d.reason = WUBU_OS_STEP_PERM_REASON_OUT_OF_STEP;
        engine->stats.out_of_step_denied++;
    } else {
        d.reason = WUBU_OS_STEP_PERM_REASON_UNKNOWN;
    }
    engine->stats.denied++;
    trace_push(engine, &d);
    (void)journal_write_decision(engine, &d);
    engine->seq++;
    if (out) *out = d;
    return WUBU_OS_STEP_PERM_EDENIED;
}

/* ==========================================================================
 * Introspection
 * ========================================================================== */

int wubu_os_step_perm_current_step(const WuBuOSStepPermEngine *engine)
{
    if (!engine || !engine->ready) return -1;
    return engine->active_step;
}

const WuBuOSStepPermDecision *
wubu_os_step_perm_trace_get(const WuBuOSStepPermEngine *engine, uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_step_perm_trace_count(const WuBuOSStepPermEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_count;
}

uint64_t wubu_os_step_perm_trace_digest(const WuBuOSStepPermEngine *engine)
{
    if (!engine) return 0u;
    return engine->chain_digest;
}

void wubu_os_step_perm_stats(const WuBuOSStepPermEngine *engine,
                             WuBuOSStepPermStats *out)
{
    if (!out) return;
    if (!engine) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = engine->stats;
}

const char *wubu_os_step_perm_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_STEP_PERM_REASON_IN_STEP: return "in_step";
    case WUBU_OS_STEP_PERM_REASON_OUT_OF_STEP: return "out_of_step";
    case WUBU_OS_STEP_PERM_REASON_REVOKED: return "revoked";
    case WUBU_OS_STEP_PERM_REASON_UNKNOWN: return "unknown";
    case WUBU_OS_STEP_PERM_REASON_INACTIVE: return "inactive";
    case WUBU_OS_STEP_PERM_REASON_TAMPERED: return "tampered";
    case WUBU_OS_STEP_PERM_REASON_INVALID: return "invalid";
    default: return "unknown";
    }
}

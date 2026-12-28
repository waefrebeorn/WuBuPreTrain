/*
 * wubu_os_approval_bind.c -- Effect-bound approval binding for irreversible
 *                            WuBuOS effects.
 *
 * See include/wubu_os_approval_bind.h and docs/WUBUOS_APPROVAL_BIND.md.
 */
#include "wubu_os_approval_bind.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ==========================================================================
 * Minimal self-contained SHA-256 / HMAC-SHA256
 * ========================================================================== */

typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t  block[64];
    size_t   block_len;
} ApprovalSha256;

static uint32_t rotr32(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(ApprovalSha256 *ctx, const uint8_t block[64])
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

static void sha256_init(ApprovalSha256 *ctx)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(ApprovalSha256 *ctx, const void *data, size_t len)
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

static void sha256_final(ApprovalSha256 *ctx, uint8_t out[32])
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

static void sha256_once(const void *data, size_t len, uint8_t out[32])
{
    ApprovalSha256 ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, out);
}

static void hmac_sha256(const uint8_t *key, size_t key_len,
                        const uint8_t *msg, size_t msg_len,
                        uint8_t out[32])
{
    uint8_t kblock[64];
    uint8_t inner[32];
    uint8_t ipad[64];
    uint8_t opad[64];
    memset(kblock, 0, sizeof(kblock));
    if (key_len > sizeof(kblock)) {
        sha256_once(key, key_len, kblock);
    } else if (key_len > 0u) {
        memcpy(kblock, key, key_len);
    }
    for (size_t i = 0; i < sizeof(kblock); i++) {
        ipad[i] = (uint8_t)(kblock[i] ^ 0x36u);
        opad[i] = (uint8_t)(kblock[i] ^ 0x5cu);
    }
    ApprovalSha256 ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, ipad, sizeof(ipad));
    sha256_update(&ctx, msg, msg_len);
    sha256_final(&ctx, inner);
    sha256_init(&ctx);
    sha256_update(&ctx, opad, sizeof(opad));
    sha256_update(&ctx, inner, sizeof(inner));
    sha256_final(&ctx, out);
}

/* ==========================================================================
 * Deterministic helpers
 * ========================================================================== */

static void le32_put(uint8_t *dst, uint32_t v)
{
    dst[0] = (uint8_t)(v & 0xffu);
    dst[1] = (uint8_t)((v >> 8) & 0xffu);
    dst[2] = (uint8_t)((v >> 16) & 0xffu);
    dst[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void le64_put(uint8_t *dst, uint64_t v)
{
    for (uint32_t i = 0; i < 8u; i++) {
        dst[i] = (uint8_t)((v >> (i * 8u)) & 0xffu);
    }
}

static uint64_t le64_get(const uint8_t *src)
{
    uint64_t v = 0;
    for (uint32_t i = 0; i < 8u; i++) {
        v |= ((uint64_t)src[i]) << (i * 8u);
    }
    return v;
}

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
                                     const WuBuOSApprovalDecision *d)
{
    uint64_t fields[6];
    uint64_t dg = le64_get(d->effect_digest);
    fields[0] = d->seq;
    fields[1] = d->effect_id;
    fields[2] = d->approval_id;
    fields[3] = ((uint64_t)d->verdict << 32) |
                ((uint64_t)d->reason << 16) |
                ((uint64_t)d->released << 8);
    fields[4] = dg;
    fields[5] = 0x4150504254524143ULL; /* "APPBTRAC" */
    return fnv64_update(hash, fields, sizeof(fields));
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_APPROVAL_EJOURNAL;
        }
        if (n == 0) return WUBU_OS_APPROVAL_EJOURNAL;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_APPROVAL_OK;
}

/* ==========================================================================
 * Config
 * ========================================================================== */

void wubu_os_approval_default_cfg(WuBuOSApprovalBindCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->key_len = WUBU_OS_APPROVAL_KEY_MAX;
    cfg->trace_capacity = 2048u;
    cfg->replay_capacity = 4096u;
    cfg->enforce_expiry = true;
    cfg->max_validity_window = 0u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->journal_path[0] = '\0';
}

static bool key_is_zero(const WuBuOSApprovalBindCfg *cfg)
{
    for (uint32_t i = 0; i < cfg->key_len; i++) {
        if (cfg->key[i] != 0u) return false;
    }
    return true;
}

int wubu_os_approval_validate_cfg(const WuBuOSApprovalBindCfg *cfg)
{
    if (!cfg) return WUBU_OS_APPROVAL_EINVAL;
    if (cfg->key_len < WUBU_OS_APPROVAL_MIN_KEY_BYTES ||
        cfg->key_len > WUBU_OS_APPROVAL_KEY_MAX) {
        return WUBU_OS_APPROVAL_EINVAL;
    }
    if (key_is_zero(cfg)) return WUBU_OS_APPROVAL_EINVAL;
    if (cfg->trace_capacity < 1u || cfg->replay_capacity < 1u) {
        return WUBU_OS_APPROVAL_EBOUND;
    }
    if (!memchr(cfg->journal_path, '\0', WUBU_OS_APPROVAL_PATH_MAX)) {
        return WUBU_OS_APPROVAL_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_APPROVAL_EINVAL;
    }
    return WUBU_OS_APPROVAL_OK;
}

/* ==========================================================================
 * Effect descriptor validation, canonicalization and approval issuance
 * ========================================================================== */

static bool effect_valid(const WuBuOSApprovalEffect *effect)
{
    if (!effect) return false;
    if (effect->effect_id == 0u) return false;
    if (effect->kind == 0u) return false;
    if (!memchr(effect->target, '\0', WUBU_OS_APPROVAL_NAME_MAX)) return false;
    if (effect->target[0] == '\0') return false;
    return true;
}

void wubu_os_approval_effect_digest(const WuBuOSApprovalEffect *effect,
                                    uint8_t out[WUBU_OS_APPROVAL_SHA256_BYTES])
{
    static const uint8_t magic[8] = {'W', 'U', 'B', 'U', 'A', 'P', 'P', 'R'};
    if (!out) return;
    memset(out, 0, WUBU_OS_APPROVAL_SHA256_BYTES);
    if (!effect) return;
    uint8_t buf[24];
    ApprovalSha256 ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, magic, sizeof(magic));
    le64_put(buf, effect->effect_id);
    le32_put(buf + 8, effect->kind);
    le32_put(buf + 12, effect->target_kind);
    le64_put(buf + 16, effect->amount);
    sha256_update(&ctx, buf, sizeof(buf));
    char target[WUBU_OS_APPROVAL_NAME_MAX];
    memset(target, 0, sizeof(target));
    memcpy(target, effect->target, WUBU_OS_APPROVAL_NAME_MAX - 1u);
    sha256_update(&ctx, target, sizeof(target));
    sha256_update(&ctx, effect->payload_digest, WUBU_OS_APPROVAL_SHA256_BYTES);
    sha256_final(&ctx, out);
}

bool wubu_os_approval_is_missing(const WuBuOSApproval *approval)
{
    if (!approval) return true;
    const uint8_t *raw = (const uint8_t *)approval;
    for (size_t i = 0; i < sizeof(*approval); i++) {
        if (raw[i] != 0u) return false;
    }
    return true;
}

static void approval_tag_compute(const WuBuOSApprovalBindCfg *cfg,
                                 const WuBuOSApproval *approval,
                                 uint8_t out[WUBU_OS_APPROVAL_MAC_BYTES])
{
    static const uint8_t magic[8] = {'W', 'U', 'B', 'U', 'A', 'P', 'P', 'T'};
    uint8_t buf[24];
    uint8_t msg[8 + 8 + WUBU_OS_APPROVAL_SHA256_BYTES +
                WUBU_OS_APPROVAL_NAME_MAX + WUBU_OS_APPROVAL_SHA256_BYTES + 16];
    size_t off = 0u;
    memcpy(msg + off, magic, sizeof(magic));
    off += sizeof(magic);
    le64_put(buf, approval->approval_id);
    memcpy(msg + off, buf, 8); off += 8u;
    memcpy(msg + off, approval->effect_digest,
           WUBU_OS_APPROVAL_SHA256_BYTES);
    off += WUBU_OS_APPROVAL_SHA256_BYTES;
    memcpy(msg + off, approval->approver, WUBU_OS_APPROVAL_NAME_MAX);
    off += WUBU_OS_APPROVAL_NAME_MAX;
    memcpy(msg + off, approval->policy_digest,
           WUBU_OS_APPROVAL_SHA256_BYTES);
    off += WUBU_OS_APPROVAL_SHA256_BYTES;
    le64_put(buf, approval->issued_at);
    memcpy(msg + off, buf, 8); off += 8u;
    le64_put(buf, approval->expires_at);
    memcpy(msg + off, buf, 8); off += 8u;
    hmac_sha256(cfg->key, cfg->key_len, msg, off, out);
}

int wubu_os_approval_verify_record(const WuBuOSApprovalBindCfg *cfg,
                                   const WuBuOSApproval *approval)
{
    if (!cfg || !approval) return WUBU_OS_APPROVAL_EINVAL;
    int rc = wubu_os_approval_validate_cfg(cfg);
    if (rc != WUBU_OS_APPROVAL_OK) return rc;
    if (wubu_os_approval_is_missing(approval)) return WUBU_OS_APPROVAL_EMISSING;
    if (approval->approval_id == 0u) return WUBU_OS_APPROVAL_EINVAL;
    if (!memchr(approval->approver, '\0', WUBU_OS_APPROVAL_NAME_MAX)) {
        return WUBU_OS_APPROVAL_ETAMPER;
    }
    if (approval->approver[0] == '\0') return WUBU_OS_APPROVAL_ETAMPER;
    uint8_t tag[WUBU_OS_APPROVAL_MAC_BYTES];
    approval_tag_compute(cfg, approval, tag);
    if (memcmp(tag, approval->tag, sizeof(tag)) != 0) {
        return WUBU_OS_APPROVAL_ETAMPER;
    }
    return WUBU_OS_APPROVAL_OK;
}

int wubu_os_approval_issue(const WuBuOSApprovalBindCfg *cfg,
                           const WuBuOSApprovalEffect *effect,
                           const WuBuOSApprovalRequest *request,
                           WuBuOSApproval *out)
{
    if (!cfg || !request || !out) return WUBU_OS_APPROVAL_EINVAL;
    memset(out, 0, sizeof(*out));
    int rc = wubu_os_approval_validate_cfg(cfg);
    if (rc != WUBU_OS_APPROVAL_OK) return rc;
    if (!effect_valid(effect)) return WUBU_OS_APPROVAL_EINVAL;
    if (request->approval_id == 0u) return WUBU_OS_APPROVAL_EINVAL;
    if (!request->approver || request->approver[0] == '\0') {
        return WUBU_OS_APPROVAL_EINVAL;
    }
    if (!memchr(request->approver, '\0', WUBU_OS_APPROVAL_NAME_MAX)) {
        return WUBU_OS_APPROVAL_EINVAL;
    }
    if (cfg->enforce_expiry) {
        if (request->expires_at <= request->issued_at) {
            return WUBU_OS_APPROVAL_EINVAL;
        }
        if (cfg->max_validity_window > 0u &&
            (request->expires_at - request->issued_at) >
                cfg->max_validity_window) {
            return WUBU_OS_APPROVAL_EBOUND;
        }
    }
    out->approval_id = request->approval_id;
    wubu_os_approval_effect_digest(effect, out->effect_digest);
    snprintf(out->approver, sizeof(out->approver), "%s", request->approver);
    if (request->policy_digest) {
        memcpy(out->policy_digest, request->policy_digest,
               WUBU_OS_APPROVAL_SHA256_BYTES);
    }
    out->issued_at = request->issued_at;
    out->expires_at = request->expires_at;
    approval_tag_compute(cfg, out, out->tag);
    return WUBU_OS_APPROVAL_OK;
}

/* ==========================================================================
 * Decision trace / journal
 * ========================================================================== */

static void trace_push(WuBuOSApprovalEngine *engine,
                       const WuBuOSApprovalDecision *decision)
{
    if (engine->trace_cap > 0u && engine->trace) {
        if (engine->trace_count < engine->trace_cap) {
            uint32_t pos = (engine->trace_head + engine->trace_count) %
                           engine->trace_cap;
            engine->trace[pos] = *decision;
            engine->trace_count++;
        } else {
            engine->trace[engine->trace_head] = *decision;
            engine->trace_head = (engine->trace_head + 1u) % engine->trace_cap;
            engine->stats.trace_dropped++;
        }
    }
    engine->chain_digest = fnv64_chain_decision(engine->chain_digest, decision);
    engine->stats.chain_digest = engine->chain_digest;
    engine->stats.trace_records++;
}

static int journal_write_decision(WuBuOSApprovalEngine *engine,
                                  const WuBuOSApprovalDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) {
        return WUBU_OS_APPROVAL_OK;
    }
    char hex[WUBU_OS_APPROVAL_SHA256_BYTES * 2u + 1u];
    static const char digits[] = "0123456789abcdef";
    for (uint32_t i = 0; i < WUBU_OS_APPROVAL_SHA256_BYTES; i++) {
        hex[i * 2u] = digits[(d->effect_digest[i] >> 4) & 0x0fu];
        hex[i * 2u + 1u] = digits[d->effect_digest[i] & 0x0fu];
    }
    hex[WUBU_OS_APPROVAL_SHA256_BYTES * 2u] = '\0';
    char line[512];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"effect_id\":%llu,"
                     "\"effect_digest\":\"%s\",\"approval_id\":%llu,"
                     "\"verdict\":\"%s\",\"reason\":\"%s\","
                     "\"released\":%s,\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq,
                     (unsigned long long)d->effect_id,
                     hex,
                     (unsigned long long)d->approval_id,
                     d->verdict == WUBU_OS_APPROVAL_VERDICT_ALLOW ?
                         "allow" : "deny",
                     wubu_os_approval_reason_name(d->reason),
                     d->released ? "true" : "false",
                     (unsigned long long)engine->chain_digest);
    if (n <= 0 || (size_t)n >= sizeof(line)) {
        engine->stats.journal_write_failures++;
        return WUBU_OS_APPROVAL_EJOURNAL;
    }
    int rc = write_all(engine->journal_fd, line, (size_t)n);
    if (rc != WUBU_OS_APPROVAL_OK) {
        engine->stats.journal_write_failures++;
        return rc;
    }
    if (engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) {
            engine->stats.journal_write_failures++;
            return WUBU_OS_APPROVAL_EJOURNAL;
        }
    }
    return WUBU_OS_APPROVAL_OK;
}

static void decision_record(WuBuOSApprovalEngine *engine,
                            WuBuOSApprovalDecision *d,
                            const WuBuOSApprovalEffect *effect,
                            uint64_t effect_id,
                            const uint8_t effect_digest[WUBU_OS_APPROVAL_SHA256_BYTES],
                            uint64_t approval_id,
                            uint8_t verdict, uint8_t reason, uint8_t released)
{
    memset(d, 0, sizeof(*d));
    d->seq = engine->seq++;
    d->effect_id = effect_id;
    if (effect_digest) {
        memcpy(d->effect_digest, effect_digest,
               WUBU_OS_APPROVAL_SHA256_BYTES);
    }
    d->approval_id = approval_id;
    d->verdict = verdict;
    d->reason = reason;
    d->released = released;
    (void)effect;
    trace_push(engine, d);
    (void)journal_write_decision(engine, d);
}

/* ==========================================================================
 * Replay (consumed nonce) ring
 * ========================================================================== */

static bool nonce_is_consumed(const WuBuOSApprovalEngine *engine,
                              uint64_t approval_id)
{
    for (uint32_t i = 0; i < engine->consumed_count; i++) {
        uint32_t pos = (engine->consumed_head + i) % engine->consumed_cap;
        if (engine->consumed[pos] == approval_id) return true;
    }
    return false;
}

static void nonce_consume(WuBuOSApprovalEngine *engine, uint64_t approval_id)
{
    if (engine->consumed_count < engine->consumed_cap) {
        uint32_t pos = (engine->consumed_head + engine->consumed_count) %
                       engine->consumed_cap;
        engine->consumed[pos] = approval_id;
        engine->consumed_count++;
    } else {
        engine->consumed[engine->consumed_head] = approval_id;
        engine->consumed_head = (engine->consumed_head + 1u) %
                                engine->consumed_cap;
    }
}

/* ==========================================================================
 * Engine lifecycle
 * ========================================================================== */

int wubu_os_approval_init(WuBuOSApprovalEngine *engine,
                          const WuBuOSApprovalBindCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_APPROVAL_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
    int rc = wubu_os_approval_validate_cfg(cfg);
    if (rc != WUBU_OS_APPROVAL_OK) return rc;
    engine->cfg = *cfg;
    engine->seq = 0u;
    engine->trace_cap = cfg->trace_capacity;
    engine->trace =
        (WuBuOSApprovalDecision *)calloc(cfg->trace_capacity,
                                         sizeof(*engine->trace));
    if (!engine->trace) return WUBU_OS_APPROVAL_EBOUND;
    engine->consumed_cap = cfg->replay_capacity;
    engine->consumed =
        (uint64_t *)calloc(cfg->replay_capacity, sizeof(*engine->consumed));
    if (!engine->consumed) {
        free(engine->trace);
        memset(engine, 0, sizeof(*engine));
        engine->journal_fd = -1;
        return WUBU_OS_APPROVAL_EBOUND;
    }
    engine->chain_digest = 1469598103934665603ULL;
    engine->stats.chain_digest = engine->chain_digest;
    if (cfg->journal_enabled) {
        int fd = open(cfg->journal_path,
                      O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (fd < 0) {
            free(engine->trace);
            free(engine->consumed);
            memset(engine, 0, sizeof(*engine));
            engine->journal_fd = -1;
            return WUBU_OS_APPROVAL_EJOURNAL;
        }
        engine->journal_fd = fd;
    }
    engine->ready = true;
    return WUBU_OS_APPROVAL_OK;
}

void wubu_os_approval_destroy(WuBuOSApprovalEngine *engine)
{
    if (!engine) return;
    if (engine->journal_fd >= 0) {
        close(engine->journal_fd);
    }
    free(engine->trace);
    free(engine->consumed);
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
}

/* ==========================================================================
 * Commit-boundary authorization / release
 * ========================================================================== */

/* Internal authorization path.  `apply_release` is true only from
 * wubu_os_approval_commit.  On any fail-closed denial, no nonce is consumed
 * and the release adapter is never invoked. */
static int authorize_internal(WuBuOSApprovalEngine *engine,
                              const WuBuOSApprovalEffect *effect,
                              const WuBuOSApproval *approval,
                              uint64_t now,
                              WuBuOSApprovalReleaseFn release_fn,
                              void *release_ctx,
                              bool apply_release,
                              WuBuOSApprovalDecision *out)
{
    uint8_t computed[WUBU_OS_APPROVAL_SHA256_BYTES];
    memset(computed, 0, sizeof(computed));
    uint64_t effect_id = 0u;
    uint64_t approval_id = 0u;
    if (effect) {
        effect_id = effect->effect_id;
        wubu_os_approval_effect_digest(effect, computed);
    }
    if (approval) approval_id = approval->approval_id;

    if (!engine || !engine->ready) {
        if (out) {
            WuBuOSApprovalDecision tmp;
            memset(&tmp, 0, sizeof(tmp));
            tmp.verdict = WUBU_OS_APPROVAL_VERDICT_DENY;
            tmp.reason = WUBU_OS_APPROVAL_REASON_INVALID;
            *out = tmp;
        }
        return WUBU_OS_APPROVAL_EINVAL;
    }

    engine->stats.checks++;

    if (!effect || !effect_valid(effect)) {
        engine->stats.invalid_denied++;
        engine->stats.denied++;
        decision_record(engine, out, effect, effect_id, computed,
                        approval_id, WUBU_OS_APPROVAL_VERDICT_DENY,
                        WUBU_OS_APPROVAL_REASON_INVALID, 0u);
        engine->stats.release_suppressed++;
        return WUBU_OS_APPROVAL_EINVAL;
    }

    if (wubu_os_approval_is_missing(approval)) {
        engine->stats.missing_approval_denied++;
        engine->stats.denied++;
        decision_record(engine, out, effect, effect_id, computed,
                        approval_id, WUBU_OS_APPROVAL_VERDICT_DENY,
                        WUBU_OS_APPROVAL_REASON_MISSING, 0u);
        engine->stats.release_suppressed++;
        return WUBU_OS_APPROVAL_EMISSING;
    }

    if (memcmp(computed, approval->effect_digest,
               WUBU_OS_APPROVAL_SHA256_BYTES) != 0) {
        engine->stats.mismatched_approval_denied++;
        engine->stats.denied++;
        decision_record(engine, out, effect, effect_id, computed,
                        approval_id, WUBU_OS_APPROVAL_VERDICT_DENY,
                        WUBU_OS_APPROVAL_REASON_MISMATCH, 0u);
        engine->stats.release_suppressed++;
        return WUBU_OS_APPROVAL_EMISMATCH;
    }

    if (approval->approval_id == 0u ||
        !memchr(approval->approver, '\0', WUBU_OS_APPROVAL_NAME_MAX) ||
        approval->approver[0] == '\0') {
        engine->stats.invalid_denied++;
        engine->stats.denied++;
        decision_record(engine, out, effect, effect_id, computed,
                        approval_id, WUBU_OS_APPROVAL_VERDICT_DENY,
                        WUBU_OS_APPROVAL_REASON_INVALID, 0u);
        engine->stats.release_suppressed++;
        return WUBU_OS_APPROVAL_EINVAL;
    }

    if (wubu_os_approval_verify_record(&engine->cfg, approval) !=
        WUBU_OS_APPROVAL_OK) {
        engine->stats.tampered_approval_denied++;
        engine->stats.denied++;
        decision_record(engine, out, effect, effect_id, computed,
                        approval_id, WUBU_OS_APPROVAL_VERDICT_DENY,
                        WUBU_OS_APPROVAL_REASON_TAMPERED, 0u);
        engine->stats.release_suppressed++;
        return WUBU_OS_APPROVAL_ETAMPER;
    }

    if (engine->cfg.enforce_expiry) {
        if (approval->expires_at <= approval->issued_at ||
            now < approval->issued_at || now >= approval->expires_at) {
            engine->stats.expired_approval_denied++;
            engine->stats.denied++;
            decision_record(engine, out, effect, effect_id, computed,
                            approval_id, WUBU_OS_APPROVAL_VERDICT_DENY,
                            WUBU_OS_APPROVAL_REASON_EXPIRED, 0u);
            engine->stats.release_suppressed++;
            return WUBU_OS_APPROVAL_EEXPIRED;
        }
    }

    if (nonce_is_consumed(engine, approval->approval_id)) {
        engine->stats.reused_approval_denied++;
        engine->stats.denied++;
        decision_record(engine, out, effect, effect_id, computed,
                        approval_id, WUBU_OS_APPROVAL_VERDICT_DENY,
                        WUBU_OS_APPROVAL_REASON_REUSED, 0u);
        engine->stats.release_suppressed++;
        return WUBU_OS_APPROVAL_EREUSE;
    }

    /* Binding succeeded: consume the one-time approval before release. */
    nonce_consume(engine, approval->approval_id);
    engine->stats.allowed++;

    if (!apply_release || release_fn == NULL) {
        decision_record(engine, out, effect, effect_id, computed,
                        approval_id, WUBU_OS_APPROVAL_VERDICT_ALLOW,
                        WUBU_OS_APPROVAL_REASON_BOUND, 0u);
        return WUBU_OS_APPROVAL_OK;
    }

    int release_rc = release_fn(release_ctx, effect, approval);
    if (release_rc != 0) {
        engine->stats.release_suppressed++;
        decision_record(engine, out, effect, effect_id, computed,
                        approval_id, WUBU_OS_APPROVAL_VERDICT_ALLOW,
                        WUBU_OS_APPROVAL_REASON_BOUND, 0u);
        return WUBU_OS_APPROVAL_ERELEASE;
    }
    engine->stats.released++;
    decision_record(engine, out, effect, effect_id, computed,
                    approval_id, WUBU_OS_APPROVAL_VERDICT_ALLOW,
                    WUBU_OS_APPROVAL_REASON_BOUND, 1u);
    return WUBU_OS_APPROVAL_OK;
}

int wubu_os_approval_authorize(WuBuOSApprovalEngine *engine,
                               const WuBuOSApprovalEffect *effect,
                               const WuBuOSApproval *approval,
                               uint64_t now,
                               WuBuOSApprovalDecision *out)
{
    WuBuOSApprovalDecision local;
    WuBuOSApprovalDecision *dec = out ? out : &local;
    return authorize_internal(engine, effect, approval, now, NULL, NULL,
                              false, dec);
}

int wubu_os_approval_commit(WuBuOSApprovalEngine *engine,
                            const WuBuOSApprovalEffect *effect,
                            const WuBuOSApproval *approval,
                            uint64_t now,
                            WuBuOSApprovalReleaseFn release_fn,
                            void *release_ctx,
                            WuBuOSApprovalDecision *out)
{
    WuBuOSApprovalDecision local;
    WuBuOSApprovalDecision *dec = out ? out : &local;
    return authorize_internal(engine, effect, approval, now, release_fn,
                              release_ctx, true, dec);
}

/* ==========================================================================
 * Trace accessors and labels
 * ========================================================================== */

const WuBuOSApprovalDecision *
wubu_os_approval_trace_get(const WuBuOSApprovalEngine *engine, uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) {
        return NULL;
    }
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_approval_trace_count(const WuBuOSApprovalEngine *engine)
{
    return engine ? engine->trace_count : 0u;
}

uint64_t wubu_os_approval_trace_digest(const WuBuOSApprovalEngine *engine)
{
    return engine ? engine->chain_digest : 0u;
}

void wubu_os_approval_stats(const WuBuOSApprovalEngine *engine,
                            WuBuOSApprovalStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!engine) return;
    *out = engine->stats;
    out->chain_digest = engine->chain_digest;
}

const char *wubu_os_approval_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_APPROVAL_REASON_BOUND:    return "bound";
    case WUBU_OS_APPROVAL_REASON_MISSING:  return "missing";
    case WUBU_OS_APPROVAL_REASON_MISMATCH: return "mismatch";
    case WUBU_OS_APPROVAL_REASON_REUSED:   return "reused";
    case WUBU_OS_APPROVAL_REASON_TAMPERED: return "tampered";
    case WUBU_OS_APPROVAL_REASON_EXPIRED:  return "expired";
    case WUBU_OS_APPROVAL_REASON_INVALID:  return "invalid";
    default:                               return "unknown";
    }
}
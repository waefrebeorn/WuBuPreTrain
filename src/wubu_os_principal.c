/*
 * wubu_os_principal.c -- Agent principal identity and effect attribution.
 *
 * See include/wubu_os_principal.h and docs/WUBUOS_PRINCIPAL.md.
 */
#include "wubu_os_principal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ==========================================================================
 * Minimal self-contained SHA-256 + HMAC (claim attestation and trace chain)
 * ========================================================================== */

typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t  block[64];
    size_t   block_len;
} PrincipalSha256;

static uint32_t rotr32(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(PrincipalSha256 *ctx, const uint8_t block[64])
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

static void sha256_init(PrincipalSha256 *ctx)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(PrincipalSha256 *ctx, const void *data, size_t len)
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

static void sha256_final(PrincipalSha256 *ctx, uint8_t out[32])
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
    PrincipalSha256 ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, out);
}

static void hmac_sha256(const uint8_t *key, size_t key_len,
                        const uint8_t *msg, size_t msg_len,
                        uint8_t out[32])
{
    uint8_t kblock[64];
    memset(kblock, 0, sizeof(kblock));
    if (key_len > sizeof(kblock)) {
        sha256_once(key, key_len, kblock);
    } else if (key != NULL && key_len > 0u) {
        memcpy(kblock, key, key_len);
    }

    uint8_t ipad[64];
    uint8_t opad[64];
    for (size_t i = 0; i < sizeof(kblock); i++) {
        ipad[i] = (uint8_t)(kblock[i] ^ 0x36u);
        opad[i] = (uint8_t)(kblock[i] ^ 0x5cu);
    }

    PrincipalSha256 ctx;
    uint8_t inner[32];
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
 * Canonical encodings (attestation tag + trace chain)
 * ========================================================================== */

static void put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void put_u64(uint8_t *p, uint64_t v)
{
    for (uint32_t i = 0; i < 8u; i++) {
        p[i] = (uint8_t)((v >> (i * 8u)) & 0xffu);
    }
}

static const char PRINCIPAL_TAG_DOMAIN[] = "wubuos.principal.effect";

/* Attestation message: domain || principal (id, kind, name) || effect || nonce */
static size_t build_claim_message(uint32_t id, uint8_t kind, const char *name,
                                  uint32_t effect, uint64_t nonce,
                                  uint8_t *msg, size_t cap)
{
    size_t nlen = name ? strlen(name) : 0u;
    size_t domain_len = sizeof(PRINCIPAL_TAG_DOMAIN) - 1u;
    size_t need = 4u + domain_len + 4u + 1u + 4u + nlen + 4u + 8u;
    if (need > cap) return 0u;
    size_t off = 0u;
    put_u32(msg + off, (uint32_t)domain_len);
    off += 4u;
    memcpy(msg + off, PRINCIPAL_TAG_DOMAIN, domain_len);
    off += domain_len;
    put_u32(msg + off, id);
    off += 4u;
    msg[off++] = kind;
    put_u32(msg + off, (uint32_t)nlen);
    off += 4u;
    if (nlen > 0u) {
        memcpy(msg + off, name, nlen);
        off += nlen;
    }
    put_u32(msg + off, effect);
    off += 4u;
    put_u64(msg + off, nonce);
    off += 8u;
    return off;
}

static size_t build_decision_message(const WuBuOSPrincipalDecision *d,
                                     uint8_t *msg, size_t cap)
{
    if (cap < 8u + 4u + 4u + 4u + 8u + 1u + 1u) return 0u;
    size_t off = 0u;
    put_u64(msg + off, d->seq);
    off += 8u;
    put_u32(msg + off, d->claimed_principal);
    off += 4u;
    put_u32(msg + off, d->bound_principal);
    off += 4u;
    put_u32(msg + off, d->effect);
    off += 4u;
    put_u64(msg + off, d->nonce);
    off += 8u;
    msg[off++] = d->verdict;
    msg[off++] = d->reason;
    return off;
}

static void chain_decision(uint8_t chain[WUBU_OS_PRINCIPAL_SHA256_BYTES],
                           const WuBuOSPrincipalDecision *d)
{
    uint8_t msg[64];
    uint8_t buf[WUBU_OS_PRINCIPAL_SHA256_BYTES + 64];
    size_t mlen = build_decision_message(d, msg, sizeof(msg));
    memcpy(buf, chain, WUBU_OS_PRINCIPAL_SHA256_BYTES);
    if (mlen > 0u) memcpy(buf + WUBU_OS_PRINCIPAL_SHA256_BYTES, msg, mlen);
    sha256_once(buf, WUBU_OS_PRINCIPAL_SHA256_BYTES + mlen, chain);
}

static uint64_t digest_u64(const uint8_t chain[WUBU_OS_PRINCIPAL_SHA256_BYTES])
{
    uint64_t v = 0u;
    for (uint32_t i = 0; i < 8u; i++) {
        v |= ((uint64_t)chain[i]) << (i * 8u);
    }
    return v;
}

/* ==========================================================================
 * Small helpers
 * ========================================================================== */

static bool copy_name(char *dst, size_t cap, const char *src)
{
    if (!src) return false;
    size_t n = strlen(src);
    if (n == 0u || n >= cap) return false;
    memcpy(dst, src, n + 1u);
    return true;
}

static bool name_is_valid(const char *name, size_t cap)
{
    if (!name) return false;
    for (size_t i = 0; i < cap; i++) {
        char c = name[i];
        if (c == '\0') return i > 0u;
    }
    return false;
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0u) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_PRINCIPAL_ETRACE;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_PRINCIPAL_OK;
}

static int principal_read(const WuBuOSPrincipalEngine *engine,
                          uint32_t principal_id, WuBuOSPrincipal *out)
{
    if (!engine || !engine->ready) return WUBU_OS_PRINCIPAL_EINVAL;
    if (principal_id == 0u) return WUBU_OS_PRINCIPAL_EMISSING;
    for (uint32_t i = 0; i < engine->principal_count; i++) {
        if (engine->principals[i].id == principal_id) {
            if (out) *out = engine->principals[i];
            return WUBU_OS_PRINCIPAL_OK;
        }
    }
    return WUBU_OS_PRINCIPAL_EFORGED;
}

/* ==========================================================================
 * Config and engine lifecycle
 * ========================================================================== */

void wubu_os_principal_default_cfg(WuBuOSPrincipalCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_principals = 64u;
    cfg->trace_capacity = 4096u;
    cfg->trace_enabled = false;
    cfg->sync_on_write = false;
    cfg->trace_path[0] = '\0';
    cfg->has_root_key = false;
}

int wubu_os_principal_validate_cfg(const WuBuOSPrincipalCfg *cfg)
{
    if (!cfg) return WUBU_OS_PRINCIPAL_EINVAL;
    if (cfg->max_principals < 1u) return WUBU_OS_PRINCIPAL_EBOUND;
    if (cfg->trace_capacity < 1u) return WUBU_OS_PRINCIPAL_EBOUND;
    if (!memchr(cfg->trace_path, '\0', WUBU_OS_PRINCIPAL_PATH_MAX)) {
        return WUBU_OS_PRINCIPAL_EINVAL;
    }
    if (cfg->trace_enabled && cfg->trace_path[0] == '\0') {
        return WUBU_OS_PRINCIPAL_EINVAL;
    }
    if (!cfg->has_root_key) return WUBU_OS_PRINCIPAL_ENOKEY;
    bool nonzero = false;
    for (uint32_t i = 0; i < WUBU_OS_PRINCIPAL_KEY_BYTES; i++) {
        if (cfg->root_key[i] != 0u) { nonzero = true; break; }
    }
    if (!nonzero) return WUBU_OS_PRINCIPAL_ENOKEY;
    return WUBU_OS_PRINCIPAL_OK;
}

int wubu_os_principal_init(WuBuOSPrincipalEngine *engine,
                           const WuBuOSPrincipalCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_PRINCIPAL_EINVAL;
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;

    int rc = wubu_os_principal_validate_cfg(cfg);
    if (rc != WUBU_OS_PRINCIPAL_OK) return rc;
    engine->cfg = *cfg;
    engine->principal_cap = cfg->max_principals;
    engine->principals = (WuBuOSPrincipal *)calloc(engine->principal_cap,
                                                   sizeof(*engine->principals));
    if (!engine->principals) {
        wubu_os_principal_destroy(engine);
        return WUBU_OS_PRINCIPAL_EBOUND;
    }
    engine->trace_cap = cfg->trace_capacity;
    engine->trace = (WuBuOSPrincipalDecision *)calloc(engine->trace_cap,
                                                      sizeof(*engine->trace));
    if (!engine->trace) {
        wubu_os_principal_destroy(engine);
        return WUBU_OS_PRINCIPAL_EBOUND;
    }
    if (cfg->trace_enabled && cfg->trace_path[0] != '\0') {
        engine->journal_fd = open(cfg->trace_path,
                                  O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (engine->journal_fd < 0) {
            wubu_os_principal_destroy(engine);
            return WUBU_OS_PRINCIPAL_ETRACE;
        }
    }
    engine->ready = true;
    return WUBU_OS_PRINCIPAL_OK;
}

void wubu_os_principal_destroy(WuBuOSPrincipalEngine *engine)
{
    if (!engine) return;
    if (engine->journal_fd >= 0) {
        (void)close(engine->journal_fd);
        engine->journal_fd = -1;
    }
    free(engine->principals);
    free(engine->trace);
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
}

/* ==========================================================================
 * Principal registry
 * ========================================================================== */

int wubu_os_principal_register(WuBuOSPrincipalEngine *engine,
                               const char *name, uint8_t kind,
                               WuBuOSPrincipal *out)
{
    if (!engine || !engine->ready) return WUBU_OS_PRINCIPAL_EINVAL;
    if (!name_is_valid(name, WUBU_OS_PRINCIPAL_NAME_MAX)) {
        return WUBU_OS_PRINCIPAL_EINVAL;
    }
    if (kind < WUBU_OS_PRINCIPAL_KIND_AGENT ||
        kind > WUBU_OS_PRINCIPAL_KIND_SYSTEM) {
        return WUBU_OS_PRINCIPAL_EINVAL;
    }
    for (uint32_t i = 0; i < engine->principal_count; i++) {
        if (strcmp(engine->principals[i].name, name) == 0) {
            return WUBU_OS_PRINCIPAL_EDUP;
        }
    }
    if (engine->principal_count >= engine->principal_cap) {
        return WUBU_OS_PRINCIPAL_EFULL;
    }
    WuBuOSPrincipal *p = &engine->principals[engine->principal_count];
    memset(p, 0, sizeof(*p));
    p->id = engine->principal_count + 1u;
    p->kind = kind;
    if (!copy_name(p->name, sizeof(p->name), name)) {
        return WUBU_OS_PRINCIPAL_EINVAL;
    }
    engine->principal_count++;
    if (out) *out = *p;
    return WUBU_OS_PRINCIPAL_OK;
}

int wubu_os_principal_lookup(const WuBuOSPrincipalEngine *engine,
                             const char *name, WuBuOSPrincipal *out)
{
    if (!engine || !engine->ready) return WUBU_OS_PRINCIPAL_EINVAL;
    if (!name_is_valid(name, WUBU_OS_PRINCIPAL_NAME_MAX)) {
        return WUBU_OS_PRINCIPAL_EINVAL;
    }
    for (uint32_t i = 0; i < engine->principal_count; i++) {
        if (strcmp(engine->principals[i].name, name) == 0) {
            if (out) *out = engine->principals[i];
            return WUBU_OS_PRINCIPAL_OK;
        }
    }
    return WUBU_OS_PRINCIPAL_EFORGED;
}

int wubu_os_principal_get(const WuBuOSPrincipalEngine *engine,
                          uint32_t principal_id, WuBuOSPrincipal *out)
{
    return principal_read(engine, principal_id, out);
}

/* ==========================================================================
 * Binding and effect attribution
 * ========================================================================== */

int wubu_os_principal_bind(WuBuOSPrincipalEngine *engine, uint32_t principal_id)
{
    if (!engine || !engine->ready) return WUBU_OS_PRINCIPAL_EINVAL;
    WuBuOSPrincipal p;
    int rc = principal_read(engine, principal_id, &p);
    if (rc != WUBU_OS_PRINCIPAL_OK) return rc;
    engine->bound_id = p.id;
    engine->bound = true;
    return WUBU_OS_PRINCIPAL_OK;
}

int wubu_os_principal_unbind(WuBuOSPrincipalEngine *engine)
{
    if (!engine || !engine->ready) return WUBU_OS_PRINCIPAL_EINVAL;
    engine->bound_id = 0u;
    engine->bound = false;
    return WUBU_OS_PRINCIPAL_OK;
}

int wubu_os_principal_bound(const WuBuOSPrincipalEngine *engine,
                            WuBuOSPrincipal *out)
{
    if (!engine || !engine->ready) return WUBU_OS_PRINCIPAL_EINVAL;
    if (!engine->bound) return WUBU_OS_PRINCIPAL_EMISSING;
    return principal_read(engine, engine->bound_id, out);
}

int wubu_os_principal_claim_issue(const WuBuOSPrincipalEngine *engine,
                                   uint32_t principal_id, uint32_t effect,
                                   uint64_t nonce, WuBuOSPrincipalClaim *out)
{
    if (!engine || !engine->ready || !out) return WUBU_OS_PRINCIPAL_EINVAL;
    WuBuOSPrincipal p;
    int rc = principal_read(engine, principal_id, &p);
    if (rc != WUBU_OS_PRINCIPAL_OK) return rc;

    WuBuOSPrincipalClaim claim;
    memset(&claim, 0, sizeof(claim));
    claim.principal_id = p.id;
    if (!copy_name(claim.principal_name, sizeof(claim.principal_name), p.name)) {
        return WUBU_OS_PRINCIPAL_EINVAL;
    }
    claim.effect = effect;
    claim.nonce = nonce;

    uint8_t msg[256];
    size_t mlen = build_claim_message(p.id, p.kind, p.name, effect, nonce,
                                      msg, sizeof(msg));
    if (mlen == 0u) return WUBU_OS_PRINCIPAL_EINVAL;
    hmac_sha256(engine->cfg.root_key, WUBU_OS_PRINCIPAL_KEY_BYTES,
                msg, mlen, claim.tag);
    *out = claim;
    return WUBU_OS_PRINCIPAL_OK;
}

/* ==========================================================================
 * Decision trace and journal
 * ========================================================================== */

static void trace_push(WuBuOSPrincipalEngine *engine,
                       const WuBuOSPrincipalDecision *decision)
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
    chain_decision(engine->chain, decision);
    engine->stats.chain_digest = digest_u64(engine->chain);
    engine->stats.trace_records++;
}

static int journal_write_decision(WuBuOSPrincipalEngine *engine,
                                  const WuBuOSPrincipalDecision *d)
{
    if (!engine->cfg.trace_enabled || engine->journal_fd < 0) {
        return WUBU_OS_PRINCIPAL_OK;
    }
    const char *verdict = d->verdict == WUBU_OS_PRINCIPAL_VERDICT_ALLOW
                              ? "allow" : "deny";
    char line[320];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"claimed\":%u,\"bound\":%u,"
                     "\"effect\":%u,\"nonce\":%llu,\"verdict\":\"%s\","
                     "\"reason\":\"%s\",\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq, d->claimed_principal,
                     d->bound_principal, d->effect,
                     (unsigned long long)d->nonce, verdict,
                     wubu_os_principal_reason_name(d->reason),
                     (unsigned long long)engine->stats.chain_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        engine->stats.journal_write_failures++;
        return WUBU_OS_PRINCIPAL_ETRACE;
    }
    int rc = write_all(engine->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_PRINCIPAL_OK && engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) rc = WUBU_OS_PRINCIPAL_ETRACE;
    }
    if (rc != WUBU_OS_PRINCIPAL_OK) {
        engine->stats.journal_write_failures++;
        return rc;
    }
    engine->stats.journal_records++;
    return WUBU_OS_PRINCIPAL_OK;
}

static void account_decision(WuBuOSPrincipalEngine *engine,
                             const WuBuOSPrincipalDecision *d)
{
    engine->stats.checks++;
    if (d->verdict == WUBU_OS_PRINCIPAL_VERDICT_ALLOW) {
        engine->stats.allowed++;
        return;
    }
    engine->stats.denied++;
    switch (d->reason) {
    case WUBU_OS_PRINCIPAL_REASON_MISSING:
        engine->stats.missing_denied++;
        break;
    case WUBU_OS_PRINCIPAL_REASON_MISMATCH:
        engine->stats.mismatched_denied++;
        break;
    case WUBU_OS_PRINCIPAL_REASON_FORGED:
        engine->stats.forged_denied++;
        break;
    case WUBU_OS_PRINCIPAL_REASON_INVALID:
        engine->stats.invalid_denied++;
        break;
    default:
        break;
    }
}

static int finalize_decision(WuBuOSPrincipalEngine *engine,
                             uint32_t claimed_principal, uint32_t bound_principal,
                             uint32_t effect, uint64_t nonce,
                             uint8_t verdict, uint8_t reason,
                             WuBuOSPrincipalDecision *out)
{
    WuBuOSPrincipalDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = ++engine->seq;
    d.claimed_principal = claimed_principal;
    d.bound_principal = bound_principal;
    d.effect = effect;
    d.nonce = nonce;
    d.verdict = verdict;
    d.reason = reason;

    trace_push(engine, &d);
    (void)journal_write_decision(engine, &d);
    account_decision(engine, &d);
    if (out) *out = d;
    return verdict == WUBU_OS_PRINCIPAL_VERDICT_ALLOW
               ? WUBU_OS_PRINCIPAL_OK
               : (reason == WUBU_OS_PRINCIPAL_REASON_MISSING
                      ? WUBU_OS_PRINCIPAL_EMISSING
                      : (reason == WUBU_OS_PRINCIPAL_REASON_MISMATCH
                             ? WUBU_OS_PRINCIPAL_EMISMATCH
                             : (reason == WUBU_OS_PRINCIPAL_REASON_FORGED
                                    ? WUBU_OS_PRINCIPAL_EFORGED
                                    : WUBU_OS_PRINCIPAL_EDENIED)));
}

int wubu_os_principal_authorize(WuBuOSPrincipalEngine *engine,
                                const WuBuOSPrincipalClaim *claim,
                                WuBuOSPrincipalDecision *out)
{
    if (!engine || !engine->ready) return WUBU_OS_PRINCIPAL_EINVAL;

    uint32_t bound_principal = engine->bound ? engine->bound_id : 0u;

    /* Missing principal on the request: nothing to attribute. */
    if (!claim) {
        return finalize_decision(engine, 0u, bound_principal, 0u, 0u,
                                 WUBU_OS_PRINCIPAL_VERDICT_DENY,
                                 WUBU_OS_PRINCIPAL_REASON_MISSING, out);
    }
    if (claim->principal_id == 0u || claim->principal_name[0] == '\0') {
        return finalize_decision(engine, claim->principal_id, bound_principal,
                                 claim->effect, claim->nonce,
                                 WUBU_OS_PRINCIPAL_VERDICT_DENY,
                                 WUBU_OS_PRINCIPAL_REASON_MISSING, out);
    }

    /* Unknown identity: a principal that was never registered is forged. */
    WuBuOSPrincipal reg;
    if (principal_read(engine, claim->principal_id, &reg) !=
        WUBU_OS_PRINCIPAL_OK) {
        return finalize_decision(engine, claim->principal_id, bound_principal,
                                 claim->effect, claim->nonce,
                                 WUBU_OS_PRINCIPAL_VERDICT_DENY,
                                 WUBU_OS_PRINCIPAL_REASON_FORGED, out);
    }
    if (strncmp(reg.name, claim->principal_name,
                WUBU_OS_PRINCIPAL_NAME_MAX) != 0 ||
        !name_is_valid(claim->principal_name, WUBU_OS_PRINCIPAL_NAME_MAX)) {
        return finalize_decision(engine, claim->principal_id, bound_principal,
                                 claim->effect, claim->nonce,
                                 WUBU_OS_PRINCIPAL_VERDICT_DENY,
                                 WUBU_OS_PRINCIPAL_REASON_FORGED, out);
    }

    /* Recompute the attestation tag over the registered identity and effect. */
    uint8_t msg[256];
    uint8_t expect[WUBU_OS_PRINCIPAL_TAG_BYTES];
    size_t mlen = build_claim_message(reg.id, reg.kind, reg.name,
                                      claim->effect, claim->nonce,
                                      msg, sizeof(msg));
    if (mlen == 0u) {
        return finalize_decision(engine, claim->principal_id, bound_principal,
                                 claim->effect, claim->nonce,
                                 WUBU_OS_PRINCIPAL_VERDICT_DENY,
                                 WUBU_OS_PRINCIPAL_REASON_INVALID, out);
    }
    hmac_sha256(engine->cfg.root_key, WUBU_OS_PRINCIPAL_KEY_BYTES,
                msg, mlen, expect);
    uint8_t diff = 0u;
    for (uint32_t i = 0; i < WUBU_OS_PRINCIPAL_TAG_BYTES; i++) {
        diff |= (uint8_t)(expect[i] ^ claim->tag[i]);
    }
    if (diff != 0u) {
        return finalize_decision(engine, claim->principal_id, bound_principal,
                                 claim->effect, claim->nonce,
                                 WUBU_OS_PRINCIPAL_VERDICT_DENY,
                                 WUBU_OS_PRINCIPAL_REASON_FORGED, out);
    }

    /* The claim is authentic, but the agent must still have a principal of its
     * own bound to the caller, and the claim must name that same principal. */
    if (!engine->bound) {
        return finalize_decision(engine, claim->principal_id, bound_principal,
                                 claim->effect, claim->nonce,
                                 WUBU_OS_PRINCIPAL_VERDICT_DENY,
                                 WUBU_OS_PRINCIPAL_REASON_MISSING, out);
    }
    if (claim->principal_id != engine->bound_id) {
        return finalize_decision(engine, claim->principal_id, bound_principal,
                                 claim->effect, claim->nonce,
                                 WUBU_OS_PRINCIPAL_VERDICT_DENY,
                                 WUBU_OS_PRINCIPAL_REASON_MISMATCH, out);
    }

    return finalize_decision(engine, claim->principal_id, bound_principal,
                             claim->effect, claim->nonce,
                             WUBU_OS_PRINCIPAL_VERDICT_ALLOW,
                             WUBU_OS_PRINCIPAL_REASON_MATCH, out);
}

/* ==========================================================================
 * Trace accessors and labels
 * ========================================================================== */

const WuBuOSPrincipalDecision *
wubu_os_principal_trace_get(const WuBuOSPrincipalEngine *engine, uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_principal_trace_count(const WuBuOSPrincipalEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_count;
}

uint64_t wubu_os_principal_trace_digest(const WuBuOSPrincipalEngine *engine)
{
    if (!engine) return 0u;
    return digest_u64(engine->chain);
}

void wubu_os_principal_stats(const WuBuOSPrincipalEngine *engine,
                             WuBuOSPrincipalStats *out)
{
    if (!engine || !out) return;
    *out = engine->stats;
}

const char *wubu_os_principal_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_PRINCIPAL_REASON_MATCH:    return "match";
    case WUBU_OS_PRINCIPAL_REASON_MISSING:  return "missing";
    case WUBU_OS_PRINCIPAL_REASON_MISMATCH: return "mismatch";
    case WUBU_OS_PRINCIPAL_REASON_FORGED:   return "forged";
    case WUBU_OS_PRINCIPAL_REASON_INVALID:  return "invalid";
    default:                                return "unknown";
    }
}

const char *wubu_os_principal_kind_name(uint8_t kind)
{
    switch (kind) {
    case WUBU_OS_PRINCIPAL_KIND_AGENT:   return "agent";
    case WUBU_OS_PRINCIPAL_KIND_SERVICE: return "service";
    case WUBU_OS_PRINCIPAL_KIND_USER:    return "user";
    case WUBU_OS_PRINCIPAL_KIND_SYSTEM:  return "system";
    default:                             return "unknown";
    }
}

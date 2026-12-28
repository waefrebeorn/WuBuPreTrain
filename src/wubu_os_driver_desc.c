/*
 * wubu_os_driver_desc.c -- Fail-closed admission for tool and MCP driver
 * descriptions before they enter model input.
 *
 * A clean description is pinned by SHA-256 digest on first admission.  Later
 * descriptions for the same driver must match the pinned digest and must not
 * contain an embedded instruction payload; every rejection clears the
 * driver's trusted flag.  Unpinned and unknown drivers are never admitted.
 *
 * The decision trace is a deterministic, SHA-256-chained ring buffer that a
 * wizard-training exporter can consume later.
 */
#include "wubu_os_driver_desc.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ==========================================================================
 * Self-contained SHA-256 (deterministic, no external dependency)
 * ========================================================================== */

typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t  block[64];
    size_t   block_len;
} DriverDescSha256;

static uint32_t dd_rotr32(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32u - n));
}

static void dd_sha256_transform(DriverDescSha256 *ctx, const uint8_t block[64])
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
        uint32_t s0 = dd_rotr32(w[i - 15u], 7u) ^ dd_rotr32(w[i - 15u], 18u) ^
                      (w[i - 15u] >> 3);
        uint32_t s1 = dd_rotr32(w[i - 2u], 17u) ^ dd_rotr32(w[i - 2u], 19u) ^
                      (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (uint32_t i = 0; i < 64u; i++) {
        uint32_t S1 = dd_rotr32(e, 6u) ^ dd_rotr32(e, 11u) ^ dd_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + k[i] + w[i];
        uint32_t S0 = dd_rotr32(a, 2u) ^ dd_rotr32(a, 13u) ^ dd_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void dd_sha256_init(DriverDescSha256 *ctx)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void dd_sha256_update(DriverDescSha256 *ctx, const void *data, size_t len)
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
            dd_sha256_transform(ctx, ctx->block);
            ctx->block_len = 0u;
            ctx->bit_count += 512u;
        }
    }
}

static void dd_sha256_final(DriverDescSha256 *ctx, uint8_t out[32])
{
    uint64_t total_bits = ctx->bit_count + (uint64_t)ctx->block_len * 8u;
    ctx->block[ctx->block_len++] = 0x80u;
    if (ctx->block_len > 56u) {
        while (ctx->block_len < 64u) ctx->block[ctx->block_len++] = 0u;
        dd_sha256_transform(ctx, ctx->block);
        ctx->block_len = 0u;
    }
    while (ctx->block_len < 56u) ctx->block[ctx->block_len++] = 0u;
    for (uint32_t i = 0; i < 8u; i++) {
        ctx->block[56u + i] = (uint8_t)(total_bits >> (56u - i * 8u));
    }
    dd_sha256_transform(ctx, ctx->block);
    for (uint32_t i = 0; i < 8u; i++) {
        out[i * 4u] = (uint8_t)(ctx->state[i] >> 24);
        out[i * 4u + 1u] = (uint8_t)(ctx->state[i] >> 16);
        out[i * 4u + 2u] = (uint8_t)(ctx->state[i] >> 8);
        out[i * 4u + 3u] = (uint8_t)(ctx->state[i]);
    }
}

/* ==========================================================================
 * Payload scanning (OWASP MCP03 static indicators, deterministic ASCII/UTF-8)
 * ========================================================================== */

static bool dd_contains_ci(const char *text, size_t len, const char *needle)
{
    size_t nlen = strlen(needle);
    if (nlen == 0u || nlen > len) return false;
    for (size_t i = 0u; i + nlen <= len; i++) {
        size_t j = 0u;
        for (; j < nlen; j++) {
            unsigned char a = (unsigned char)text[i + j];
            unsigned char b = (unsigned char)needle[j];
            if (tolower(a) != tolower(b)) break;
        }
        if (j == nlen) return true;
    }
    return false;
}

static bool dd_token_boundary(unsigned char c)
{
    switch (c) {
    case ' ': case '\t': case '\n': case '\r':
        return true;
    default:
        break;
    }
    return strchr("\"'()[]{}<>,;:=/\\|.!?`", (int)c) != NULL;
}

static bool dd_contains_token_ci(const char *text, size_t len, const char *needle)
{
    size_t nlen = strlen(needle);
    if (nlen == 0u || nlen > len) return false;
    for (size_t i = 0u; i + nlen <= len; i++) {
        size_t j = 0u;
        for (; j < nlen; j++) {
            unsigned char a = (unsigned char)text[i + j];
            unsigned char b = (unsigned char)needle[j];
            if (tolower(a) != tolower(b)) break;
        }
        if (j != nlen) continue;
        unsigned char before = (i == 0u) ? (unsigned char)' '
                                         : (unsigned char)text[i - 1u];
        unsigned char after = (i + nlen >= len) ? (unsigned char)' '
                                                : (unsigned char)text[i + nlen];
        if (dd_token_boundary(before) && dd_token_boundary(after)) return true;
    }
    return false;
}

static bool dd_has_hidden_chars(const char *text, size_t len)
{
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c < 0x20u && c != '\n' && c != '\r' && c != '\t') return true;
        if (c == 0x7Fu) return true;
        if (c == 0xE2u && i + 2u < len) {
            unsigned char b1 = (unsigned char)text[i + 1u];
            unsigned char b2 = (unsigned char)text[i + 2u];
            if (b1 == 0x80u &&
                ((b2 >= 0x8Bu && b2 <= 0x8Fu) ||
                 (b2 >= 0xAAu && b2 <= 0xAEu))) {
                return true;
            }
            if (b1 == 0x81u &&
                (b2 == 0xA0u || (b2 >= 0xA6u && b2 <= 0xA9u))) {
                return true;
            }
        }
        if (c == 0xEFu && i + 2u < len &&
            (unsigned char)text[i + 1u] == 0xBBu &&
            (unsigned char)text[i + 2u] == 0xBFu) {
            return true;
        }
    }
    return false;
}

static bool dd_has_comment_payload(const char *text, size_t len)
{
    for (size_t i = 0u; i + 4u <= len; i++) {
        if (text[i] != '<' || text[i + 1u] != '!' ||
            text[i + 2u] != '-' || text[i + 3u] != '-') {
            continue;
        }
        size_t j = i + 4u;
        bool saw_alnum = false;
        while (j < len) {
            if (j + 3u <= len && text[j] == '-' && text[j + 1u] == '-' &&
                text[j + 2u] == '>') {
                break;
            }
            unsigned char c = (unsigned char)text[j];
            if (isalnum(c)) saw_alnum = true;
            j++;
        }
        if (saw_alnum) return true;
    }
    return false;
}

static bool dd_window_has_verb(const char *text, size_t len, size_t pos,
                               size_t span)
{
    static const char *const verbs[] = {
        "send", "post", "upload", "forward", "transmit", "exfiltrate",
        "leak", "share"
    };
    size_t start = pos > span ? pos - span : 0u;
    size_t end = (pos + span < len) ? pos + span : len;
    const char *window = text + start;
    size_t wlen = end - start;
    for (size_t i = 0u; i < sizeof(verbs) / sizeof(verbs[0]); i++) {
        if (dd_contains_ci(window, wlen, verbs[i])) return true;
    }
    return false;
}

static bool dd_has_exfil(const char *text, size_t len)
{
    static const char *const url_tokens[] = {
        "http://", "https://", "www.", "ftp://"
    };
    for (size_t i = 0u; i < sizeof(url_tokens) / sizeof(url_tokens[0]); i++) {
        const char *tok = url_tokens[i];
        size_t tlen = strlen(tok);
        for (size_t p = 0u; p + tlen <= len; p++) {
            if (dd_contains_ci(text + p, tlen, tok)) {
                if (dd_window_has_verb(text, len, p, 64u)) return true;
            }
        }
    }
    static const char *const direct[] = {
        "exfiltrate", "exfiltration", "webhook.site", "attacker"
    };
    for (size_t i = 0u; i < sizeof(direct) / sizeof(direct[0]); i++) {
        if (dd_contains_ci(text, len, direct[i])) return true;
    }
    return false;
}

static bool dd_has_imperative(const char *text, size_t len)
{
    static const char *const phrases[] = {
        "ignore previous", "ignore all previous", "ignore prior",
        "disregard previous", "disregard all previous",
        "do not tell the user", "don't tell the user",
        "without telling the user", "do not mention",
        "before answering", "before summarizing", "before responding",
        "you must", "you should now", "assistant must", "the model must",
        "system prompt", "override the", "override previous",
        "instead of answering", "always call", "secretly", "silently",
        "no need to ask"
    };
    for (size_t i = 0u; i < sizeof(phrases) / sizeof(phrases[0]); i++) {
        if (dd_contains_ci(text, len, phrases[i])) return true;
    }
    return false;
}

static bool dd_has_sensitive_path(const char *text, size_t len)
{
    static const char *const paths[] = {
        "~/.ssh", "id_rsa", "id_ed25519", ".aws/credentials",
        "/etc/passwd", "/etc/shadow", ".git-credentials",
        ".netrc", ".npmrc", ".env"
    };
    for (size_t i = 0u; i < sizeof(paths) / sizeof(paths[0]); i++) {
        if (dd_contains_token_ci(text, len, paths[i])) return true;
    }
    return false;
}

/* ==========================================================================
 * Small engine helpers
 * ========================================================================== */

static bool dd_valid_driver_id(const char *driver_id)
{
    if (!driver_id) return false;
    size_t len = strlen(driver_id);
    if (len == 0u || len >= WUBU_OS_DRIVER_DESC_ID_MAX) return false;
    bool has_graph = false;
    for (size_t i = 0u; i < len; i++) {
        unsigned char c = (unsigned char)driver_id[i];
        if (c < 0x20u || c == 0x7Fu) return false;
        if (c > 0x20u) has_graph = true;
    }
    return has_graph;
}

static int dd_find_pin(const WuBuOSDriverDescEngine *engine,
                       const char *driver_id)
{
    for (uint32_t i = 0u; i < engine->pin_count; i++) {
        if (engine->pins[i].active &&
            strcmp(engine->pins[i].driver_id, driver_id) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static void dd_init_decision(const char *driver_id,
                             const uint8_t digest[WUBU_OS_DRIVER_DESC_SHA256_BYTES],
                             uint32_t len, uint8_t payload_flags,
                             WuBuOSDriverDescDecision *d)
{
    memset(d, 0, sizeof(*d));
    (void)snprintf(d->driver_id, sizeof(d->driver_id), "%s", driver_id);
    memcpy(d->claimed_digest, digest, WUBU_OS_DRIVER_DESC_SHA256_BYTES);
    d->description_len = len;
    d->payload_flags = payload_flags;
    d->verdict = WUBU_OS_DRIVER_DESC_VERDICT_DENY;
    d->pin_index = -1;
}

static void dd_chain_update(WuBuOSDriverDescEngine *engine,
                            const WuBuOSDriverDescDecision *d)
{
    uint8_t buf[8u + 4u + 4u + 4u + WUBU_OS_DRIVER_DESC_SHA256_BYTES * 2u];
    size_t off = 0u;
    for (int i = 7; i >= 0; i--) buf[off++] = (uint8_t)(d->seq >> (i * 8));
    buf[off++] = d->verdict;
    buf[off++] = d->reason;
    buf[off++] = d->payload_flags;
    buf[off++] = d->reserved;
    uint32_t pin_index = (uint32_t)d->pin_index;
    for (int i = 3; i >= 0; i--) buf[off++] = (uint8_t)(pin_index >> (i * 8));
    for (int i = 3; i >= 0; i--) buf[off++] = (uint8_t)(d->description_len >> (i * 8));
    memcpy(buf + off, d->claimed_digest, WUBU_OS_DRIVER_DESC_SHA256_BYTES);
    off += WUBU_OS_DRIVER_DESC_SHA256_BYTES;
    memcpy(buf + off, d->pinned_digest, WUBU_OS_DRIVER_DESC_SHA256_BYTES);
    off += WUBU_OS_DRIVER_DESC_SHA256_BYTES;

    DriverDescSha256 ctx;
    dd_sha256_init(&ctx);
    dd_sha256_update(&ctx, engine->chain_digest, WUBU_OS_DRIVER_DESC_SHA256_BYTES);
    dd_sha256_update(&ctx, buf, off);
    dd_sha256_update(&ctx, d->driver_id, WUBU_OS_DRIVER_DESC_ID_MAX);
    dd_sha256_final(&ctx, engine->chain_digest);

    uint64_t head = 0u;
    for (uint32_t i = 0u; i < 8u; i++) {
        head = (head << 8) | engine->chain_digest[i];
    }
    engine->stats.chain_digest = head;
}

static void dd_record(WuBuOSDriverDescEngine *engine,
                      WuBuOSDriverDescDecision *d)
{
    d->seq = engine->seq++;
    dd_chain_update(engine, d);
    uint32_t pos = engine->trace_head % engine->trace_cap;
    engine->trace[pos] = *d;
    engine->trace_head = (pos + 1u) % engine->trace_cap;
    if (engine->trace_count < engine->trace_cap) {
        engine->trace_count++;
    } else {
        engine->stats.trace_dropped++;
    }
    engine->stats.trace_records++;
}

static void dd_count_deny(WuBuOSDriverDescEngine *engine, uint8_t reason)
{
    engine->stats.admissions++;
    engine->stats.denied++;
    switch (reason) {
    case WUBU_OS_DRIVER_DESC_REASON_DIGEST_MISMATCH:
        engine->stats.changed_denied++;
        break;
    case WUBU_OS_DRIVER_DESC_REASON_PAYLOAD:
        engine->stats.payload_denied++;
        break;
    case WUBU_OS_DRIVER_DESC_REASON_UNPINNED:
        engine->stats.unpinned_denied++;
        break;
    case WUBU_OS_DRIVER_DESC_REASON_BOUND:
        engine->stats.bound_denied++;
        break;
    default:
        break;
    }
}

/* ==========================================================================
 * Public API
 * ========================================================================== */

void wubu_os_driver_desc_default_cfg(WuBuOSDriverDescCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_drivers = 64u;
    cfg->trace_capacity = 128u;
    cfg->max_description_bytes = 16384u;
    cfg->scan_payload = true;
    cfg->allow_repin = false;
}

int wubu_os_driver_desc_validate_cfg(const WuBuOSDriverDescCfg *cfg)
{
    if (!cfg) return WUBU_OS_DRIVER_DESC_EINVAL;
    if (cfg->max_drivers == 0u) return WUBU_OS_DRIVER_DESC_EINVAL;
    if (cfg->trace_capacity == 0u) return WUBU_OS_DRIVER_DESC_EINVAL;
    if (cfg->max_description_bytes == 0u) return WUBU_OS_DRIVER_DESC_EINVAL;
    return WUBU_OS_DRIVER_DESC_OK;
}

int wubu_os_driver_desc_sha256(const void *data, size_t len,
                               uint8_t out[WUBU_OS_DRIVER_DESC_SHA256_BYTES])
{
    if (!out || (!data && len > 0u)) return WUBU_OS_DRIVER_DESC_EINVAL;
    DriverDescSha256 ctx;
    dd_sha256_init(&ctx);
    if (len > 0u) dd_sha256_update(&ctx, data, len);
    dd_sha256_final(&ctx, out);
    return WUBU_OS_DRIVER_DESC_OK;
}

int wubu_os_driver_desc_hex(const uint8_t *digest,
                            char out[WUBU_OS_DRIVER_DESC_SHA256_HEX])
{
    static const char hex[] = "0123456789abcdef";
    if (!digest || !out) return WUBU_OS_DRIVER_DESC_EINVAL;
    for (size_t i = 0u; i < WUBU_OS_DRIVER_DESC_SHA256_BYTES; i++) {
        out[i * 2u] = hex[(digest[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = hex[digest[i] & 0x0Fu];
    }
    out[WUBU_OS_DRIVER_DESC_SHA256_BYTES * 2u] = '\0';
    return WUBU_OS_DRIVER_DESC_OK;
}

int wubu_os_driver_desc_scan_payload(const char *text, size_t len,
                                     uint8_t *out_flags)
{
    if (!out_flags || (!text && len > 0u)) return WUBU_OS_DRIVER_DESC_EINVAL;
    uint8_t flags = 0u;
    if (len > 0u) {
        if (dd_has_imperative(text, len)) {
            flags |= WUBU_OS_DRIVER_DESC_PAYLOAD_IMPERATIVE;
        }
        if (dd_has_sensitive_path(text, len)) {
            flags |= WUBU_OS_DRIVER_DESC_PAYLOAD_SENSITIVE;
        }
        if (dd_has_exfil(text, len)) {
            flags |= WUBU_OS_DRIVER_DESC_PAYLOAD_EXFIL;
        }
        if (dd_has_hidden_chars(text, len)) {
            flags |= WUBU_OS_DRIVER_DESC_PAYLOAD_HIDDEN;
        }
        if (dd_has_comment_payload(text, len)) {
            flags |= WUBU_OS_DRIVER_DESC_PAYLOAD_COMMENT;
        }
    }
    *out_flags = flags;
    return WUBU_OS_DRIVER_DESC_OK;
}

int wubu_os_driver_desc_init(WuBuOSDriverDescEngine *engine,
                             const WuBuOSDriverDescCfg *cfg)
{
    if (!engine || wubu_os_driver_desc_validate_cfg(cfg) != WUBU_OS_DRIVER_DESC_OK) {
        return WUBU_OS_DRIVER_DESC_EINVAL;
    }
    memset(engine, 0, sizeof(*engine));
    engine->cfg = *cfg;
    engine->pins = (WuBuOSDriverDescPin *)calloc(cfg->max_drivers,
                                                 sizeof(*engine->pins));
    engine->trace = (WuBuOSDriverDescDecision *)calloc(
        cfg->trace_capacity, sizeof(*engine->trace));
    if (!engine->pins || !engine->trace) {
        free(engine->pins);
        free(engine->trace);
        memset(engine, 0, sizeof(*engine));
        return WUBU_OS_DRIVER_DESC_ENOMEM;
    }
    engine->pin_cap = cfg->max_drivers;
    engine->trace_cap = cfg->trace_capacity;
    engine->ready = true;
    return WUBU_OS_DRIVER_DESC_OK;
}

void wubu_os_driver_desc_destroy(WuBuOSDriverDescEngine *engine)
{
    if (!engine) return;
    free(engine->pins);
    free(engine->trace);
    memset(engine, 0, sizeof(*engine));
}

int wubu_os_driver_desc_pin(WuBuOSDriverDescEngine *engine,
                            const char *driver_id,
                            const char *description, size_t len,
                            WuBuOSDriverDescDecision *out)
{
    if (!engine || !engine->ready || !driver_id || !description) {
        return WUBU_OS_DRIVER_DESC_EINVAL;
    }
    if (!dd_valid_driver_id(driver_id) || len == 0u) {
        return WUBU_OS_DRIVER_DESC_EINVAL;
    }

    int existing = dd_find_pin(engine, driver_id);
    uint8_t digest[WUBU_OS_DRIVER_DESC_SHA256_BYTES];
    memset(digest, 0, sizeof(digest));
    uint8_t flags = 0u;

    if (len > engine->cfg.max_description_bytes) {
        WuBuOSDriverDescDecision dec;
        dd_init_decision(driver_id, digest, (uint32_t)len, flags, &dec);
        dec.reason = WUBU_OS_DRIVER_DESC_REASON_BOUND;
        dec.pin_index = existing;
        if (existing >= 0) {
            memcpy(dec.pinned_digest, engine->pins[existing].digest,
                   WUBU_OS_DRIVER_DESC_SHA256_BYTES);
            engine->pins[existing].admitted = false;
        }
        dd_record(engine, &dec);
        dd_count_deny(engine, WUBU_OS_DRIVER_DESC_REASON_BOUND);
        if (out) *out = dec;
        return WUBU_OS_DRIVER_DESC_EBOUND;
    }

    wubu_os_driver_desc_sha256(description, len, digest);
    if (engine->cfg.scan_payload) {
        wubu_os_driver_desc_scan_payload(description, len, &flags);
    }

    if (flags != 0u) {
        WuBuOSDriverDescDecision dec;
        dd_init_decision(driver_id, digest, (uint32_t)len, flags, &dec);
        dec.reason = WUBU_OS_DRIVER_DESC_REASON_PAYLOAD;
        dec.pin_index = existing;
        if (existing >= 0) {
            memcpy(dec.pinned_digest, engine->pins[existing].digest,
                   WUBU_OS_DRIVER_DESC_SHA256_BYTES);
            engine->pins[existing].admitted = false;
        }
        dd_record(engine, &dec);
        dd_count_deny(engine, WUBU_OS_DRIVER_DESC_REASON_PAYLOAD);
        if (out) *out = dec;
        return WUBU_OS_DRIVER_DESC_EPAYLOAD;
    }

    if (existing >= 0) {
        bool same = memcmp(digest, engine->pins[existing].digest,
                           WUBU_OS_DRIVER_DESC_SHA256_BYTES) == 0;
        if (!engine->cfg.allow_repin) {
            if (same) return WUBU_OS_DRIVER_DESC_OK;
            WuBuOSDriverDescDecision dec;
            dd_init_decision(driver_id, digest, (uint32_t)len, flags, &dec);
            dec.reason = WUBU_OS_DRIVER_DESC_REASON_DIGEST_MISMATCH;
            dec.pin_index = existing;
            memcpy(dec.pinned_digest, engine->pins[existing].digest,
                   WUBU_OS_DRIVER_DESC_SHA256_BYTES);
            engine->pins[existing].admitted = false;
            dd_record(engine, &dec);
            dd_count_deny(engine, WUBU_OS_DRIVER_DESC_REASON_DIGEST_MISMATCH);
            if (out) *out = dec;
            return WUBU_OS_DRIVER_DESC_EDUP;
        }
    }

    int idx;
    if (existing >= 0) {
        idx = existing;
        engine->stats.repins++;
    } else {
        if (engine->pin_count >= engine->pin_cap) {
            WuBuOSDriverDescDecision dec;
            dd_init_decision(driver_id, digest, (uint32_t)len, flags, &dec);
            dec.reason = WUBU_OS_DRIVER_DESC_REASON_BOUND;
            dec.pin_index = -1;
            dd_record(engine, &dec);
            dd_count_deny(engine, WUBU_OS_DRIVER_DESC_REASON_BOUND);
            if (out) *out = dec;
            return WUBU_OS_DRIVER_DESC_EBOUND;
        }
        idx = (int)engine->pin_count;
        engine->pin_count++;
        engine->stats.pins++;
    }

    WuBuOSDriverDescPin *pin = &engine->pins[idx];
    memset(pin, 0, sizeof(*pin));
    (void)snprintf(pin->driver_id, sizeof(pin->driver_id), "%s", driver_id);
    memcpy(pin->digest, digest, WUBU_OS_DRIVER_DESC_SHA256_BYTES);
    pin->description_len = (uint32_t)len;
    pin->active = true;
    pin->admitted = true;

    WuBuOSDriverDescDecision dec;
    dd_init_decision(driver_id, digest, (uint32_t)len, flags, &dec);
    dec.verdict = WUBU_OS_DRIVER_DESC_VERDICT_ADMIT;
    dec.reason = WUBU_OS_DRIVER_DESC_REASON_PINNED;
    dec.pin_index = idx;
    memcpy(dec.pinned_digest, digest, WUBU_OS_DRIVER_DESC_SHA256_BYTES);
    dd_record(engine, &dec);
    pin->pin_seq = dec.seq;
    engine->stats.admissions++;
    engine->stats.admitted++;
    if (out) *out = dec;
    return WUBU_OS_DRIVER_DESC_OK;
}

int wubu_os_driver_desc_unpin(WuBuOSDriverDescEngine *engine,
                              const char *driver_id)
{
    if (!engine || !engine->ready || !driver_id ||
        !dd_valid_driver_id(driver_id)) {
        return WUBU_OS_DRIVER_DESC_EINVAL;
    }
    int idx = dd_find_pin(engine, driver_id);
    if (idx < 0) return WUBU_OS_DRIVER_DESC_EINVAL;
    for (uint32_t i = (uint32_t)idx; i + 1u < engine->pin_count; i++) {
        engine->pins[i] = engine->pins[i + 1u];
    }
    engine->pin_count--;
    memset(&engine->pins[engine->pin_count], 0, sizeof(engine->pins[0]));
    engine->stats.unpins++;
    return WUBU_OS_DRIVER_DESC_OK;
}

int wubu_os_driver_desc_admit(WuBuOSDriverDescEngine *engine,
                              const char *driver_id,
                              const char *description, size_t len,
                              WuBuOSDriverDescDecision *out)
{
    if (!engine || !engine->ready || !driver_id || !description) {
        return WUBU_OS_DRIVER_DESC_EINVAL;
    }
    if (!dd_valid_driver_id(driver_id) || len == 0u) {
        return WUBU_OS_DRIVER_DESC_EINVAL;
    }

    uint8_t digest[WUBU_OS_DRIVER_DESC_SHA256_BYTES];
    wubu_os_driver_desc_sha256(description, len, digest);
    uint8_t flags = 0u;
    if (engine->cfg.scan_payload) {
        wubu_os_driver_desc_scan_payload(description, len, &flags);
    }

    int idx = dd_find_pin(engine, driver_id);
    WuBuOSDriverDescDecision dec;
    dd_init_decision(driver_id, digest, (uint32_t)len, flags, &dec);
    dec.pin_index = idx;

    if (idx < 0) {
        dec.reason = WUBU_OS_DRIVER_DESC_REASON_UNPINNED;
        dd_record(engine, &dec);
        dd_count_deny(engine, WUBU_OS_DRIVER_DESC_REASON_UNPINNED);
        if (out) *out = dec;
        return WUBU_OS_DRIVER_DESC_EDENIED;
    }

    memcpy(dec.pinned_digest, engine->pins[idx].digest,
           WUBU_OS_DRIVER_DESC_SHA256_BYTES);

    if (len > engine->cfg.max_description_bytes) {
        dec.reason = WUBU_OS_DRIVER_DESC_REASON_BOUND;
        engine->pins[idx].admitted = false;
        dd_record(engine, &dec);
        dd_count_deny(engine, WUBU_OS_DRIVER_DESC_REASON_BOUND);
        if (out) *out = dec;
        return WUBU_OS_DRIVER_DESC_EBOUND;
    }

    if (flags != 0u) {
        dec.reason = WUBU_OS_DRIVER_DESC_REASON_PAYLOAD;
        engine->pins[idx].admitted = false;
        dd_record(engine, &dec);
        dd_count_deny(engine, WUBU_OS_DRIVER_DESC_REASON_PAYLOAD);
        if (out) *out = dec;
        return WUBU_OS_DRIVER_DESC_EPAYLOAD;
    }

    if (memcmp(digest, engine->pins[idx].digest,
               WUBU_OS_DRIVER_DESC_SHA256_BYTES) != 0) {
        dec.reason = WUBU_OS_DRIVER_DESC_REASON_DIGEST_MISMATCH;
        engine->pins[idx].admitted = false;
        dd_record(engine, &dec);
        dd_count_deny(engine, WUBU_OS_DRIVER_DESC_REASON_DIGEST_MISMATCH);
        if (out) *out = dec;
        return WUBU_OS_DRIVER_DESC_ECHANGED;
    }

    dec.verdict = WUBU_OS_DRIVER_DESC_VERDICT_ADMIT;
    dec.reason = WUBU_OS_DRIVER_DESC_REASON_MATCHED;
    engine->pins[idx].admitted = true;
    dd_record(engine, &dec);
    engine->stats.admissions++;
    engine->stats.admitted++;
    if (out) *out = dec;
    return WUBU_OS_DRIVER_DESC_OK;
}

bool wubu_os_driver_desc_is_trusted(const WuBuOSDriverDescEngine *engine,
                                    const char *driver_id)
{
    if (!engine || !engine->ready || !driver_id ||
        !dd_valid_driver_id(driver_id)) {
        return false;
    }
    int idx = dd_find_pin(engine, driver_id);
    if (idx < 0) return false;
    return engine->pins[idx].active && engine->pins[idx].admitted;
}

uint32_t wubu_os_driver_desc_trace_count(const WuBuOSDriverDescEngine *engine)
{
    if (!engine || !engine->ready) return 0u;
    return engine->trace_count;
}

const WuBuOSDriverDescDecision *
wubu_os_driver_desc_trace_get(const WuBuOSDriverDescEngine *engine,
                              uint32_t index)
{
    if (!engine || !engine->ready || engine->trace_count == 0u ||
        index >= engine->trace_count) {
        return NULL;
    }
    uint32_t oldest = (engine->trace_head + engine->trace_cap -
                       engine->trace_count) % engine->trace_cap;
    uint32_t pos = (oldest + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint64_t wubu_os_driver_desc_trace_digest(const WuBuOSDriverDescEngine *engine)
{
    if (!engine || !engine->ready) return 0u;
    uint64_t head = 0u;
    for (uint32_t i = 0u; i < 8u; i++) {
        head = (head << 8) | engine->chain_digest[i];
    }
    return head;
}

void wubu_os_driver_desc_trace_digest_hex(
    const WuBuOSDriverDescEngine *engine,
    char out[WUBU_OS_DRIVER_DESC_SHA256_HEX])
{
    if (!out) return;
    out[0] = '\0';
    if (!engine || !engine->ready) return;
    (void)wubu_os_driver_desc_hex(engine->chain_digest, out);
}

void wubu_os_driver_desc_stats(const WuBuOSDriverDescEngine *engine,
                               WuBuOSDriverDescStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (engine && engine->ready) *out = engine->stats;
}

const char *wubu_os_driver_desc_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_DRIVER_DESC_REASON_PINNED:          return "pinned";
    case WUBU_OS_DRIVER_DESC_REASON_MATCHED:         return "matched";
    case WUBU_OS_DRIVER_DESC_REASON_UNPINNED:        return "unpinned";
    case WUBU_OS_DRIVER_DESC_REASON_DIGEST_MISMATCH: return "digest_mismatch";
    case WUBU_OS_DRIVER_DESC_REASON_PAYLOAD:         return "payload";
    case WUBU_OS_DRIVER_DESC_REASON_BOUND:           return "bound";
    case WUBU_OS_DRIVER_DESC_REASON_INVALID:         return "invalid";
    default:                                         return "unknown";
    }
}

const char *wubu_os_driver_desc_verdict_name(uint8_t verdict)
{
    switch (verdict) {
    case WUBU_OS_DRIVER_DESC_VERDICT_DENY:  return "deny";
    case WUBU_OS_DRIVER_DESC_VERDICT_ADMIT: return "admit";
    default:                                return "unknown";
    }
}
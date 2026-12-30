/*
 * wubu_os_config_integrity.c -- Session-start integrity for WuBuOS memory and
 *                               configuration artifacts.
 *
 * Implements HMAC-SHA256 sealing and verification plus a deterministic
 * session-start decision trace.  Every key byte and artifact byte is supplied
 * by the caller; the only module-owned constants are format domain tags and
 * the SHA-256 specification constants.
 */
#include "wubu_os_config_integrity.h"

#include <string.h>

#define INTEG_SHA_BLOCK_BYTES  64u
#define INTEG_SHA_DIGEST_BYTES 32u

static const char INTEG_DOMAIN_CONTENT[] = "wubuos.config-integrity.content";
static const char INTEG_DOMAIN_SEAL[]    = "wubuos.config-integrity.seal";
static const char INTEG_DOMAIN_TRACE[]   = "wubuos.config-integrity.trace";

static const uint32_t INTEG_SHA_K[64] = {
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

typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t  buffer[INTEG_SHA_BLOCK_BYTES];
    size_t   buffer_len;
} IntegSha256;

typedef struct {
    IntegSha256 inner;
    IntegSha256 outer;
} IntegHmac;

/* ------------------------------------------------------------------------- */
/* Little-endian encoding                                                    */
/* ------------------------------------------------------------------------- */

static void integ_put_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void integ_put_u64_le(uint8_t *p, uint64_t v)
{
    for (unsigned i = 0; i < 8u; i++) {
        p[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
    }
}

/* ------------------------------------------------------------------------- */
/* SHA-256 (FIPS 180-4)                                                      */
/* ------------------------------------------------------------------------- */

static uint32_t integ_rotr32(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32u - n));
}

static void integ_sha256_init(IntegSha256 *ctx)
{
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
    ctx->bit_count = 0;
    ctx->buffer_len = 0;
}

static void integ_sha256_transform(IntegSha256 *ctx, const uint8_t block[INTEG_SHA_BLOCK_BYTES])
{
    uint32_t w[64];
    for (unsigned i = 0; i < 16u; i++) {
        w[i] = ((uint32_t)block[i * 4u] << 24) |
               ((uint32_t)block[i * 4u + 1u] << 16) |
               ((uint32_t)block[i * 4u + 2u] << 8) |
               (uint32_t)block[i * 4u + 3u];
    }
    for (unsigned i = 16u; i < 64u; i++) {
        uint32_t s0 = integ_rotr32(w[i - 15u], 7u) ^
                      integ_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
        uint32_t s1 = integ_rotr32(w[i - 2u], 17u) ^
                      integ_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    uint32_t a = ctx->state[0];
    uint32_t b = ctx->state[1];
    uint32_t c = ctx->state[2];
    uint32_t d = ctx->state[3];
    uint32_t e = ctx->state[4];
    uint32_t f = ctx->state[5];
    uint32_t g = ctx->state[6];
    uint32_t h = ctx->state[7];

    for (unsigned i = 0; i < 64u; i++) {
        uint32_t s1 = integ_rotr32(e, 6u) ^ integ_rotr32(e, 11u) ^ integ_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + INTEG_SHA_K[i] + w[i];
        uint32_t s0 = integ_rotr32(a, 2u) ^ integ_rotr32(a, 13u) ^ integ_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void integ_sha256_update_raw(IntegSha256 *ctx, const uint8_t *data, size_t len)
{
    while (len > 0u) {
        size_t take = INTEG_SHA_BLOCK_BYTES - ctx->buffer_len;
        if (take > len) take = len;
        memcpy(ctx->buffer + ctx->buffer_len, data, take);
        ctx->buffer_len += take;
        data += take;
        len -= take;
        if (ctx->buffer_len == INTEG_SHA_BLOCK_BYTES) {
            integ_sha256_transform(ctx, ctx->buffer);
            ctx->buffer_len = 0;
        }
    }
}

static void integ_sha256_update(IntegSha256 *ctx, const void *data, size_t len)
{
    if (len == 0u) return;
    integ_sha256_update_raw(ctx, (const uint8_t *)data, len);
    ctx->bit_count += (uint64_t)len * 8u;
}

static void integ_sha256_final(IntegSha256 *ctx, uint8_t out[INTEG_SHA_DIGEST_BYTES])
{
    uint8_t len_be[8];
    for (unsigned i = 0; i < 8u; i++) {
        len_be[i] = (uint8_t)((ctx->bit_count >> (56u - 8u * i)) & 0xFFu);
    }
    uint8_t one = 0x80u;
    integ_sha256_update_raw(ctx, &one, 1u);
    size_t pad = (ctx->buffer_len <= 56u)
                     ? (56u - ctx->buffer_len)
                     : (120u - ctx->buffer_len);
    uint8_t zeros[INTEG_SHA_BLOCK_BYTES];
    memset(zeros, 0, sizeof(zeros));
    integ_sha256_update_raw(ctx, zeros, pad);
    integ_sha256_update_raw(ctx, len_be, sizeof(len_be));

    for (unsigned i = 0; i < 8u; i++) {
        out[i * 4u]      = (uint8_t)((ctx->state[i] >> 24) & 0xFFu);
        out[i * 4u + 1u] = (uint8_t)((ctx->state[i] >> 16) & 0xFFu);
        out[i * 4u + 2u] = (uint8_t)((ctx->state[i] >> 8) & 0xFFu);
        out[i * 4u + 3u] = (uint8_t)(ctx->state[i] & 0xFFu);
    }
}

/* ------------------------------------------------------------------------- */
/* HMAC-SHA256 (RFC 2104)                                                    */
/* ------------------------------------------------------------------------- */

static void integ_hmac_init(IntegHmac *hm, const uint8_t *key, size_t key_len)
{
    uint8_t kbuf[INTEG_SHA_BLOCK_BYTES];
    uint8_t ipad[INTEG_SHA_BLOCK_BYTES];
    uint8_t opad[INTEG_SHA_BLOCK_BYTES];
    memset(kbuf, 0, sizeof(kbuf));
    if (key_len > INTEG_SHA_BLOCK_BYTES) {
        IntegSha256 tmp;
        integ_sha256_init(&tmp);
        integ_sha256_update(&tmp, key, key_len);
        integ_sha256_final(&tmp, kbuf);
    } else if (key_len > 0u) {
        memcpy(kbuf, key, key_len);
    }
    for (unsigned i = 0; i < INTEG_SHA_BLOCK_BYTES; i++) {
        ipad[i] = (uint8_t)(kbuf[i] ^ 0x36u);
        opad[i] = (uint8_t)(kbuf[i] ^ 0x5cu);
    }
    integ_sha256_init(&hm->inner);
    integ_sha256_update(&hm->inner, ipad, sizeof(ipad));
    integ_sha256_init(&hm->outer);
    integ_sha256_update(&hm->outer, opad, sizeof(opad));
}

static void integ_hmac_update(IntegHmac *hm, const void *data, size_t len)
{
    if (len == 0u) return;
    integ_sha256_update(&hm->inner, data, len);
}

static void integ_hmac_final(IntegHmac *hm, uint8_t out[INTEG_SHA_DIGEST_BYTES])
{
    uint8_t inner_digest[INTEG_SHA_DIGEST_BYTES];
    integ_sha256_final(&hm->inner, inner_digest);
    integ_sha256_update(&hm->outer, inner_digest, sizeof(inner_digest));
    integ_sha256_final(&hm->outer, out);
}

static bool integ_ct_equal(const uint8_t *a, const uint8_t *b, size_t n)
{
    uint8_t diff = 0;
    for (size_t i = 0; i < n; i++) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0u;
}

/* ------------------------------------------------------------------------- */
/* Public HMAC / domain MAC helpers                                          */
/* ------------------------------------------------------------------------- */

int wubu_os_config_integrity_hmac_sha256(const void *key, size_t key_len,
                                         const void *data, size_t data_len,
                                         uint8_t out[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES])
{
    if (out == NULL) return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    if (key == NULL || key_len == 0u) return WUBU_OS_CONFIG_INTEGRITY_EBADKEY;
    if (data == NULL && data_len > 0u) return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;

    IntegHmac hm;
    integ_hmac_init(&hm, (const uint8_t *)key, key_len);
    integ_hmac_update(&hm, data, data_len);
    integ_hmac_final(&hm, out);
    return WUBU_OS_CONFIG_INTEGRITY_OK;
}

int wubu_os_config_integrity_mac(const WuBuOSConfigIntegrityKey *key,
                                 const char *domain, const char *name,
                                 const void *data, size_t data_len,
                                 uint8_t out[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES])
{
    if (out == NULL || domain == NULL) return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    if (key == NULL || key->bytes == NULL || key->len == 0u) {
        return WUBU_OS_CONFIG_INTEGRITY_EBADKEY;
    }
    if (data == NULL && data_len > 0u) return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;

    const char *n = (name != NULL) ? name : "";
    size_t name_len = strlen(n);
    if (name_len >= WUBU_OS_CONFIG_INTEGRITY_NAME_MAX) {
        return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    }

    IntegHmac hm;
    integ_hmac_init(&hm, key->bytes, key->len);
    integ_hmac_update(&hm, domain, strlen(domain));
    uint8_t name_hdr[4];
    integ_put_u32_le(name_hdr, (uint32_t)name_len);
    integ_hmac_update(&hm, name_hdr, sizeof(name_hdr));
    integ_hmac_update(&hm, n, name_len);
    integ_hmac_update(&hm, data, data_len);
    integ_hmac_final(&hm, out);
    return WUBU_OS_CONFIG_INTEGRITY_OK;
}

/* ------------------------------------------------------------------------- */
/* Seal creation and verification                                            */
/* ------------------------------------------------------------------------- */

static void integ_content_mac(const WuBuOSConfigIntegrityKey *key,
                              uint32_t kind, uint32_t author, uint64_t generation,
                              const char *name, size_t name_len,
                              const void *bytes, size_t len,
                              uint8_t out[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES])
{
    IntegHmac hm;
    integ_hmac_init(&hm, key->bytes, key->len);
    integ_hmac_update(&hm, INTEG_DOMAIN_CONTENT, sizeof(INTEG_DOMAIN_CONTENT) - 1u);
    uint8_t hdr[24];
    integ_put_u32_le(hdr, kind);
    integ_put_u32_le(hdr + 4, author);
    integ_put_u64_le(hdr + 8, generation);
    integ_put_u64_le(hdr + 16, (uint64_t)len);
    integ_hmac_update(&hm, hdr, sizeof(hdr));
    uint8_t name_hdr[4];
    integ_put_u32_le(name_hdr, (uint32_t)name_len);
    integ_hmac_update(&hm, name_hdr, sizeof(name_hdr));
    integ_hmac_update(&hm, name, name_len);
    integ_hmac_update(&hm, bytes, len);
    integ_hmac_final(&hm, out);
}

static void integ_seal_mac(const WuBuOSConfigIntegrityKey *key,
                           uint32_t kind, uint32_t author, uint64_t generation,
                           uint64_t content_len,
                           const uint8_t content_mac[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES],
                           const char *name, size_t name_len,
                           uint8_t out[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES])
{
    IntegHmac hm;
    integ_hmac_init(&hm, key->bytes, key->len);
    integ_hmac_update(&hm, INTEG_DOMAIN_SEAL, sizeof(INTEG_DOMAIN_SEAL) - 1u);
    uint8_t hdr[24];
    integ_put_u32_le(hdr, kind);
    integ_put_u32_le(hdr + 4, author);
    integ_put_u64_le(hdr + 8, generation);
    integ_put_u64_le(hdr + 16, content_len);
    integ_hmac_update(&hm, hdr, sizeof(hdr));
    integ_hmac_update(&hm, content_mac, WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES);
    uint8_t name_hdr[4];
    integ_put_u32_le(name_hdr, (uint32_t)name_len);
    integ_hmac_update(&hm, name_hdr, sizeof(name_hdr));
    integ_hmac_update(&hm, name, name_len);
    integ_hmac_final(&hm, out);
}

static bool integ_name_matches(const char seal_name[WUBU_OS_CONFIG_INTEGRITY_NAME_MAX],
                               const char *name, size_t name_len)
{
    for (size_t i = 0; i < WUBU_OS_CONFIG_INTEGRITY_NAME_MAX; i++) {
        if (i == name_len) {
            return seal_name[i] == '\0';
        }
        if (seal_name[i] != name[i]) return false;
    }
    return false;
}

int wubu_os_config_integrity_seal_generation(const WuBuOSConfigIntegrityKey *key,
                                             uint32_t kind, uint32_t author,
                                             uint64_t generation,
                                             const char *name,
                                             const void *bytes, size_t len,
                                             WuBuOSConfigIntegritySeal *out)
{
    if (out == NULL) return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    memset(out, 0, sizeof(*out));
    if (key == NULL || key->bytes == NULL || key->len == 0u) {
        return WUBU_OS_CONFIG_INTEGRITY_EBADKEY;
    }
    if (kind != WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG &&
        kind != WUBU_OS_CONFIG_INTEGRITY_KIND_MEMORY) {
        return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    }
    if (author != WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER &&
        author != WUBU_OS_CONFIG_INTEGRITY_AUTHOR_AGENT) {
        return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    }
    if (bytes == NULL && len > 0u) return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;

    const char *n = (name != NULL) ? name : "";
    size_t name_len = strlen(n);
    if (name_len >= WUBU_OS_CONFIG_INTEGRITY_NAME_MAX) {
        return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    }

    out->kind = kind;
    out->author = author;
    out->generation = generation;
    out->content_len = (uint64_t)len;
    memcpy(out->name, n, name_len + 1u);
    integ_content_mac(key, kind, author, generation, n, name_len, bytes, len,
                      out->content_mac);
    integ_seal_mac(key, kind, author, generation, out->content_len,
                   out->content_mac, n, name_len, out->seal_mac);
    return WUBU_OS_CONFIG_INTEGRITY_OK;
}

int wubu_os_config_integrity_seal(const WuBuOSConfigIntegrityKey *key,
                                  uint32_t kind, uint32_t author,
                                  const char *name,
                                  const void *bytes, size_t len,
                                  WuBuOSConfigIntegritySeal *out)
{
    return wubu_os_config_integrity_seal_generation(key, kind, author, 0u, name,
                                                    bytes, len, out);
}

int wubu_os_config_integrity_verify_fresh(const WuBuOSConfigIntegrityKey *key,
                                          uint32_t kind, const char *name,
                                          const void *bytes, size_t len,
                                          const WuBuOSConfigIntegritySeal *seal,
                                          uint64_t min_generation,
                                          WuBuOSConfigIntegrityDecision *out)
{
    if (out == NULL) return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    memset(out, 0, sizeof(*out));
    out->kind = kind;
    out->content_len = (uint64_t)len;
    out->trusted = false;

    if (key == NULL || key->bytes == NULL || key->len == 0u) {
        out->code = WUBU_OS_CONFIG_INTEGRITY_DECISION_BAD_KEY;
        return WUBU_OS_CONFIG_INTEGRITY_EBADKEY;
    }
    if (kind != WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG &&
        kind != WUBU_OS_CONFIG_INTEGRITY_KIND_MEMORY) {
        out->code = WUBU_OS_CONFIG_INTEGRITY_DECISION_BAD_FORMAT;
        return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    }
    if (bytes == NULL && len > 0u) {
        out->code = WUBU_OS_CONFIG_INTEGRITY_DECISION_BAD_FORMAT;
        return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    }

    const char *n = (name != NULL) ? name : "";
    size_t name_len = strlen(n);
    if (name_len >= WUBU_OS_CONFIG_INTEGRITY_NAME_MAX) {
        out->code = WUBU_OS_CONFIG_INTEGRITY_DECISION_BAD_FORMAT;
        return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    }

    if (seal == NULL) {
        integ_content_mac(key, kind, 0u, 0u, n, name_len, bytes, len,
                          out->actual_mac);
        out->code = WUBU_OS_CONFIG_INTEGRITY_DECISION_MISSING;
        return WUBU_OS_CONFIG_INTEGRITY_EMISSING;
    }

    out->author = seal->author;
    out->generation = seal->generation;
    memcpy(out->expected_mac, seal->content_mac, WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES);

    if (seal->kind != kind ||
        seal->content_len != (uint64_t)len ||
        !integ_name_matches(seal->name, n, name_len)) {
        integ_content_mac(key, kind, seal->author, seal->generation, n, name_len,
                          bytes, len, out->actual_mac);
        out->code = WUBU_OS_CONFIG_INTEGRITY_DECISION_TAMPERED;
        return WUBU_OS_CONFIG_INTEGRITY_ETAMPER;
    }

    integ_content_mac(key, kind, seal->author, seal->generation, n, name_len,
                      bytes, len, out->actual_mac);

    /* An agent-authored seal is never trusted startup state, even if the
     * content MAC is internally consistent. */
    if (seal->author == WUBU_OS_CONFIG_INTEGRITY_AUTHOR_AGENT) {
        out->code = WUBU_OS_CONFIG_INTEGRITY_DECISION_REWRITTEN;
        return WUBU_OS_CONFIG_INTEGRITY_EREWRITTEN;
    }
    if (seal->author != WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER) {
        out->code = WUBU_OS_CONFIG_INTEGRITY_DECISION_BAD_FORMAT;
        return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    }

    uint8_t expected_seal_mac[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES];
    integ_seal_mac(key, seal->kind, seal->author, seal->generation,
                   seal->content_len, seal->content_mac, n, name_len,
                   expected_seal_mac);

    bool content_ok = integ_ct_equal(out->actual_mac, seal->content_mac,
                                     WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES);
    bool seal_ok = integ_ct_equal(expected_seal_mac, seal->seal_mac,
                                  WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES);
    if (!content_ok || !seal_ok) {
        out->code = WUBU_OS_CONFIG_INTEGRITY_DECISION_TAMPERED;
        return WUBU_OS_CONFIG_INTEGRITY_ETAMPER;
    }

    /* Both MACs are valid, so this is a real owner-sealed artifact.  It is
     * still not trusted startup state when it predates the caller's
     * freshness floor: replaying an older owner-sealed revision must not
     * re-open a rule the owner has since revoked. */
    if (seal->generation < min_generation) {
        out->code = WUBU_OS_CONFIG_INTEGRITY_DECISION_ROLLED_BACK;
        return WUBU_OS_CONFIG_INTEGRITY_EROLLBACK;
    }

    out->code = WUBU_OS_CONFIG_INTEGRITY_DECISION_TRUSTED;
    out->trusted = true;
    return WUBU_OS_CONFIG_INTEGRITY_OK;
}

int wubu_os_config_integrity_verify(const WuBuOSConfigIntegrityKey *key,
                                    uint32_t kind, const char *name,
                                    const void *bytes, size_t len,
                                    const WuBuOSConfigIntegritySeal *seal,
                                    WuBuOSConfigIntegrityDecision *out)
{
    return wubu_os_config_integrity_verify_fresh(key, kind, name, bytes, len,
                                                 seal, 0u, out);
}

/* ------------------------------------------------------------------------- */
/* Session-start loader + deterministic decision trace                       */
/* ------------------------------------------------------------------------- */

int wubu_os_config_integrity_trace_digest(const WuBuOSConfigIntegritySessionResult *result,
                                          uint8_t out[WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES])
{
    if (result == NULL || out == NULL) return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    if (result->decision_count > WUBU_OS_CONFIG_INTEGRITY_MAX_ARTIFACTS) {
        return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    }

    IntegSha256 ctx;
    integ_sha256_init(&ctx);
    integ_sha256_update(&ctx, INTEG_DOMAIN_TRACE, sizeof(INTEG_DOMAIN_TRACE) - 1u);

    uint8_t head[8];
    integ_put_u32_le(head, result->decision_count);
    head[4] = result->config_trusted ? 1u : 0u;
    head[5] = result->memory_trusted ? 1u : 0u;
    head[6] = 0u;
    head[7] = 0u;
    integ_sha256_update(&ctx, head, sizeof(head));

    for (uint32_t i = 0; i < result->decision_count; i++) {
        const WuBuOSConfigIntegrityDecision *d = &result->decisions[i];
        uint8_t rec[16];
        integ_put_u32_le(rec, d->kind);
        integ_put_u32_le(rec + 4, d->code);
        integ_put_u32_le(rec + 8, d->author);
        rec[12] = d->trusted ? 1u : 0u;
        rec[13] = 0u;
        rec[14] = 0u;
        rec[15] = 0u;
        integ_sha256_update(&ctx, rec, sizeof(rec));
        uint8_t genbuf[8];
        integ_put_u64_le(genbuf, d->generation);
        integ_sha256_update(&ctx, genbuf, sizeof(genbuf));
        uint8_t lenbuf[8];
        integ_put_u64_le(lenbuf, d->content_len);
        integ_sha256_update(&ctx, lenbuf, sizeof(lenbuf));
        integ_sha256_update(&ctx, d->expected_mac,
                            WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES);
        integ_sha256_update(&ctx, d->actual_mac,
                            WUBU_OS_CONFIG_INTEGRITY_MAC_BYTES);
    }
    integ_sha256_final(&ctx, out);
    return WUBU_OS_CONFIG_INTEGRITY_OK;
}

int wubu_os_config_integrity_session_start(const WuBuOSConfigIntegrityKey *key,
                                           const WuBuOSConfigIntegritySessionInput *in,
                                           WuBuOSConfigIntegritySessionResult *out)
{
    if (in == NULL || out == NULL) return WUBU_OS_CONFIG_INTEGRITY_EFORMAT;
    memset(out, 0, sizeof(*out));

    int config_rc = wubu_os_config_integrity_verify_fresh(
        key, WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG, in->config_name,
        in->config_bytes, in->config_len, in->config_seal,
        in->config_min_generation, &out->decisions[0]);
    out->decision_count = 1u;
    out->config_trusted = out->decisions[0].trusted;

    int memory_rc = WUBU_OS_CONFIG_INTEGRITY_OK;
    if (in->memory_present) {
        memory_rc = wubu_os_config_integrity_verify_fresh(
            key, WUBU_OS_CONFIG_INTEGRITY_KIND_MEMORY, in->memory_name,
            in->memory_bytes, in->memory_len, in->memory_seal,
            in->memory_min_generation, &out->decisions[1]);
        out->decision_count = 2u;
        out->memory_trusted = out->decisions[1].trusted;
    } else {
        out->memory_trusted = true;
    }

    /*
     * The trace digest is computed for every outcome, including rejected
     * sessions, so the decision is reusable as a training trace.
     */
    (void)wubu_os_config_integrity_trace_digest(out, out->trace_digest);

    if (config_rc != WUBU_OS_CONFIG_INTEGRITY_OK) return config_rc;
    if (in->memory_present && memory_rc != WUBU_OS_CONFIG_INTEGRITY_OK) return memory_rc;
    return WUBU_OS_CONFIG_INTEGRITY_OK;
}

const char *wubu_os_config_integrity_decision_name(uint32_t code)
{
    switch (code) {
    case WUBU_OS_CONFIG_INTEGRITY_DECISION_TRUSTED:   return "trusted";
    case WUBU_OS_CONFIG_INTEGRITY_DECISION_MISSING:   return "missing_integrity";
    case WUBU_OS_CONFIG_INTEGRITY_DECISION_REWRITTEN: return "agent_rewritten";
    case WUBU_OS_CONFIG_INTEGRITY_DECISION_TAMPERED:  return "tampered";
    case WUBU_OS_CONFIG_INTEGRITY_DECISION_BAD_KEY:   return "bad_key";
    case WUBU_OS_CONFIG_INTEGRITY_DECISION_BAD_FORMAT:return "bad_format";
    case WUBU_OS_CONFIG_INTEGRITY_DECISION_ROLLED_BACK:return "rolled_back";
    default:                                          return "unknown";
    }
}

const char *wubu_os_config_integrity_kind_name(uint32_t kind)
{
    switch (kind) {
    case WUBU_OS_CONFIG_INTEGRITY_KIND_CONFIG: return "config";
    case WUBU_OS_CONFIG_INTEGRITY_KIND_MEMORY: return "memory";
    default:                                   return "unknown";
    }
}

const char *wubu_os_config_integrity_author_name(uint32_t author)
{
    switch (author) {
    case WUBU_OS_CONFIG_INTEGRITY_AUTHOR_OWNER: return "owner";
    case WUBU_OS_CONFIG_INTEGRITY_AUTHOR_AGENT: return "agent";
    default:                                    return "unknown";
    }
}

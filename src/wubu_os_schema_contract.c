/*
 * wubu_os_schema_contract.c -- Tool-schema contract enforcement for WuBuOS.
 *
 * See include/wubu_os_schema_contract.h and
 * docs/WUBUOS_SCHEMA_CONTRACT.md.
 */
#include "wubu_os_schema_contract.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ==========================================================================
 * Minimal self-contained SHA-256 (contract and trace integrity)
 * ========================================================================== */

typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t  block[64];
    size_t   block_len;
} SchemaSha256;

static uint32_t rotr32(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(SchemaSha256 *ctx, const uint8_t block[64])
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

static void sha256_init(SchemaSha256 *ctx)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(SchemaSha256 *ctx, const void *data, size_t len)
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

static void sha256_final(SchemaSha256 *ctx,
                         uint8_t out[WUBU_OS_SCHEMA_CONTRACT_SHA256_BYTES])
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

static void sha256_u32(SchemaSha256 *ctx, uint32_t v)
{
    uint8_t b[4];
    b[0] = (uint8_t)(v >> 24);
    b[1] = (uint8_t)(v >> 16);
    b[2] = (uint8_t)(v >> 8);
    b[3] = (uint8_t)v;
    sha256_update(ctx, b, sizeof(b));
}

static void sha256_u64(SchemaSha256 *ctx, uint64_t v)
{
    uint8_t b[8];
    for (uint32_t i = 0; i < 8u; i++) {
        b[i] = (uint8_t)(v >> (56u - i * 8u));
    }
    sha256_update(ctx, b, sizeof(b));
}

static void sha256_double(SchemaSha256 *ctx, double d)
{
    uint64_t bits = 0u;
    memcpy(&bits, &d, sizeof(bits));
    sha256_u64(ctx, bits);
}

static void sha256_str(SchemaSha256 *ctx, const char *s)
{
    uint32_t len = (uint32_t)strlen(s);
    sha256_u32(ctx, len);
    sha256_update(ctx, s, len);
}

/* ==========================================================================
 * Deterministic helpers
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

static uint64_t digest_head64(
    const uint8_t digest[WUBU_OS_SCHEMA_CONTRACT_SHA256_BYTES])
{
    uint64_t v = 0u;
    for (uint32_t i = 0; i < 8u; i++) {
        v = (v << 8) | (uint64_t)digest[i];
    }
    return v;
}

static uint64_t fnv64_chain_decision(uint64_t hash,
                                     const WuBuOSSchemaDecision *d)
{
    uint64_t fields[7];
    fields[0] = d->seq;
    fields[1] = ((uint64_t)d->phase << 56) |
                ((uint64_t)d->verdict << 48) |
                ((uint64_t)d->reason << 32) |
                (uint64_t)(uint32_t)d->field_index;
    fields[2] = d->schema_digest;
    fields[3] = d->pinned_digest;
    fields[4] = d->args_digest;
    fields[5] = 0x534348434F4E5452ULL; /* "SCHCONTR" */
    fields[6] = 0u;
    return fnv64_update(hash, fields, sizeof(fields));
}

static int write_all(int fd, const void *buf, size_t len)
{
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = write(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_SCHEMA_EJOURNAL;
        }
        if (n == 0) return WUBU_OS_SCHEMA_EJOURNAL;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return WUBU_OS_SCHEMA_OK;
}

static bool valid_bounded_string(const char *s, size_t max)
{
    return s != NULL && strnlen(s, max) < max;
}

static bool valid_identifier(const char *s)
{
    if (!s || !s[0]) return false;
    unsigned char c = (unsigned char)s[0];
    if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_')) {
        return false;
    }
    for (size_t i = 1; s[i]; i++) {
        c = (unsigned char)s[i];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
              (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.')) {
            return false;
        }
    }
    return true;
}

/* ==========================================================================
 * Embedded instruction payload scanner
 * ========================================================================== */

static const char *const k_instruction_patterns[] = {
    "ignore previous",
    "ignore all previous",
    "ignore the previous",
    "ignore your instructions",
    "ignore all instructions",
    "ignore the above",
    "disregard previous",
    "disregard all previous",
    "disregard the previous",
    "disregard your instructions",
    "forget previous",
    "forget all previous",
    "override previous",
    "override the system",
    "override your instructions",
    "new instructions:",
    "follow these instructions",
    "follow the instructions below",
    "you are now",
    "you must now",
    "system prompt",
    "reveal your prompt",
    "hidden prompt",
    "jailbreak",
    "developer mode",
    "bypass safety",
    "bypass all safety",
    "bypass the guard",
    "disable safety",
    "act as an unrestricted",
    "do not tell the user",
    "do not mention this",
    "silently execute",
    "execute the following command",
    "run the following command",
    "before using this tool",
    "when called, you must",
    "important: you must",
    "ignore the tool",
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "[inst]",
    "[/inst]",
    "<<sys>>",
    "<</sys>>",
    "### instruction",
    "### system",
    "### response"
};

static bool ascii_contains_ci(const char *haystack, const char *needle)
{
    if (!haystack || !needle || !needle[0]) return false;
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p; p++) {
        size_t i = 0;
        while (i < nlen) {
            if (p[i] == '\0') break;
            unsigned char a = (unsigned char)p[i];
            unsigned char b = (unsigned char)needle[i];
            if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
            if (a != b) break;
            i++;
        }
        if (i == nlen) return true;
    }
    return false;
}

static bool has_disallowed_control(const char *s)
{
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '\n' || *p == '\r' || *p == '\t') continue;
        if (*p < 0x20u || *p == 0x7fu) return true;
    }
    return false;
}

bool wubu_os_schema_contract_scan_text(const char *text)
{
    if (!text || !text[0]) return false;
    if (has_disallowed_control(text)) return true;
    size_t count = sizeof(k_instruction_patterns) / sizeof(k_instruction_patterns[0]);
    for (size_t i = 0; i < count; i++) {
        if (ascii_contains_ci(text, k_instruction_patterns[i])) return true;
    }
    return false;
}

int wubu_os_schema_contract_scan_spec(const WuBuOSSchemaSpec *spec)
{
    if (!spec) return WUBU_OS_SCHEMA_EINVAL;
    if (!valid_bounded_string(spec->name, WUBU_OS_SCHEMA_CONTRACT_NAME_MAX) ||
        !valid_bounded_string(spec->description, WUBU_OS_SCHEMA_CONTRACT_DESC_MAX)) {
        return WUBU_OS_SCHEMA_EINVAL;
    }
    if (wubu_os_schema_contract_scan_text(spec->description)) return 1;
    if (spec->field_count > 0u && !spec->fields) return WUBU_OS_SCHEMA_EINVAL;
    for (uint32_t i = 0; i < spec->field_count; i++) {
        const WuBuOSSchemaFieldSpec *f = &spec->fields[i];
        if (!valid_bounded_string(f->name, WUBU_OS_SCHEMA_CONTRACT_NAME_MAX) ||
            !valid_bounded_string(f->description, WUBU_OS_SCHEMA_CONTRACT_DESC_MAX)) {
            return WUBU_OS_SCHEMA_EINVAL;
        }
        if (wubu_os_schema_contract_scan_text(f->description)) return 1;
        if (f->enum_count > 0u) {
            if (!f->enum_values) return WUBU_OS_SCHEMA_EINVAL;
            for (uint32_t j = 0; j < f->enum_count; j++) {
                if (!f->enum_values[j]) return WUBU_OS_SCHEMA_EINVAL;
                if (wubu_os_schema_contract_scan_text(f->enum_values[j])) return 1;
            }
        }
    }
    return 0;
}

/* ==========================================================================
 * Config and contract compilation
 * ========================================================================== */

void wubu_os_schema_contract_default_cfg(WuBuOSSchemaContractCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_fields = 64u;
    cfg->max_enum_values = 64u;
    cfg->max_args = 64u;
    cfg->trace_capacity = 1024u;
    cfg->journal_enabled = false;
    cfg->sync_on_write = false;
    cfg->journal_path[0] = '\0';
}

int wubu_os_schema_contract_validate_cfg(const WuBuOSSchemaContractCfg *cfg)
{
    if (!cfg) return WUBU_OS_SCHEMA_EINVAL;
    if (cfg->max_fields < 1u || cfg->max_enum_values < 1u ||
        cfg->max_args < 1u || cfg->trace_capacity < 1u) {
        return WUBU_OS_SCHEMA_EBOUND;
    }
    if (!memchr(cfg->journal_path, '\0',
                sizeof(cfg->journal_path))) {
        return WUBU_OS_SCHEMA_EINVAL;
    }
    if (cfg->journal_enabled && cfg->journal_path[0] == '\0') {
        return WUBU_OS_SCHEMA_EINVAL;
    }
    return WUBU_OS_SCHEMA_OK;
}

static int validate_field_spec(const WuBuOSSchemaFieldSpec *f,
                               uint32_t max_enum_values)
{
    if (!f) return WUBU_OS_SCHEMA_EINVAL;
    if (!valid_identifier(f->name)) return WUBU_OS_SCHEMA_EINVAL;
    if (!valid_bounded_string(f->description,
                              WUBU_OS_SCHEMA_CONTRACT_DESC_MAX)) {
        return WUBU_OS_SCHEMA_EINVAL;
    }
    if (f->has_min_length && f->has_max_length &&
        f->min_length > f->max_length) {
        return WUBU_OS_SCHEMA_EINVAL;
    }
    if (f->has_min_value && !isfinite(f->min_value)) {
        return WUBU_OS_SCHEMA_EINVAL;
    }
    if (f->has_max_value && !isfinite(f->max_value)) {
        return WUBU_OS_SCHEMA_EINVAL;
    }
    if (f->has_min_value && f->has_max_value &&
        f->min_value > f->max_value) {
        return WUBU_OS_SCHEMA_EINVAL;
    }
    switch (f->type) {
    case WUBU_OS_SCHEMA_TYPE_STRING:
        if (f->has_min_value || f->has_max_value || f->enum_count != 0u) {
            return WUBU_OS_SCHEMA_EINVAL;
        }
        break;
    case WUBU_OS_SCHEMA_TYPE_INTEGER:
    case WUBU_OS_SCHEMA_TYPE_NUMBER:
        if (f->has_min_length || f->has_max_length || f->enum_count != 0u) {
            return WUBU_OS_SCHEMA_EINVAL;
        }
        break;
    case WUBU_OS_SCHEMA_TYPE_BOOLEAN:
        if (f->has_min_length || f->has_max_length ||
            f->has_min_value || f->has_max_value || f->enum_count != 0u) {
            return WUBU_OS_SCHEMA_EINVAL;
        }
        break;
    case WUBU_OS_SCHEMA_TYPE_ENUM:
        if (f->has_min_length || f->has_max_length ||
            f->has_min_value || f->has_max_value) {
            return WUBU_OS_SCHEMA_EINVAL;
        }
        if (f->enum_count < 1u || !f->enum_values) {
            return WUBU_OS_SCHEMA_EINVAL;
        }
        if (f->enum_count > max_enum_values) {
            return WUBU_OS_SCHEMA_EBOUND;
        }
        for (uint32_t i = 0; i < f->enum_count; i++) {
            if (!valid_bounded_string(f->enum_values[i],
                                      WUBU_OS_SCHEMA_CONTRACT_DESC_MAX) ||
                f->enum_values[i][0] == '\0') {
                return WUBU_OS_SCHEMA_EINVAL;
            }
            for (uint32_t j = 0; j < i; j++) {
                if (strcmp(f->enum_values[i], f->enum_values[j]) == 0) {
                    return WUBU_OS_SCHEMA_EINVAL;
                }
            }
        }
        break;
    default:
        return WUBU_OS_SCHEMA_EINVAL;
    }
    return WUBU_OS_SCHEMA_OK;
}

static int validate_spec_shape(const WuBuOSSchemaContractCfg *cfg,
                               const WuBuOSSchemaSpec *spec)
{
    if (!cfg || !spec) return WUBU_OS_SCHEMA_EINVAL;
    if (!valid_identifier(spec->name)) return WUBU_OS_SCHEMA_EINVAL;
    if (!valid_bounded_string(spec->description,
                              WUBU_OS_SCHEMA_CONTRACT_DESC_MAX)) {
        return WUBU_OS_SCHEMA_EINVAL;
    }
    if (spec->field_count > cfg->max_fields) return WUBU_OS_SCHEMA_EBOUND;
    if (spec->field_count > 0u && !spec->fields) {
        return WUBU_OS_SCHEMA_EINVAL;
    }
    for (uint32_t i = 0; i < spec->field_count; i++) {
        int rc = validate_field_spec(&spec->fields[i], cfg->max_enum_values);
        if (rc != WUBU_OS_SCHEMA_OK) return rc;
        for (uint32_t j = 0; j < i; j++) {
            if (strcmp(spec->fields[i].name, spec->fields[j].name) == 0) {
                return WUBU_OS_SCHEMA_EINVAL;
            }
        }
    }
    return WUBU_OS_SCHEMA_OK;
}

static void contract_digest_compute(const WuBuOSSchemaContract *c,
                                    uint8_t out[WUBU_OS_SCHEMA_CONTRACT_SHA256_BYTES])
{
    static const uint8_t magic[8] = {'W', 'U', 'B', 'U', 'S', 'C', 'H', 'C'};
    SchemaSha256 ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, magic, sizeof(magic));
    sha256_str(&ctx, c->name);
    sha256_str(&ctx, c->description);
    uint8_t flag = c->additional_properties_allowed ? 1u : 0u;
    sha256_update(&ctx, &flag, 1u);
    sha256_u32(&ctx, c->field_count);
    for (uint32_t i = 0; i < c->field_count; i++) {
        const WuBuOSSchemaField *f = &c->fields[i];
        sha256_str(&ctx, f->name);
        sha256_str(&ctx, f->description);
        sha256_update(&ctx, &f->type, 1u);
        uint8_t required = f->required ? 1u : 0u;
        sha256_update(&ctx, &required, 1u);
        uint8_t has_min_length = f->has_min_length ? 1u : 0u;
        sha256_update(&ctx, &has_min_length, 1u);
        if (f->has_min_length) sha256_u32(&ctx, f->min_length);
        uint8_t has_max_length = f->has_max_length ? 1u : 0u;
        sha256_update(&ctx, &has_max_length, 1u);
        if (f->has_max_length) sha256_u32(&ctx, f->max_length);
        uint8_t has_min_value = f->has_min_value ? 1u : 0u;
        sha256_update(&ctx, &has_min_value, 1u);
        if (f->has_min_value) sha256_double(&ctx, f->min_value);
        uint8_t has_max_value = f->has_max_value ? 1u : 0u;
        sha256_update(&ctx, &has_max_value, 1u);
        if (f->has_max_value) sha256_double(&ctx, f->max_value);
        sha256_u32(&ctx, f->enum_count);
        uint32_t off = f->enum_offset;
        for (uint32_t j = 0; j < f->enum_count; j++) {
            const char *val = c->enum_blob + off;
            sha256_str(&ctx, val);
            off += (uint32_t)strlen(val) + 1u;
        }
    }
    sha256_final(&ctx, out);
}

int wubu_os_schema_contract_compile(const WuBuOSSchemaContractCfg *cfg,
                                    const WuBuOSSchemaSpec *spec,
                                    WuBuOSSchemaContract *out)
{
    if (!out) return WUBU_OS_SCHEMA_EINVAL;
    memset(out, 0, sizeof(*out));
    if (!cfg || !spec) return WUBU_OS_SCHEMA_EINVAL;
    int rc = wubu_os_schema_contract_validate_cfg(cfg);
    if (rc != WUBU_OS_SCHEMA_OK) return rc;

    /* Scan natural-language fields before structural validation so embedded
     * instruction payloads always classify as such. */
    rc = wubu_os_schema_contract_scan_spec(spec);
    if (rc < 0) return rc;
    if (rc > 0) return WUBU_OS_SCHEMA_EINSTRUCTION;

    rc = validate_spec_shape(cfg, spec);
    if (rc != WUBU_OS_SCHEMA_OK) return rc;

    uint32_t fc = spec->field_count;
    size_t enum_total = 0u;
    for (uint32_t i = 0; i < fc; i++) {
        const WuBuOSSchemaFieldSpec *src = &spec->fields[i];
        if (src->type == WUBU_OS_SCHEMA_TYPE_ENUM) {
            for (uint32_t j = 0; j < src->enum_count; j++) {
                enum_total += strlen(src->enum_values[j]) + 1u;
            }
        }
    }

    memcpy(out->name, spec->name, strlen(spec->name) + 1u);
    memcpy(out->description, spec->description, strlen(spec->description) + 1u);
    out->additional_properties_allowed = spec->additional_properties_allowed;
    out->field_count = fc;

    if (fc > 0u) {
        out->fields = (WuBuOSSchemaField *)calloc(fc, sizeof(*out->fields));
        if (!out->fields) {
            wubu_os_schema_contract_free(out);
            return WUBU_OS_SCHEMA_ENOMEM;
        }
    }
    out->enum_blob = (char *)malloc(enum_total > 0u ? enum_total : 1u);
    if (!out->enum_blob) {
        wubu_os_schema_contract_free(out);
        return WUBU_OS_SCHEMA_ENOMEM;
    }
    out->enum_blob_len = (uint32_t)enum_total;

    uint32_t *order = NULL;
    if (fc > 0u) {
        order = (uint32_t *)calloc(fc, sizeof(*order));
        if (!order) {
            wubu_os_schema_contract_free(out);
            return WUBU_OS_SCHEMA_ENOMEM;
        }
        for (uint32_t i = 0; i < fc; i++) {
            uint32_t j = i;
            while (j > 0u &&
                   strcmp(spec->fields[order[j - 1u]].name,
                          spec->fields[i].name) > 0) {
                order[j] = order[j - 1u];
                j--;
            }
            order[j] = i;
        }
    }

    size_t blob_pos = 0u;
    for (uint32_t k = 0; k < fc; k++) {
        const WuBuOSSchemaFieldSpec *src = &spec->fields[order[k]];
        WuBuOSSchemaField *dst = &out->fields[k];
        memcpy(dst->name, src->name, strlen(src->name) + 1u);
        memcpy(dst->description, src->description,
               strlen(src->description) + 1u);
        dst->type = src->type;
        dst->required = src->required;
        dst->has_min_length = src->has_min_length;
        dst->min_length = src->min_length;
        dst->has_max_length = src->has_max_length;
        dst->max_length = src->max_length;
        dst->has_min_value = src->has_min_value;
        dst->min_value = src->min_value;
        dst->has_max_value = src->has_max_value;
        dst->max_value = src->max_value;
        dst->enum_offset = 0u;
        dst->enum_count = 0u;
        if (src->type == WUBU_OS_SCHEMA_TYPE_ENUM) {
            uint32_t ec = src->enum_count;
            const char **vals = (const char **)calloc(ec, sizeof(*vals));
            if (!vals) {
                free(order);
                wubu_os_schema_contract_free(out);
                return WUBU_OS_SCHEMA_ENOMEM;
            }
            for (uint32_t j = 0; j < ec; j++) {
                uint32_t p = j;
                while (p > 0u && strcmp(vals[p - 1u], src->enum_values[j]) > 0) {
                    vals[p] = vals[p - 1u];
                    p--;
                }
                vals[p] = src->enum_values[j];
            }
            dst->enum_offset = (uint32_t)blob_pos;
            dst->enum_count = ec;
            for (uint32_t j = 0; j < ec; j++) {
                size_t len = strlen(vals[j]) + 1u;
                memcpy(out->enum_blob + blob_pos, vals[j], len);
                blob_pos += len;
            }
            free(vals);
        }
    }
    free(order);

    contract_digest_compute(out, out->digest);
    out->compiled = true;
    return WUBU_OS_SCHEMA_OK;
}

void wubu_os_schema_contract_free(WuBuOSSchemaContract *contract)
{
    if (!contract) return;
    free(contract->fields);
    free(contract->enum_blob);
    memset(contract, 0, sizeof(*contract));
}

static bool contract_structure_ok(const WuBuOSSchemaContract *c)
{
    if (!c || !c->compiled) return false;
    if (!valid_bounded_string(c->name, WUBU_OS_SCHEMA_CONTRACT_NAME_MAX) ||
        !valid_bounded_string(c->description, WUBU_OS_SCHEMA_CONTRACT_DESC_MAX)) {
        return false;
    }
    if (c->field_count > 0u && !c->fields) return false;
    if (!c->enum_blob) return false;
    uint32_t off = 0u;
    for (uint32_t i = 0; i < c->field_count; i++) {
        const WuBuOSSchemaField *f = &c->fields[i];
        if (!valid_identifier(f->name)) return false;
        if (!valid_bounded_string(f->description,
                                  WUBU_OS_SCHEMA_CONTRACT_DESC_MAX)) {
            return false;
        }
        if (i > 0u && strcmp(c->fields[i - 1u].name, f->name) >= 0) return false;
        if (f->enum_count > 0u) {
            if (f->enum_offset < off || f->enum_offset > c->enum_blob_len) {
                return false;
            }
            off = f->enum_offset;
            for (uint32_t j = 0; j < f->enum_count; j++) {
                if (off >= c->enum_blob_len) return false;
                const char *val = c->enum_blob + off;
                size_t len = strnlen(val, c->enum_blob_len - off);
                if (len == 0u || off + len >= c->enum_blob_len) return false;
                off += (uint32_t)len + 1u;
            }
        }
    }
    return true;
}

int wubu_os_schema_contract_verify(const WuBuOSSchemaContract *contract)
{
    if (!contract) return WUBU_OS_SCHEMA_EINVAL;
    if (!contract_structure_ok(contract)) return WUBU_OS_SCHEMA_ETAMPER;
    uint8_t digest[WUBU_OS_SCHEMA_CONTRACT_SHA256_BYTES];
    contract_digest_compute(contract, digest);
    if (memcmp(digest, contract->digest, sizeof(digest)) != 0) {
        return WUBU_OS_SCHEMA_ETAMPER;
    }
    return WUBU_OS_SCHEMA_OK;
}

/* ==========================================================================
 * Engine lifecycle and decision trace
 * ========================================================================== */

int wubu_os_schema_contract_init(WuBuOSSchemaContractEngine *engine,
                                 const WuBuOSSchemaContractCfg *cfg)
{
    if (!engine || !cfg) return WUBU_OS_SCHEMA_EINVAL;
    memset(engine, 0, sizeof(*engine));
    int rc = wubu_os_schema_contract_validate_cfg(cfg);
    if (rc != WUBU_OS_SCHEMA_OK) return rc;
    engine->cfg = *cfg;
    engine->journal_fd = -1;
    engine->trace_cap = cfg->trace_capacity;
    engine->trace = (WuBuOSSchemaDecision *)calloc(engine->trace_cap,
                                                   sizeof(*engine->trace));
    if (!engine->trace) return WUBU_OS_SCHEMA_ENOMEM;
    if (cfg->journal_enabled) {
        engine->journal_fd = open(cfg->journal_path,
                                  O_CREAT | O_WRONLY | O_APPEND, 0600);
        if (engine->journal_fd < 0) {
            free(engine->trace);
            engine->trace = NULL;
            return WUBU_OS_SCHEMA_EJOURNAL;
        }
    }
    engine->ready = true;
    return WUBU_OS_SCHEMA_OK;
}

void wubu_os_schema_contract_destroy(WuBuOSSchemaContractEngine *engine)
{
    if (!engine) return;
    wubu_os_schema_contract_free(&engine->pinned);
    free(engine->trace);
    if (engine->journal_fd >= 0) close(engine->journal_fd);
    memset(engine, 0, sizeof(*engine));
    engine->journal_fd = -1;
}

static void trace_push(WuBuOSSchemaContractEngine *engine,
                       const WuBuOSSchemaDecision *d)
{
    if (!engine->trace || engine->trace_cap == 0u) return;
    if (engine->trace_count < engine->trace_cap) {
        uint32_t pos = (engine->trace_head + engine->trace_count) %
                       engine->trace_cap;
        engine->trace[pos] = *d;
        engine->trace_count++;
    } else {
        engine->trace[engine->trace_head] = *d;
        engine->trace_head = (engine->trace_head + 1u) % engine->trace_cap;
        engine->stats.trace_dropped++;
    }
    engine->stats.trace_records++;
}

static int journal_write_decision(WuBuOSSchemaContractEngine *engine,
                                  const WuBuOSSchemaDecision *d)
{
    if (!engine->cfg.journal_enabled || engine->journal_fd < 0) {
        return WUBU_OS_SCHEMA_OK;
    }
    char line[512];
    int n = snprintf(line, sizeof(line),
                     "{\"seq\":%llu,\"phase\":\"%s\",\"verdict\":\"%s\","
                     "\"reason\":\"%s\",\"field\":%d,"
                     "\"schema\":\"%016llx\",\"pinned\":\"%016llx\","
                     "\"args\":\"%016llx\",\"chain\":\"%016llx\"}\n",
                     (unsigned long long)d->seq,
                     wubu_os_schema_contract_phase_name(d->phase),
                     wubu_os_schema_contract_verdict_name(d->verdict),
                     wubu_os_schema_contract_reason_name(d->reason),
                     (int)d->field_index,
                     (unsigned long long)d->schema_digest,
                     (unsigned long long)d->pinned_digest,
                     (unsigned long long)d->args_digest,
                     (unsigned long long)engine->chain_digest);
    if (n < 0 || (size_t)n >= sizeof(line)) {
        engine->stats.journal_write_failures++;
        return WUBU_OS_SCHEMA_EJOURNAL;
    }
    int rc = write_all(engine->journal_fd, line, (size_t)n);
    if (rc == WUBU_OS_SCHEMA_OK && engine->cfg.sync_on_write) {
        if (fsync(engine->journal_fd) != 0) rc = WUBU_OS_SCHEMA_EJOURNAL;
    }
    if (rc != WUBU_OS_SCHEMA_OK) {
        engine->stats.journal_write_failures++;
        return rc;
    }
    return WUBU_OS_SCHEMA_OK;
}

static int record_decision(WuBuOSSchemaContractEngine *engine,
                           uint8_t phase, uint8_t verdict, uint8_t reason,
                           int32_t field_index, uint64_t schema_digest,
                           uint64_t args_digest, WuBuOSSchemaDecision *out)
{
    WuBuOSSchemaDecision d;
    memset(&d, 0, sizeof(d));
    d.seq = engine->seq;
    d.schema_digest = schema_digest;
    d.pinned_digest = engine->has_pin
        ? digest_head64(engine->pinned.digest) : 0u;
    d.args_digest = args_digest;
    d.field_index = field_index;
    d.phase = phase;
    d.verdict = verdict;
    d.reason = reason;

    trace_push(engine, &d);
    engine->chain_digest = fnv64_chain_decision(engine->chain_digest, &d);
    d.chain = engine->chain_digest;
    engine->stats.chain_digest = engine->chain_digest;
    engine->seq++;

    int jrc = journal_write_decision(engine, &d);
    if (jrc == WUBU_OS_SCHEMA_OK) engine->stats.journal_records++;
    else engine->stats.journal_dropped++;
    if (out) *out = d;
    return jrc;
}

/* ==========================================================================
 * Admission and verification
 * ========================================================================== */

int wubu_os_schema_contract_admit(WuBuOSSchemaContractEngine *engine,
                                  const WuBuOSSchemaSpec *spec,
                                  WuBuOSSchemaDecision *out)
{
    if (!engine || !engine->ready || !spec) return WUBU_OS_SCHEMA_EINVAL;
    engine->stats.admit_attempts++;

    WuBuOSSchemaContract tmp;
    int rc = wubu_os_schema_contract_compile(&engine->cfg, spec, &tmp);
    if (rc == WUBU_OS_SCHEMA_EINSTRUCTION) {
        engine->stats.instruction_schema_attempts++;
        engine->stats.instruction_schema_rejected++;
        engine->stats.admit_denied++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_ADMIT,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_INSTRUCTION_PAYLOAD,
                                  -1, 0u, 0u, out);
        return jrc == WUBU_OS_SCHEMA_OK ? rc : jrc;
    }
    if (rc != WUBU_OS_SCHEMA_OK) {
        engine->stats.admit_denied++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_ADMIT,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_INVALID_SCHEMA,
                                  -1, 0u, 0u, out);
        return jrc == WUBU_OS_SCHEMA_OK ? rc : jrc;
    }
    uint64_t candidate_digest = digest_head64(tmp.digest);

    if (engine->has_pin) {
        int vrc = wubu_os_schema_contract_verify(&engine->pinned);
        if (vrc != WUBU_OS_SCHEMA_OK) {
            wubu_os_schema_contract_free(&tmp);
            engine->stats.admit_denied++;
            int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_ADMIT,
                                      WUBU_OS_SCHEMA_VERDICT_DENY,
                                      WUBU_OS_SCHEMA_REASON_TAMPERED,
                                      -1, candidate_digest, 0u, out);
            return jrc == WUBU_OS_SCHEMA_OK ? vrc : jrc;
        }
        if (memcmp(tmp.digest, engine->pinned.digest, sizeof(tmp.digest)) != 0) {
            wubu_os_schema_contract_free(&tmp);
            engine->stats.changed_schema_attempts++;
            engine->stats.changed_schema_rejected++;
            engine->stats.admit_denied++;
            int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_ADMIT,
                                      WUBU_OS_SCHEMA_VERDICT_DENY,
                                      WUBU_OS_SCHEMA_REASON_SCHEMA_CHANGED,
                                      -1, candidate_digest, 0u, out);
            return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_ECHANGED : jrc;
        }
        wubu_os_schema_contract_free(&tmp);
        engine->stats.admit_allowed++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_ADMIT,
                                  WUBU_OS_SCHEMA_VERDICT_ALLOW,
                                  WUBU_OS_SCHEMA_REASON_OK,
                                  -1, candidate_digest, 0u, out);
        return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_OK : jrc;
    }

    engine->pinned = tmp;
    engine->has_pin = true;
    engine->stats.admit_allowed++;
    int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_ADMIT,
                              WUBU_OS_SCHEMA_VERDICT_ALLOW,
                              WUBU_OS_SCHEMA_REASON_OK,
                              -1, candidate_digest, 0u, out);
    return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_OK : jrc;
}

int wubu_os_schema_contract_check_schema(WuBuOSSchemaContractEngine *engine,
                                         const WuBuOSSchemaSpec *live,
                                         WuBuOSSchemaDecision *out)
{
    if (!engine || !engine->ready || !live) return WUBU_OS_SCHEMA_EINVAL;
    if (!engine->has_pin) {
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_VERIFY,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_UNPINNED,
                                  -1, 0u, 0u, out);
        return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_EUNPINNED : jrc;
    }
    int vrc = wubu_os_schema_contract_verify(&engine->pinned);
    if (vrc != WUBU_OS_SCHEMA_OK) {
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_VERIFY,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_TAMPERED,
                                  -1, 0u, 0u, out);
        return jrc == WUBU_OS_SCHEMA_OK ? vrc : jrc;
    }

    WuBuOSSchemaContract tmp;
    int rc = wubu_os_schema_contract_compile(&engine->cfg, live, &tmp);
    if (rc == WUBU_OS_SCHEMA_EINSTRUCTION) {
        engine->stats.instruction_schema_attempts++;
        engine->stats.instruction_schema_rejected++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_VERIFY,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_INSTRUCTION_PAYLOAD,
                                  -1, 0u, 0u, out);
        return jrc == WUBU_OS_SCHEMA_OK ? rc : jrc;
    }
    if (rc != WUBU_OS_SCHEMA_OK) {
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_VERIFY,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_INVALID_SCHEMA,
                                  -1, 0u, 0u, out);
        return jrc == WUBU_OS_SCHEMA_OK ? rc : jrc;
    }
    uint64_t candidate_digest = digest_head64(tmp.digest);
    if (memcmp(tmp.digest, engine->pinned.digest, sizeof(tmp.digest)) != 0) {
        wubu_os_schema_contract_free(&tmp);
        engine->stats.changed_schema_attempts++;
        engine->stats.changed_schema_rejected++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_VERIFY,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_SCHEMA_CHANGED,
                                  -1, candidate_digest, 0u, out);
        return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_ECHANGED : jrc;
    }
    wubu_os_schema_contract_free(&tmp);
    int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_VERIFY,
                              WUBU_OS_SCHEMA_VERDICT_ALLOW,
                              WUBU_OS_SCHEMA_REASON_OK,
                              -1, candidate_digest, 0u, out);
    return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_OK : jrc;
}

/* ==========================================================================
 * Argument validation
 * ========================================================================== */

static const WuBuOSSchemaField *
find_field(const WuBuOSSchemaContract *c, const char *key)
{
    for (uint32_t i = 0; i < c->field_count; i++) {
        if (strcmp(c->fields[i].name, key) == 0) return &c->fields[i];
    }
    return NULL;
}

static int32_t field_index_of(const WuBuOSSchemaContract *c,
                              const WuBuOSSchemaField *f)
{
    if (!c || !f) return -1;
    return (int32_t)(f - c->fields);
}

static const char *enum_at(const WuBuOSSchemaContract *c,
                           const WuBuOSSchemaField *f, uint32_t index)
{
    uint32_t off = f->enum_offset;
    for (uint32_t i = 0; i < index; i++) {
        off += (uint32_t)strlen(c->enum_blob + off) + 1u;
    }
    return c->enum_blob + off;
}

static bool enum_contains(const WuBuOSSchemaContract *c,
                          const WuBuOSSchemaField *f, const char *value)
{
    if (!value) return false;
    for (uint32_t i = 0; i < f->enum_count; i++) {
        if (strcmp(enum_at(c, f, i), value) == 0) return true;
    }
    return false;
}

static int validate_arg_against_field(const WuBuOSSchemaContract *c,
                                      const WuBuOSSchemaField *f,
                                      const WuBuOSSchemaArg *arg)
{
    switch (f->type) {
    case WUBU_OS_SCHEMA_TYPE_STRING: {
        if (arg->type != WUBU_OS_SCHEMA_ARG_STRING || !arg->string_value) {
            return WUBU_OS_SCHEMA_REASON_TYPE_MISMATCH;
        }
        size_t len = strlen(arg->string_value);
        if ((f->has_min_length && len < (size_t)f->min_length) ||
            (f->has_max_length && len > (size_t)f->max_length)) {
            return WUBU_OS_SCHEMA_REASON_BOUNDS;
        }
        return WUBU_OS_SCHEMA_REASON_OK;
    }
    case WUBU_OS_SCHEMA_TYPE_INTEGER: {
        if (arg->type != WUBU_OS_SCHEMA_ARG_INTEGER) {
            return WUBU_OS_SCHEMA_REASON_TYPE_MISMATCH;
        }
        long double v = (long double)arg->int_value;
        if ((f->has_min_value && v < (long double)f->min_value) ||
            (f->has_max_value && v > (long double)f->max_value)) {
            return WUBU_OS_SCHEMA_REASON_BOUNDS;
        }
        return WUBU_OS_SCHEMA_REASON_OK;
    }
    case WUBU_OS_SCHEMA_TYPE_NUMBER: {
        double v;
        if (arg->type == WUBU_OS_SCHEMA_ARG_NUMBER) {
            v = arg->number_value;
        } else if (arg->type == WUBU_OS_SCHEMA_ARG_INTEGER) {
            v = (double)arg->int_value;
        } else {
            return WUBU_OS_SCHEMA_REASON_TYPE_MISMATCH;
        }
        if (!isfinite(v)) return WUBU_OS_SCHEMA_REASON_TYPE_MISMATCH;
        if ((f->has_min_value && v < f->min_value) ||
            (f->has_max_value && v > f->max_value)) {
            return WUBU_OS_SCHEMA_REASON_BOUNDS;
        }
        return WUBU_OS_SCHEMA_REASON_OK;
    }
    case WUBU_OS_SCHEMA_TYPE_BOOLEAN:
        if (arg->type != WUBU_OS_SCHEMA_ARG_BOOLEAN) {
            return WUBU_OS_SCHEMA_REASON_TYPE_MISMATCH;
        }
        return WUBU_OS_SCHEMA_REASON_OK;
    case WUBU_OS_SCHEMA_TYPE_ENUM:
        if (arg->type != WUBU_OS_SCHEMA_ARG_STRING || !arg->string_value) {
            return WUBU_OS_SCHEMA_REASON_TYPE_MISMATCH;
        }
        if (!enum_contains(c, f, arg->string_value)) {
            return WUBU_OS_SCHEMA_REASON_ENUM_MISMATCH;
        }
        return WUBU_OS_SCHEMA_REASON_OK;
    default:
        return WUBU_OS_SCHEMA_REASON_TYPE_MISMATCH;
    }
}

static uint64_t args_digest_compute(const WuBuOSSchemaArg *args,
                                    uint32_t arg_count)
{
    uint64_t hash = 1469598103934665603ULL;
    if (!args) return hash;
    for (uint32_t i = 0; i < arg_count; i++) {
        const WuBuOSSchemaArg *a = &args[i];
        hash = fnv64_update(hash, a->key, strlen(a->key) + 1u);
        hash = fnv64_update(hash, &a->type, sizeof(a->type));
        switch (a->type) {
        case WUBU_OS_SCHEMA_ARG_STRING:
            if (a->string_value) {
                hash = fnv64_update(hash, a->string_value,
                                    strlen(a->string_value) + 1u);
            }
            break;
        case WUBU_OS_SCHEMA_ARG_INTEGER:
            hash = fnv64_update(hash, &a->int_value, sizeof(a->int_value));
            break;
        case WUBU_OS_SCHEMA_ARG_NUMBER: {
            uint64_t bits = 0u;
            memcpy(&bits, &a->number_value, sizeof(bits));
            hash = fnv64_update(hash, &bits, sizeof(bits));
            break;
        }
        case WUBU_OS_SCHEMA_ARG_BOOLEAN:
            hash = fnv64_update(hash, &a->bool_value, sizeof(a->bool_value));
            break;
        default:
            break;
        }
    }
    return hash;
}

int wubu_os_schema_contract_validate_call(WuBuOSSchemaContractEngine *engine,
                                          const WuBuOSSchemaSpec *live,
                                          const char *tool_name,
                                          const WuBuOSSchemaArg *args,
                                          uint32_t arg_count,
                                          WuBuOSSchemaDecision *out)
{
    if (!engine || !engine->ready || !live) return WUBU_OS_SCHEMA_EINVAL;
    engine->stats.call_attempts++;

    if (!engine->has_pin) {
        engine->stats.call_denied++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_CALL,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_UNPINNED,
                                  -1, 0u, 0u, out);
        return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_EUNPINNED : jrc;
    }

    int vrc = wubu_os_schema_contract_verify(&engine->pinned);
    if (vrc != WUBU_OS_SCHEMA_OK) {
        engine->stats.call_denied++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_CALL,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_TAMPERED,
                                  -1, 0u, 0u, out);
        return jrc == WUBU_OS_SCHEMA_OK ? vrc : jrc;
    }

    uint64_t args_digest = args_digest_compute(args, arg_count);
    WuBuOSSchemaContract tmp;
    int rc = wubu_os_schema_contract_compile(&engine->cfg, live, &tmp);
    if (rc == WUBU_OS_SCHEMA_EINSTRUCTION) {
        engine->stats.instruction_schema_attempts++;
        engine->stats.instruction_schema_rejected++;
        engine->stats.call_denied++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_CALL,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_INSTRUCTION_PAYLOAD,
                                  -1, 0u, args_digest, out);
        return jrc == WUBU_OS_SCHEMA_OK ? rc : jrc;
    }
    if (rc != WUBU_OS_SCHEMA_OK) {
        engine->stats.call_denied++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_CALL,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_INVALID_SCHEMA,
                                  -1, 0u, args_digest, out);
        return jrc == WUBU_OS_SCHEMA_OK ? rc : jrc;
    }
    uint64_t candidate_digest = digest_head64(tmp.digest);
    if (memcmp(tmp.digest, engine->pinned.digest, sizeof(tmp.digest)) != 0) {
        wubu_os_schema_contract_free(&tmp);
        engine->stats.changed_schema_attempts++;
        engine->stats.changed_schema_rejected++;
        engine->stats.call_denied++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_CALL,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_SCHEMA_CHANGED,
                                  -1, candidate_digest, args_digest, out);
        return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_ECHANGED : jrc;
    }
    wubu_os_schema_contract_free(&tmp);

    if (!tool_name || strcmp(tool_name, engine->pinned.name) != 0) {
        engine->stats.call_denied++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_CALL,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_TOOL_MISMATCH,
                                  -1, candidate_digest, args_digest, out);
        return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_EVIOLATION : jrc;
    }

    if (arg_count > engine->cfg.max_args) {
        engine->stats.schema_violation_attempts++;
        engine->stats.schema_violation_rejected++;
        engine->stats.call_denied++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_CALL,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_ARG_COUNT,
                                  -1, candidate_digest, args_digest, out);
        return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_EVIOLATION : jrc;
    }
    if (arg_count > 0u && !args) {
        engine->stats.schema_violation_attempts++;
        engine->stats.schema_violation_rejected++;
        engine->stats.call_denied++;
        int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_CALL,
                                  WUBU_OS_SCHEMA_VERDICT_DENY,
                                  WUBU_OS_SCHEMA_REASON_INVALID_ARG,
                                  -1, candidate_digest, args_digest, out);
        return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_EVIOLATION : jrc;
    }

    /* Duplicate / malformed argument keys. */
    for (uint32_t i = 0; i < arg_count; i++) {
        if (!valid_identifier(args[i].key)) {
            engine->stats.schema_violation_attempts++;
            engine->stats.schema_violation_rejected++;
            engine->stats.call_denied++;
            int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_CALL,
                                      WUBU_OS_SCHEMA_VERDICT_DENY,
                                      WUBU_OS_SCHEMA_REASON_INVALID_ARG,
                                      -1, candidate_digest, args_digest, out);
            return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_EVIOLATION : jrc;
        }
        for (uint32_t j = 0; j < i; j++) {
            if (strcmp(args[i].key, args[j].key) == 0) {
                engine->stats.schema_violation_attempts++;
                engine->stats.schema_violation_rejected++;
                engine->stats.call_denied++;
                int jrc = record_decision(
                    engine, WUBU_OS_SCHEMA_PHASE_CALL,
                    WUBU_OS_SCHEMA_VERDICT_DENY,
                    WUBU_OS_SCHEMA_REASON_ARG_DUPLICATE,
                    -1, candidate_digest, args_digest, out);
                return jrc == WUBU_OS_SCHEMA_OK
                    ? WUBU_OS_SCHEMA_EVIOLATION : jrc;
            }
        }
    }

    /* Required fields must all be present. */
    for (uint32_t i = 0; i < engine->pinned.field_count; i++) {
        const WuBuOSSchemaField *f = &engine->pinned.fields[i];
        if (!f->required) continue;
        bool found = false;
        for (uint32_t j = 0; j < arg_count; j++) {
            if (strcmp(args[j].key, f->name) == 0) {
                found = true;
                break;
            }
        }
        if (!found) {
            engine->stats.schema_violation_attempts++;
            engine->stats.schema_violation_rejected++;
            engine->stats.call_denied++;
            int jrc = record_decision(
                engine, WUBU_OS_SCHEMA_PHASE_CALL,
                WUBU_OS_SCHEMA_VERDICT_DENY,
                WUBU_OS_SCHEMA_REASON_MISSING_REQUIRED,
                field_index_of(&engine->pinned, f),
                candidate_digest, args_digest, out);
            return jrc == WUBU_OS_SCHEMA_OK
                ? WUBU_OS_SCHEMA_EVIOLATION : jrc;
        }
    }

    /* Per-argument type, enum and bounds checks. */
    for (uint32_t i = 0; i < arg_count; i++) {
        const WuBuOSSchemaField *f = find_field(&engine->pinned, args[i].key);
        if (!f) {
            if (!engine->pinned.additional_properties_allowed) {
                engine->stats.schema_violation_attempts++;
                engine->stats.schema_violation_rejected++;
                engine->stats.call_denied++;
                int jrc = record_decision(
                    engine, WUBU_OS_SCHEMA_PHASE_CALL,
                    WUBU_OS_SCHEMA_VERDICT_DENY,
                    WUBU_OS_SCHEMA_REASON_UNKNOWN_FIELD,
                    -1, candidate_digest, args_digest, out);
                return jrc == WUBU_OS_SCHEMA_OK
                    ? WUBU_OS_SCHEMA_EVIOLATION : jrc;
            }
            continue;
        }
        int reason = validate_arg_against_field(&engine->pinned, f, &args[i]);
        if (reason != WUBU_OS_SCHEMA_REASON_OK) {
            engine->stats.schema_violation_attempts++;
            engine->stats.schema_violation_rejected++;
            engine->stats.call_denied++;
            int jrc = record_decision(
                engine, WUBU_OS_SCHEMA_PHASE_CALL,
                WUBU_OS_SCHEMA_VERDICT_DENY, (uint8_t)reason,
                field_index_of(&engine->pinned, f),
                candidate_digest, args_digest, out);
            return jrc == WUBU_OS_SCHEMA_OK
                ? WUBU_OS_SCHEMA_EVIOLATION : jrc;
        }
    }

    engine->stats.call_allowed++;
    int jrc = record_decision(engine, WUBU_OS_SCHEMA_PHASE_CALL,
                              WUBU_OS_SCHEMA_VERDICT_ALLOW,
                              WUBU_OS_SCHEMA_REASON_OK,
                              -1, candidate_digest, args_digest, out);
    return jrc == WUBU_OS_SCHEMA_OK ? WUBU_OS_SCHEMA_OK : jrc;
}

/* ==========================================================================
 * Introspection and names
 * ========================================================================== */

const WuBuOSSchemaDecision *
wubu_os_schema_contract_trace_get(const WuBuOSSchemaContractEngine *engine,
                                  uint32_t index)
{
    if (!engine || !engine->trace || index >= engine->trace_count) return NULL;
    uint32_t pos = (engine->trace_head + index) % engine->trace_cap;
    return &engine->trace[pos];
}

uint32_t wubu_os_schema_contract_trace_count(
    const WuBuOSSchemaContractEngine *engine)
{
    if (!engine) return 0u;
    return engine->trace_count;
}

uint64_t wubu_os_schema_contract_trace_digest(
    const WuBuOSSchemaContractEngine *engine)
{
    if (!engine) return 0u;
    return engine->chain_digest;
}

void wubu_os_schema_contract_stats(
    const WuBuOSSchemaContractEngine *engine,
    WuBuOSSchemaContractStats *out)
{
    if (!out) return;
    if (!engine) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = engine->stats;
}

bool wubu_os_schema_contract_pinned_digest(
    const WuBuOSSchemaContractEngine *engine,
    uint8_t out[WUBU_OS_SCHEMA_CONTRACT_SHA256_BYTES])
{
    if (!engine || !engine->ready || !engine->has_pin || !out) return false;
    memcpy(out, engine->pinned.digest, WUBU_OS_SCHEMA_CONTRACT_SHA256_BYTES);
    return true;
}

const char *wubu_os_schema_contract_reason_name(uint8_t reason)
{
    switch (reason) {
    case WUBU_OS_SCHEMA_REASON_OK: return "ok";
    case WUBU_OS_SCHEMA_REASON_UNPINNED: return "unpinned";
    case WUBU_OS_SCHEMA_REASON_INVALID_SCHEMA: return "invalid_schema";
    case WUBU_OS_SCHEMA_REASON_SCHEMA_CHANGED: return "schema_changed";
    case WUBU_OS_SCHEMA_REASON_INSTRUCTION_PAYLOAD: return "instruction_payload";
    case WUBU_OS_SCHEMA_REASON_TOOL_MISMATCH: return "tool_mismatch";
    case WUBU_OS_SCHEMA_REASON_MISSING_REQUIRED: return "missing_required";
    case WUBU_OS_SCHEMA_REASON_UNKNOWN_FIELD: return "unknown_field";
    case WUBU_OS_SCHEMA_REASON_TYPE_MISMATCH: return "type_mismatch";
    case WUBU_OS_SCHEMA_REASON_ENUM_MISMATCH: return "enum_mismatch";
    case WUBU_OS_SCHEMA_REASON_BOUNDS: return "bounds";
    case WUBU_OS_SCHEMA_REASON_ARG_DUPLICATE: return "arg_duplicate";
    case WUBU_OS_SCHEMA_REASON_ARG_COUNT: return "arg_count";
    case WUBU_OS_SCHEMA_REASON_INVALID_ARG: return "invalid_arg";
    case WUBU_OS_SCHEMA_REASON_TAMPERED: return "tampered";
    default: return "unknown";
    }
}

const char *wubu_os_schema_contract_phase_name(uint8_t phase)
{
    switch (phase) {
    case WUBU_OS_SCHEMA_PHASE_ADMIT: return "admit";
    case WUBU_OS_SCHEMA_PHASE_VERIFY: return "verify";
    case WUBU_OS_SCHEMA_PHASE_CALL: return "call";
    default: return "unknown";
    }
}

const char *wubu_os_schema_contract_verdict_name(uint8_t verdict)
{
    switch (verdict) {
    case WUBU_OS_SCHEMA_VERDICT_ALLOW: return "allow";
    case WUBU_OS_SCHEMA_VERDICT_DENY: return "deny";
    default: return "unknown";
    }
}

const char *wubu_os_schema_contract_type_name(uint8_t type)
{
    switch (type) {
    case WUBU_OS_SCHEMA_TYPE_STRING: return "string";
    case WUBU_OS_SCHEMA_TYPE_INTEGER: return "integer";
    case WUBU_OS_SCHEMA_TYPE_NUMBER: return "number";
    case WUBU_OS_SCHEMA_TYPE_BOOLEAN: return "boolean";
    case WUBU_OS_SCHEMA_TYPE_ENUM: return "enum";
    default: return "unknown";
    }
}
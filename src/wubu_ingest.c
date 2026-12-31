/*
 * wubu_ingest.c -- Unified streaming ingest core for WuBu (G6).
 *
 * Implements include/wubu_ingest.h: typed records with SHA-256 provenance,
 * bounded blocking record queue, resumable per-source checkpoints, the
 * streaming safety/quality policy (license, PII redaction, 13-gram
 * decontamination, MinHash near-duplicate dedup, language ID, quality score),
 * local streaming adapters (text/CSV/TSV/JSONL/HTML) and WIBF frames used by
 * the stdlib-Python media shims.
 *
 * Pure C11 + libc + libm + pthreads.  No hardcoded manifold constants: every
 * limit is a field of WuBuIngestConfig / runtime arguments.
 */
#define _POSIX_C_SOURCE 200809L

#include "wubu_ingest.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------------- */
/* Modality names                                                             */
/* ------------------------------------------------------------------------- */
static const char *const k_modality_names[WUBU_INGEST_MOD_COUNT] = {
    "text", "image", "audio", "video", "tensor", "action"
};

const char *wubu_ingest_modality_name(WuBuIngestModality m)
{
    if ((unsigned)m >= (unsigned)WUBU_INGEST_MOD_COUNT) return "unknown";
    return k_modality_names[(unsigned)m];
}

bool wubu_ingest_modality_from_name(const char *name, WuBuIngestModality *out)
{
    if (!name || !out) return false;
    for (unsigned i = 0; i < (unsigned)WUBU_INGEST_MOD_COUNT; i++) {
        if (strcmp(name, k_modality_names[i]) == 0) {
            *out = (WuBuIngestModality)i;
            return true;
        }
    }
    return false;
}

/* ------------------------------------------------------------------------- */
/* SHA-256 (self-contained)                                                   */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} Sha256;

static uint32_t rotr32(uint32_t v, unsigned n)
{
    return (v >> n) | (v << (32u - n));
}

static void sha256_block(Sha256 *ctx, const uint8_t block[64])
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
    for (unsigned i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4u] << 24) |
               ((uint32_t)block[i * 4u + 1u] << 16) |
               ((uint32_t)block[i * 4u + 2u] << 8) |
               (uint32_t)block[i * 4u + 3u];
    }
    for (unsigned i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15u], 7) ^ rotr32(w[i - 15u], 18) ^
                      (w[i - 15u] >> 3);
        uint32_t s1 = rotr32(w[i - 2u], 17) ^ rotr32(w[i - 2u], 19) ^
                      (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = ctx->h[0], b = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
    uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];
    for (unsigned i = 0; i < 64; i++) {
        uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + k[i] + w[i];
        uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->h[0] += a; ctx->h[1] += b; ctx->h[2] += c; ctx->h[3] += d;
    ctx->h[4] += e; ctx->h[5] += f; ctx->h[6] += g; ctx->h[7] += h;
}

static void sha256_init(Sha256 *ctx)
{
    ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u;
    ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
    ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu;
    ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
    ctx->bits = 0;
    ctx->used = 0;
}

static void sha256_update(Sha256 *ctx, const uint8_t *data, size_t len)
{
    ctx->bits += (uint64_t)len * 8u;
    while (len > 0u) {
        size_t take = 64u - ctx->used;
        if (take > len) take = len;
        memcpy(ctx->block + ctx->used, data, take);
        ctx->used += take;
        data += take;
        len -= take;
        if (ctx->used == 64u) {
            sha256_block(ctx, ctx->block);
            ctx->used = 0;
        }
    }
}

static void sha256_final(Sha256 *ctx, uint8_t out[32])
{
    uint64_t bits = ctx->bits;
    uint8_t pad = 0x80;
    sha256_update(ctx, &pad, 1u);
    uint8_t zero = 0u;
    while (ctx->used != 56u) sha256_update(ctx, &zero, 1u);
    uint8_t len_be[8];
    for (unsigned i = 0; i < 8; i++) {
        len_be[i] = (uint8_t)(bits >> (56u - 8u * i));
    }
    for (unsigned i = 0; i < 8; i++) {
        ctx->block[ctx->used++] = len_be[i];
    }
    sha256_block(ctx, ctx->block);
    for (unsigned i = 0; i < 8; i++) {
        out[i * 4u] = (uint8_t)(ctx->h[i] >> 24);
        out[i * 4u + 1u] = (uint8_t)(ctx->h[i] >> 16);
        out[i * 4u + 2u] = (uint8_t)(ctx->h[i] >> 8);
        out[i * 4u + 3u] = (uint8_t)(ctx->h[i]);
    }
}

void wubu_ingest_sha256(const uint8_t *data, size_t len, uint8_t out[32])
{
    Sha256 ctx;
    sha256_init(&ctx);
    if (data && len > 0u) sha256_update(&ctx, data, len);
    sha256_final(&ctx, out);
}

void wubu_ingest_sha256_hex(const uint8_t *data, size_t len, char out_hex[65])
{
    static const char hex[] = "0123456789abcdef";
    uint8_t digest[32];
    wubu_ingest_sha256(data, len, digest);
    for (unsigned i = 0; i < 32; i++) {
        out_hex[i * 2u] = hex[digest[i] >> 4];
        out_hex[i * 2u + 1u] = hex[digest[i] & 0x0Fu];
    }
    out_hex[64] = '\0';
}

/* ------------------------------------------------------------------------- */
/* Record lifecycle                                                           */
/* ------------------------------------------------------------------------- */
void wubu_ingest_record_free(WuBuIngestRecord *rec)
{
    if (!rec) return;
    free(rec->payload);
    free(rec->metadata);
    memset(rec, 0, sizeof(*rec));
}

int wubu_ingest_record_copy(WuBuIngestRecord *dst, const WuBuIngestRecord *src)
{
    if (!dst || !src) return -1;
    memset(dst, 0, sizeof(*dst));
    *dst = *src;
    dst->payload = NULL;
    dst->metadata = NULL;
    if (src->payload && src->payload_len > 0u) {
        dst->payload = (uint8_t *)malloc(src->payload_len);
        if (!dst->payload) return -1;
        memcpy(dst->payload, src->payload, src->payload_len);
    }
    if (src->metadata && src->metadata_len > 0u) {
        dst->metadata = (char *)malloc(src->metadata_len + 1u);
        if (!dst->metadata) {
            free(dst->payload);
            memset(dst, 0, sizeof(*dst));
            return -1;
        }
        memcpy(dst->metadata, src->metadata, src->metadata_len);
        dst->metadata[src->metadata_len] = '\0';
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Minimal JSON string lookup                                                 */
/* ------------------------------------------------------------------------- */
static const char *find_key(const char *json, const char *key)
{
    size_t klen = strlen(key);
    const char *p = json;
    while (p && *p) {
        const char *q = strchr(p, '"');
        if (!q) break;
        q++;
        if ((size_t)(strlen(q)) >= klen &&
            strncmp(q, key, klen) == 0 && q[klen] == '"') {
            const char *r = q + klen + 1u;
            while (*r && isspace((unsigned char)*r)) r++;
            if (*r == ':') return r + 1;
        }
        p = q;
    }
    return NULL;
}

bool wubu_ingest_meta_get_string(const char *json, const char *key,
                                 char *out, size_t out_cap)
{
    if (!json || !key || !out || out_cap == 0u) return false;
    const char *v = find_key(json, key);
    if (!v) return false;
    while (*v && isspace((unsigned char)*v)) v++;
    if (*v != '"') return false;
    v++;
    size_t n = 0;
    while (*v && *v != '"' && n + 1u < out_cap) {
        if (*v == '\\' && v[1]) {
            v++;
            char c = *v;
            if (c == 'n') c = '\n';
            else if (c == 't') c = '\t';
            else if (c == 'r') c = '\r';
            out[n++] = c;
        } else {
            out[n++] = *v;
        }
        v++;
    }
    out[n] = '\0';
    return *v == '"';
}

/* ------------------------------------------------------------------------- */
/* Language ID + quality score (configurable heuristics; recorded honestly)   */
/* ------------------------------------------------------------------------- */
const char *wubu_ingest_lang_id(const uint8_t *data, size_t len,
                                char out[WUBU_INGEST_LANG_MAX])
{
    if (out && WUBU_INGEST_LANG_MAX > 0u) {
        out[0] = 'u'; out[1] = 'n'; out[2] = 'd'; out[3] = '\0';
    }
    if (!data || len == 0u) return out ? out : "und";
    size_t cyr = 0, cjk = 0, arab = 0, latin = 0, other = 0;
    size_t i = 0;
    while (i < len) {
        uint8_t b = data[i];
        if (b < 0x80u) {
            if (isalpha((unsigned char)b)) latin++;
            i++;
        } else if ((b & 0xE0u) == 0xC0u && i + 1u < len) {
            uint32_t cp = ((uint32_t)(b & 0x1Fu) << 6) | (data[i + 1u] & 0x3Fu);
            if (cp >= 0x0400u && cp <= 0x04FFu) cyr++;
            else other++;
            i += 2u;
        } else if ((b & 0xF0u) == 0xE0u && i + 2u < len) {
            uint32_t cp = ((uint32_t)(b & 0x0Fu) << 12) |
                          ((uint32_t)(data[i + 1u] & 0x3Fu) << 6) |
                          (data[i + 2u] & 0x3Fu);
            if ((cp >= 0x4E00u && cp <= 0x9FFFu) ||
                (cp >= 0x3040u && cp <= 0x30FFu)) cjk++;
            else if (cp >= 0x0600u && cp <= 0x06FFu) arab++;
            else other++;
            i += 3u;
        } else {
            other++;
            i++;
        }
    }
    const char *lang = "en";
    if (cyr > latin && cyr >= cjk && cyr >= arab) lang = "ru";
    else if (cjk > latin) lang = "zh";
    else if (arab > latin) lang = "ar";
    else if (latin == 0u) lang = "und";
    if (out && WUBU_INGEST_LANG_MAX > 0u) {
        size_t n = strlen(lang);
        if (n >= WUBU_INGEST_LANG_MAX) n = WUBU_INGEST_LANG_MAX - 1u;
        memcpy(out, lang, n);
        out[n] = '\0';
    }
    return out ? out : lang;
}

double wubu_ingest_quality_score(const uint8_t *data, size_t len)
{
    if (!data || len == 0u) return 0.0;
    size_t printable = 0, alnum = 0, spaces = 0;
    size_t distinct = 0;
    uint32_t seen[256 / 32];
    memset(seen, 0, sizeof(seen));
    for (size_t i = 0; i < len; i++) {
        uint8_t b = data[i];
        if (b >= 0x20u && b < 0x7Fu) printable++;
        if (isalnum((unsigned char)b)) alnum++;
        if (b == ' ' || b == '\n' || b == '\t') spaces++;
        if (b < 255u) {
            uint32_t bit = 1u << (b & 31u);
            if (!(seen[b >> 5] & bit)) {
                seen[b >> 5] |= bit;
                distinct++;
            }
        }
    }
    double n = (double)len;
    double printable_ratio = (double)printable / n;
    double alnum_ratio = (double)alnum / n;
    double diversity = (double)distinct / 128.0;
    if (diversity > 1.0) diversity = 1.0;
    double length_term = n >= 200.0 ? 1.0 : (n / 200.0);
    double score = 0.45 * printable_ratio + 0.25 * alnum_ratio +
                   0.20 * diversity + 0.10 * length_term;
    if (spaces == 0u && len > 200u) score *= 0.6;
    if (score < 0.0) score = 0.0;
    if (score > 1.0) score = 1.0;
    return score;
}

/* ------------------------------------------------------------------------- */
/* MinHash near-duplicate detector                                            */
/* ------------------------------------------------------------------------- */
#define WUBU_INGEST_MINHASH_PERM 8u
#define WUBU_INGEST_SHINGLE      3u

struct WuBuIngestDedup {
    size_t   capacity;
    double   threshold;
    size_t   count;
    size_t   cursor;
    uint64_t *sigs; /* capacity * WUBU_INGEST_MINHASH_PERM */
};

static uint64_t fnv1a64_seeded(const uint8_t *data, size_t len, uint64_t seed)
{
    uint64_t h = 1469598103934665603ULL ^ seed;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void minhash_signature(const uint8_t *data, size_t len, uint64_t out[WUBU_INGEST_MINHASH_PERM])
{
    for (size_t p = 0; p < WUBU_INGEST_MINHASH_PERM; p++) out[p] = UINT64_MAX;
    if (!data || len == 0u) return;
    size_t shingle = WUBU_INGEST_SHINGLE;
    if (len <= shingle) {
        for (size_t p = 0; p < WUBU_INGEST_MINHASH_PERM; p++) {
            out[p] = fnv1a64_seeded(data, len, 0x9E3779B97F4A7C15ULL * (p + 1u));
        }
        return;
    }
    for (size_t i = 0; i + shingle <= len; i++) {
        for (size_t p = 0; p < WUBU_INGEST_MINHASH_PERM; p++) {
            uint64_t h = fnv1a64_seeded(data + i, shingle,
                                        0x9E3779B97F4A7C15ULL * (p + 1u));
            if (h < out[p]) out[p] = h;
        }
    }
}

WuBuIngestDedup *wubu_ingest_dedup_new(size_t capacity, double jaccard_threshold)
{
    if (capacity == 0u) capacity = 1u;
    WuBuIngestDedup *d = (WuBuIngestDedup *)calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->sigs = (uint64_t *)calloc(capacity * WUBU_INGEST_MINHASH_PERM, sizeof(uint64_t));
    if (!d->sigs) {
        free(d);
        return NULL;
    }
    d->capacity = capacity;
    d->threshold = jaccard_threshold <= 0.0 ? 0.85 : jaccard_threshold;
    return d;
}

void wubu_ingest_dedup_free(WuBuIngestDedup *d)
{
    if (!d) return;
    free(d->sigs);
    free(d);
}

bool wubu_ingest_dedup_is_dup(WuBuIngestDedup *d, const uint8_t *data,
                              size_t len, double *jaccard_out)
{
    if (!d) return false;
    uint64_t sig[WUBU_INGEST_MINHASH_PERM];
    minhash_signature(data, len, sig);
    double best = 0.0;
    for (size_t i = 0; i < d->count; i++) {
        size_t matches = 0;
        for (size_t p = 0; p < WUBU_INGEST_MINHASH_PERM; p++) {
            if (d->sigs[i * WUBU_INGEST_MINHASH_PERM + p] == sig[p]) matches++;
        }
        double jac = (double)matches / (double)WUBU_INGEST_MINHASH_PERM;
        if (jac > best) best = jac;
        if (jac >= d->threshold) {
            if (jaccard_out) *jaccard_out = jac;
            return true;
        }
    }
    if (jaccard_out) *jaccard_out = best;
    size_t slot = d->count < d->capacity ? d->count++ : d->cursor;
    d->cursor = (slot + 1u) % d->capacity;
    memcpy(d->sigs + slot * WUBU_INGEST_MINHASH_PERM, sig, sizeof(sig));
    return false;
}

void wubu_ingest_dedup_reset(WuBuIngestDedup *d)
{
    if (!d) return;
    d->count = 0;
    d->cursor = 0;
}

/* ------------------------------------------------------------------------- */
/* Policy                                                                     */
/* ------------------------------------------------------------------------- */
struct WuBuIngestPolicy {
    WuBuIngestConfig cfg;
    WuBuIngestDedup *dedup;
    uint64_t *decontam;
    size_t    decontam_count;
    size_t    decontam_cap;
};

void wubu_ingest_config_init(WuBuIngestConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_record_bytes = 32u << 20;
    cfg->queue_max_records = 64u;
    cfg->queue_max_bytes = 64u << 20;
    cfg->max_retries = 4;
    cfg->require_provenance = true;
    cfg->require_license = true;
    cfg->enable_pii = true;
    cfg->enable_decontam = true;
    cfg->enable_dedup = true;
    cfg->decontam_ngram = 13u;
    cfg->min_quality = 0.15;
    cfg->dedup_jaccard = 0.85;
    cfg->dedup_capacity = 4096u;
    snprintf(cfg->default_license, sizeof(cfg->default_license), "%s", "cc-by-4.0");
    cfg->allow_langs[0] = '\0';
    cfg->checkpoint_path[0] = '\0';
}

static int decontam_add_ngrams(WuBuIngestPolicy *p, const uint8_t *text, size_t len)
{
    if (!p || !text) return 0;
    size_t n = p->cfg.decontam_ngram ? p->cfg.decontam_ngram : 13u;
    if (len < n) return 0;
    size_t added = 0;
    for (size_t i = 0; i + n <= len; i++) {
        if (p->decontam_count >= p->decontam_cap) {
            size_t new_cap = p->decontam_cap ? p->decontam_cap * 2u : 1024u;
            uint64_t *grown = (uint64_t *)realloc(p->decontam, new_cap * sizeof(uint64_t));
            if (!grown) return 0;
            p->decontam = grown;
            p->decontam_cap = new_cap;
        }
        p->decontam[p->decontam_count++] = fnv1a64_seeded(text + i, n, 0u);
        added++;
    }
    return (int)added;
}

WuBuIngestPolicy *wubu_ingest_policy_new(const WuBuIngestConfig *cfg)
{
    WuBuIngestPolicy *p = (WuBuIngestPolicy *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    if (cfg) p->cfg = *cfg;
    else wubu_ingest_config_init(&p->cfg);
    if (p->cfg.enable_dedup) {
        p->dedup = wubu_ingest_dedup_new(
            p->cfg.dedup_capacity ? p->cfg.dedup_capacity : 1u,
            p->cfg.dedup_jaccard);
        if (!p->dedup) {
            free(p);
            return NULL;
        }
    }
    return p;
}

void wubu_ingest_policy_free(WuBuIngestPolicy *p)
{
    if (!p) return;
    wubu_ingest_dedup_free(p->dedup);
    free(p->decontam);
    free(p);
}

int wubu_ingest_policy_add_decontam_text(WuBuIngestPolicy *p,
                                         const uint8_t *text, size_t len)
{
    if (!p || !text) return -1;
    return decontam_add_ngrams(p, text, len);
}

int wubu_ingest_policy_add_val_file(WuBuIngestPolicy *p, const char *path)
{
    if (!p || !path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    char buf[8192];
    size_t n;
    int total = 0;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0u) {
        total += decontam_add_ngrams(p, (const uint8_t *)buf, n);
    }
    fclose(fp);
    return total;
}

static bool license_is_permissive(const char *license)
{
    if (!license || !license[0]) return false;
    char lower[WUBU_INGEST_LICENSE_MAX];
    size_t n = strlen(license);
    if (n >= sizeof(lower)) n = sizeof(lower) - 1u;
    for (size_t i = 0; i < n; i++) lower[i] = (char)tolower((unsigned char)license[i]);
    lower[n] = '\0';
    static const char *const deny[] = {
        "gpl", "agpl", "lgpl", "non-commercial", "noncommercial", "nc-",
        "proprietary", "restricted", "eula", "unknown", "gated", "all rights"
    };
    for (size_t i = 0; i < sizeof(deny) / sizeof(deny[0]); i++) {
        if (strstr(lower, deny[i])) return false;
    }
    static const char *const allow[] = {
        "mit", "apache", "bsd", "cc0", "cc-by", "public domain",
        "public-domain", "odc", "openrail", "cdla", "open"
    };
    for (size_t i = 0; i < sizeof(allow) / sizeof(allow[0]); i++) {
        if (strstr(lower, allow[i])) return true;
    }
    return false;
}

static bool lang_allowed(const char *allow_langs, const char *lang)
{
    if (!allow_langs || !allow_langs[0]) return true;
    const char *p = allow_langs;
    size_t llen = strlen(lang);
    while (*p) {
        while (*p == ',' || *p == ' ') p++;
        if (!*p) break;
        const char *end = p;
        while (*end && *end != ',') end++;
        size_t n = (size_t)(end - p);
        while (n > 0u && p[n - 1u] == ' ') n--;
        if (n == llen && strncmp(p, lang, n) == 0) return true;
        p = end;
    }
    return false;
}

static bool is_email_char(char c)
{
    return isalnum((unsigned char)c) || c == '@' || c == '.' || c == '_' ||
           c == '-' || c == '+';
}

static size_t pii_scrub_text(uint8_t *buf, size_t len, uint64_t *redactions)
{
    size_t out = 0;
    size_t i = 0;
    while (i < len) {
        /* Email: local@domain.tld */
        size_t at = i;
        while (at < len && (isalnum((unsigned char)buf[at]) || buf[at] == '.' ||
                            buf[at] == '_' || buf[at] == '-' || buf[at] == '+')) at++;
        if (at > i && at < len && buf[at] == '@') {
            size_t end = at + 1u;
            while (end < len && is_email_char((char)buf[end])) end++;
            bool has_dot = false;
            for (size_t k = at + 1u; k < end; k++) {
                if (buf[k] == '.') has_dot = true;
            }
            if (has_dot && end - at >= 4u) {
                static const char tag[] = "[EMAIL]";
                memcpy(buf + out, tag, sizeof(tag) - 1u);
                out += sizeof(tag) - 1u;
                if (redactions) (*redactions)++;
                i = end;
                continue;
            }
        }
        /* Phone: 7..15 digits with optional +, spaces, dashes, parens */
        size_t dstart = i;
        size_t digits = 0;
        size_t last_digit_end = i;
        size_t j = i;
        if (j < len && memcmp(buf + j, "+", 1u) == 0) j++;
        while (j < len) {
            char c = (char)buf[j];
            if (isdigit((unsigned char)c)) {
                digits++;
                j++;
                last_digit_end = j;
            } else if (c == ' ' || c == '-' || c == '(' || c == ')') {
                j++;
            } else {
                break;
            }
        }
        if (digits >= 7u && digits <= 15u && last_digit_end > dstart &&
            (dstart == 0u || !isalnum((unsigned char)buf[dstart - 1u])) &&
            (last_digit_end == len ||
             !isalnum((unsigned char)buf[last_digit_end]))) {
            static const char tag[] = "[PHONE]";
            memcpy(buf + out, tag, sizeof(tag) - 1u);
            out += sizeof(tag) - 1u;
            if (redactions) (*redactions)++;
            i = j;
            continue;
        }
        buf[out++] = buf[i++];
    }
    return out;
}

static bool has_decontam_ngram(const WuBuIngestPolicy *p,
                               const uint8_t *text, size_t len)
{
    if (!p || p->decontam_count == 0u) return false;
    size_t n = p->cfg.decontam_ngram ? p->cfg.decontam_ngram : 13u;
    if (len < n) return false;
    for (size_t i = 0; i + n <= len; i++) {
        uint64_t h = fnv1a64_seeded(text + i, n, 0u);
        /* Linear scan is fine for bounded val sets; callers can split files. */
        for (size_t k = 0; k < p->decontam_count; k++) {
            if (p->decontam[k] == h) return true;
        }
    }
    return false;
}

int wubu_ingest_policy_apply(WuBuIngestPolicy *p, WuBuIngestRecord *rec,
                             WuBuIngestStats *stats)
{
    if (!p || !rec) return 0;
    if (stats) {
        stats->records_in++;
        stats->bytes_in += rec->payload_len;
    }
    if (rec->payload_len == 0u || !rec->payload) {
        if (stats) stats->rejected_empty++;
        return 0;
    }
    if (rec->payload_len > p->cfg.max_record_bytes && p->cfg.max_record_bytes > 0u) {
        if (stats) stats->rejected_oversize++;
        return 0;
    }
    if (p->cfg.require_provenance) {
        if (!rec->has_provenance) {
            if (stats) stats->rejected_missing_provenance++;
            return 0;
        }
        uint8_t digest[32];
        wubu_ingest_sha256(rec->payload, rec->payload_len, digest);
        if (memcmp(digest, rec->provenance, 32u) != 0) {
            if (stats) stats->rejected_bad_provenance++;
            return 0;
        }
    }
    if (!rec->license[0] && p->cfg.default_license[0]) {
        snprintf(rec->license, sizeof(rec->license), "%s", p->cfg.default_license);
    }
    if (p->cfg.require_license && !license_is_permissive(rec->license)) {
        if (stats) stats->rejected_license++;
        return 0;
    }
    bool is_text = rec->modality == WUBU_INGEST_MOD_TEXT;
    if (p->cfg.enable_pii && is_text) {
        uint64_t redactions = 0;
        size_t new_len = pii_scrub_text(rec->payload, rec->payload_len, &redactions);
        rec->payload_len = new_len;
        rec->payload[new_len] = '\0';
        if (stats && redactions) stats->pii_redactions += redactions;
        wubu_ingest_sha256(rec->payload, rec->payload_len, rec->provenance);
    }
    if (is_text) {
        wubu_ingest_lang_id(rec->payload, rec->payload_len, rec->lang);
        if (!lang_allowed(p->cfg.allow_langs, rec->lang)) {
            if (stats) stats->rejected_lang++;
            return 0;
        }
        rec->quality = wubu_ingest_quality_score(rec->payload, rec->payload_len);
        if (rec->quality < p->cfg.min_quality) {
            if (stats) stats->rejected_quality++;
            return 0;
        }
        if (p->cfg.enable_decontam && has_decontam_ngram(p, rec->payload, rec->payload_len)) {
            if (stats) stats->rejected_decontam++;
            return 0;
        }
        if (p->cfg.enable_dedup && p->dedup) {
            double jac = 0.0;
            if (wubu_ingest_dedup_is_dup(p->dedup, rec->payload, rec->payload_len, &jac)) {
                if (stats) stats->rejected_dup++;
                return 0;
            }
        }
    }
    if (stats) {
        stats->records_out++;
        stats->bytes_out += rec->payload_len;
    }
    return 1;
}

/* ------------------------------------------------------------------------- */
/* Bounded blocking queue (backpressure)                                      */
/* ------------------------------------------------------------------------- */
struct WuBuIngestQueue {
    pthread_mutex_t lock;
    pthread_cond_t  not_empty;
    pthread_cond_t  not_full;
    WuBuIngestRecord *slots;
    size_t cap;
    size_t head;
    size_t tail;
    size_t count;
    size_t max_bytes;
    size_t bytes;
    bool   closed;
};

WuBuIngestQueue *wubu_ingest_queue_new(size_t max_records, size_t max_bytes)
{
    if (max_records == 0u) max_records = 1u;
    WuBuIngestQueue *q = (WuBuIngestQueue *)calloc(1, sizeof(*q));
    if (!q) return NULL;
    q->slots = (WuBuIngestRecord *)calloc(max_records, sizeof(WuBuIngestRecord));
    if (!q->slots) {
        free(q);
        return NULL;
    }
    q->cap = max_records;
    q->max_bytes = max_bytes;
    pthread_mutex_init(&q->lock, NULL);
    pthread_cond_init(&q->not_empty, NULL);
    pthread_cond_init(&q->not_full, NULL);
    return q;
}

void wubu_ingest_queue_free(WuBuIngestQueue *q)
{
    if (!q) return;
    for (size_t i = 0; i < q->cap; i++) wubu_ingest_record_free(&q->slots[i]);
    pthread_mutex_destroy(&q->lock);
    pthread_cond_destroy(&q->not_empty);
    pthread_cond_destroy(&q->not_full);
    free(q->slots);
    free(q);
}

int wubu_ingest_queue_push(WuBuIngestQueue *q, WuBuIngestRecord *rec)
{
    if (!q || !rec) return -1;
    pthread_mutex_lock(&q->lock);
    while (!q->closed &&
           (q->count >= q->cap ||
            (q->max_bytes > 0u && q->count > 0u && q->bytes + rec->payload_len > q->max_bytes))) {
        pthread_cond_wait(&q->not_full, &q->lock);
    }
    if (q->closed) {
        pthread_mutex_unlock(&q->lock);
        return -1;
    }
    q->slots[q->tail] = *rec;
    q->tail = (q->tail + 1u) % q->cap;
    q->count++;
    q->bytes += rec->payload_len;
    /* ownership transferred to the queue */
    rec->payload = NULL;
    rec->metadata = NULL;
    rec->payload_len = 0;
    rec->metadata_len = 0;
    pthread_cond_signal(&q->not_empty);
    pthread_mutex_unlock(&q->lock);
    return 0;
}

int wubu_ingest_queue_pop(WuBuIngestQueue *q, WuBuIngestRecord *out)
{
    if (!q || !out) return 0;
    pthread_mutex_lock(&q->lock);
    while (q->count == 0u && !q->closed) {
        pthread_cond_wait(&q->not_empty, &q->lock);
    }
    if (q->count == 0u) {
        pthread_mutex_unlock(&q->lock);
        return 0;
    }
    *out = q->slots[q->head];
    memset(&q->slots[q->head], 0, sizeof(WuBuIngestRecord));
    q->head = (q->head + 1u) % q->cap;
    q->count--;
    if (q->bytes >= out->payload_len) q->bytes -= out->payload_len;
    else q->bytes = 0;
    pthread_cond_signal(&q->not_full);
    pthread_mutex_unlock(&q->lock);
    return 1;
}

void wubu_ingest_queue_close(WuBuIngestQueue *q)
{
    if (!q) return;
    pthread_mutex_lock(&q->lock);
    q->closed = true;
    pthread_cond_broadcast(&q->not_empty);
    pthread_cond_broadcast(&q->not_full);
    pthread_mutex_unlock(&q->lock);
}

size_t wubu_ingest_queue_len(WuBuIngestQueue *q)
{
    if (!q) return 0;
    pthread_mutex_lock(&q->lock);
    size_t n = q->count;
    pthread_mutex_unlock(&q->lock);
    return n;
}

size_t wubu_ingest_queue_bytes(WuBuIngestQueue *q)
{
    if (!q) return 0;
    pthread_mutex_lock(&q->lock);
    size_t n = q->bytes;
    pthread_mutex_unlock(&q->lock);
    return n;
}

/* ------------------------------------------------------------------------- */
/* Per-source resumable checkpoints                                           */
/* ------------------------------------------------------------------------- */
int wubu_ingest_checkpoint_load(const char *path, const char *source_id,
                                WuBuIngestCheckpoint *out)
{
    if (!path || !source_id || !out) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    char line[1024];
    int found = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#') continue;
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        if (strcmp(line, source_id) != 0) continue;
        unsigned long long offset = 0, seq = 0, bytes = 0, rejects = 0;
        if (sscanf(tab + 1, "%llu\t%llu\t%llu\t%llu",
                   &offset, &seq, &bytes, &rejects) == 4) {
            memset(out, 0, sizeof(*out));
            snprintf(out->source_id, sizeof(out->source_id), "%s", source_id);
            out->offset = (uint64_t)offset;
            out->seq = (uint64_t)seq;
            out->bytes = (uint64_t)bytes;
            out->rejects = (uint64_t)rejects;
            found = 1;
            break;
        }
    }
    fclose(fp);
    return found;
}

int wubu_ingest_checkpoint_save(const char *path,
                                const WuBuIngestCheckpoint *cp)
{
    if (!path || !cp) return -1;
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -1;
    fprintf(fp, "# wubu-ingest-checkpoint\n");
    fprintf(fp, "%s\t%llu\t%llu\t%llu\t%llu\n",
            cp->source_id,
            (unsigned long long)cp->offset,
            (unsigned long long)cp->seq,
            (unsigned long long)cp->bytes,
            (unsigned long long)cp->rejects);
    if (fclose(fp) != 0) {
        remove(tmp);
        return -1;
    }
    return rename(tmp, path) == 0 ? 0 : -1;
}

/* ------------------------------------------------------------------------- */
/* Local streaming adapters                                                   */
/* ------------------------------------------------------------------------- */
typedef enum {
    ADAPTER_TEXT = 0,
    ADAPTER_CSV,
    ADAPTER_JSONL,
    ADAPTER_HTML
} IngestAdapterKind;

struct WuBuIngestSource {
    IngestAdapterKind kind;
    FILE    *fp;
    char     source_id[WUBU_INGEST_SOURCE_MAX];
    uint64_t offset;
    uint64_t seq;
    uint64_t bytes_read;
    WuBuIngestConfig cfg;
    char     delim;
    bool     header;
    char    *header_line;
    bool     in_script;
};

static const char *adapter_name(IngestAdapterKind kind)
{
    switch (kind) {
    case ADAPTER_TEXT:  return "text";
    case ADAPTER_CSV:   return "csv";
    case ADAPTER_JSONL: return "jsonl";
    case ADAPTER_HTML:  return "html";
    }
    return "unknown";
}

static void source_apply_checkpoint(WuBuIngestSource *src)
{
    if (!src || !src->fp || src->cfg.checkpoint_path[0] == '\0') return;
    WuBuIngestCheckpoint cp;
    memset(&cp, 0, sizeof(cp));
    if (wubu_ingest_checkpoint_load(src->cfg.checkpoint_path, src->source_id, &cp) != 1) {
        return;
    }
    if (fseeko(src->fp, (off_t)cp.offset, SEEK_SET) != 0) return;
    src->offset = cp.offset;
    src->seq = cp.seq;
    src->bytes_read = cp.bytes;
}

static void source_save_checkpoint(const WuBuIngestSource *src)
{
    if (!src || src->cfg.checkpoint_path[0] == '\0') return;
    WuBuIngestCheckpoint cp;
    memset(&cp, 0, sizeof(cp));
    snprintf(cp.source_id, sizeof(cp.source_id), "%s", src->source_id);
    cp.offset = src->offset;
    cp.seq = src->seq;
    cp.bytes = src->bytes_read;
    cp.rejects = 0;
    (void)wubu_ingest_checkpoint_save(src->cfg.checkpoint_path, &cp);
}

static WuBuIngestSource *source_open_common(const char *path,
                                            IngestAdapterKind kind,
                                            const WuBuIngestConfig *cfg)
{
    if (!path) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    WuBuIngestSource *src = (WuBuIngestSource *)calloc(1, sizeof(*src));
    if (!src) {
        fclose(fp);
        return NULL;
    }
    src->kind = kind;
    src->fp = fp;
    src->delim = ',';
    if (cfg) src->cfg = *cfg;
    else wubu_ingest_config_init(&src->cfg);
    snprintf(src->source_id, sizeof(src->source_id), "%s", path);
    return src;
}

WuBuIngestSource *wubu_ingest_source_text_open(const char *path,
                                               const WuBuIngestConfig *cfg)
{
    WuBuIngestSource *src = source_open_common(path, ADAPTER_TEXT, cfg);
    if (src) source_apply_checkpoint(src);
    return src;
}

WuBuIngestSource *wubu_ingest_source_csv_open(const char *path, char delim,
                                              bool header,
                                              const WuBuIngestConfig *cfg)
{
    WuBuIngestSource *src = source_open_common(path, ADAPTER_CSV, cfg);
    if (!src) return NULL;
    src->delim = delim ? delim : ',';
    src->header = header;
    if (header) {
        src->header_line = (char *)malloc(1u << 20);
        if (src->header_line) {
            if (!fgets(src->header_line, 1 << 20, src->fp)) {
                src->header_line[0] = '\0';
            } else {
                size_t n = strlen(src->header_line);
                while (n > 0u && (src->header_line[n - 1u] == '\n' ||
                                  src->header_line[n - 1u] == '\r')) {
                    src->header_line[--n] = '\0';
                }
                src->offset += n;
            }
        }
    }
    source_apply_checkpoint(src);
    return src;
}

WuBuIngestSource *wubu_ingest_source_jsonl_open(const char *path,
                                                const WuBuIngestConfig *cfg)
{
    WuBuIngestSource *src = source_open_common(path, ADAPTER_JSONL, cfg);
    if (src) source_apply_checkpoint(src);
    return src;
}

WuBuIngestSource *wubu_ingest_source_html_open(const char *path,
                                               const WuBuIngestConfig *cfg)
{
    WuBuIngestSource *src = source_open_common(path, ADAPTER_HTML, cfg);
    if (src) source_apply_checkpoint(src);
    return src;
}

const char *wubu_ingest_source_adapter(const WuBuIngestSource *src)
{
    if (!src) return "unknown";
    return adapter_name(src->kind);
}

static int read_line(FILE *fp, char **buf, size_t *cap)
{
    if (!*buf) {
        *cap = 4096u;
        *buf = (char *)malloc(*cap);
        if (!*buf) return -1;
    }
    size_t used = 0;
    int c;
    while ((c = fgetc(fp)) != EOF) {
        if (used + 2u >= *cap) {
            size_t new_cap = *cap * 2u;
            char *grown = (char *)realloc(*buf, new_cap);
            if (!grown) return -1;
            *buf = grown;
            *cap = new_cap;
        }
        (*buf)[used++] = (char)c;
        if (c == '\n') break;
    }
    if (used == 0u) return 0;
    (*buf)[used] = '\0';
    return 1;
}

static void strip_eol(char *line)
{
    size_t n = strlen(line);
    while (n > 0u && (line[n - 1u] == '\n' || line[n - 1u] == '\r')) {
        line[--n] = '\0';
    }
}

static bool fill_record(WuBuIngestSource *src, WuBuIngestRecord *out,
                        const uint8_t *payload, size_t len, const char *metadata,
                        WuBuIngestModality modality)
{
    memset(out, 0, sizeof(*out));
    out->modality = modality;
    out->payload = (uint8_t *)malloc(len + 1u);
    if (!out->payload) return false;
    if (len > 0u) memcpy(out->payload, payload, len);
    out->payload[len] = '\0';
    out->payload_len = len;
    if (metadata) {
        out->metadata = strdup(metadata);
        if (!out->metadata) {
            wubu_ingest_record_free(out);
            return false;
        }
        out->metadata_len = strlen(out->metadata);
    }
    wubu_ingest_sha256(out->payload, len, out->provenance);
    out->has_provenance = true;
    snprintf(out->source_id, sizeof(out->source_id), "%s", src->source_id);
    snprintf(out->license, sizeof(out->license), "%s", src->cfg.default_license);
    out->offset = src->offset;
    out->seq = src->seq++;
    return true;
}

static size_t html_strip(char *line, bool *in_script)
{
    size_t out = 0;
    size_t i = 0;
    size_t n = strlen(line);
    while (i < n) {
        if (line[i] == '<') {
            if (strncmp(line + i, "<script", 7u) == 0) *in_script = true;
            else if (strncmp(line + i, "<style", 6u) == 0) *in_script = true;
            else if (strncmp(line + i, "</script", 8u) == 0) *in_script = false;
            else if (strncmp(line + i, "</style", 7u) == 0) *in_script = false;
            while (i < n && line[i] != '>') i++;
            if (i < n) i++;
            line[out++] = ' ';
            continue;
        }
        if (!*in_script) {
            char c = line[i];
            if (c == '\t' || c == '\r' || c == '\n') c = ' ';
            if (!(c == ' ' && out > 0u && line[out - 1u] == ' ')) {
                line[out++] = c;
            }
        }
        i++;
    }
    line[out] = '\0';
    return out;
}

int wubu_ingest_source_next(WuBuIngestSource *src, WuBuIngestRecord *out)
{
    if (!src || !out || !src->fp) return 0;
    char *line = NULL;
    size_t cap = 0;
    int rc = 0;
    for (;;) {
        int got = read_line(src->fp, &line, &cap);
        if (got <= 0) {
            rc = got;
            break;
        }
        size_t raw_len = strlen(line);
        src->offset += raw_len;
        src->bytes_read += raw_len;
        strip_eol(line);
        if (line[0] == '\0') continue;
        if (src->kind == ADAPTER_TEXT) {
            if (fill_record(src, out, (const uint8_t *)line, strlen(line),
                            "{\"column\":\"text\"}", WUBU_INGEST_MOD_TEXT)) {
                rc = 1;
                break;
            }
            rc = -1;
            break;
        }
        if (src->kind == ADAPTER_JSONL) {
            char text_field[4096];
            const char *payload = line;
            size_t plen = strlen(line);
            if (wubu_ingest_meta_get_string(line, "text", text_field,
                                            sizeof(text_field)) && text_field[0]) {
                payload = text_field;
                plen = strlen(text_field);
            }
            if (fill_record(src, out, (const uint8_t *)payload, plen, line,
                            WUBU_INGEST_MOD_TEXT)) {
                rc = 1;
                break;
            }
            rc = -1;
            break;
        }
        if (src->kind == ADAPTER_CSV) {
            /* Emit the row as text; metadata carries the header-mapped row. */
            if (fill_record(src, out, (const uint8_t *)line, strlen(line),
                            src->header_line ? src->header_line : "{\"format\":\"csv\"}",
                            WUBU_INGEST_MOD_TEXT)) {
                rc = 1;
                break;
            }
            rc = -1;
            break;
        }
        if (src->kind == ADAPTER_HTML) {
            size_t len = html_strip(line, &src->in_script);
            if (len == 0u) continue;
            if (fill_record(src, out, (const uint8_t *)line, len,
                            "{\"adapter\":\"html\"}", WUBU_INGEST_MOD_TEXT)) {
                rc = 1;
                break;
            }
            rc = -1;
            break;
        }
    }
    free(line);
    if (rc == 1) source_save_checkpoint(src);
    return rc;
}

void wubu_ingest_source_close(WuBuIngestSource *src)
{
    if (!src) return;
    source_save_checkpoint(src);
    if (src->fp) fclose(src->fp);
    free(src->header_line);
    free(src);
}

/* ------------------------------------------------------------------------- */
/* WIBF frames (shim <-> C core)                                              */
/* ------------------------------------------------------------------------- */
static void put_u16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint16_t get_u16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int wubu_ingest_frame_write(FILE *out, const WuBuIngestRecord *rec)
{
    if (!out || !rec) return -1;
    if (rec->payload_len > 0xFFFFFFFFu || rec->metadata_len > 0xFFFFFFFFu) return -1;
    uint8_t hdr[WUBU_INGEST_FRAME_HDR_BYTES];
    memset(hdr, 0, sizeof(hdr));
    put_u32(hdr + 0, WUBU_INGEST_FRAME_MAGIC);
    put_u32(hdr + 4, WUBU_INGEST_FRAME_VER);
    put_u32(hdr + 8, (uint32_t)rec->modality);
    put_u32(hdr + 12, rec->has_provenance ? WUBU_INGEST_FRAME_FLAG_PROVENANCE : 0u);
    put_u32(hdr + 16, (uint32_t)rec->payload_len);
    put_u32(hdr + 20, (uint32_t)rec->metadata_len);
    put_u32(hdr + 24, (uint32_t)(rec->offset & 0xFFFFFFFFu));
    put_u32(hdr + 28, (uint32_t)(rec->seq & 0xFFFFFFFFu));
    put_u16(hdr + 32, rec->width > 65535u ? 65535u : (uint16_t)rec->width);
    put_u16(hdr + 34, rec->height > 65535u ? 65535u : (uint16_t)rec->height);
    put_u16(hdr + 36, rec->n_frames > 65535u ? 65535u : (uint16_t)rec->n_frames);
    put_u16(hdr + 38, rec->sample_rate > 65535u ? 65535u : (uint16_t)rec->sample_rate);
    size_t slen = strnlen(rec->source_id, sizeof(rec->source_id) - 1u);
    size_t llen = strnlen(rec->license, sizeof(rec->license) - 1u);
    size_t glen = strnlen(rec->lang, sizeof(rec->lang) - 1u);
    hdr[40] = (uint8_t)slen;
    hdr[41] = (uint8_t)llen;
    hdr[42] = (uint8_t)glen;
    if (rec->has_provenance) memcpy(hdr + 52, rec->provenance, 32u);
    if (fwrite(hdr, 1, sizeof(hdr), out) != sizeof(hdr)) return -1;
    if (rec->metadata_len > 0u && rec->metadata &&
        fwrite(rec->metadata, 1, rec->metadata_len, out) != rec->metadata_len) return -1;
    if (slen > 0u && fwrite(rec->source_id, 1, slen, out) != slen) return -1;
    if (llen > 0u && fwrite(rec->license, 1, llen, out) != llen) return -1;
    if (glen > 0u && fwrite(rec->lang, 1, glen, out) != glen) return -1;
    if (rec->payload_len > 0u && rec->payload &&
        fwrite(rec->payload, 1, rec->payload_len, out) != rec->payload_len) return -1;
    return 0;
}

int wubu_ingest_frame_read(FILE *in, WuBuIngestRecord *rec)
{
    if (!in || !rec) return -1;
    uint8_t hdr[WUBU_INGEST_FRAME_HDR_BYTES];
    size_t got = fread(hdr, 1, sizeof(hdr), in);
    if (got == 0u) return 0;
    if (got != sizeof(hdr)) return -1;
    if (get_u32(hdr + 0) != WUBU_INGEST_FRAME_MAGIC) return -1;
    if (get_u32(hdr + 4) != WUBU_INGEST_FRAME_VER) return -1;
    uint32_t modality = get_u32(hdr + 8);
    uint32_t flags = get_u32(hdr + 12);
    uint32_t plen = get_u32(hdr + 16);
    uint32_t mlen = get_u32(hdr + 20);
    size_t slen = hdr[40], llen = hdr[41], glen = hdr[42];
    if (plen > (1u << 30) || mlen > (1u << 30)) return -1;
    if (slen >= sizeof(rec->source_id) || llen >= sizeof(rec->license) ||
        glen >= sizeof(rec->lang)) return -1;
    memset(rec, 0, sizeof(*rec));
    rec->modality = (WuBuIngestModality)modality;
    rec->offset = get_u32(hdr + 24);
    rec->seq = get_u32(hdr + 28);
    rec->width = get_u16(hdr + 32);
    rec->height = get_u16(hdr + 34);
    rec->n_frames = get_u16(hdr + 36);
    rec->sample_rate = get_u16(hdr + 38);
    if (flags & WUBU_INGEST_FRAME_FLAG_PROVENANCE) {
        memcpy(rec->provenance, hdr + 52, 32u);
        rec->has_provenance = true;
    } else {
        rec->has_provenance = false;
    }
    if (mlen > 0u) {
        rec->metadata = (char *)malloc((size_t)mlen + 1u);
        if (!rec->metadata) return -1;
        if (fread(rec->metadata, 1, mlen, in) != mlen) {
            wubu_ingest_record_free(rec);
            return -1;
        }
        rec->metadata[mlen] = '\0';
        rec->metadata_len = mlen;
    }
    if (slen > 0u) {
        if (fread(rec->source_id, 1, slen, in) != slen) {
            wubu_ingest_record_free(rec);
            return -1;
        }
        rec->source_id[slen] = '\0';
    }
    if (llen > 0u) {
        if (fread(rec->license, 1, llen, in) != llen) {
            wubu_ingest_record_free(rec);
            return -1;
        }
        rec->license[llen] = '\0';
    }
    if (glen > 0u) {
        if (fread(rec->lang, 1, glen, in) != glen) {
            wubu_ingest_record_free(rec);
            return -1;
        }
        rec->lang[glen] = '\0';
    }
    if (plen > 0u) {
        rec->payload = (uint8_t *)malloc((size_t)plen + 1u);
        if (!rec->payload) {
            wubu_ingest_record_free(rec);
            return -1;
        }
        if (fread(rec->payload, 1, plen, in) != plen) {
            wubu_ingest_record_free(rec);
            return -1;
        }
        rec->payload[plen] = '\0';
        rec->payload_len = plen;
    }
    return 1;
}

/* ------------------------------------------------------------------------- */
/* Stats JSON                                                                 */
/* ------------------------------------------------------------------------- */
int wubu_ingest_stats_json(const WuBuIngestStats *stats, const char *source_id,
                           char *out, size_t out_cap)
{
    if (!stats || !out || out_cap == 0u) return -1;
    int n = snprintf(
        out, out_cap,
        "{\"source\":\"%s\",\"records_in\":%llu,\"records_out\":%llu,"
        "\"bytes_in\":%llu,\"bytes_out\":%llu,\"rejected_missing_provenance\":%llu,"
        "\"rejected_bad_provenance\":%llu,\"rejected_license\":%llu,"
        "\"rejected_empty\":%llu,\"rejected_oversize\":%llu,"
        "\"rejected_decontam\":%llu,\"rejected_dup\":%llu,"
        "\"rejected_quality\":%llu,\"rejected_lang\":%llu,"
        "\"pii_redactions\":%llu,\"retries\":%llu,\"errors\":%llu,"
        "\"elapsed_s\":%.6f}\n",
        source_id ? source_id : "",
        (unsigned long long)stats->records_in,
        (unsigned long long)stats->records_out,
        (unsigned long long)stats->bytes_in,
        (unsigned long long)stats->bytes_out,
        (unsigned long long)stats->rejected_missing_provenance,
        (unsigned long long)stats->rejected_bad_provenance,
        (unsigned long long)stats->rejected_license,
        (unsigned long long)stats->rejected_empty,
        (unsigned long long)stats->rejected_oversize,
        (unsigned long long)stats->rejected_decontam,
        (unsigned long long)stats->rejected_dup,
        (unsigned long long)stats->rejected_quality,
        (unsigned long long)stats->rejected_lang,
        (unsigned long long)stats->pii_redactions,
        (unsigned long long)stats->retries,
        (unsigned long long)stats->errors,
        stats->elapsed_s);
    if (n < 0 || (size_t)n >= out_cap) return -1;
    return n;
}

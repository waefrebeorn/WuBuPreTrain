#define _POSIX_C_SOURCE 200809L

#include "wubu_curriculum.h"

#include <ctype.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ========================================================================== */
/* Small shared helpers                                                       */
/* ========================================================================== */

static double clampd(double x, double lo, double hi)
{
    if (!isfinite(x)) return lo;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static uint64_t mix64(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static int next_pow2_log2(uint32_t log2v, uint32_t *out_cap)
{
    if (log2v > 30u) return -1;
    uint32_t cap = 1u << log2v;
    if (cap == 0u) return -1;
    *out_cap = cap;
    return 0;
}

/*
 * Strict UTF-8 validation: rejects invalid lead/continuation bytes, overlong
 * forms, UTF-16 surrogate code points and code points above U+10FFFF.
 * Returns true only for a well-formed byte stream (empty is valid).
 */
static bool wubu_utf8_valid(const uint8_t *data, size_t len)
{
    if (!data) return len == 0u;
    size_t i = 0;
    while (i < len) {
        uint8_t c = data[i];
        if (c <= 0x7fu) {
            i += 1u;
            continue;
        }
        size_t need;
        uint8_t lo = 0x80u, hi = 0xbfu;
        if (c >= 0xc2u && c <= 0xdfu) {
            need = 1u;
        } else if (c >= 0xe0u && c <= 0xefu) {
            need = 2u;
            if (c == 0xe0u) lo = 0xa0u;
            else if (c == 0xedu) hi = 0x9fu;
        } else if (c >= 0xf0u && c <= 0xf4u) {
            need = 3u;
            if (c == 0xf0u) lo = 0x90u;
            else if (c == 0xf4u) hi = 0x8fu;
        } else {
            return false;
        }
        if (len - i < need + 1u) return false;
        if (data[i + 1u] < lo || data[i + 1u] > hi) return false;
        for (size_t k = 2u; k <= need; k++) {
            if (data[i + k] < 0x80u || data[i + k] > 0xbfu) return false;
        }
        i += need + 1u;
    }
    return true;
}

/* Standard reflected CRC32 (IEEE 802.3 polynomial), used to seal state files. */
static uint32_t wubu_crc32_update(uint32_t crc, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    if (!p) return crc;
    crc = ~crc;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (unsigned k = 0; k < 8u; k++) {
            uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xedb88320u & mask);
        }
    }
    return ~crc;
}

static uint32_t wubu_crc32(const void *data, size_t len)
{
    return wubu_crc32_update(0u, data, len);
}

/* Open-addressing uint64 set with evict-on-full policy (W2500-0838). */
static int oa_alloc(uint64_t **keys, uint8_t **used, uint32_t cap)
{
    *keys = (uint64_t *)calloc(cap, sizeof(uint64_t));
    *used = (uint8_t *)calloc(cap, sizeof(uint8_t));
    if (!*keys || !*used) {
        free(*keys);
        free(*used);
        *keys = NULL;
        *used = NULL;
        return -1;
    }
    return 0;
}

static bool oa_contains(const uint64_t *keys, const uint8_t *used,
                        uint32_t cap, uint64_t key)
{
    uint32_t mask = cap - 1u;
    uint32_t idx = (uint32_t)(key & mask);
    for (uint32_t probe = 0; probe < cap; probe++) {
        uint32_t at = (idx + probe) & mask;
        if (!used[at]) return false;
        if (keys[at] == key) return true;
    }
    return false;
}

static bool oa_insert(uint64_t *keys, uint8_t *used, uint32_t cap,
                      uint32_t *count, uint64_t key)
{
    uint32_t mask = cap - 1u;
    if (*count >= cap - (cap / 4u)) {
        memset(used, 0, cap);
        *count = 0;
    }
    uint32_t idx = (uint32_t)(key & mask);
    for (uint32_t probe = 0; probe < cap; probe++) {
        uint32_t at = (idx + probe) & mask;
        if (!used[at]) {
            used[at] = 1u;
            keys[at] = key;
            (*count)++;
            return true;
        }
        if (keys[at] == key) return false;
    }
    return false;
}

static char *read_text_file(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    size_t n = (size_t)sz;
    char *buf = (char *)malloc(n + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1u, n, fp);
    fclose(fp);
    if (got != n) { free(buf); return NULL; }
    buf[n] = '\0';
    if (out_len) *out_len = n;
    return buf;
}

static int write_bytes_atomic(const char *path, const void *data, size_t len)
{
    size_t plen = strlen(path);
    if (plen == 0 || plen + 8u > 1024u) return -1;
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return -2;
    if (len > 0 && fwrite(data, 1u, len, fp) != len) {
        fclose(fp);
        remove(tmp);
        return -3;
    }
    if (fclose(fp) != 0) {
        remove(tmp);
        return -4;
    }
    if (rename(tmp, path) != 0) {
        remove(tmp);
        return -5;
    }
    return 0;
}

/* ========================================================================== */
/* 1. Streaming xxHash64                                                      */
/* ========================================================================== */

#define WUBU_XXH_PRIME64_1 11400714785074694791ULL
#define WUBU_XXH_PRIME64_2 14029467366897019727ULL
#define WUBU_XXH_PRIME64_3  1609587929392839161ULL
#define WUBU_XXH_PRIME64_4  9650029242287828579ULL
#define WUBU_XXH_PRIME64_5  2870177450012600261ULL

static uint64_t xxh_round(uint64_t acc, uint64_t input)
{
    acc += input * WUBU_XXH_PRIME64_2;
    acc = (acc << 31) | (acc >> 33);
    acc *= WUBU_XXH_PRIME64_1;
    return acc;
}

static uint64_t xxh_merge(uint64_t acc, uint64_t val)
{
    acc ^= xxh_round(0, val);
    acc = acc * WUBU_XXH_PRIME64_1 + WUBU_XXH_PRIME64_4;
    return acc;
}

static uint64_t xxh_read64(const unsigned char *p)
{
    uint64_t v;
    memcpy(&v, p, sizeof(v));
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    v = __builtin_bswap64(v);
#endif
    return v;
}

static uint32_t xxh_read32(const unsigned char *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    v = __builtin_bswap32(v);
#endif
    return v;
}

void wubu_xxh64_init(WuBuXxHash64 *st, uint64_t seed)
{
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->seed = seed;
    st->v1 = seed + WUBU_XXH_PRIME64_1 + WUBU_XXH_PRIME64_2;
    st->v2 = seed + WUBU_XXH_PRIME64_2;
    st->v3 = seed;
    st->v4 = seed - WUBU_XXH_PRIME64_1;
}

void wubu_xxh64_update(WuBuXxHash64 *st, const void *data, size_t len)
{
    if (!st || (!data && len > 0)) return;
    const unsigned char *p = (const unsigned char *)data;
    st->total_len += (uint64_t)len;

    if (st->memsize + len < 32u) {
        if (len > 0) {
            memcpy(st->mem + st->memsize, p, len);
            st->memsize += len;
        }
        return;
    }

    size_t off = 0;
    if (st->memsize > 0) {
        size_t fill = 32u - st->memsize;
        memcpy(st->mem + st->memsize, p, fill);
        st->v1 = xxh_round(st->v1, xxh_read64(st->mem + 0));
        st->v2 = xxh_round(st->v2, xxh_read64(st->mem + 8));
        st->v3 = xxh_round(st->v3, xxh_read64(st->mem + 16));
        st->v4 = xxh_round(st->v4, xxh_read64(st->mem + 24));
        off += fill;
        st->memsize = 0;
    }

    while (off + 32u <= len) {
        st->v1 = xxh_round(st->v1, xxh_read64(p + off + 0));
        st->v2 = xxh_round(st->v2, xxh_read64(p + off + 8));
        st->v3 = xxh_round(st->v3, xxh_read64(p + off + 16));
        st->v4 = xxh_round(st->v4, xxh_read64(p + off + 24));
        off += 32u;
    }

    size_t rem = len - off;
    if (rem > 0) {
        memcpy(st->mem, p + off, rem);
        st->memsize = rem;
    }
}

uint64_t wubu_xxh64_digest(const WuBuXxHash64 *st)
{
    if (!st) return 0;
    uint64_t h64;
    if (st->total_len >= 32u) {
        h64 = (st->v1 << 1) | (st->v1 >> 63);
        h64 += (st->v2 << 7) | (st->v2 >> 57);
        h64 += (st->v3 << 12) | (st->v3 >> 52);
        h64 += (st->v4 << 18) | (st->v4 >> 46);
        h64 = xxh_merge(h64, st->v1);
        h64 = xxh_merge(h64, st->v2);
        h64 = xxh_merge(h64, st->v3);
        h64 = xxh_merge(h64, st->v4);
    } else {
        h64 = st->seed + WUBU_XXH_PRIME64_5;
    }
    h64 += st->total_len;

    const unsigned char *p = st->mem;
    size_t rem = st->memsize;
    while (rem >= 8u) {
        h64 ^= xxh_round(0, xxh_read64(p));
        h64 = ((h64 << 27) | (h64 >> 37)) * WUBU_XXH_PRIME64_1 + WUBU_XXH_PRIME64_4;
        p += 8u;
        rem -= 8u;
    }
    if (rem >= 4u) {
        h64 ^= (uint64_t)xxh_read32(p) * WUBU_XXH_PRIME64_1;
        h64 = ((h64 << 23) | (h64 >> 41)) * WUBU_XXH_PRIME64_2 + WUBU_XXH_PRIME64_3;
        p += 4u;
        rem -= 4u;
    }
    while (rem > 0) {
        h64 ^= (uint64_t)(*p) * WUBU_XXH_PRIME64_5;
        h64 = ((h64 << 11) | (h64 >> 53)) * WUBU_XXH_PRIME64_1;
        p++;
        rem--;
    }

    h64 ^= h64 >> 33;
    h64 *= WUBU_XXH_PRIME64_2;
    h64 ^= h64 >> 29;
    h64 *= WUBU_XXH_PRIME64_3;
    h64 ^= h64 >> 32;
    return h64;
}

uint64_t wubu_xxh64(const void *data, size_t len, uint64_t seed)
{
    WuBuXxHash64 st;
    wubu_xxh64_init(&st, seed);
    wubu_xxh64_update(&st, data, len);
    return wubu_xxh64_digest(&st);
}

/* ========================================================================== */
/* 2. Deterministic RNG                                                       */
/* ========================================================================== */

void wubu_rng_seed(WuBuRng *rng, uint64_t seed)
{
    if (!rng) return;
    rng->state = seed;
}

uint64_t wubu_rng_next(WuBuRng *rng)
{
    if (!rng) return 0;
    rng->state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = rng->state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double wubu_rng_uniform(WuBuRng *rng)
{
    return (double)(wubu_rng_next(rng) >> 11) * (1.0 / 9007199254740992.0);
}

uint32_t wubu_rng_bounded(WuBuRng *rng, uint32_t bound)
{
    if (bound == 0u) return 0u;
    return (uint32_t)(wubu_rng_next(rng) % (uint64_t)bound);
}

void wubu_rng_shuffle_u32(WuBuRng *rng, uint32_t *arr, uint32_t n)
{
    if (!rng || !arr || n < 2u) return;
    for (uint32_t i = n - 1u; i > 0u; i--) {
        uint32_t j = wubu_rng_bounded(rng, i + 1u);
        uint32_t tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

/* ========================================================================== */
/* 3. Text statistics, byte-bigram model and quality gates                    */
/* ========================================================================== */

double wubu_byte_entropy_bits(const uint8_t *data, size_t len)
{
    if (!data || len == 0) return 0.0;
    uint64_t hist[256];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0; i < len; i++) hist[data[i]]++;
    double h = 0.0;
    double inv = 1.0 / (double)len;
    for (uint32_t b = 0; b < 256u; b++) {
        if (hist[b] == 0) continue;
        double p = (double)hist[b] * inv;
        if (!isfinite(p) || p <= 0.0) continue;
        h -= p * (log(p) / log(2.0));
    }
    if (!isfinite(h) || h < 0.0) return 0.0;
    return h;
}

size_t wubu_text_normalize_whitespace(const char *in, size_t len,
                                      char *out, size_t out_cap)
{
    if (!in || !out || out_cap == 0) return 0;
    size_t w = 0;
    bool pending_space = false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)in[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
            c == '\v' || c == '\f') {
            if (w > 0) pending_space = true;
            continue;
        }
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        if (pending_space) {
            if (w + 1u >= out_cap) break;
            out[w++] = ' ';
            pending_space = false;
        }
        if (w + 1u >= out_cap) break;
        out[w++] = (char)c;
    }
    out[w] = '\0';
    return w;
}

double wubu_line_repeat_ratio(const uint8_t *data, size_t len,
                              uint32_t *line_hashes, uint32_t max_hashes)
{
    if (!data || len == 0 || !line_hashes || max_hashes == 0u) return 0.0;
    uint32_t cap = 1u;
    while (cap < max_hashes && cap < (1u << 30)) cap <<= 1;
    memset(line_hashes, 0, (size_t)cap * sizeof(uint32_t));
    uint32_t mask = cap - 1u;
    uint64_t nonempty = 0;
    uint64_t dup = 0;
    size_t start = 0;
    for (size_t i = 0; i <= len; i++) {
        if (i != len && data[i] != '\n') continue;
        size_t s = start;
        size_t e = i;
        while (s < e && (data[s] == ' ' || data[s] == '\t' || data[s] == '\r')) s++;
        while (e > s && (data[e - 1u] == ' ' || data[e - 1u] == '\t' || data[e - 1u] == '\r')) e--;
        if (e > s) {
            nonempty++;
            uint32_t h = (uint32_t)wubu_xxh64(data + s, e - s, 0);
            if (h == 0u) h = 1u;
            uint32_t at = h & mask;
            bool found = false;
            for (uint32_t probe = 0; probe < cap; probe++) {
                uint32_t slot = (at + probe) & mask;
                if (line_hashes[slot] == 0u) {
                    line_hashes[slot] = h;
                    break;
                }
                if (line_hashes[slot] == h) {
                    found = true;
                    break;
                }
            }
            if (found) dup++;
        }
        start = i + 1u;
    }
    return (nonempty > 0) ? (double)dup / (double)nonempty : 0.0;
}

void wubu_bigram_init(WuBuByteBigramModel *m)
{
    if (!m) return;
    memset(m, 0, sizeof(*m));
    for (uint32_t i = 0; i < 256u; i++) {
        m->unigram[i] = 256u;
        for (uint32_t j = 0; j < 256u; j++) {
            m->bigram[i][j] = 1u;
        }
    }
    m->total = 65536u;
}

void wubu_bigram_train(WuBuByteBigramModel *m, const uint8_t *data, size_t len)
{
    if (!m || !data || len == 0) return;
    for (size_t i = 0; i < len; i++) {
        m->unigram[data[i]]++;
        if (i > 0) m->bigram[data[i - 1u]][data[i]]++;
    }
    m->total += (uint64_t)len;
}

double wubu_bigram_cross_entropy(const WuBuByteBigramModel *m,
                                 const uint8_t *data, size_t len,
                                 double smoothing)
{
    double fallback = log(256.0) / log(2.0);
    if (!isfinite(fallback) || fallback <= 0.0) fallback = 8.0;
    if (!m || !data || len < 2u) return fallback;
    if (!isfinite(smoothing) || smoothing <= 0.0) smoothing = 1e-9;
    double sm = smoothing;
    double ce = 0.0;
    for (size_t i = 1; i < len; i++) {
        uint32_t prev = data[i - 1u];
        uint32_t cur = data[i];
        double num = (double)m->bigram[prev][cur] + sm;
        double den = (double)m->unigram[prev] + sm * 256.0;
        double p = (den > 0.0 && isfinite(den)) ? (num / den) : 0.0;
        if (!isfinite(p) || p < 1e-300) p = 1e-300;
        if (p > 1.0) p = 1.0;
        ce += -(log(p) / log(2.0));
    }
    double out = ce / (double)(len - 1u);
    if (!isfinite(out)) return fallback;
    if (out < 0.0) out = 0.0;
    return out;
}

void wubu_quality_config_default(WuBuQualityConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_doc_bytes = 64u;
    cfg->max_doc_bytes = 1048576u;
    cfg->min_unique_bytes = 8u;
    cfg->min_unique_tokens = 8u;
    cfg->min_token_len = 2u;
    cfg->token_table_log2 = 10u;
    cfg->line_table_log2 = 10u;
    cfg->min_entropy_bits = 1.0;
    cfg->max_entropy_bits = 7.95;
    cfg->max_line_repeat_ratio = 0.5;
    cfg->min_bigram_perplexity = 1.0;
    cfg->max_bigram_perplexity = 1.0e6;
    cfg->bigram_smoothing = 0.1;
    cfg->anneal_strictness = 1.2;
    cfg->min_bigram_train_bytes = 256u;
}

#define WUBU_QUALITY_TABLE_MAX_LOG2 16u

/* Reusable per-thread scratch for token/line hash tables (bounded, no
 * per-row allocation, safe to call from parallel batch workers). */
static _Thread_local uint64_t g_quality_keys[1u << WUBU_QUALITY_TABLE_MAX_LOG2];
static _Thread_local uint8_t  g_quality_used[1u << WUBU_QUALITY_TABLE_MAX_LOG2];

static uint32_t count_unique_tokens(const uint8_t *data, size_t len,
                                    uint32_t min_token_len,
                                    uint32_t table_log2)
{
    if (!data || len == 0) return 0u;
    uint32_t log2v = table_log2;
    if (log2v < 4u) log2v = 4u;
    if (log2v > WUBU_QUALITY_TABLE_MAX_LOG2) log2v = WUBU_QUALITY_TABLE_MAX_LOG2;
    uint32_t cap = 1u << log2v;
    uint64_t *keys = g_quality_keys;
    uint8_t *used = g_quality_used;
    memset(used, 0, (size_t)cap);
    uint32_t count = 0;
    size_t start = 0;
    for (size_t i = 0; i <= len; i++) {
        if (i != len && !isspace(data[i])) continue;
        size_t tl = i - start;
        if (tl >= (size_t)min_token_len) {
            uint64_t h = wubu_xxh64(data + start, tl, 0x51ed270bULL);
            oa_insert(keys, used, cap, &count, h);
        }
        start = i + 1u;
    }
    return count;
}

static bool quality_config_valid(const WuBuQualityConfig *cfg)
{
    if (!cfg) return false;
    if (cfg->min_doc_bytes > cfg->max_doc_bytes) return false;
    if (!isfinite(cfg->min_entropy_bits) || !isfinite(cfg->max_entropy_bits) ||
        !isfinite(cfg->max_line_repeat_ratio) ||
        !isfinite(cfg->min_bigram_perplexity) ||
        !isfinite(cfg->max_bigram_perplexity) ||
        !isfinite(cfg->bigram_smoothing) ||
        !isfinite(cfg->anneal_strictness)) {
        return false;
    }
    if (cfg->min_entropy_bits < 0.0 || cfg->min_entropy_bits > 8.0 ||
        cfg->max_entropy_bits < 0.0 || cfg->max_entropy_bits > 8.0 ||
        cfg->min_entropy_bits > cfg->max_entropy_bits) {
        return false;
    }
    if (cfg->max_line_repeat_ratio < 0.0 ||
        cfg->max_line_repeat_ratio > 1.0) {
        return false;
    }
    if (cfg->min_bigram_perplexity < 0.0 ||
        cfg->max_bigram_perplexity < cfg->min_bigram_perplexity) {
        return false;
    }
    if (cfg->bigram_smoothing < 0.0 || cfg->anneal_strictness < 0.0) return false;
    return true;
}

void wubu_quality_evaluate(const WuBuByteBigramModel *bigram,
                           const WuBuQualityConfig *cfg,
                           bool anneal_mode,
                           const uint8_t *data, size_t len,
                           WuBuQualityReport *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!cfg || !data || len == 0) {
        out->accepted = false;
        out->reason = WUBU_QUALITY_ARG;
        return;
    }
    if (!quality_config_valid(cfg)) {
        out->accepted = false;
        out->reason = WUBU_QUALITY_ARG;
        return;
    }
    if (!wubu_utf8_valid(data, len)) {
        out->accepted = false;
        out->reason = WUBU_QUALITY_ARG;
        return;
    }

    double strict = 1.0;
    if (anneal_mode && cfg->anneal_strictness > 1.0) strict = cfg->anneal_strictness;

    out->entropy_bits = wubu_byte_entropy_bits(data, len);
    if (!isfinite(out->entropy_bits)) out->entropy_bits = 0.0;
    out->entropy_bits = clampd(out->entropy_bits, 0.0, 8.0);

    uint8_t seen[256];
    memset(seen, 0, sizeof(seen));
    for (size_t i = 0; i < len; i++) seen[data[i]] = 1u;
    uint32_t unique_bytes = 0;
    for (uint32_t b = 0; b < 256u; b++) {
        if (seen[b]) unique_bytes++;
    }
    out->unique_bytes = unique_bytes;

    uint32_t line_log2 = cfg->line_table_log2;
    if (line_log2 < 4u) line_log2 = 4u;
    if (line_log2 > WUBU_QUALITY_TABLE_MAX_LOG2) {
        line_log2 = WUBU_QUALITY_TABLE_MAX_LOG2;
    }
    uint32_t line_cap = 1u << line_log2;
    uint64_t *line_keys = g_quality_keys;
    uint8_t *line_used = g_quality_used;
    memset(line_used, 0, (size_t)line_cap);
    {
        uint32_t count = 0;
        uint64_t nonempty = 0;
        uint64_t dup = 0;
        size_t start = 0;
        for (size_t i = 0; i <= len; i++) {
            if (i != len && data[i] != '\n') continue;
            size_t s = start;
            size_t e = i;
            while (s < e && (data[s] == ' ' || data[s] == '\t' || data[s] == '\r')) s++;
            while (e > s && (data[e - 1u] == ' ' || data[e - 1u] == '\t' || data[e - 1u] == '\r')) e--;
            if (e > s) {
                nonempty++;
                uint64_t h = wubu_xxh64(data + s, e - s, 0);
                if (!oa_insert(line_keys, line_used, line_cap, &count, h)) dup++;
            }
            start = i + 1u;
        }
        out->line_repeat_ratio = (nonempty > 0)
                                 ? (double)dup / (double)nonempty : 0.0;
        if (!isfinite(out->line_repeat_ratio)) out->line_repeat_ratio = 0.0;
        out->line_repeat_ratio = clampd(out->line_repeat_ratio, 0.0, 1.0);
    }

    if (len > 0) {
        out->unique_tokens = count_unique_tokens(data, len, cfg->min_token_len,
                                                 cfg->token_table_log2);
    }

    out->bigram_perplexity = 0.0;
    if (bigram && bigram->total >= cfg->min_bigram_train_bytes && len >= 2u) {
        double ce = wubu_bigram_cross_entropy(bigram, data, len,
                                              cfg->bigram_smoothing);
        ce = clampd(ce, 0.0, 64.0);
        double ppl = exp2(ce);
        out->bigram_perplexity = isfinite(ppl) ? ppl : 0.0;
    }

    uint32_t min_bytes = cfg->min_doc_bytes;
    uint32_t max_bytes = cfg->max_doc_bytes;
    uint32_t min_unique_bytes = cfg->min_unique_bytes;
    uint32_t min_unique_tokens = cfg->min_unique_tokens;
    double min_entropy = cfg->min_entropy_bits;
    double max_entropy = cfg->max_entropy_bits;
    double max_repeat = cfg->max_line_repeat_ratio;
    double min_ppl = cfg->min_bigram_perplexity;
    double max_ppl = cfg->max_bigram_perplexity;

    if (strict > 1.0) {
        double s_ub = (double)min_unique_bytes * strict;
        if (s_ub > (double)UINT32_MAX) s_ub = (double)UINT32_MAX;
        min_unique_bytes = (uint32_t)s_ub;
        double s_ut = (double)min_unique_tokens * strict;
        if (s_ut > (double)UINT32_MAX) s_ut = (double)UINT32_MAX;
        min_unique_tokens = (uint32_t)s_ut;
        min_entropy *= strict;
        max_entropy /= strict;
        max_repeat /= strict;
        max_ppl /= strict;
        double s_mb = (double)max_bytes / strict;
        if (s_mb > (double)UINT32_MAX) s_mb = (double)UINT32_MAX;
        max_bytes = (uint32_t)s_mb;
        if (max_bytes < min_bytes) max_bytes = min_bytes;
    }

    if (len < (size_t)min_bytes) {
        out->accepted = false;
        out->reason = WUBU_QUALITY_TOO_SHORT;
        return;
    }
    if (len > (size_t)max_bytes) {
        out->accepted = false;
        out->reason = WUBU_QUALITY_TOO_LONG;
        return;
    }
    if (unique_bytes < min_unique_bytes) {
        out->accepted = false;
        out->reason = WUBU_QUALITY_LOW_DIVERSITY;
        return;
    }
    if (out->unique_tokens < min_unique_tokens) {
        out->accepted = false;
        out->reason = WUBU_QUALITY_TOKEN_DIVERSITY;
        return;
    }
    if (out->entropy_bits < min_entropy) {
        out->accepted = false;
        out->reason = WUBU_QUALITY_LOW_ENTROPY;
        return;
    }
    if (out->entropy_bits > max_entropy) {
        out->accepted = false;
        out->reason = WUBU_QUALITY_HIGH_ENTROPY;
        return;
    }
    if (out->line_repeat_ratio > max_repeat) {
        out->accepted = false;
        out->reason = WUBU_QUALITY_REPETITIVE_LINES;
        return;
    }
    if (out->bigram_perplexity > 0.0) {
        if (out->bigram_perplexity < min_ppl) {
            out->accepted = false;
            out->reason = WUBU_QUALITY_PERPLEXITY_LOW;
            return;
        }
        if (out->bigram_perplexity > max_ppl) {
            out->accepted = false;
            out->reason = WUBU_QUALITY_PERPLEXITY_HIGH;
            return;
        }
    }

    out->accepted = true;
    out->reason = WUBU_QUALITY_OK;
}

const char *wubu_quality_reason_name(uint32_t reason)
{
    switch (reason) {
    case WUBU_QUALITY_OK: return "ok";
    case WUBU_QUALITY_TOO_SHORT: return "too_short";
    case WUBU_QUALITY_TOO_LONG: return "too_long";
    case WUBU_QUALITY_LOW_DIVERSITY: return "low_diversity";
    case WUBU_QUALITY_LOW_ENTROPY: return "low_entropy";
    case WUBU_QUALITY_HIGH_ENTROPY: return "high_entropy";
    case WUBU_QUALITY_REPETITIVE_LINES: return "repetitive_lines";
    case WUBU_QUALITY_PERPLEXITY_LOW: return "perplexity_low";
    case WUBU_QUALITY_PERPLEXITY_HIGH: return "perplexity_high";
    case WUBU_QUALITY_TOKEN_DIVERSITY: return "token_diversity";
    default: return "arg";
    }
}

/* ========================================================================== */
/* 4. Streaming near-duplicate filter                                         */
/* ========================================================================== */

void wubu_dedup_config_default(WuBuDedupConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->seed = 0x9e3779b97f4a7c15ULL;
    cfg->shingle_bytes = 5u;
    cfg->minhash_rows = 32u;
    cfg->minhash_bands = 8u;
    cfg->jaccard_threshold = 0.8;
    cfg->bloom_bits_log2 = 22u;
    cfg->bloom_hashes = 3u;
    cfg->exact_window_log2 = 12u;
    cfg->lsh_buckets_log2 = 11u;
    cfg->lsh_bucket_cap = 4u;
    cfg->open_table_log2 = 14u;
    cfg->countmin_depth = 4u;
    cfg->countmin_width_log2 = 16u;
    cfg->chunk_bytes = 64u;
    cfg->max_dup_fraction = 0.5;
    cfg->countmin_max_count = 4u;
}

int wubu_dedup_init(WuBuDedupFilter *f, const WuBuDedupConfig *cfg)
{
    if (!f || !cfg) return -1;
    if (cfg->minhash_rows == 0u || cfg->minhash_bands == 0u ||
        cfg->minhash_rows % cfg->minhash_bands != 0u) return -2;
    if (cfg->shingle_bytes == 0u || cfg->chunk_bytes == 0u) return -3;
    if (cfg->bloom_bits_log2 == 0u || cfg->bloom_bits_log2 > 30u) return -4;
    if (cfg->bloom_hashes == 0u || cfg->bloom_hashes > 16u) return -5;
    if (cfg->exact_window_log2 == 0u || cfg->exact_window_log2 > 24u) return -6;
    if (cfg->lsh_buckets_log2 == 0u || cfg->lsh_buckets_log2 > 20u) return -7;
    if (cfg->lsh_bucket_cap == 0u || cfg->open_table_log2 == 0u ||
        cfg->open_table_log2 > 24u) return -8;
    if (cfg->countmin_depth == 0u || cfg->countmin_width_log2 == 0u ||
        cfg->countmin_width_log2 > 20u) return -9;
    if (!isfinite(cfg->jaccard_threshold) || !isfinite(cfg->max_dup_fraction))
        return -10;
    if (cfg->jaccard_threshold < 0.0 || cfg->jaccard_threshold > 1.0) return -10;
    if (cfg->max_dup_fraction < 0.0 || cfg->max_dup_fraction > 1.0) return -11;

    memset(f, 0, sizeof(*f));
    f->cfg = *cfg;

    if (next_pow2_log2(cfg->exact_window_log2, &f->exact_cap) != 0) return -12;
    if (next_pow2_log2(cfg->open_table_log2, &f->open_cap) != 0) return -13;
    if (next_pow2_log2(cfg->lsh_buckets_log2, &f->lsh_buckets) != 0) return -14;
    if (next_pow2_log2(cfg->countmin_width_log2, &f->cm_width) != 0) return -15;
    f->lsh_cap = cfg->lsh_bucket_cap;
    f->lsh_rows = cfg->minhash_rows;
    f->lsh_bands = cfg->minhash_bands;
    f->lsh_rows_per_band = cfg->minhash_rows / cfg->minhash_bands;
    f->cm_depth = cfg->countmin_depth;
    uint64_t bloom_bits = 1ULL << cfg->bloom_bits_log2;
    f->bloom_words = (size_t)((bloom_bits + 63ULL) / 64ULL);

    if (oa_alloc(&f->exact_keys, &f->exact_used, f->exact_cap) != 0) goto fail;
    if (oa_alloc(&f->open_keys, &f->open_used, f->open_cap) != 0) goto fail;
    f->bloom = (uint64_t *)calloc(f->bloom_words, sizeof(uint64_t));
    f->lsh_counts = (uint32_t *)calloc(f->lsh_buckets, sizeof(uint32_t));
    size_t lsh_slots = (size_t)f->lsh_buckets * (size_t)f->lsh_cap;
    if (f->lsh_cap != 0 &&
        (lsh_slots > SIZE_MAX / (size_t)f->lsh_rows ||
         lsh_slots * (size_t)f->lsh_rows > SIZE_MAX / sizeof(uint64_t))) {
        goto fail;
    }
    if ((uint64_t)f->cm_depth * (uint64_t)f->cm_width >
        (uint64_t)(SIZE_MAX / sizeof(uint16_t))) {
        goto fail;
    }
    f->lsh_sigs = (uint64_t *)calloc(lsh_slots * (size_t)f->lsh_rows,
                                     sizeof(uint64_t));
    f->cm_sketch = (uint16_t *)calloc((size_t)f->cm_depth * f->cm_width,
                                      sizeof(uint16_t));
    f->scratch_sig = (uint64_t *)calloc(f->lsh_rows, sizeof(uint64_t));
    if (!f->bloom || !f->lsh_counts || !f->lsh_sigs || !f->cm_sketch ||
        !f->scratch_sig) goto fail;
    return 0;

fail:
    wubu_dedup_destroy(f);
    return -16;
}

void wubu_dedup_destroy(WuBuDedupFilter *f)
{
    if (!f) return;
    free(f->exact_keys);
    free(f->exact_used);
    free(f->bloom);
    free(f->lsh_sigs);
    free(f->lsh_counts);
    free(f->open_keys);
    free(f->open_used);
    free(f->cm_sketch);
    free(f->scratch_sig);
    free(f->norm_buf);
    free(f->block_hashes);
    memset(f, 0, sizeof(*f));
}

static bool bloom_test_bit(const WuBuDedupFilter *f, uint64_t h)
{
    uint64_t bits = 1ULL << f->cfg.bloom_bits_log2;
    uint64_t mask = bits - 1ULL;
    uint64_t h1 = mix64(h);
    uint64_t h2 = mix64(h ^ 0x9e3779b97f4a7c15ULL) | 1ULL;
    for (uint32_t i = 0; i < f->cfg.bloom_hashes; i++) {
        uint64_t bit = (h1 + (uint64_t)i * h2) & mask;
        if ((f->bloom[bit >> 6] & (1ULL << (bit & 63ULL))) == 0ULL) return false;
    }
    return true;
}

static void bloom_set_bit(WuBuDedupFilter *f, uint64_t h)
{
    uint64_t bits = 1ULL << f->cfg.bloom_bits_log2;
    uint64_t mask = bits - 1ULL;
    uint64_t h1 = mix64(h);
    uint64_t h2 = mix64(h ^ 0x9e3779b97f4a7c15ULL) | 1ULL;
    for (uint32_t i = 0; i < f->cfg.bloom_hashes; i++) {
        uint64_t bit = (h1 + (uint64_t)i * h2) & mask;
        f->bloom[bit >> 6] |= (1ULL << (bit & 63ULL));
    }
}

static uint16_t countmin_estimate(const WuBuDedupFilter *f, uint64_t h)
{
    uint32_t mask = f->cm_width - 1u;
    uint16_t best = UINT16_MAX;
    for (uint32_t d = 0; d < f->cm_depth; d++) {
        uint32_t col = (uint32_t)(mix64(h + ((uint64_t)d + 1ULL) *
                           0x9e3779b97f4a7c15ULL) & mask);
        uint16_t v = f->cm_sketch[(size_t)d * f->cm_width + col];
        if (v < best) best = v;
    }
    return best;
}

static void countmin_increment(WuBuDedupFilter *f, uint64_t h)
{
    uint32_t mask = f->cm_width - 1u;
    for (uint32_t d = 0; d < f->cm_depth; d++) {
        uint32_t col = (uint32_t)(mix64(h + ((uint64_t)d + 1ULL) *
                           0x9e3779b97f4a7c15ULL) & mask);
        uint16_t *cell = &f->cm_sketch[(size_t)d * f->cm_width + col];
        if (*cell < UINT16_MAX) (*cell)++;
    }
}

void wubu_dedup_minhash(const WuBuDedupConfig *cfg, const uint8_t *doc, size_t len,
                        uint64_t *sig)
{
    if (!cfg || !sig || cfg->minhash_rows == 0u) return;
    uint32_t rows = cfg->minhash_rows;
    for (uint32_t r = 0; r < rows; r++) sig[r] = UINT64_MAX;
    if (!doc || len == 0) {
        for (uint32_t r = 0; r < rows; r++) sig[r] = 0;
        return;
    }
    uint32_t sh = cfg->shingle_bytes ? cfg->shingle_bytes : 1u;
    if (len < (size_t)sh) {
        uint64_t h = wubu_xxh64(doc, len, cfg->seed);
        for (uint32_t r = 0; r < rows; r++) {
            sig[r] = mix64(h ^ ((uint64_t)r * 0x9e3779b97f4a7c15ULL + cfg->seed));
        }
        return;
    }
    for (size_t off = 0; off + (size_t)sh <= len; off++) {
        uint64_t h = wubu_xxh64(doc + off, sh, cfg->seed);
        for (uint32_t r = 0; r < rows; r++) {
            uint64_t v = mix64(h ^ ((uint64_t)r * 0x9e3779b97f4a7c15ULL + cfg->seed));
            if (v < sig[r]) sig[r] = v;
        }
    }
}

double wubu_dedup_jaccard(const uint64_t *sig_a, const uint64_t *sig_b,
                          uint32_t rows)
{
    if (!sig_a || !sig_b || rows == 0u) return 0.0;
    uint32_t eq = 0;
    for (uint32_t r = 0; r < rows; r++) {
        if (sig_a[r] == sig_b[r]) eq++;
    }
    double j = (double)eq / (double)rows;
    if (!isfinite(j)) return 0.0;
    if (j < 0.0) return 0.0;
    if (j > 1.0) return 1.0;
    return j;
}

static uint64_t dedup_band_hash(const WuBuDedupConfig *cfg, const uint64_t *sig,
                                uint32_t band, uint32_t rows_per_band)
{
    return wubu_xxh64(sig + (size_t)band * rows_per_band,
                      (size_t)rows_per_band * sizeof(uint64_t),
                      cfg->seed ^ ((uint64_t)band + 1ULL) *
                      0x9e3779b97f4a7c15ULL);
}

static uint32_t dedup_lsh_find(WuBuDedupFilter *f, const uint64_t *sig)
{
    uint32_t bucket_mask = f->lsh_buckets - 1u;
    for (uint32_t band = 0; band < f->lsh_bands; band++) {
        uint64_t bh = dedup_band_hash(&f->cfg, sig, band, f->lsh_rows_per_band);
        uint32_t bucket = (uint32_t)(bh & bucket_mask);
        uint32_t count = f->lsh_counts[bucket];
        if (count > f->lsh_cap) count = f->lsh_cap;
        for (uint32_t j = 0; j < count; j++) {
            const uint64_t *stored = f->lsh_sigs +
                ((size_t)bucket * f->lsh_cap + j) * f->lsh_rows;
            if (wubu_dedup_jaccard(sig, stored, f->lsh_rows) >=
                f->cfg.jaccard_threshold) {
                return 1u;
            }
        }
    }
    return 0u;
}

static void dedup_lsh_insert(WuBuDedupFilter *f, const uint64_t *sig,
                             uint64_t doc_hash)
{
    uint32_t bucket_mask = f->lsh_buckets - 1u;
    for (uint32_t band = 0; band < f->lsh_bands; band++) {
        uint64_t bh = dedup_band_hash(&f->cfg, sig, band, f->lsh_rows_per_band);
        uint32_t bucket = (uint32_t)(bh & bucket_mask);
        uint32_t at = f->lsh_counts[bucket];
        if (at >= f->lsh_cap) {
            at = (uint32_t)(mix64(doc_hash ^ (uint64_t)band) % f->lsh_cap);
        } else {
            f->lsh_counts[bucket] = at + 1u;
        }
        memcpy(f->lsh_sigs + ((size_t)bucket * f->lsh_cap + at) * f->lsh_rows,
               sig, (size_t)f->lsh_rows * sizeof(uint64_t));
    }
}

static int dedup_block_count(size_t len, size_t chunk, size_t *out)
{
    if (!out || chunk == 0u) return -1;
    if (len == 0u) {
        *out = 1u;
        return 0;
    }
    if (len > SIZE_MAX - (chunk - 1u)) return -1;
    *out = (len + chunk - 1u) / chunk;
    return 0;
}

static int dedup_prepare_scratch(WuBuDedupFilter *f, size_t doc_len)
{
    if (doc_len == SIZE_MAX) return -1;
    if (f->norm_cap < doc_len + 1u) {
        size_t want = doc_len + 1u;
        uint8_t *nb = (uint8_t *)realloc(f->norm_buf, want);
        if (!nb) return -1;
        f->norm_buf = nb;
        f->norm_cap = want;
    }
    size_t chunk = f->cfg.chunk_bytes ? f->cfg.chunk_bytes : 1u;
    size_t blocks = 0u;
    if (dedup_block_count(doc_len, chunk, &blocks) != 0) return -1;
    if (blocks > SIZE_MAX / sizeof(uint64_t)) return -1;
    uint64_t *bh = (uint64_t *)realloc(f->block_hashes,
                                       blocks * sizeof(uint64_t));
    if (!bh) return -1;
    f->block_hashes = bh;
    return 0;
}

uint32_t wubu_dedup_check(WuBuDedupFilter *f, const uint8_t *doc, size_t len)
{
    if (!f || !doc || len == 0) return WUBU_DEDUP_REJECT_ARG;
    if (!isfinite(f->cfg.max_dup_fraction) ||
        !isfinite(f->cfg.jaccard_threshold) ||
        f->cfg.max_dup_fraction < 0.0 || f->cfg.max_dup_fraction > 1.0 ||
        f->cfg.jaccard_threshold < 0.0 || f->cfg.jaccard_threshold > 1.0) {
        return WUBU_DEDUP_REJECT_ARG;
    }
    f->docs_seen++;
    f->bytes_seen += (uint64_t)len;

    if (!wubu_utf8_valid(doc, len)) {
        f->docs_rejected++;
        return WUBU_DEDUP_REJECT_ARG;
    }

    if (dedup_prepare_scratch(f, len) != 0) {
        f->docs_rejected++;
        return WUBU_DEDUP_REJECT_ARG;
    }
    size_t nlen = wubu_text_normalize_whitespace((const char *)doc, len,
                                                 (char *)f->norm_buf,
                                                 f->norm_cap);
    if (nlen == 0) {
        f->docs_rejected++;
        f->reject_exact++;
        return WUBU_DEDUP_REJECT_EXACT;
    }

    uint64_t doc_hash = wubu_xxh64(f->norm_buf, nlen, f->cfg.seed);

    /* W2500-0827: bounded exact-hash LRU set. */
    if (oa_contains(f->exact_keys, f->exact_used, f->exact_cap, doc_hash)) {
        f->docs_rejected++;
        f->reject_exact++;
        return WUBU_DEDUP_REJECT_EXACT;
    }

    /* W2500-0829 / W2500-0838 / W2500-0849: block-level Bloom, open table, CM. */
    size_t chunk = f->cfg.chunk_bytes ? f->cfg.chunk_bytes : 1u;
    size_t nblocks = 0u;
    if (dedup_block_count(nlen, chunk, &nblocks) != 0) {
        f->docs_rejected++;
        return WUBU_DEDUP_REJECT_ARG;
    }
    uint64_t bloom_hits = 0;
    uint64_t open_hits = 0;
    for (size_t b = 0; b < nblocks; b++) {
        size_t off = b * chunk;
        size_t blen = (nlen - off < chunk) ? (nlen - off) : chunk;
        uint64_t bh = wubu_xxh64(f->norm_buf + off, blen, f->cfg.seed ^ 1ULL);
        f->block_hashes[b] = bh;
        f->bloom_probes++;
        if (bloom_test_bit(f, bh)) {
            bloom_hits++;
            f->bloom_hits++;
        }
        if (countmin_estimate(f, bh) >= f->cfg.countmin_max_count) {
            f->docs_rejected++;
            f->reject_countmin++;
            return WUBU_DEDUP_REJECT_COUNTMIN;
        }
        if (oa_contains(f->open_keys, f->open_used, f->open_cap, bh)) {
            open_hits++;
        }
    }
    double bloom_frac = (nblocks > 0)
                        ? (double)bloom_hits / (double)nblocks : 0.0;
    double open_frac = (nblocks > 0)
                       ? (double)open_hits / (double)nblocks : 0.0;
    if (bloom_frac >= f->cfg.max_dup_fraction) {
        f->docs_rejected++;
        f->reject_bloom++;
        return WUBU_DEDUP_REJECT_BLOOM;
    }
    if (open_frac >= f->cfg.max_dup_fraction) {
        f->docs_rejected++;
        f->reject_fraction++;
        return WUBU_DEDUP_REJECT_FRACTION;
    }

    /* W2500-0826: MinHash banded LSH near-duplicate verification. */
    wubu_dedup_minhash(&f->cfg, f->norm_buf, nlen, f->scratch_sig);
    if (dedup_lsh_find(f, f->scratch_sig) != 0u) {
        f->docs_rejected++;
        f->reject_minhash++;
        return WUBU_DEDUP_REJECT_MINHASH;
    }

    /* Accepted: commit to all bounded structures. */
    oa_insert(f->exact_keys, f->exact_used, f->exact_cap,
              &f->exact_count, doc_hash);
    for (size_t b = 0; b < nblocks; b++) {
        uint64_t bh = f->block_hashes[b];
        bloom_set_bit(f, bh);
        countmin_increment(f, bh);
        oa_insert(f->open_keys, f->open_used, f->open_cap,
                  &f->open_count, bh);
    }
    dedup_lsh_insert(f, f->scratch_sig, doc_hash);

    f->docs_accepted++;
    f->bytes_accepted += (uint64_t)len;
    return WUBU_DEDUP_ACCEPT;
}

uint32_t wubu_dedup_check_page(WuBuDedupFilter *f, const uint8_t *page, size_t len,
                               double page_threshold)
{
    if (!f || !page || len == 0) return WUBU_DEDUP_REJECT_ARG;
    if (!isfinite(f->cfg.max_dup_fraction) ||
        f->cfg.max_dup_fraction < 0.0 || f->cfg.max_dup_fraction > 1.0) {
        return WUBU_DEDUP_REJECT_ARG;
    }
    if (!isfinite(page_threshold) || page_threshold <= 0.0)
        page_threshold = f->cfg.max_dup_fraction;
    if (page_threshold > 1.0) page_threshold = 1.0;
    if (!wubu_utf8_valid(page, len)) return WUBU_DEDUP_REJECT_ARG;
    if (dedup_prepare_scratch(f, len) != 0) return WUBU_DEDUP_REJECT_ARG;
    size_t nlen = wubu_text_normalize_whitespace((const char *)page, len,
                                                 (char *)f->norm_buf,
                                                 f->norm_cap);
    if (nlen == 0) return WUBU_DEDUP_REJECT_ARG;
    size_t chunk = f->cfg.chunk_bytes ? f->cfg.chunk_bytes : 1u;
    size_t nblocks = 0u;
    if (dedup_block_count(nlen, chunk, &nblocks) != 0) {
        return WUBU_DEDUP_REJECT_ARG;
    }
    uint64_t hits = 0;
    for (size_t b = 0; b < nblocks; b++) {
        size_t off = b * chunk;
        size_t blen = (nlen - off < chunk) ? (nlen - off) : chunk;
        uint64_t bh = wubu_xxh64(f->norm_buf + off, blen, f->cfg.seed ^ 1ULL);
        if (bloom_test_bit(f, bh)) hits++;
    }
    double frac = (double)hits / (double)nblocks;
    if (frac >= page_threshold) {
        f->page_skips++;
        return WUBU_DEDUP_REJECT_PAGE;
    }
    return WUBU_DEDUP_ACCEPT;
}

const char *wubu_dedup_decision_name(uint32_t decision)
{
    switch (decision) {
    case WUBU_DEDUP_ACCEPT: return "accept";
    case WUBU_DEDUP_REJECT_EXACT: return "exact_duplicate";
    case WUBU_DEDUP_REJECT_BLOOM: return "bloom_duplicate";
    case WUBU_DEDUP_REJECT_MINHASH: return "minhash_near_duplicate";
    case WUBU_DEDUP_REJECT_COUNTMIN: return "countmin_duplicate";
    case WUBU_DEDUP_REJECT_FRACTION: return "block_duplicate";
    case WUBU_DEDUP_REJECT_PAGE: return "page_skipped";
    default: return "arg";
    }
}

static void hash_u64(WuBuXxHash64 *st, uint64_t v)
{
    wubu_xxh64_update(st, &v, sizeof(v));
}

static void hash_double(WuBuXxHash64 *st, double v)
{
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    wubu_xxh64_update(st, &bits, sizeof(bits));
}

uint64_t wubu_dedup_state_hash(const WuBuDedupFilter *f)
{
    if (!f) return 0;
    WuBuXxHash64 st;
    wubu_xxh64_init(&st, 0x9e3779b97f4a7c15ULL);
    hash_u64(&st, f->cfg.seed);
    hash_u64(&st, f->cfg.shingle_bytes);
    hash_u64(&st, f->cfg.minhash_rows);
    hash_u64(&st, f->cfg.minhash_bands);
    hash_double(&st, f->cfg.jaccard_threshold);
    hash_u64(&st, f->cfg.bloom_bits_log2);
    hash_u64(&st, f->cfg.bloom_hashes);
    hash_u64(&st, f->cfg.exact_window_log2);
    hash_u64(&st, f->cfg.lsh_buckets_log2);
    hash_u64(&st, f->cfg.lsh_bucket_cap);
    hash_u64(&st, f->cfg.open_table_log2);
    hash_u64(&st, f->cfg.countmin_depth);
    hash_u64(&st, f->cfg.countmin_width_log2);
    hash_u64(&st, f->cfg.chunk_bytes);
    hash_double(&st, f->cfg.max_dup_fraction);
    hash_u64(&st, f->cfg.countmin_max_count);
    hash_u64(&st, f->docs_seen);
    hash_u64(&st, f->docs_accepted);
    hash_u64(&st, f->docs_rejected);
    hash_u64(&st, f->reject_exact);
    hash_u64(&st, f->reject_bloom);
    hash_u64(&st, f->reject_minhash);
    hash_u64(&st, f->reject_countmin);
    hash_u64(&st, f->reject_fraction);
    hash_u64(&st, f->page_skips);
    hash_u64(&st, f->bytes_seen);
    hash_u64(&st, f->bytes_accepted);
    hash_u64(&st, f->exact_count);
    hash_u64(&st, f->open_count);
    hash_u64(&st, f->bloom_probes);
    hash_u64(&st, f->bloom_hits);
    wubu_xxh64_update(&st, f->exact_used, f->exact_cap);
    wubu_xxh64_update(&st, f->exact_keys, (size_t)f->exact_cap * sizeof(uint64_t));
    wubu_xxh64_update(&st, f->bloom, f->bloom_words * sizeof(uint64_t));
    wubu_xxh64_update(&st, f->lsh_counts, (size_t)f->lsh_buckets * sizeof(uint32_t));
    wubu_xxh64_update(&st, f->lsh_sigs,
                      (size_t)f->lsh_buckets * f->lsh_cap * f->lsh_rows *
                      sizeof(uint64_t));
    wubu_xxh64_update(&st, f->open_used, f->open_cap);
    wubu_xxh64_update(&st, f->open_keys, (size_t)f->open_cap * sizeof(uint64_t));
    wubu_xxh64_update(&st, f->cm_sketch,
                      (size_t)f->cm_depth * f->cm_width * sizeof(uint16_t));
    return wubu_xxh64_digest(&st);
}

typedef struct {
    uint64_t magic;
    uint32_t schema;
    uint32_t crc32;
    uint64_t state_hash;
    uint64_t payload_bytes;
    uint32_t exact_cap;
    uint32_t exact_count;
    uint32_t bloom_words;
    uint32_t lsh_buckets;
    uint32_t lsh_cap;
    uint32_t lsh_rows;
    uint32_t lsh_bands;
    uint32_t lsh_rows_per_band;
    uint32_t open_cap;
    uint32_t open_count;
    uint32_t cm_depth;
    uint32_t cm_width;
    uint64_t docs_seen;
    uint64_t docs_accepted;
    uint64_t docs_rejected;
    uint64_t reject_exact;
    uint64_t reject_bloom;
    uint64_t reject_minhash;
    uint64_t reject_countmin;
    uint64_t reject_fraction;
    uint64_t page_skips;
    uint64_t bytes_seen;
    uint64_t bytes_accepted;
    uint64_t bloom_probes;
    uint64_t bloom_hits;
} WuBuDedupHeader;

#define WUBU_DEDUP_FILE_MAGIC 0x5755425544440055ULL
#define WUBU_DEDUP_SCHEMA_TAG 0x57554255u

static int dedup_buffer_layout(const WuBuDedupFilter *f, size_t sizes[8])
{
    if (!f || !sizes) return -1;
    if (f->exact_cap == 0u || f->open_cap == 0u || f->lsh_buckets == 0u ||
        f->lsh_cap == 0u || f->lsh_rows == 0u || f->lsh_bands == 0u ||
        f->cm_depth == 0u || f->cm_width == 0u) {
        return -1;
    }
    if (f->cfg.bloom_bits_log2 == 0u || f->cfg.bloom_bits_log2 > 30u) return -1;
    if (f->lsh_rows % f->lsh_bands != 0u) return -1;
    if (f->lsh_rows_per_band != f->lsh_rows / f->lsh_bands) return -1;
    if (f->lsh_rows_per_band == 0u) return -1;
    if (f->exact_count > f->exact_cap || f->open_count > f->open_cap) return -1;
    uint64_t bloom_bits = 1ULL << f->cfg.bloom_bits_log2;
    size_t expect_words = (size_t)((bloom_bits + 63ULL) / 64ULL);
    if (f->bloom_words != expect_words) return -1;
    if (expect_words > UINT32_MAX) return -1;

    size_t lsh_slots = (size_t)f->lsh_buckets * (size_t)f->lsh_cap;
    if (f->lsh_buckets != 0u && lsh_slots / f->lsh_buckets != (size_t)f->lsh_cap)
        return -1;
    if (lsh_slots > SIZE_MAX / (size_t)f->lsh_rows) return -1;
    if (lsh_slots * (size_t)f->lsh_rows > SIZE_MAX / sizeof(uint64_t)) return -1;
    if ((size_t)f->cm_depth > SIZE_MAX / (size_t)f->cm_width) return -1;
    if ((size_t)f->cm_depth * f->cm_width > SIZE_MAX / sizeof(uint16_t)) return -1;

    sizes[0] = (size_t)f->exact_cap * sizeof(uint64_t);
    sizes[1] = (size_t)f->exact_cap * sizeof(uint8_t);
    sizes[2] = f->bloom_words * sizeof(uint64_t);
    sizes[3] = (size_t)f->lsh_buckets * sizeof(uint32_t);
    sizes[4] = lsh_slots * (size_t)f->lsh_rows * sizeof(uint64_t);
    sizes[5] = (size_t)f->open_cap * sizeof(uint64_t);
    sizes[6] = (size_t)f->open_cap * sizeof(uint8_t);
    sizes[7] = (size_t)f->cm_depth * f->cm_width * sizeof(uint16_t);
    return 0;
}

int wubu_dedup_save(const WuBuDedupFilter *f, const char *path)
{
    if (!f || !path) return -1;
    if (!isfinite(f->cfg.jaccard_threshold) ||
        !isfinite(f->cfg.max_dup_fraction) ||
        f->cfg.jaccard_threshold < 0.0 || f->cfg.jaccard_threshold > 1.0 ||
        f->cfg.max_dup_fraction < 0.0 || f->cfg.max_dup_fraction > 1.0) {
        return -1;
    }
    size_t sizes[8];
    if (dedup_buffer_layout(f, sizes) != 0) return -1;
    const void *ptrs[8] = {
        f->exact_keys, f->exact_used, f->bloom, f->lsh_counts,
        f->lsh_sigs, f->open_keys, f->open_used, f->cm_sketch
    };
    size_t payload = 0;
    for (int i = 0; i < 8; i++) {
        if (sizes[i] > 0 && !ptrs[i]) return -1;
        if (sizes[i] > SIZE_MAX - payload) return -1;
        payload += sizes[i];
    }
    if (payload > SIZE_MAX - sizeof(WuBuDedupHeader)) return -1;
    size_t total = sizeof(WuBuDedupHeader) + payload;

    WuBuDedupHeader h;
    memset(&h, 0, sizeof(h));
    h.magic = WUBU_DEDUP_FILE_MAGIC;
    h.schema = WUBU_DEDUP_SCHEMA_TAG;
    h.crc32 = 0u;
    h.state_hash = wubu_dedup_state_hash(f);
    h.payload_bytes = (uint64_t)payload;
    h.exact_cap = f->exact_cap;
    h.exact_count = f->exact_count;
    h.bloom_words = (uint32_t)f->bloom_words;
    h.lsh_buckets = f->lsh_buckets;
    h.lsh_cap = f->lsh_cap;
    h.lsh_rows = f->lsh_rows;
    h.lsh_bands = f->lsh_bands;
    h.lsh_rows_per_band = f->lsh_rows_per_band;
    h.open_cap = f->open_cap;
    h.open_count = f->open_count;
    h.cm_depth = f->cm_depth;
    h.cm_width = f->cm_width;
    h.docs_seen = f->docs_seen;
    h.docs_accepted = f->docs_accepted;
    h.docs_rejected = f->docs_rejected;
    h.reject_exact = f->reject_exact;
    h.reject_bloom = f->reject_bloom;
    h.reject_minhash = f->reject_minhash;
    h.reject_countmin = f->reject_countmin;
    h.reject_fraction = f->reject_fraction;
    h.page_skips = f->page_skips;
    h.bytes_seen = f->bytes_seen;
    h.bytes_accepted = f->bytes_accepted;
    h.bloom_probes = f->bloom_probes;
    h.bloom_hits = f->bloom_hits;

    unsigned char *buf = (unsigned char *)malloc(total);
    if (!buf) return -2;
    memcpy(buf, &h, sizeof(h));
    size_t off = sizeof(h);
    for (int i = 0; i < 8; i++) {
        if (sizes[i] > 0) memcpy(buf + off, ptrs[i], sizes[i]);
        off += sizes[i];
    }
    uint32_t crc = wubu_crc32(buf, total);
    memcpy(&h, buf, sizeof(h));
    h.crc32 = crc;
    memcpy(buf, &h, sizeof(h));
    int rc = write_bytes_atomic(path, buf, total);
    free(buf);
    return rc < 0 ? rc : 0;
}

int wubu_dedup_load(WuBuDedupFilter *f, const char *path)
{
    if (!f || !path) return -1;
    if (!isfinite(f->cfg.jaccard_threshold) ||
        !isfinite(f->cfg.max_dup_fraction) ||
        f->cfg.jaccard_threshold < 0.0 || f->cfg.jaccard_threshold > 1.0 ||
        f->cfg.max_dup_fraction < 0.0 || f->cfg.max_dup_fraction > 1.0) {
        return -1;
    }
    size_t sizes[8];
    if (dedup_buffer_layout(f, sizes) != 0) return -1;
    size_t payload = 0;
    for (int i = 0; i < 8; i++) {
        if (sizes[i] > SIZE_MAX - payload) return -1;
        payload += sizes[i];
    }
    if (payload > SIZE_MAX - sizeof(WuBuDedupHeader)) return -1;
    size_t expected_total = sizeof(WuBuDedupHeader) + payload;

    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -3; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return -3; }
    if ((uint64_t)sz < (uint64_t)sizeof(WuBuDedupHeader)) {
        fclose(fp);
        return -3;
    }
    if ((uint64_t)sz != (uint64_t)expected_total) {
        fclose(fp);
        return -6;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -3; }
    unsigned char *buf = (unsigned char *)malloc(expected_total);
    if (!buf) { fclose(fp); return -9; }
    size_t got = fread(buf, 1u, expected_total, fp);
    fclose(fp);
    if (got != expected_total) { free(buf); return -6; }

    WuBuDedupHeader h;
    memcpy(&h, buf, sizeof(h));
    if (h.magic != WUBU_DEDUP_FILE_MAGIC) { free(buf); return -4; }
    if (h.schema != WUBU_DEDUP_SCHEMA_TAG) { free(buf); return -5; }
    if (h.payload_bytes != (uint64_t)payload) { free(buf); return -6; }
    if (h.exact_cap != f->exact_cap ||
        h.open_cap != f->open_cap ||
        h.bloom_words != (uint32_t)f->bloom_words ||
        h.lsh_buckets != f->lsh_buckets ||
        h.lsh_cap != f->lsh_cap ||
        h.lsh_rows != f->lsh_rows ||
        h.lsh_bands != f->lsh_bands ||
        h.lsh_rows_per_band != f->lsh_rows_per_band ||
        h.cm_depth != f->cm_depth ||
        h.cm_width != f->cm_width) {
        free(buf);
        return -5;
    }
    if (h.exact_count > h.exact_cap || h.open_count > h.open_cap ||
        h.docs_accepted > h.docs_seen || h.docs_rejected > h.docs_seen ||
        h.docs_rejected > h.docs_seen - h.docs_accepted ||
        h.bytes_accepted > h.bytes_seen || h.bloom_hits > h.bloom_probes) {
        free(buf);
        return -5;
    }

    WuBuDedupHeader hz = h;
    hz.crc32 = 0u;
    uint32_t crc_actual = wubu_crc32_update(
        wubu_crc32(&hz, sizeof(hz)), buf + sizeof(hz), payload);
    if (crc_actual != h.crc32) { free(buf); return -7; }

    size_t offsets[8];
    size_t off = 0u;
    for (int i = 0; i < 8; i++) {
        offsets[i] = off;
        off += sizes[i];
    }

    const unsigned char *payload_ptr = buf + sizeof(h);
    WuBuDedupFilter staged = *f;
    staged.exact_keys = (uint64_t *)(void *)(payload_ptr + offsets[0]);
    staged.exact_used = (uint8_t *)(void *)(payload_ptr + offsets[1]);
    staged.bloom = (uint64_t *)(void *)(payload_ptr + offsets[2]);
    staged.lsh_counts = (uint32_t *)(void *)(payload_ptr + offsets[3]);
    staged.lsh_sigs = (uint64_t *)(void *)(payload_ptr + offsets[4]);
    staged.open_keys = (uint64_t *)(void *)(payload_ptr + offsets[5]);
    staged.open_used = (uint8_t *)(void *)(payload_ptr + offsets[6]);
    staged.cm_sketch = (uint16_t *)(void *)(payload_ptr + offsets[7]);
    staged.exact_count = h.exact_count;
    staged.open_count = h.open_count;
    staged.docs_seen = h.docs_seen;
    staged.docs_accepted = h.docs_accepted;
    staged.docs_rejected = h.docs_rejected;
    staged.reject_exact = h.reject_exact;
    staged.reject_bloom = h.reject_bloom;
    staged.reject_minhash = h.reject_minhash;
    staged.reject_countmin = h.reject_countmin;
    staged.reject_fraction = h.reject_fraction;
    staged.page_skips = h.page_skips;
    staged.bytes_seen = h.bytes_seen;
    staged.bytes_accepted = h.bytes_accepted;
    staged.bloom_probes = h.bloom_probes;
    staged.bloom_hits = h.bloom_hits;
    if (wubu_dedup_state_hash(&staged) != h.state_hash) {
        free(buf);
        return -8;
    }

    void *ptrs[8] = {
        f->exact_keys, f->exact_used, f->bloom, f->lsh_counts,
        f->lsh_sigs, f->open_keys, f->open_used, f->cm_sketch
    };
    for (int i = 0; i < 8; i++) {
        if (sizes[i] > 0) {
            if (!ptrs[i]) { free(buf); return -1; }
            memcpy(ptrs[i], payload_ptr + offsets[i], sizes[i]);
        }
    }
    free(buf);

    f->exact_count = h.exact_count;
    f->open_count = h.open_count;
    f->docs_seen = h.docs_seen;
    f->docs_accepted = h.docs_accepted;
    f->docs_rejected = h.docs_rejected;
    f->reject_exact = h.reject_exact;
    f->reject_bloom = h.reject_bloom;
    f->reject_minhash = h.reject_minhash;
    f->reject_countmin = h.reject_countmin;
    f->reject_fraction = h.reject_fraction;
    f->page_skips = h.page_skips;
    f->bytes_seen = h.bytes_seen;
    f->bytes_accepted = h.bytes_accepted;
    f->bloom_probes = h.bloom_probes;
    f->bloom_hits = h.bloom_hits;
    return 0;
}

/* ========================================================================== */
/* 5. EXP3 basin bandit + dynamic basin temperature scheduler                 */
/* ========================================================================== */

void wubu_bandit_config_default(WuBuBanditConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->seed = 0x9e3779b97f4a7c15ULL;
    cfg->eta = 0.15;
    cfg->gamma_init = 0.10;
    cfg->gamma_min = 0.01;
    cfg->gamma_decay = 0.999;
    cfg->temp_init = 1.0;
    cfg->temp_min = 0.25;
    cfg->temp_max = 4.0;
    cfg->temp_lr = 0.02;
    cfg->target_entropy_frac = 0.80;
    cfg->min_prob = 0.01;
    cfg->weight_min = 1e-6;
    cfg->weight_max = 1e6;
    cfg->reward_clip_lo = 0.0;
    cfg->reward_clip_hi = 4.0;
    cfg->loss_clip_lo = 0.0;
    cfg->loss_clip_hi = 64.0;
    cfg->ema_alpha = 0.1;
    cfg->ucb_scale = 0.05;
    cfg->ramp_steps = 0.0;
    cfg->worst_loss_gap = 1e9;
    cfg->worst_boost = 0.0;
    cfg->epoch_penalty = 0.0;
    cfg->reward_mode = WUBU_REWARD_INVERSE;
    cfg->frozen = false;
}

static int bandit_recompute(WuBuBasinBandit *b, bool adapt_temp)
{
    if (!b || b->n_basins == 0u || b->n_basins > WUBU_CURRICULUM_MAX_BASINS) {
        return -1;
    }
    uint32_t K = b->n_basins;
    double logK = log((double)K);

    if (b->cfg.frozen) {
        double p = 1.0 / (double)K;
        for (uint32_t i = 0; i < K; i++) b->probs[i] = p;
        b->entropy = logK;
        for (uint32_t i = 0; i < K; i++) {
            b->basin_temp[i] = b->cfg.temp_min +
                (b->cfg.temp_max - b->cfg.temp_min) * (1.0 - p);
        }
        return 0;
    }

    double T = clampd(b->temperature, b->cfg.temp_min, b->cfg.temp_max);
    if (T <= 0.0) T = 1.0;
    double avg_pulls = (b->total_pulls > 0)
                       ? (double)b->total_pulls / (double)K : 0.0;
    double max_score = -DBL_MAX;
    uint32_t active = 0;
    for (uint32_t i = 0; i < K; i++) {
        if (b->blocked[i]) {
            b->probs[i] = 0.0;
            continue;
        }
        active++;
        double w = b->weights[i];
        if (!isfinite(w) || w < b->cfg.weight_min) w = b->cfg.weight_min;
        double score = log(w);
        if (b->cfg.epoch_penalty > 0.0 && avg_pulls > 0.0) {
            double epochs = (double)b->pulls[i] / avg_pulls;
            if (epochs > 1.0) score -= b->cfg.epoch_penalty * (epochs - 1.0);
        }
        if (b->cfg.ucb_scale > 0.0) {
            score += b->cfg.ucb_scale *
                     sqrt(log((double)b->t + 2.0) / ((double)b->pulls[i] + 1.0));
        }
        b->probs[i] = score;
        if (score > max_score) max_score = score;
    }

    if (active == 0u) {
        double p = 1.0 / (double)K;
        for (uint32_t i = 0; i < K; i++) {
            b->probs[i] = p;
            b->basin_temp[i] = b->cfg.temp_min;
        }
        b->entropy = logK;
        return 0;
    }

    double sum = 0.0;
    for (uint32_t i = 0; i < K; i++) {
        if (b->blocked[i]) continue;
        double e = exp((b->probs[i] - max_score) / T);
        if (!isfinite(e)) e = 0.0;
        b->probs[i] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        for (uint32_t i = 0; i < K; i++) b->probs[i] = b->blocked[i] ? 0.0 : 1.0;
        sum = (double)active;
    }
    for (uint32_t i = 0; i < K; i++) {
        if (b->blocked[i]) continue;
        b->probs[i] /= sum;
    }

    double gamma = clampd(b->gamma, 0.0, 1.0);
    double p_floor = clampd(b->cfg.min_prob, 0.0, 1.0 / (double)K);
    sum = 0.0;
    for (uint32_t i = 0; i < K; i++) {
        if (b->blocked[i]) continue;
        double p = (1.0 - gamma) * b->probs[i] + gamma / (double)K;
        if (p < p_floor) p = p_floor;
        b->probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        for (uint32_t i = 0; i < K; i++) {
            b->probs[i] = b->blocked[i] ? 0.0 : 1.0 / (double)active;
        }
    } else {
        for (uint32_t i = 0; i < K; i++) {
            if (!b->blocked[i]) b->probs[i] /= sum;
        }
    }

    /* W2500-0813: interpolate from uniform manual shares to bandit shares. */
    if (b->cfg.ramp_steps > 0.0) {
        double r = clampd((double)b->t / b->cfg.ramp_steps, 0.0, 1.0);
        sum = 0.0;
        for (uint32_t i = 0; i < K; i++) {
            if (b->blocked[i]) continue;
            b->probs[i] = (1.0 - r) / (double)K + r * b->probs[i];
            sum += b->probs[i];
        }
        if (sum > 0.0) {
            for (uint32_t i = 0; i < K; i++) {
                if (!b->blocked[i]) b->probs[i] /= sum;
            }
        }
    }

    double H = 0.0;
    for (uint32_t i = 0; i < K; i++) {
        if (b->probs[i] > 0.0) H -= b->probs[i] * log(b->probs[i]);
    }
    if (H < 0.0) H = 0.0;
    b->entropy = H;

    if (adapt_temp && b->t > 0 && b->cfg.temp_lr > 0.0) {
        double target = clampd(b->cfg.target_entropy_frac, 0.0, 1.0) * logK;
        if (H < target) {
            b->temperature *= (1.0 + b->cfg.temp_lr);
        } else if (H > target) {
            b->temperature *= (1.0 - b->cfg.temp_lr);
        }
        b->temperature = clampd(b->temperature, b->cfg.temp_min, b->cfg.temp_max);
    }

    for (uint32_t i = 0; i < K; i++) {
        double t = b->cfg.temp_min +
                   (b->cfg.temp_max - b->cfg.temp_min) * (1.0 - b->probs[i]);
        b->basin_temp[i] = clampd(t, b->cfg.temp_min, b->cfg.temp_max);
    }
    return 0;
}

int wubu_bandit_init(WuBuBasinBandit *b, const WuBuBanditConfig *cfg,
                     uint32_t n_basins)
{
    if (!b || !cfg || n_basins == 0u || n_basins > WUBU_CURRICULUM_MAX_BASINS) {
        return -1;
    }
    memset(b, 0, sizeof(*b));
    b->cfg = *cfg;
    b->n_basins = n_basins;
    b->weights = (double *)calloc(n_basins, sizeof(double));
    b->probs = (double *)calloc(n_basins, sizeof(double));
    b->ema_loss = (double *)calloc(n_basins, sizeof(double));
    b->basin_temp = (double *)calloc(n_basins, sizeof(double));
    b->prev_regret = (double *)calloc(n_basins, sizeof(double));
    b->pulls = (uint64_t *)calloc(n_basins, sizeof(uint64_t));
    b->blocked = (uint8_t *)calloc(n_basins, sizeof(uint8_t));
    if (!b->weights || !b->probs || !b->ema_loss || !b->basin_temp ||
        !b->prev_regret || !b->pulls || !b->blocked) {
        wubu_bandit_destroy(b);
        return -2;
    }
    for (uint32_t i = 0; i < n_basins; i++) {
        b->weights[i] = 1.0;
        b->ema_loss[i] = -1.0;
        b->basin_temp[i] = cfg->temp_init;
    }
    b->gamma = cfg->gamma_init;
    b->temperature = cfg->temp_init;
    b->t = 0;
    b->total_pulls = 0;
    b->lagrange_boosts = 0;
    wubu_rng_seed(&b->rng, cfg->seed);
    return bandit_recompute(b, false);
}

void wubu_bandit_destroy(WuBuBasinBandit *b)
{
    if (!b) return;
    free(b->weights);
    free(b->probs);
    free(b->ema_loss);
    free(b->basin_temp);
    free(b->prev_regret);
    free(b->pulls);
    free(b->blocked);
    memset(b, 0, sizeof(*b));
}

int wubu_bandit_refresh(WuBuBasinBandit *b)
{
    return bandit_recompute(b, true);
}

int wubu_bandit_select(WuBuBasinBandit *b, uint32_t *out_basin,
                       double *out_temp)
{
    if (!b || !out_basin || b->n_basins == 0u) return -1;
    double u = wubu_rng_uniform(&b->rng);
    double acc = 0.0;
    uint32_t chosen = b->n_basins;
    for (uint32_t i = 0; i < b->n_basins; i++) {
        acc += b->probs[i];
        if (u < acc) {
            chosen = i;
            break;
        }
    }
    if (chosen == b->n_basins) {
        for (uint32_t i = b->n_basins; i > 0u; i--) {
            if (b->probs[i - 1u] > 0.0 && !b->blocked[i - 1u]) {
                chosen = i - 1u;
                break;
            }
        }
    }
    if (chosen == b->n_basins) chosen = 0;
    *out_basin = chosen;
    if (out_temp) *out_temp = b->basin_temp[chosen];
    return 0;
}

int wubu_bandit_update(WuBuBasinBandit *b, uint32_t basin,
                       double loss, uint64_t samples)
{
    if (!b || basin >= b->n_basins) return -1;
    (void)samples;
    if (!isfinite(loss)) loss = b->cfg.loss_clip_hi;
    double cl = clampd(loss, b->cfg.loss_clip_lo, b->cfg.loss_clip_hi);

    double prev = b->ema_loss[basin];
    double reward;
    if (prev < 0.0) {
        b->ema_loss[basin] = cl;
        reward = 1.0 / (1.0 + fmax(cl, 0.0));
    } else {
        b->ema_loss[basin] = (1.0 - b->cfg.ema_alpha) * prev +
                             b->cfg.ema_alpha * cl;
        if (b->cfg.reward_mode == WUBU_REWARD_IMPROVEMENT) {
            reward = clampd(prev - cl + 0.5, 0.0, 1.0);
        } else if (b->cfg.reward_mode == WUBU_REWARD_ZSCORE) {
            double mean = 0.0;
            double var = 0.0;
            uint32_t obs = 0;
            for (uint32_t i = 0; i < b->n_basins; i++) {
                if (b->ema_loss[i] < 0.0) continue;
                mean += b->ema_loss[i];
                obs++;
            }
            if (obs > 0u) mean /= (double)obs;
            for (uint32_t i = 0; i < b->n_basins; i++) {
                if (b->ema_loss[i] < 0.0) continue;
                double d = b->ema_loss[i] - mean;
                var += d * d;
            }
            double sd = (obs > 0u) ? sqrt(var / (double)obs + 1e-9) : 1.0;
            double z = (b->ema_loss[basin] - mean) / sd;
            reward = 1.0 / (1.0 + exp(clampd(z, -30.0, 30.0)));
        } else {
            reward = 1.0 / (1.0 + fmax(b->ema_loss[basin], 0.0));
        }
    }
    reward = clampd(reward, b->cfg.reward_clip_lo, b->cfg.reward_clip_hi);

    if (!b->cfg.frozen) {
        double p = fmax(b->probs[basin], b->cfg.min_prob);
        if (p < 1e-12) p = 1e-12;
        double gain = reward / p;
        double lw = log(fmax(b->weights[basin], 1e-300)) +
                    b->cfg.eta * gain;
        b->weights[basin] = clampd(exp(clampd(lw, -700.0, 700.0)),
                                   b->cfg.weight_min, b->cfg.weight_max);
        double wmax = b->cfg.weight_min;
        for (uint32_t i = 0; i < b->n_basins; i++) {
            if (b->weights[i] > wmax) wmax = b->weights[i];
        }
        if (wmax > 0.0) {
            for (uint32_t i = 0; i < b->n_basins; i++) {
                b->weights[i] = clampd(b->weights[i] / wmax,
                                       b->cfg.weight_min, b->cfg.weight_max);
            }
        }
        b->gamma = clampd(b->gamma * b->cfg.gamma_decay,
                          b->cfg.gamma_min, b->cfg.gamma_init);
    }

    b->pulls[basin]++;
    b->total_pulls++;
    b->t++;

    /* W2500-0818: Lagrangian worst-domain constraint. */
    if (!b->cfg.frozen && b->cfg.worst_loss_gap > 0.0 &&
        b->cfg.worst_boost > 0.0) {
        double mean = 0.0;
        double worst = -1.0;
        uint32_t worst_i = 0;
        uint32_t obs = 0;
        for (uint32_t i = 0; i < b->n_basins; i++) {
            if (b->ema_loss[i] < 0.0) continue;
            mean += b->ema_loss[i];
            obs++;
            if (b->ema_loss[i] > worst) {
                worst = b->ema_loss[i];
                worst_i = i;
            }
        }
        if (obs > 1u) {
            mean /= (double)obs;
            if (worst - mean > b->cfg.worst_loss_gap) {
                b->weights[worst_i] = clampd(
                    b->weights[worst_i] * (1.0 + b->cfg.worst_boost),
                    b->cfg.weight_min, b->cfg.weight_max);
                b->lagrange_boosts++;
            }
        }
    }

    return bandit_recompute(b, true);
}

int wubu_bandit_mask(WuBuBasinBandit *b, uint32_t basin, bool blocked)
{
    if (!b || basin >= b->n_basins) return -1;
    b->blocked[basin] = blocked ? 1u : 0u;
    return bandit_recompute(b, false);
}

double wubu_bandit_entropy(const WuBuBasinBandit *b)
{
    return b ? b->entropy : 0.0;
}

uint64_t wubu_bandit_state_hash(const WuBuBasinBandit *b)
{
    if (!b) return 0;
    WuBuXxHash64 st;
    wubu_xxh64_init(&st, 0x9e3779b97f4a7c15ULL);
    hash_u64(&st, b->n_basins);
    hash_u64(&st, b->t);
    hash_u64(&st, b->total_pulls);
    hash_u64(&st, b->lagrange_boosts);
    hash_double(&st, b->gamma);
    hash_double(&st, b->temperature);
    hash_double(&st, b->entropy);
    hash_u64(&st, b->rng.state);
    hash_u64(&st, b->cfg.frozen ? 1u : 0u);
    for (uint32_t i = 0; i < b->n_basins; i++) {
        hash_double(&st, b->weights[i]);
        hash_double(&st, b->probs[i]);
        hash_double(&st, b->ema_loss[i]);
        hash_double(&st, b->basin_temp[i]);
        hash_u64(&st, b->pulls[i]);
        hash_u64(&st, b->blocked[i]);
    }
    return wubu_xxh64_digest(&st);
}

int wubu_bandit_serialize(const WuBuBasinBandit *b, char *buf, size_t cap)
{
    if (!b || !buf || cap == 0u) return -1;
    int off = snprintf(buf, cap,
                       "wubu-bandit\n"
                       "n=%u\n"
                       "t=%llu\n"
                       "gamma=%.17g\n"
                       "temperature=%.17g\n"
                       "entropy=%.17g\n"
                       "total_pulls=%llu\n"
                       "lagrange=%llu\n"
                       "rng=%016llx\n",
                       b->n_basins,
                       (unsigned long long)b->t,
                       b->gamma,
                       b->temperature,
                       b->entropy,
                       (unsigned long long)b->total_pulls,
                       (unsigned long long)b->lagrange_boosts,
                       (unsigned long long)b->rng.state);
    if (off < 0 || (size_t)off >= cap) return -1;
    for (uint32_t i = 0; i < b->n_basins; i++) {
        int n = snprintf(buf + off, cap - (size_t)off,
                         "basin %u %.17g %.17g %llu %u\n",
                         i, b->weights[i], b->ema_loss[i],
                         (unsigned long long)b->pulls[i],
                         (unsigned)b->blocked[i]);
        if (n < 0 || (size_t)n >= cap - (size_t)off) return -1;
        off += n;
    }
    uint64_t cks = wubu_xxh64(buf, (size_t)off, 0);
    int n = snprintf(buf + off, cap - (size_t)off,
                     "checksum=%016llx\n", (unsigned long long)cks);
    if (n < 0 || (size_t)n >= cap - (size_t)off) return -1;
    off += n;
    return off;
}

int wubu_bandit_deserialize(WuBuBasinBandit *b, const char *text)
{
    if (!b || !text) return -1;
    const char *ck = strstr(text, "checksum=");
    if (!ck) return -2;
    unsigned long long stored = 0;
    if (sscanf(ck, "checksum=%llx", &stored) != 1) return -3;
    uint64_t actual = wubu_xxh64(text, (size_t)(ck - text), 0);
    if (actual != (uint64_t)stored) return -4;

    uint32_t n = 0;
    unsigned long long t = 0, total_pulls = 0, lagrange = 0, rng_state = 0;
    double gamma = 0.0, temp = 0.0, entropy = 0.0;
    uint32_t seen_basins = 0;
    const char *p = text;
    while (p < ck) {
        const char *nl = strchr(p, '\n');
        if (!nl) break;
        if (strncmp(p, "n=", 2) == 0) {
            if (sscanf(p, "n=%u", &n) != 1) return -5;
        } else if (strncmp(p, "t=", 2) == 0) {
            if (sscanf(p, "t=%llu", &t) != 1) return -5;
        } else if (strncmp(p, "gamma=", 6) == 0) {
            if (sscanf(p, "gamma=%lf", &gamma) != 1) return -5;
        } else if (strncmp(p, "temperature=", 12) == 0) {
            if (sscanf(p, "temperature=%lf", &temp) != 1) return -5;
        } else if (strncmp(p, "entropy=", 8) == 0) {
            if (sscanf(p, "entropy=%lf", &entropy) != 1) return -5;
        } else if (strncmp(p, "total_pulls=", 12) == 0) {
            if (sscanf(p, "total_pulls=%llu", &total_pulls) != 1) return -5;
        } else if (strncmp(p, "lagrange=", 9) == 0) {
            if (sscanf(p, "lagrange=%llu", &lagrange) != 1) return -5;
        } else if (strncmp(p, "rng=", 4) == 0) {
            if (sscanf(p, "rng=%llx", &rng_state) != 1) return -5;
        } else if (strncmp(p, "basin ", 6) == 0) {
            unsigned idx = 0, blk = 0;
            double w = 0.0, ema = 0.0;
            unsigned long long pulls = 0;
            if (sscanf(p, "basin %u %lf %lf %llu %u",
                       &idx, &w, &ema, &pulls, &blk) != 5) return -5;
            if (idx >= b->n_basins) return -6;
            b->weights[idx] = w;
            b->ema_loss[idx] = ema;
            b->pulls[idx] = (uint64_t)pulls;
            b->blocked[idx] = (blk != 0u) ? 1u : 0u;
            seen_basins++;
        }
        p = nl + 1;
    }
    if (n != b->n_basins || seen_basins != b->n_basins) return -7;
    b->t = (uint64_t)t;
    b->total_pulls = (uint64_t)total_pulls;
    b->lagrange_boosts = (uint64_t)lagrange;
    b->gamma = gamma;
    b->temperature = temp;
    b->entropy = entropy;
    b->rng.state = (uint64_t)rng_state;
    if (bandit_recompute(b, false) != 0) return -8;
    b->temperature = clampd(temp, b->cfg.temp_min, b->cfg.temp_max);
    b->entropy = entropy;
    return 0;
}

int wubu_bandit_save(const WuBuBasinBandit *b, const char *path)
{
    if (!b || !path) return -1;
    size_t cap = 256u + (size_t)b->n_basins * 128u;
    char *buf = (char *)malloc(cap);
    if (!buf) return -2;
    int n = wubu_bandit_serialize(b, buf, cap);
    if (n < 0) {
        free(buf);
        return -3;
    }
    int rc = write_bytes_atomic(path, buf, (size_t)n);
    free(buf);
    return rc;
}

int wubu_bandit_load(WuBuBasinBandit *b, const char *path)
{
    if (!b || !path) return -1;
    char *text = read_text_file(path, NULL);
    if (!text) return -2;
    int rc = wubu_bandit_deserialize(b, text);
    free(text);
    return rc;
}

/* ========================================================================== */
/* 6. Difficulty-aware loss-gradient curriculum weighting                     */
/* ========================================================================== */

void wubu_difficulty_config_default(WuBuDifficultyConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->ema_alpha = 0.1;
    cfg->var_eps = 1e-6;
    cfg->loss_clip_lo = 0.0;
    cfg->loss_clip_hi = 64.0;
    cfg->grad_clip = 100.0;
    cfg->loss_weight = 1.0;
    cfg->grad_weight = 0.5;
    cfg->entropy_weight = 0.25;
    cfg->entropy_ref_bits = 8.0;
    cfg->easy_bias = 0.5;
    cfg->hard_bias = 1.5;
    cfg->anneal_bias_scale = 1.25;
    cfg->weight_floor = 0.1;
    cfg->weight_ceiling = 10.0;
    cfg->band_low_z = 2.5;
    cfg->band_high_z = 2.5;
    cfg->plateau_eps = 1e-4;
    cfg->plateau_patience = 16u;
    cfg->n_buckets = 4u;
    cfg->bucket_length_mix = 0.25;
}

int wubu_difficulty_init(WuBuDifficultyCurriculum *c,
                         const WuBuDifficultyConfig *cfg)
{
    if (!c || !cfg) return -1;
    if (cfg->n_buckets < 2u || cfg->n_buckets > 16u) return -2;
    memset(c, 0, sizeof(*c));
    c->cfg = *cfg;
    if (c->cfg.var_eps <= 0.0) c->cfg.var_eps = 1e-9;
    if (c->cfg.weight_floor <= 0.0) c->cfg.weight_floor = 1e-6;
    if (c->cfg.weight_ceiling < c->cfg.weight_floor) {
        c->cfg.weight_ceiling = c->cfg.weight_floor;
    }
    c->ema_loss = -1.0;
    c->best_loss = DBL_MAX;
    c->progress = 0.0;
    return 0;
}

void wubu_difficulty_destroy(WuBuDifficultyCurriculum *c)
{
    if (c) memset(c, 0, sizeof(*c));
}

void wubu_difficulty_set_progress(WuBuDifficultyCurriculum *c, double progress)
{
    if (c) c->progress = clampd(progress, 0.0, 1.0);
}

void wubu_difficulty_set_anneal(WuBuDifficultyCurriculum *c, bool anneal_mode)
{
    if (c) c->anneal_mode = anneal_mode;
}

int wubu_difficulty_weigh(WuBuDifficultyCurriculum *c,
                          double loss, double grad_norm, double entropy_bits,
                          double *out_weight, double *out_difficulty)
{
    if (!c || !out_weight || !out_difficulty) return -1;
    double cl = clampd(loss, c->cfg.loss_clip_lo, c->cfg.loss_clip_hi);
    double cg = clampd(fmax(grad_norm, 0.0), 0.0, c->cfg.grad_clip);
    double ce = clampd(entropy_bits, 0.0,
                       c->cfg.entropy_ref_bits > 0.0 ? c->cfg.entropy_ref_bits : 1.0);

    c->steps++;
    double n = (double)c->steps;
    double delta_l = cl - c->mean_loss;
    c->mean_loss += delta_l / n;
    c->var_loss += delta_l * (cl - c->mean_loss);

    double delta_g = cg - c->mean_grad;
    c->mean_grad += delta_g / n;
    c->var_grad += delta_g * (cg - c->mean_grad);

    double sd_l = sqrt(fmax(c->var_loss / n, 0.0) + c->cfg.var_eps);
    double sd_g = sqrt(fmax(c->var_grad / n, 0.0) + c->cfg.var_eps);
    double z_l = (cl - c->mean_loss) / sd_l;
    double z_g = (cg - c->mean_grad) / sd_g;
    double e_norm = (c->cfg.entropy_ref_bits > 0.0)
                    ? ce / c->cfg.entropy_ref_bits : 0.0;

    double score = c->cfg.loss_weight * z_l +
                   c->cfg.grad_weight * z_g +
                   c->cfg.entropy_weight * (e_norm - 0.5);
    double difficulty = 1.0 / (1.0 + exp(-clampd(score, -50.0, 50.0)));
    double bias_scale = c->anneal_mode ? c->cfg.anneal_bias_scale : 1.0;

    double p = clampd(c->progress, 0.0, 1.0);
    double early = -(c->cfg.easy_bias * bias_scale) * difficulty;
    double late = (c->cfg.hard_bias * bias_scale) * difficulty;
    double logw = (1.0 - p) * early + p * late;
    double weight = exp(clampd(logw, -50.0, 50.0));
    weight = clampd(weight, c->cfg.weight_floor, c->cfg.weight_ceiling);

    if (c->ema_loss < 0.0) {
        c->ema_loss = cl;
        c->best_loss = cl;
        c->plateau_steps = 0;
    } else {
        c->ema_loss = (1.0 - c->cfg.ema_alpha) * c->ema_loss +
                      c->cfg.ema_alpha * cl;
        if (cl < c->best_loss - c->cfg.plateau_eps) {
            c->best_loss = cl;
            c->plateau_steps = 0;
        } else {
            c->plateau_steps++;
        }
    }

    c->last_difficulty = difficulty;
    c->last_weight = weight;
    *out_weight = weight;
    *out_difficulty = difficulty;
    return 0;
}

bool wubu_difficulty_accept_loss(WuBuDifficultyCurriculum *c, double loss)
{
    if (!c) return true;
    if (!isfinite(loss)) {
        c->rejected_high++;
        return false;
    }
    if (c->steps < 2u) {
        c->accepted++;
        return true;
    }
    double n = (double)c->steps;
    double sd = sqrt(fmax(c->var_loss / n, 0.0) + c->cfg.var_eps);
    double high = c->mean_loss + c->cfg.band_high_z * sd;
    double low = c->mean_loss - c->cfg.band_low_z * sd;
    if (c->cfg.band_high_z > 0.0 && loss > high) {
        c->rejected_high++;
        return false;
    }
    if (c->cfg.band_low_z > 0.0 && c->progress > 0.5 && loss < low) {
        c->rejected_low++;
        return false;
    }
    c->accepted++;
    return true;
}

bool wubu_difficulty_is_plateau(const WuBuDifficultyCurriculum *c)
{
    if (!c || c->cfg.plateau_patience == 0u) return false;
    return c->plateau_steps >= c->cfg.plateau_patience;
}

uint32_t wubu_difficulty_bucket(const WuBuDifficultyCurriculum *c,
                                double difficulty, double length_norm)
{
    if (!c) return 0;
    uint32_t n = c->cfg.n_buckets ? c->cfg.n_buckets : 2u;
    double mix = clampd(c->cfg.bucket_length_mix, 0.0, 1.0);
    double d = clampd(difficulty, 0.0, 1.0);
    double l = clampd(length_norm, 0.0, 1.0);
    double total = (1.0 - mix) * d + mix * l;
    uint32_t b = (uint32_t)(total * (double)n);
    if (b >= n) b = n - 1u;
    return b;
}

double wubu_difficulty_bucket_weight(const WuBuDifficultyCurriculum *c,
                                     uint32_t bucket)
{
    if (!c) return 1.0;
    uint32_t n = c->cfg.n_buckets ? c->cfg.n_buckets : 2u;
    if (bucket >= n) bucket = n - 1u;
    double target = clampd(c->progress, 0.0, 1.0) * (double)(n - 1u);
    double dist = (double)bucket - target;
    double sigma = (double)n;
    double w = exp(-0.5 * (dist / sigma) * (dist / sigma));
    if (w < c->cfg.weight_floor) w = c->cfg.weight_floor;
    if (w > 1.0) w = 1.0;
    return w;
}

void wubu_difficulty_set_bucket_order(const WuBuDifficultyCurriculum *c,
                                      uint32_t *order)
{
    if (!c || !order) return;
    uint32_t n = c->cfg.n_buckets ? c->cfg.n_buckets : 2u;
    double target = clampd(c->progress, 0.0, 1.0) * (double)(n - 1u);
    for (uint32_t i = 0; i < n; i++) order[i] = i;
    /* Stable insertion sort by distance to the active curriculum tier. */
    for (uint32_t i = 1; i < n; i++) {
        uint32_t v = order[i];
        double dv = fabs((double)v - target);
        uint32_t j = i;
        while (j > 0u) {
            double dj = fabs((double)order[j - 1u] - target);
            if (dj < dv || (dj == dv && order[j - 1u] <= v)) break;
            order[j] = order[j - 1u];
            j--;
        }
        order[j] = v;
    }
}

/* ========================================================================== */
/* 7. Perplexity / entropy anomaly quarantine                                 */
/* ========================================================================== */

void wubu_quarantine_config_default(WuBuQuarantineConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->z_threshold = 4.0;
    cfg->hysteresis = 0.5;
    cfg->min_perplexity = 1.0;
    cfg->max_perplexity = 1.0e6;
    cfg->min_entropy_bits = 0.5;
    cfg->max_entropy_bits = 7.95;
    cfg->ema_alpha = 0.1;
    cfg->var_eps = 1e-6;
    cfg->warmup_samples = 32u;
    cfg->capacity_log2 = 6u;
    cfg->release_after = 8u;
    cfg->max_loss = 100.0;
}

int wubu_quarantine_init(WuBuQuarantine *q, const WuBuQuarantineConfig *cfg,
                         uint32_t n_basins)
{
    if (!q || !cfg || n_basins == 0u || n_basins > WUBU_CURRICULUM_MAX_BASINS) {
        return -1;
    }
    if (cfg->capacity_log2 < 1u || cfg->capacity_log2 > 16u) return -2;
    if (cfg->z_threshold <= 0.0 || cfg->hysteresis < 0.0 ||
        cfg->hysteresis > 1.0) return -3;
    memset(q, 0, sizeof(*q));
    q->cfg = *cfg;
    if (q->cfg.var_eps <= 0.0) q->cfg.var_eps = 1e-9;
    q->n_basins = n_basins;
    if (next_pow2_log2(cfg->capacity_log2, &q->cap) != 0) return -4;
    q->ring = (WuBuQuarantineEntry *)calloc(q->cap, sizeof(*q->ring));
    q->basin_blocked = (uint8_t *)calloc(n_basins, sizeof(uint8_t));
    q->basin_healthy = (uint32_t *)calloc(n_basins, sizeof(uint32_t));
    if (!q->ring || !q->basin_blocked || !q->basin_healthy) {
        wubu_quarantine_destroy(q);
        return -5;
    }
    q->ema_loss = -1.0;
    q->ema_ppl = -1.0;
    q->ema_entropy = -1.0;
    wubu_rng_seed(&q->rng, 0x9e3779b97f4a7c15ULL);
    return 0;
}

void wubu_quarantine_destroy(WuBuQuarantine *q)
{
    if (!q) return;
    free(q->ring);
    free(q->basin_blocked);
    free(q->basin_healthy);
    memset(q, 0, sizeof(*q));
}

static void welford_add(double *mean, double *var, uint64_t n, double x)
{
    double d = x - *mean;
    *mean += d / (double)n;
    *var += d * (x - *mean);
}

static double welford_z(const double *mean, const double *var, uint64_t n,
                        double eps, double x)
{
    if (n < 2u) return 0.0;
    double sd = sqrt(fmax(*var / (double)n, 0.0) + eps);
    if (sd <= 0.0) return 0.0;
    return fabs(x - *mean) / sd;
}

static void quarantine_record(WuBuQuarantine *q, uint32_t basin, uint64_t step,
                              double loss, double ppl, double entropy,
                              uint32_t reason)
{
    WuBuQuarantineEntry e;
    memset(&e, 0, sizeof(e));
    e.id = q->next_id++;
    e.basin = basin;
    e.step = step;
    e.loss = loss;
    e.perplexity = ppl;
    e.entropy_bits = entropy;
    e.reason = reason;
    e.healthy_steps = 0;
    q->ring[q->head] = e;
    q->head = (q->head + 1u) % q->cap;
    if (q->count < q->cap) q->count++;
}

uint32_t wubu_quarantine_check(WuBuQuarantine *q, uint32_t basin,
                               double loss, double entropy_bits, uint64_t step)
{
    if (!q || basin >= q->n_basins) return WUBU_QUARANTINE_HEALTHY;

    bool finite_input = isfinite(loss) && isfinite(entropy_bits) &&
                        loss >= 0.0 && loss <= q->cfg.max_loss;
    double ppl = DBL_MAX;
    if (finite_input) {
        double l = clampd(loss, 0.0, log(DBL_MAX));
        ppl = exp(l);
        if (!isfinite(ppl)) {
            finite_input = false;
            ppl = DBL_MAX;
        }
    }
    double ent = isfinite(entropy_bits) ? entropy_bits : 0.0;

    uint32_t reason = WUBU_QUARANTINE_HEALTHY;
    if (!finite_input) {
        reason = WUBU_QUARANTINE_NONFINITE;
    } else if (ppl > q->cfg.max_perplexity) {
        reason = WUBU_QUARANTINE_HIGH_PERPLEXITY;
    } else if (ppl < q->cfg.min_perplexity) {
        reason = WUBU_QUARANTINE_LOW_PERPLEXITY;
    } else if (ent > q->cfg.max_entropy_bits) {
        reason = WUBU_QUARANTINE_HIGH_ENTROPY;
    } else if (ent < q->cfg.min_entropy_bits) {
        reason = WUBU_QUARANTINE_LOW_ENTROPY;
    }

    double z_ppl = 0.0;
    double z_ent = 0.0;
    if (reason == WUBU_QUARANTINE_HEALTHY &&
        q->samples >= q->cfg.warmup_samples) {
        z_ppl = welford_z(&q->mean_ppl, &q->var_ppl, q->samples,
                          q->cfg.var_eps, ppl);
        z_ent = welford_z(&q->mean_entropy, &q->var_entropy, q->samples,
                          q->cfg.var_eps, ent);
        double z_limit = q->cfg.z_threshold;
        if (q->basin_blocked[basin]) z_limit *= q->cfg.hysteresis;
        if (z_ppl > z_limit || z_ent > z_limit) {
            reason = WUBU_QUARANTINE_ZSCORE;
        }
    }

    if (q->basin_blocked[basin]) {
        if (reason == WUBU_QUARANTINE_HEALTHY) {
            q->basin_healthy[basin]++;
            if (q->basin_healthy[basin] >= q->cfg.release_after) {
                q->basin_blocked[basin] = 0u;
                q->basin_healthy[basin] = 0u;
                q->released++;
            }
        } else {
            q->basin_healthy[basin] = 0u;
        }
    } else if (reason != WUBU_QUARANTINE_HEALTHY) {
        q->basin_blocked[basin] = 1u;
        q->basin_healthy[basin] = 0u;
        q->quarantined++;
        quarantine_record(q, basin, step, loss, ppl, ent, reason);
    } else {
        q->healthy++;
    }

    if (reason == WUBU_QUARANTINE_HEALTHY) {
        q->samples++;
        welford_add(&q->mean_loss, &q->var_loss, q->samples, loss);
        welford_add(&q->mean_ppl, &q->var_ppl, q->samples, ppl);
        welford_add(&q->mean_entropy, &q->var_entropy, q->samples, ent);
        if (q->ema_loss < 0.0) {
            q->ema_loss = loss;
            q->ema_ppl = ppl;
            q->ema_entropy = ent;
        } else {
            double a = q->cfg.ema_alpha;
            q->ema_loss = (1.0 - a) * q->ema_loss + a * loss;
            q->ema_ppl = (1.0 - a) * q->ema_ppl + a * ppl;
            q->ema_entropy = (1.0 - a) * q->ema_entropy + a * ent;
        }
    }
    return reason;
}

bool wubu_quarantine_is_blocked(const WuBuQuarantine *q, uint32_t basin)
{
    if (!q || basin >= q->n_basins) return false;
    return q->basin_blocked[basin] != 0u;
}

void wubu_quarantine_release(WuBuQuarantine *q, uint32_t basin)
{
    if (!q || basin >= q->n_basins) return;
    if (q->basin_blocked[basin]) {
        q->basin_blocked[basin] = 0u;
        q->basin_healthy[basin] = 0u;
        q->released++;
    }
}

const WuBuQuarantineEntry *wubu_quarantine_last(const WuBuQuarantine *q)
{
    if (!q || q->count == 0u) return NULL;
    uint32_t idx = (q->head + q->cap - 1u) % q->cap;
    return &q->ring[idx];
}

const char *wubu_quarantine_reason_name(uint32_t reason)
{
    switch (reason) {
    case WUBU_QUARANTINE_HEALTHY: return "healthy";
    case WUBU_QUARANTINE_HIGH_PERPLEXITY: return "high_perplexity";
    case WUBU_QUARANTINE_LOW_PERPLEXITY: return "low_perplexity";
    case WUBU_QUARANTINE_HIGH_ENTROPY: return "high_entropy";
    case WUBU_QUARANTINE_LOW_ENTROPY: return "low_entropy";
    case WUBU_QUARANTINE_ZSCORE: return "zscore_anomaly";
    case WUBU_QUARANTINE_NONFINITE: return "nonfinite";
    default: return "unknown";
    }
}

/* ========================================================================== */
/* 8. Deterministic resumable stream cursor                                   */
/* ========================================================================== */

void wubu_cursor_init(WuBuStreamCursor *c)
{
    if (!c) return;
    memset(c, 0, sizeof(*c));
    c->checksum = wubu_cursor_checksum(c);
}

uint64_t wubu_cursor_checksum(const WuBuStreamCursor *c)
{
    if (!c) return 0;
    uint64_t fields[10];
    fields[0] = c->step;
    fields[1] = c->basin;
    fields[2] = c->shard;
    fields[3] = c->page;
    fields[4] = c->row_offset;
    fields[5] = c->byte_offset;
    fields[6] = c->tokens_seen;
    fields[7] = c->rng_state;
    fields[8] = c->bandit_hash;
    fields[9] = c->dedup_hash;
    return wubu_xxh64(fields, sizeof(fields), 0x5755425543555253ULL);
}

int wubu_cursor_serialize(const WuBuStreamCursor *c, char *buf, size_t cap)
{
    if (!c || !buf || cap == 0u) return -1;
    uint64_t cks = wubu_cursor_checksum(c);
    int n = snprintf(buf, cap,
                     "wubu-cursor\n"
                     "step=%016llx\n"
                     "basin=%016llx\n"
                     "shard=%016llx\n"
                     "page=%016llx\n"
                     "row=%016llx\n"
                     "byte=%016llx\n"
                     "tokens=%016llx\n"
                     "rng=%016llx\n"
                     "bandit=%016llx\n"
                     "dedup=%016llx\n"
                     "checksum=%016llx\n",
                     (unsigned long long)c->step,
                     (unsigned long long)c->basin,
                     (unsigned long long)c->shard,
                     (unsigned long long)c->page,
                     (unsigned long long)c->row_offset,
                     (unsigned long long)c->byte_offset,
                     (unsigned long long)c->tokens_seen,
                     (unsigned long long)c->rng_state,
                     (unsigned long long)c->bandit_hash,
                     (unsigned long long)c->dedup_hash,
                     (unsigned long long)cks);
    if (n < 0 || (size_t)n >= cap) return -1;
    return n;
}

static bool parse_hex_field(const char *line, const char *key, uint64_t *out)
{
    size_t klen = strlen(key);
    if (strncmp(line, key, klen) != 0) return false;
    unsigned long long v = 0;
    if (sscanf(line + klen, "%llx", &v) != 1) return false;
    *out = (uint64_t)v;
    return true;
}

int wubu_cursor_deserialize(WuBuStreamCursor *c, const char *text)
{
    if (!c || !text) return -1;
    if (strncmp(text, "wubu-cursor\n", 12) != 0) return -2;
    WuBuStreamCursor tmp;
    memset(&tmp, 0, sizeof(tmp));
    unsigned seen = 0;
    uint64_t stored_cks = 0;
    bool got_cks = false;
    const char *p = strchr(text, '\n');
    if (!p) return -3;
    p++;
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        char line[128];
        if (len >= sizeof(line)) return -4;
        memcpy(line, p, len);
        line[len] = '\0';

        if (parse_hex_field(line, "step=", &tmp.step)) seen |= 1u;
        else if (parse_hex_field(line, "basin=", &tmp.basin)) seen |= 2u;
        else if (parse_hex_field(line, "shard=", &tmp.shard)) seen |= 4u;
        else if (parse_hex_field(line, "page=", &tmp.page)) seen |= 8u;
        else if (parse_hex_field(line, "row=", &tmp.row_offset)) seen |= 16u;
        else if (parse_hex_field(line, "byte=", &tmp.byte_offset)) seen |= 32u;
        else if (parse_hex_field(line, "tokens=", &tmp.tokens_seen)) seen |= 64u;
        else if (parse_hex_field(line, "rng=", &tmp.rng_state)) seen |= 128u;
        else if (parse_hex_field(line, "bandit=", &tmp.bandit_hash)) seen |= 256u;
        else if (parse_hex_field(line, "dedup=", &tmp.dedup_hash)) seen |= 512u;
        else if (parse_hex_field(line, "checksum=", &stored_cks)) got_cks = true;

        if (!nl) break;
        p = nl + 1;
    }
    if (seen != 1023u || !got_cks) return -5;
    if (wubu_cursor_checksum(&tmp) != stored_cks) return -6;
    tmp.checksum = stored_cks;
    *c = tmp;
    return 0;
}

int wubu_cursor_save(const WuBuStreamCursor *c, const char *path)
{
    if (!c || !path) return -1;
    char buf[WUBU_CURSOR_TEXT_MAX];
    int n = wubu_cursor_serialize(c, buf, sizeof(buf));
    if (n < 0) return -2;
    return write_bytes_atomic(path, buf, (size_t)n);
}

int wubu_cursor_load(WuBuStreamCursor *c, const char *path)
{
    if (!c || !path) return -1;
    char *text = read_text_file(path, NULL);
    if (!text) return -2;
    int rc = wubu_cursor_deserialize(c, text);
    free(text);
    return rc;
}

/* ========================================================================== */
/* 9. Synthetic self-play verification buffer                                 */
/* ========================================================================== */

void wubu_selfplay_config_default(WuBuSelfPlayConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->capacity = 64u;
    cfg->max_bytes = 2048u;
    cfg->min_bytes = 64u;
    cfg->min_entropy_bits = 2.0;
    cfg->max_entropy_bits = 7.9;
    cfg->min_bigram_perplexity = 1.0;
    cfg->max_bigram_perplexity = 1.0e6;
    cfg->bigram_smoothing = 0.1;
    cfg->max_ngram_overlap = 0.9;
    cfg->shingle_bytes = 5u;
    cfg->min_quality = 0.0;
    cfg->self_play_share = 0.1;
    cfg->seed = 0x9e3779b97f4a7c15ULL;
    cfg->seen_table_log2 = 12u;
}

int wubu_selfplay_init(WuBuSelfPlayBuffer *b, const WuBuSelfPlayConfig *cfg)
{
    if (!b || !cfg || cfg->capacity == 0u) return -1;
    if (cfg->max_bytes < cfg->min_bytes || cfg->min_bytes == 0u) return -2;
    if (cfg->shingle_bytes == 0u || cfg->self_play_share < 0.0 ||
        cfg->self_play_share > 1.0) return -3;
    if (cfg->seen_table_log2 < 4u || cfg->seen_table_log2 > 22u) return -4;

    memset(b, 0, sizeof(*b));
    b->cfg = *cfg;
    b->capacity = cfg->capacity;
    b->slots = (uint8_t **)calloc(b->capacity, sizeof(uint8_t *));
    b->lens = (uint32_t *)calloc(b->capacity, sizeof(uint32_t));
    b->quality = (double *)calloc(b->capacity, sizeof(double));
    b->entropy = (double *)calloc(b->capacity, sizeof(double));
    b->perplexity = (double *)calloc(b->capacity, sizeof(double));
    b->order = (uint32_t *)calloc(b->capacity, sizeof(uint32_t));
    b->model = (WuBuByteBigramModel *)calloc(1, sizeof(*b->model));
    if (!b->slots || !b->lens || !b->quality || !b->entropy ||
        !b->perplexity || !b->order || !b->model) {
        wubu_selfplay_destroy(b);
        return -5;
    }
    if (next_pow2_log2(cfg->seen_table_log2, &b->seen_cap) != 0) {
        wubu_selfplay_destroy(b);
        return -6;
    }
    if (oa_alloc(&b->seen_keys, &b->seen_used, b->seen_cap) != 0) {
        wubu_selfplay_destroy(b);
        return -7;
    }
    wubu_bigram_init(b->model);
    wubu_rng_seed(&b->rng, cfg->seed);
    return 0;
}

void wubu_selfplay_destroy(WuBuSelfPlayBuffer *b)
{
    if (!b) return;
    if (b->slots) {
        for (uint32_t i = 0; i < b->capacity; i++) free(b->slots[i]);
    }
    free(b->slots);
    free(b->lens);
    free(b->quality);
    free(b->entropy);
    free(b->perplexity);
    free(b->order);
    free(b->model);
    free(b->seen_keys);
    free(b->seen_used);
    memset(b, 0, sizeof(*b));
}

static double shingle_overlap(const uint8_t *a, size_t alen,
                              const uint8_t *b, size_t blen,
                              uint32_t sh, uint32_t table_log2)
{
    if (!a || !b || alen < sh || blen < sh) return 0.0;
    uint32_t cap = 1u << (table_log2 < 4u ? 4u :
                         (table_log2 > 16u ? 16u : table_log2));
    uint64_t *ka = (uint64_t *)calloc(cap, sizeof(uint64_t));
    uint8_t *ua = (uint8_t *)calloc(cap, sizeof(uint8_t));
    uint64_t *kb = (uint64_t *)calloc(cap, sizeof(uint64_t));
    uint8_t *ub = (uint8_t *)calloc(cap, sizeof(uint8_t));
    if (!ka || !ua || !kb || !ub) {
        free(ka); free(ua); free(kb); free(ub);
        return 1.0;
    }
    uint32_t ca = 0, cb = 0;
    for (size_t i = 0; i + sh <= alen; i++) {
        uint64_t h = wubu_xxh64(a + i, sh, 0x51ed270bULL);
        oa_insert(ka, ua, cap, &ca, h);
    }
    uint64_t matches = 0;
    for (size_t i = 0; i + sh <= blen; i++) {
        uint64_t h = wubu_xxh64(b + i, sh, 0x51ed270bULL);
        if (!oa_contains(ka, ua, cap, h)) continue;
        bool fresh = oa_insert(kb, ub, cap, &cb, h);
        if (fresh) matches++;
    }
    free(ka); free(ua); free(kb); free(ub);
    uint64_t denom = (uint64_t)ca + (uint64_t)cb - matches;
    if (denom == 0u) return 0.0;
    return (double)matches / (double)denom;
}

int wubu_selfplay_add(WuBuSelfPlayBuffer *b, const uint8_t *text, size_t len,
                      double quality)
{
    if (!b || !text || len == 0) return -1;
    if (len < (size_t)b->cfg.min_bytes || len > (size_t)b->cfg.max_bytes) {
        b->rejected_short++;
        return -2;
    }
    double ent = wubu_byte_entropy_bits(text, len);
    if (ent < b->cfg.min_entropy_bits || ent > b->cfg.max_entropy_bits) {
        b->rejected_entropy++;
        return -3;
    }
    double ce = wubu_bigram_cross_entropy(b->model, text, len,
                                          b->cfg.bigram_smoothing);
    ce = clampd(ce, 0.0, 64.0);
    double ppl = exp2(ce);
    if (ppl < b->cfg.min_bigram_perplexity ||
        ppl > b->cfg.max_bigram_perplexity) {
        b->rejected_perplexity++;
        return -4;
    }
    uint64_t h = wubu_xxh64(text, len, b->cfg.seed);
    if (oa_contains(b->seen_keys, b->seen_used, b->seen_cap, h)) {
        b->rejected_dup++;
        return -5;
    }
    for (uint32_t i = 0; i < b->count; i++) {
        if (!b->slots[i]) continue;
        double ov = shingle_overlap(b->slots[i], b->lens[i], text, len,
                                    b->cfg.shingle_bytes,
                                    b->cfg.seen_table_log2);
        if (ov >= b->cfg.max_ngram_overlap) {
            b->rejected_overlap++;
            return -7;
        }
    }
    if (quality < b->cfg.min_quality) {
        b->rejected_quality++;
        return -6;
    }

    uint32_t idx;
    if (b->count < b->capacity) {
        idx = b->count++;
    } else {
        idx = b->cursor;
        b->cursor = (b->cursor + 1u) % b->capacity;
        free(b->slots[idx]);
        b->slots[idx] = NULL;
    }
    uint8_t *copy = (uint8_t *)malloc(len);
    if (!copy) return -8;
    memcpy(copy, text, len);
    b->slots[idx] = copy;
    b->lens[idx] = (uint32_t)len;
    b->quality[idx] = quality;
    b->entropy[idx] = ent;
    b->perplexity[idx] = ppl;
    oa_insert(b->seen_keys, b->seen_used, b->seen_cap, &b->seen_count, h);
    wubu_bigram_train(b->model, text, len);
    b->order_pos = b->count;
    b->accepted++;
    return 0;
}

int wubu_selfplay_sample(WuBuSelfPlayBuffer *b, uint32_t *out_index)
{
    if (!b || !out_index) return -1;
    if (b->count == 0u) return -2;
    if (b->order_pos >= b->count || b->order[b->order_pos] >= b->count) {
        for (uint32_t i = 0; i < b->count; i++) b->order[i] = i;
        wubu_rng_shuffle_u32(&b->rng, b->order, b->count);
        b->order_pos = 0;
    }
    uint32_t idx = b->order[b->order_pos++];
    if (b->order_pos >= b->count) b->order_pos = b->count;
    *out_index = idx;
    return 0;
}

bool wubu_selfplay_should_use(WuBuSelfPlayBuffer *b)
{
    if (!b) return false;
    return wubu_rng_uniform(&b->rng) < b->cfg.self_play_share;
}

uint32_t wubu_selfplay_compact(WuBuSelfPlayBuffer *b)
{
    if (!b) return 0;
    memset(b->seen_used, 0, b->seen_cap);
    b->seen_count = 0;
    uint32_t dst = 0;
    uint32_t removed = 0;
    for (uint32_t i = 0; i < b->count; i++) {
        if (!b->slots[i]) continue;
        uint64_t h = wubu_xxh64(b->slots[i], b->lens[i], b->cfg.seed);
        if (oa_insert(b->seen_keys, b->seen_used, b->seen_cap,
                      &b->seen_count, h)) {
            if (dst != i) {
                b->slots[dst] = b->slots[i];
                b->lens[dst] = b->lens[i];
                b->quality[dst] = b->quality[i];
                b->entropy[dst] = b->entropy[i];
                b->perplexity[dst] = b->perplexity[i];
                b->slots[i] = NULL;
                b->lens[i] = 0u;
            }
            dst++;
        } else {
            free(b->slots[i]);
            b->slots[i] = NULL;
            b->lens[i] = 0u;
            removed++;
        }
    }
    for (uint32_t i = dst; i < b->count; i++) {
        free(b->slots[i]);
        b->slots[i] = NULL;
        b->lens[i] = 0u;
    }
    b->count = dst;
    b->cursor = 0u;
    b->order_pos = b->count;
    b->compacted += removed;
    return removed;
}

const uint8_t *wubu_selfplay_item(const WuBuSelfPlayBuffer *b, uint32_t idx,
                                  uint32_t *out_len)
{
    if (!b || idx >= b->count || !b->slots[idx]) return NULL;
    if (out_len) *out_len = b->lens[idx];
    return b->slots[idx];
}

/* ========================================================================== */
/* 10. Unified curriculum engine                                              */
/* ========================================================================== */

void wubu_curriculum_config_default(WuBuCurriculumConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->seed = 0x9e3779b97f4a7c15ULL;
    cfg->n_basins = 4u;
    wubu_bandit_config_default(&cfg->bandit);
    wubu_dedup_config_default(&cfg->dedup);
    wubu_quality_config_default(&cfg->quality);
    wubu_difficulty_config_default(&cfg->difficulty);
    wubu_quarantine_config_default(&cfg->quarantine);
    wubu_selfplay_config_default(&cfg->selfplay);
    cfg->bandit.seed = cfg->seed;
    cfg->dedup.seed = cfg->seed;
    cfg->selfplay.seed = cfg->seed;
}

int wubu_curriculum_init(WuBuCurriculumEngine *e,
                         const WuBuCurriculumConfig *cfg)
{
    if (!e || !cfg || cfg->n_basins == 0u ||
        cfg->n_basins > WUBU_CURRICULUM_MAX_BASINS) {
        return -1;
    }
    memset(e, 0, sizeof(*e));
    e->cfg = *cfg;
    e->n_basins = cfg->n_basins;
    e->doc_bigram = (WuBuByteBigramModel *)calloc(1, sizeof(*e->doc_bigram));
    if (!e->doc_bigram) return -2;
    wubu_bigram_init(e->doc_bigram);

    if (wubu_bandit_init(&e->bandit, &cfg->bandit, cfg->n_basins) != 0) goto fail;
    if (wubu_dedup_init(&e->dedup, &cfg->dedup) != 0) goto fail;
    if (wubu_difficulty_init(&e->difficulty, &cfg->difficulty) != 0) goto fail;
    if (wubu_quarantine_init(&e->quarantine, &cfg->quarantine, cfg->n_basins) != 0) goto fail;
    if (wubu_selfplay_init(&e->selfplay, &cfg->selfplay) != 0) goto fail;
    wubu_cursor_init(&e->cursor);
    wubu_rng_seed(&e->rng, cfg->seed);
    e->anneal_mode = false;
    return 0;

fail:
    wubu_curriculum_destroy(e);
    return -3;
}

void wubu_curriculum_destroy(WuBuCurriculumEngine *e)
{
    if (!e) return;
    wubu_bandit_destroy(&e->bandit);
    wubu_dedup_destroy(&e->dedup);
    wubu_difficulty_destroy(&e->difficulty);
    wubu_quarantine_destroy(&e->quarantine);
    wubu_selfplay_destroy(&e->selfplay);
    free(e->doc_bigram);
    memset(e, 0, sizeof(*e));
}

int wubu_curriculum_select_basin(WuBuCurriculumEngine *e,
                                 uint32_t *out_basin, double *out_temp)
{
    if (!e || !out_basin) return -1;
    if (wubu_bandit_select(&e->bandit, out_basin, out_temp) != 0) return -2;
    e->cursor.basin = *out_basin;
    return 0;
}

int wubu_curriculum_admit(WuBuCurriculumEngine *e, uint32_t basin,
                          const uint8_t *data, size_t len,
                          double loss, double grad_norm,
                          WuBuCurriculumDecision *out)
{
    if (!e || !data || len == 0 || !out || basin >= e->n_basins) return -1;
    memset(out, 0, sizeof(*out));
    out->basin = basin;
    out->weight = 1.0;
    out->temperature = e->bandit.temperature;
    e->docs_seen++;
    e->cursor.step = e->step;

    WuBuQualityReport qrep;
    wubu_quality_evaluate(e->doc_bigram, &e->cfg.quality, e->anneal_mode,
                          data, len, &qrep);
    out->entropy_bits = qrep.entropy_bits;
    if (!qrep.accepted) {
        out->accepted = false;
        out->quality_reason = qrep.reason;
        e->docs_rejected++;
        return 0;
    }

    uint32_t dd = wubu_dedup_check(&e->dedup, data, len);
    out->dedup_decision = dd;
    if (dd != WUBU_DEDUP_ACCEPT) {
        out->accepted = false;
        e->docs_rejected++;
        return 0;
    }

    double ppl = DBL_MAX;
    if (isfinite(loss) && loss >= 0.0) {
        ppl = exp(clampd(loss, 0.0, log(DBL_MAX)));
    }
    out->perplexity = ppl;

    uint32_t qr = wubu_quarantine_check(&e->quarantine, basin, loss,
                                        qrep.entropy_bits, e->step);
    out->quarantine_reason = qr;
    if (qr != WUBU_QUARANTINE_HEALTHY) {
        out->quarantined_now = true;
        wubu_bandit_mask(&e->bandit, basin, true);
    }
    if (wubu_quarantine_is_blocked(&e->quarantine, basin)) {
        out->accepted = false;
        e->docs_rejected++;
        return 0;
    }
    if (e->bandit.blocked[basin]) {
        wubu_bandit_mask(&e->bandit, basin, false);
    }

    double weight = 1.0;
    double difficulty = 0.5;
    wubu_difficulty_weigh(&e->difficulty, loss, grad_norm, qrep.entropy_bits,
                          &weight, &difficulty);
    out->weight = weight;
    out->difficulty = difficulty;
    out->accepted = true;
    e->docs_admitted++;
    e->tokens_seen += (uint64_t)len;
    e->cursor.tokens_seen = e->tokens_seen;
    wubu_bigram_train(e->doc_bigram, data, len);
    return 0;
}

int wubu_curriculum_observe(WuBuCurriculumEngine *e, uint32_t basin,
                            double loss, double grad_norm, uint64_t samples)
{
    if (!e || basin >= e->n_basins) return -1;
    if (wubu_bandit_update(&e->bandit, basin, loss, samples) != 0) return -2;
    double weight = 1.0;
    double difficulty = 0.5;
    wubu_difficulty_weigh(&e->difficulty, loss, grad_norm, 0.0,
                          &weight, &difficulty);
    bool blocked = wubu_quarantine_is_blocked(&e->quarantine, basin);
    if (blocked != (e->bandit.blocked[basin] != 0u)) {
        wubu_bandit_mask(&e->bandit, basin, blocked);
    }
    e->step++;
    e->cursor.step = e->step;
    return 0;
}

void wubu_curriculum_set_progress(WuBuCurriculumEngine *e, double progress)
{
    if (!e) return;
    wubu_difficulty_set_progress(&e->difficulty, progress);
}

void wubu_curriculum_set_anneal(WuBuCurriculumEngine *e, bool anneal_mode)
{
    if (!e) return;
    e->anneal_mode = anneal_mode;
    wubu_difficulty_set_anneal(&e->difficulty, anneal_mode);
}

static int cursor_sidecar(const char *path, const char *suffix,
                          char *out, size_t cap)
{
    int n = snprintf(out, cap, "%s%s", path, suffix);
    if (n < 0 || (size_t)n >= cap) return -1;
    return 0;
}

typedef struct {
    uint64_t magic;
    uint64_t checksum;
    uint64_t step;
    uint64_t tokens_seen;
    uint64_t docs_seen;
    uint64_t docs_admitted;
    uint64_t docs_rejected;
    uint64_t selfplay_admitted;
    uint64_t diff_steps;
    uint64_t diff_plateau_steps;
    uint64_t diff_accepted;
    uint64_t diff_rejected_low;
    uint64_t diff_rejected_high;
    uint64_t q_samples;
    uint64_t q_healthy;
    uint64_t q_quarantined;
    uint64_t q_released;
    uint64_t q_next_id;
    uint32_t anneal_mode;
    uint32_t diff_anneal;
    double diff_progress;
    double diff_mean_loss;
    double diff_var_loss;
    double diff_mean_grad;
    double diff_var_grad;
    double diff_ema_loss;
    double diff_best_loss;
    double diff_last_difficulty;
    double diff_last_weight;
    double q_ema_loss;
    double q_ema_ppl;
    double q_ema_entropy;
    double q_mean_loss;
    double q_var_loss;
    double q_mean_ppl;
    double q_var_ppl;
    double q_mean_entropy;
    double q_var_entropy;
    uint8_t basin_blocked[WUBU_CURRICULUM_MAX_BASINS];
    uint32_t basin_healthy[WUBU_CURRICULUM_MAX_BASINS];
} WuBuEngineMeta;

#define WUBU_ENGINE_META_MAGIC 0x5755425554454d41ULL

static int engine_meta_save(const WuBuCurriculumEngine *e, const char *path)
{
    WuBuEngineMeta m;
    memset(&m, 0, sizeof(m));
    m.magic = WUBU_ENGINE_META_MAGIC;
    m.step = e->step;
    m.tokens_seen = e->tokens_seen;
    m.docs_seen = e->docs_seen;
    m.docs_admitted = e->docs_admitted;
    m.docs_rejected = e->docs_rejected;
    m.selfplay_admitted = e->selfplay_admitted;
    m.diff_steps = e->difficulty.steps;
    m.diff_plateau_steps = e->difficulty.plateau_steps;
    m.diff_accepted = e->difficulty.accepted;
    m.diff_rejected_low = e->difficulty.rejected_low;
    m.diff_rejected_high = e->difficulty.rejected_high;
    m.q_samples = e->quarantine.samples;
    m.q_healthy = e->quarantine.healthy;
    m.q_quarantined = e->quarantine.quarantined;
    m.q_released = e->quarantine.released;
    m.q_next_id = e->quarantine.next_id;
    m.anneal_mode = e->anneal_mode ? 1u : 0u;
    m.diff_anneal = e->difficulty.anneal_mode ? 1u : 0u;
    m.diff_progress = e->difficulty.progress;
    m.diff_mean_loss = e->difficulty.mean_loss;
    m.diff_var_loss = e->difficulty.var_loss;
    m.diff_mean_grad = e->difficulty.mean_grad;
    m.diff_var_grad = e->difficulty.var_grad;
    m.diff_ema_loss = e->difficulty.ema_loss;
    m.diff_best_loss = e->difficulty.best_loss;
    m.diff_last_difficulty = e->difficulty.last_difficulty;
    m.diff_last_weight = e->difficulty.last_weight;
    m.q_ema_loss = e->quarantine.ema_loss;
    m.q_ema_ppl = e->quarantine.ema_ppl;
    m.q_ema_entropy = e->quarantine.ema_entropy;
    m.q_mean_loss = e->quarantine.mean_loss;
    m.q_var_loss = e->quarantine.var_loss;
    m.q_mean_ppl = e->quarantine.mean_ppl;
    m.q_var_ppl = e->quarantine.var_ppl;
    m.q_mean_entropy = e->quarantine.mean_entropy;
    m.q_var_entropy = e->quarantine.var_entropy;
    for (uint32_t i = 0; i < e->quarantine.n_basins &&
                         i < WUBU_CURRICULUM_MAX_BASINS; i++) {
        m.basin_blocked[i] = e->quarantine.basin_blocked[i];
        m.basin_healthy[i] = e->quarantine.basin_healthy[i];
    }
    m.checksum = wubu_xxh64(&m, sizeof(m), 0x5755425554454d41ULL);
    return write_bytes_atomic(path, &m, sizeof(m));
}

static int engine_meta_load(WuBuCurriculumEngine *e, const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    WuBuEngineMeta m;
    size_t got = fread(&m, 1u, sizeof(m), fp);
    fclose(fp);
    if (got != sizeof(m)) return -2;
    if (m.magic != WUBU_ENGINE_META_MAGIC) return -3;
    uint64_t stored = m.checksum;
    m.checksum = 0;
    if (wubu_xxh64(&m, sizeof(m), 0x5755425554454d41ULL) != stored) return -4;
    e->step = m.step;
    e->tokens_seen = m.tokens_seen;
    e->docs_seen = m.docs_seen;
    e->docs_admitted = m.docs_admitted;
    e->docs_rejected = m.docs_rejected;
    e->selfplay_admitted = m.selfplay_admitted;
    e->difficulty.steps = m.diff_steps;
    e->difficulty.plateau_steps = m.diff_plateau_steps;
    e->difficulty.accepted = m.diff_accepted;
    e->difficulty.rejected_low = m.diff_rejected_low;
    e->difficulty.rejected_high = m.diff_rejected_high;
    e->quarantine.samples = m.q_samples;
    e->quarantine.healthy = m.q_healthy;
    e->quarantine.quarantined = m.q_quarantined;
    e->quarantine.released = m.q_released;
    e->quarantine.next_id = m.q_next_id;
    e->anneal_mode = m.anneal_mode != 0u;
    e->difficulty.anneal_mode = m.diff_anneal != 0u;
    e->difficulty.progress = m.diff_progress;
    e->difficulty.mean_loss = m.diff_mean_loss;
    e->difficulty.var_loss = m.diff_var_loss;
    e->difficulty.mean_grad = m.diff_mean_grad;
    e->difficulty.var_grad = m.diff_var_grad;
    e->difficulty.ema_loss = m.diff_ema_loss;
    e->difficulty.best_loss = m.diff_best_loss;
    e->difficulty.last_difficulty = m.diff_last_difficulty;
    e->difficulty.last_weight = m.diff_last_weight;
    e->quarantine.ema_loss = m.q_ema_loss;
    e->quarantine.ema_ppl = m.q_ema_ppl;
    e->quarantine.ema_entropy = m.q_ema_entropy;
    e->quarantine.mean_loss = m.q_mean_loss;
    e->quarantine.var_loss = m.q_var_loss;
    e->quarantine.mean_ppl = m.q_mean_ppl;
    e->quarantine.var_ppl = m.q_var_ppl;
    e->quarantine.mean_entropy = m.q_mean_entropy;
    e->quarantine.var_entropy = m.q_var_entropy;
    for (uint32_t i = 0; i < e->quarantine.n_basins &&
                         i < WUBU_CURRICULUM_MAX_BASINS; i++) {
        e->quarantine.basin_blocked[i] = m.basin_blocked[i];
        e->quarantine.basin_healthy[i] = m.basin_healthy[i];
    }
    return 0;
}

int wubu_curriculum_save_cursor(WuBuCurriculumEngine *e, const char *path)
{
    if (!e || !path) return -1;
    e->cursor.step = e->step;
    e->cursor.tokens_seen = e->tokens_seen;
    e->cursor.rng_state = e->bandit.rng.state;
    e->cursor.bandit_hash = wubu_bandit_state_hash(&e->bandit);
    e->cursor.dedup_hash = wubu_dedup_state_hash(&e->dedup);
    e->cursor.checksum = wubu_cursor_checksum(&e->cursor);

    if (wubu_cursor_save(&e->cursor, path) != 0) return -2;
    char bpath[1024];
    char dpath[1024];
    char mpath[1024];
    if (cursor_sidecar(path, ".bandit", bpath, sizeof(bpath)) != 0) return -3;
    if (cursor_sidecar(path, ".dedup", dpath, sizeof(dpath)) != 0) return -3;
    if (cursor_sidecar(path, ".meta", mpath, sizeof(mpath)) != 0) return -3;
    if (wubu_bandit_save(&e->bandit, bpath) != 0) return -4;
    if (wubu_dedup_save(&e->dedup, dpath) != 0) return -5;
    if (engine_meta_save(e, mpath) != 0) return -6;
    return 0;
}

int wubu_curriculum_load_cursor(WuBuCurriculumEngine *e, const char *path)
{
    if (!e || !path) return -1;
    WuBuStreamCursor c;
    if (wubu_cursor_load(&c, path) != 0) return -2;
    e->cursor = c;
    e->step = c.step;
    e->tokens_seen = c.tokens_seen;
    wubu_rng_seed(&e->rng, c.rng_state);

    char bpath[1024];
    char dpath[1024];
    char mpath[1024];
    bool got_b = false;
    bool got_d = false;
    bool got_m = false;
    if (cursor_sidecar(path, ".bandit", bpath, sizeof(bpath)) == 0 &&
        wubu_bandit_load(&e->bandit, bpath) == 0) {
        got_b = true;
    }
    if (cursor_sidecar(path, ".dedup", dpath, sizeof(dpath)) == 0 &&
        wubu_dedup_load(&e->dedup, dpath) == 0) {
        got_d = true;
    }
    if (cursor_sidecar(path, ".meta", mpath, sizeof(mpath)) == 0 &&
        engine_meta_load(e, mpath) == 0) {
        got_m = true;
    }
    if (!got_b && !got_d && !got_m) return 1;
    bool match = true;
    if (got_b && wubu_bandit_state_hash(&e->bandit) != c.bandit_hash) match = false;
    if (got_d && wubu_dedup_state_hash(&e->dedup) != c.dedup_hash) match = false;
    return match ? 0 : 2;
}

uint64_t wubu_curriculum_state_hash(const WuBuCurriculumEngine *e)
{
    if (!e) return 0;
    WuBuXxHash64 st;
    wubu_xxh64_init(&st, 0x9e3779b97f4a7c15ULL);
    hash_u64(&st, e->n_basins);
    hash_u64(&st, e->step);
    hash_u64(&st, e->tokens_seen);
    hash_u64(&st, e->docs_seen);
    hash_u64(&st, e->docs_admitted);
    hash_u64(&st, e->docs_rejected);
    hash_u64(&st, e->selfplay_admitted);
    hash_u64(&st, e->anneal_mode ? 1u : 0u);
    hash_u64(&st, wubu_bandit_state_hash(&e->bandit));
    hash_u64(&st, wubu_dedup_state_hash(&e->dedup));
    hash_u64(&st, e->difficulty.steps);
    hash_double(&st, e->difficulty.progress);
    hash_double(&st, e->difficulty.mean_loss);
    hash_double(&st, e->difficulty.ema_loss);
    hash_u64(&st, e->quarantine.samples);
    hash_u64(&st, e->quarantine.quarantined);
    hash_u64(&st, e->quarantine.released);
    hash_u64(&st, e->cursor.step);
    hash_u64(&st, e->cursor.basin);
    hash_u64(&st, e->cursor.tokens_seen);
    return wubu_xxh64_digest(&st);
}





/* ========================================================================== */
/* 11. Batched deterministic quality evaluation (prefetch + worker pool)      */
/* ========================================================================== */

#define WUBU_BATCH_WORKERS_MAX 16u

typedef struct {
    const WuBuByteBigramModel *bigram;
    const WuBuQualityConfig   *cfg;
    bool                       anneal_mode;
    const uint8_t *const      *docs;
    const size_t              *lens;
    WuBuQualityReport         *out;
    uint32_t                   count;
    uint32_t                   next;
    pthread_mutex_t            lock;
} WuBuQualityBatch;

static void *quality_batch_worker(void *arg)
{
    WuBuQualityBatch *job = (WuBuQualityBatch *)arg;
    for (;;) {
        pthread_mutex_lock(&job->lock);
        uint32_t idx = job->next;
        if (idx < job->count) job->next = idx + 1u;
        pthread_mutex_unlock(&job->lock);
        if (idx >= job->count) break;
        wubu_quality_evaluate(job->bigram, job->cfg, job->anneal_mode,
                              job->docs[idx], job->lens[idx], &job->out[idx]);
    }
    return NULL;
}

/*
 * Evaluate `count` rows across `n_workers` threads.  Each row is claimed by
 * exactly one worker and written to its own slot, so the result stream is
 * byte-identical to the serial loop regardless of scheduling order.
 * A worker count of 0 (or 1) selects the serial path.
 */
int wubu_quality_evaluate_batch(const WuBuByteBigramModel *bigram,
                                const WuBuQualityConfig *cfg,
                                bool anneal_mode,
                                const uint8_t *const *docs,
                                const size_t *lens,
                                uint32_t count,
                                WuBuQualityReport *out,
                                uint32_t n_workers)
{
    if (count == 0u) return 0;
    if (!docs || !lens || !out || !cfg) return -1;
    if (n_workers == 0u) n_workers = 1u;
    if (n_workers > WUBU_BATCH_WORKERS_MAX) n_workers = WUBU_BATCH_WORKERS_MAX;
    if (n_workers > count) n_workers = count;

    if (n_workers <= 1u) {
        for (uint32_t i = 0; i < count; i++) {
            wubu_quality_evaluate(bigram, cfg, anneal_mode, docs[i], lens[i],
                                  &out[i]);
        }
        return 0;
    }

    WuBuQualityBatch job;
    memset(&job, 0, sizeof(job));
    job.bigram = bigram;
    job.cfg = cfg;
    job.anneal_mode = anneal_mode;
    job.docs = docs;
    job.lens = lens;
    job.out = out;
    job.count = count;
    if (pthread_mutex_init(&job.lock, NULL) != 0) return -1;

    pthread_t threads[WUBU_BATCH_WORKERS_MAX];
    uint32_t started = 0u;
    for (uint32_t t = 0u; t < n_workers; t++) {
        if (pthread_create(&threads[t], NULL, quality_batch_worker, &job) != 0)
            break;
        started++;
    }
    if (started == 0u) {
        job.next = 0u;
        quality_batch_worker(&job);
    } else {
        for (uint32_t t = 0u; t < started; t++) {
            pthread_join(threads[t], NULL);
        }
    }
    pthread_mutex_destroy(&job.lock);
    return 0;
}

/* ========================================================================== */
/* 12. In-source boundary, oracle, persistence and fuzz self-test             */
/* ========================================================================== */

typedef struct {
    uint32_t checks;
    uint32_t failures;
} WuBuCurriculumSelfTest;

static void st_check(WuBuCurriculumSelfTest *st, bool ok, const char *what)
{
    st->checks++;
    if (!ok) {
        st->failures++;
        fprintf(stderr, "wubu_curriculum self-test FAIL: %s\n", what);
    }
}

/* Independent brute-force reference for the byte entropy formula. */
static double st_entropy_oracle(const uint8_t *data, size_t len)
{
    if (!data || len == 0) return 0.0;
    double h = 0.0;
    double total = (double)len;
    for (uint32_t b = 0; b < 256u; b++) {
        size_t c = 0;
        for (size_t i = 0; i < len; i++) {
            if (data[i] == (uint8_t)b) c++;
        }
        if (c == 0) continue;
        double p = (double)c / total;
        h -= p * (log(p) / log(2.0));
    }
    return h;
}

/* Independent brute-force reference for the bigram cross-entropy formula. */
static double st_bigram_ce_oracle(const WuBuByteBigramModel *m,
                                  const uint8_t *data, size_t len,
                                  double smoothing)
{
    if (!m || !data || len < 2u) return 8.0;
    double sm = (isfinite(smoothing) && smoothing > 0.0) ? smoothing : 1e-9;
    double ce = 0.0;
    for (size_t i = 1; i < len; i++) {
        uint32_t prev = data[i - 1u];
        uint32_t cur = data[i];
        double num = (double)m->bigram[prev][cur] + sm;
        double den = (double)m->unigram[prev] + sm * 256.0;
        double p = num / den;
        if (p < 1e-300) p = 1e-300;
        if (p > 1.0) p = 1.0;
        ce -= log(p) / log(2.0);
    }
    return ce / (double)(len - 1u);
}

static double st_minhash_jaccard_oracle(const WuBuDedupConfig *cfg,
                                        const uint8_t *a, size_t alen,
                                        const uint8_t *b, size_t blen)
{
    if (!cfg || cfg->minhash_rows == 0u) return 0.0;
    uint32_t rows = cfg->minhash_rows;
    uint64_t *sa = (uint64_t *)calloc(rows, sizeof(uint64_t));
    uint64_t *sb = (uint64_t *)calloc(rows, sizeof(uint64_t));
    if (!sa || !sb) {
        free(sa);
        free(sb);
        return -1.0;
    }
    wubu_dedup_minhash(cfg, a, alen, sa);
    wubu_dedup_minhash(cfg, b, blen, sb);
    uint32_t eq = 0;
    for (uint32_t r = 0; r < rows; r++) {
        if (sa[r] == sb[r]) eq++;
    }
    free(sa);
    free(sb);
    return (double)eq / (double)rows;
}

static void st_make_text(char *out, size_t cap, uint64_t seed, size_t target)
{
    static const char *words[] = {
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "theta",
        "lambda", "sigma", "omega", "stream", "curriculum", "quality",
        "dedup", "entropy", "minhash", "shard", "token", "window", "basin"
    };
    const uint32_t nwords = (uint32_t)(sizeof(words) / sizeof(words[0]));
    WuBuRng rng;
    wubu_rng_seed(&rng, seed);
    size_t len = 0;
    while (len + 8u < target && len + 8u < cap) {
        const char *w = words[wubu_rng_bounded(&rng, nwords)];
        int n = snprintf(out + len, cap - len, "%s%s", w,
                         wubu_rng_bounded(&rng, 5u) == 0u ? "\n" : " ");
        if (n < 0) break;
        len += (size_t)n;
    }
    if (cap > 0) out[len < cap ? len : cap - 1u] = '\0';
}

static void st_suite_boundaries(WuBuCurriculumSelfTest *st)
{
    WuBuQualityConfig qcfg;
    wubu_quality_config_default(&qcfg);
    WuBuByteBigramModel model;
    wubu_bigram_init(&model);

    /* Entropy: empty, singleton, constant and uniform shapes. */
    st_check(st, wubu_byte_entropy_bits(NULL, 0u) == 0.0, "entropy null");
    uint8_t one = (uint8_t)'a';
    st_check(st, wubu_byte_entropy_bits(&one, 1u) == 0.0, "entropy singleton");
    uint8_t constant[33];
    memset(constant, 0, sizeof(constant));
    st_check(st, wubu_byte_entropy_bits(constant, sizeof(constant)) == 0.0,
             "entropy constant");
    uint8_t uniform[256];
    for (uint32_t i = 0; i < 256u; i++) uniform[i] = (uint8_t)i;
    st_check(st, fabs(wubu_byte_entropy_bits(uniform, sizeof(uniform)) - 8.0)
                 < 1e-9, "entropy uniform");

    /* Bigram cross-entropy: short, unaligned and smoothing extremes. */
    st_check(st, fabs(wubu_bigram_cross_entropy(&model, &one, 1u, 0.1) - 8.0)
                 < 1.1e-2, "bigram CE singleton fallback");
    st_check(st, fabs(wubu_bigram_cross_entropy(NULL, &one, 1u, 0.1) - 8.0)
                 < 1.1e-2, "bigram CE null model fallback");
    double ce_nan = wubu_bigram_cross_entropy(&model, (const uint8_t *)"abab",
                                              4u, NAN);
    st_check(st, isfinite(ce_nan), "bigram CE NaN smoothing finite");
    double ce_inf = wubu_bigram_cross_entropy(&model, (const uint8_t *)"abab",
                                              4u, INFINITY);
    st_check(st, isfinite(ce_inf), "bigram CE infinite smoothing finite");

    /* Quality: argument and malformed UTF-8 shapes. */
    WuBuQualityReport rep;
    wubu_quality_evaluate(&model, NULL, false, &one, 1u, &rep);
    st_check(st, !rep.accepted && rep.reason == WUBU_QUALITY_ARG,
             "quality null config rejected");
    wubu_quality_evaluate(&model, &qcfg, false, NULL, 0u, &rep);
    st_check(st, !rep.accepted && rep.reason == WUBU_QUALITY_ARG,
             "quality null data rejected");
    const uint8_t *bad_utf8[] = {
        (const uint8_t *)"\xff", (const uint8_t *)"\xc0\xaf",
        (const uint8_t *)"\xed\xa0\x80", (const uint8_t *)"\xe2\x82",
        (const uint8_t *)"\xf4\x90\x80\x80"
    };
    const size_t bad_lens[] = { 1u, 2u, 3u, 2u, 4u };
    for (uint32_t i = 0; i < 5u; i++) {
        wubu_quality_evaluate(&model, &qcfg, false, bad_utf8[i], bad_lens[i],
                              &rep);
        st_check(st, !rep.accepted && rep.reason == WUBU_QUALITY_ARG,
                 "quality rejects malformed UTF-8");
    }
    WuBuQualityConfig qnan = qcfg;
    qnan.min_entropy_bits = NAN;
    wubu_quality_evaluate(&model, &qnan, false, (const uint8_t *)"hello", 5u,
                          &rep);
    st_check(st, !rep.accepted && rep.reason == WUBU_QUALITY_ARG,
             "quality rejects non-finite config");
    WuBuQualityConfig qrange = qcfg;
    qrange.max_line_repeat_ratio = 1.5;
    wubu_quality_evaluate(&model, &qrange, false, (const uint8_t *)"hello", 5u,
                          &rep);
    st_check(st, !rep.accepted && rep.reason == WUBU_QUALITY_ARG,
             "quality rejects out-of-range repeat ratio");
    qrange = qcfg;
    qrange.min_bigram_perplexity = 2.0;
    qrange.max_bigram_perplexity = 1.0;
    wubu_quality_evaluate(&model, &qrange, false, (const uint8_t *)"hello", 5u,
                          &rep);
    st_check(st, !rep.accepted && rep.reason == WUBU_QUALITY_ARG,
             "quality rejects inverted perplexity bounds");
    wubu_quality_evaluate(&model, &qcfg, false, (const uint8_t *)"", 0u, &rep);
    st_check(st, !rep.accepted && rep.reason == WUBU_QUALITY_ARG,
             "quality empty row rejected");
    wubu_quality_evaluate(&model, &qcfg, false, &one, 1u, &rep);
    st_check(st, !rep.accepted && rep.reason == WUBU_QUALITY_TOO_SHORT,
             "quality singleton row rejected");
    wubu_quality_evaluate(&model, &qcfg, false, (const uint8_t *)"tiny", 4u,
                          &rep);
    st_check(st, !rep.accepted && rep.reason == WUBU_QUALITY_TOO_SHORT,
             "quality too-short boundary");

    /* MinHash / Jaccard: empty, singleton, short-shingle and zero rows. */
    WuBuDedupConfig dcfg;
    wubu_dedup_config_default(&dcfg);
    dcfg.minhash_rows = 16u;
    dcfg.minhash_bands = 4u;
    dcfg.shingle_bytes = 5u;
    uint64_t sig[16];
    for (uint32_t i = 0; i < 16u; i++) sig[i] = 0xdeadbeefULL;
    wubu_dedup_minhash(&dcfg, NULL, 0u, sig);
    bool all_zero = true;
    for (uint32_t i = 0; i < 16u; i++) {
        if (sig[i] != 0u) all_zero = false;
    }
    st_check(st, all_zero, "minhash empty signature zero");
    for (uint32_t i = 0; i < 16u; i++) sig[i] = 0xdeadbeefULL;
    WuBuDedupConfig dzero = dcfg;
    dzero.minhash_rows = 0u;
    wubu_dedup_minhash(&dzero, &one, 1u, sig);
    st_check(st, sig[0] == 0xdeadbeefULL, "minhash zero rows untouched");
    wubu_dedup_minhash(&dcfg, &one, 1u, sig);
    uint64_t sig2[16];
    wubu_dedup_minhash(&dcfg, &one, 1u, sig2);
    st_check(st, memcmp(sig, sig2, sizeof(sig)) == 0,
             "minhash singleton deterministic");
    st_check(st, fabs(wubu_dedup_jaccard(sig, sig, 16u) - 1.0) < 1e-12,
             "jaccard identical");
    st_check(st, wubu_dedup_jaccard(sig, sig2, 0u) == 0.0,
             "jaccard zero rows");
    st_check(st, wubu_dedup_jaccard(NULL, sig2, 16u) == 0.0,
             "jaccard null signature");

    /* Dedup init: deterministic error codes for invalid configs. */
    WuBuDedupConfig bad = dcfg;
    bad.minhash_rows = 0u;
    WuBuDedupFilter tmp;
    st_check(st, wubu_dedup_init(&tmp, &bad) == -2, "dedup init zero rows");
    bad = dcfg;
    bad.minhash_rows = 15u;
    bad.minhash_bands = 4u;
    st_check(st, wubu_dedup_init(&tmp, &bad) == -2,
             "dedup init non-multiple width");
    bad = dcfg;
    bad.jaccard_threshold = NAN;
    st_check(st, wubu_dedup_init(&tmp, &bad) == -10,
             "dedup init NaN threshold");
    bad = dcfg;
    bad.max_dup_fraction = INFINITY;
    st_check(st, wubu_dedup_init(&tmp, &bad) == -10,
             "dedup init infinite fraction");

    /* Dedup check / page: argument, whitespace and malformed UTF-8. */
    WuBuDedupConfig small = dcfg;
    small.seed = 7u;
    small.shingle_bytes = 4u;
    small.minhash_rows = 16u;
    small.minhash_bands = 4u;
    small.bloom_bits_log2 = 12u;
    small.exact_window_log2 = 8u;
    small.lsh_buckets_log2 = 6u;
    small.open_table_log2 = 8u;
    small.countmin_width_log2 = 6u;
    small.countmin_depth = 2u;
    small.countmin_max_count = 3u;
    WuBuDedupFilter f;
    st_check(st, wubu_dedup_init(&f, &small) == 0, "dedup self-test init");
    st_check(st, wubu_dedup_check(NULL, &one, 1u) == WUBU_DEDUP_REJECT_ARG,
             "dedup check null filter");
    st_check(st, wubu_dedup_check(&f, NULL, 1u) == WUBU_DEDUP_REJECT_ARG,
             "dedup check null doc");
    st_check(st, wubu_dedup_check(&f, &one, 0u) == WUBU_DEDUP_REJECT_ARG,
             "dedup check zero length");
    uint64_t seen0 = f.docs_seen, rej0 = f.docs_rejected;
    st_check(st, wubu_dedup_check(&f, bad_utf8[0], 1u) ==
             WUBU_DEDUP_REJECT_ARG, "dedup check malformed UTF-8");
    st_check(st, f.docs_seen == seen0 + 1u && f.docs_rejected == rej0 + 1u,
             "dedup malformed counters");
    const uint8_t *spaces = (const uint8_t *)"   \t\n  ";
    st_check(st, wubu_dedup_check(&f, spaces, 7u) == WUBU_DEDUP_REJECT_EXACT,
             "dedup whitespace-only exact");
    st_check(st, wubu_dedup_check_page(&f, NULL, 4u, 0.5) ==
             WUBU_DEDUP_REJECT_ARG, "dedup page null");
    st_check(st, wubu_dedup_check_page(&f, spaces, 7u, 0.5) ==
             WUBU_DEDUP_REJECT_ARG, "dedup page whitespace-only");
    st_check(st, wubu_dedup_check_page(&f, bad_utf8[1], 2u, 0.5) ==
             WUBU_DEDUP_REJECT_ARG, "dedup page malformed UTF-8");
    st_check(st, wubu_dedup_check_page(&f, (const uint8_t *)"alpha beta", 10u,
                                       NAN) == WUBU_DEDUP_ACCEPT,
             "dedup page NaN threshold fallback");
    st_check(st, wubu_dedup_check_page(&f, &one, 0u, 0.5) ==
             WUBU_DEDUP_REJECT_ARG, "dedup page empty row");
    wubu_dedup_destroy(&f);

    /* Capacity-limit and unaligned-chunk boundary exercise. */
    WuBuDedupConfig capcfg = small;
    capcfg.exact_window_log2 = 4u;
    capcfg.lsh_buckets_log2 = 4u;
    capcfg.lsh_bucket_cap = 1u;
    capcfg.countmin_max_count = 100000u;
    capcfg.chunk_bytes = 16u;
    capcfg.jaccard_threshold = 1.0;
    capcfg.max_dup_fraction = 1.0;
    WuBuDedupFilter capf;
    st_check(st, wubu_dedup_init(&capf, &capcfg) == 0,
             "dedup capacity boundary init");
    bool cap_accept = true;
    char capdoc[80];
    WuBuRng caprng;
    wubu_rng_seed(&caprng, 0xc0ffeeULL);
    for (uint32_t i = 0; i < 64u; i++) {
        size_t n = 48u + (size_t)(i % 17u);
        for (size_t j = 0; j < n; j++) {
            capdoc[j] = (char)('a' + wubu_rng_bounded(&caprng, 26u));
        }
        if (wubu_dedup_check(&capf, (const uint8_t *)capdoc, n) !=
            WUBU_DEDUP_ACCEPT) {
            cap_accept = false;
        }
    }
    st_check(st, cap_accept, "dedup capacity eviction accepts unique rows");
    bool chunk_decisions = true;
    for (size_t len = 1u; len <= 33u; len++) {
        uint8_t chunkbuf[33];
        for (size_t i = 0; i < len; i++) {
            chunkbuf[i] = (uint8_t)('a' + ((i * 7u + len) % 26u));
        }
        uint32_t p = wubu_dedup_check_page(&capf, chunkbuf, len, 0.5);
        if (p != WUBU_DEDUP_ACCEPT && p != WUBU_DEDUP_REJECT_PAGE &&
            p != WUBU_DEDUP_REJECT_ARG) {
            chunk_decisions = false;
        }
    }
    st_check(st, chunk_decisions, "dedup unaligned chunk boundary codes");
    wubu_dedup_destroy(&capf);
}

static void st_suite_oracles(WuBuCurriculumSelfTest *st)
{
    WuBuByteBigramModel model;
    wubu_bigram_init(&model);
    char train[2048];
    st_make_text(train, sizeof(train), 11u, 1800u);
    size_t tlen = strlen(train);
    wubu_bigram_train(&model, (const uint8_t *)train, tlen);

    /* Cross-language golden vectors (computed by an independent Python
     * implementation of the same byte formulas). */
    WuBuByteBigramModel init_model;
    wubu_bigram_init(&init_model);
    const uint8_t *golden_doc =
        (const uint8_t *)"the quick brown fox jumps over the lazy dog";
    size_t golden_len = strlen((const char *)golden_doc);
    st_check(st, fabs(wubu_byte_entropy_bits(golden_doc, golden_len) -
                      4.385453417442482) < 1e-12,
             "entropy golden fixture");
    st_check(st, fabs(wubu_bigram_cross_entropy(
                          &init_model, (const uint8_t *)"abab", 4u, 0.1) -
                      8.0) < 1e-12,
             "bigram CE golden fixture");
    const uint64_t golden_sig[16] = {
        0x03fbba4d274f16b6ULL, 0x0543b31c61f014baULL,
        0x029155c826c62d7dULL, 0x04f970e5ff50aac5ULL,
        0x0f45e7e7914cf1e9ULL, 0x046010d64f8593a2ULL,
        0x02da2f3ddea1136eULL, 0x0bc98125d406d101ULL,
        0x0d87fe86102e995fULL, 0x054f8f9f35f41b30ULL,
        0x0bcbfb5014d3f3aeULL, 0x0a111823fd802e5dULL,
        0x0236ec94c8dc59acULL, 0x06838eed22999b5aULL,
        0x06ddc502cc019eb6ULL, 0x088fd6f914c8142dULL
    };
    WuBuDedupConfig gdcfg;
    wubu_dedup_config_default(&gdcfg);
    gdcfg.minhash_rows = 16u;
    gdcfg.minhash_bands = 4u;
    gdcfg.shingle_bytes = 5u;
    uint64_t golden_got[16];
    wubu_dedup_minhash(&gdcfg, golden_doc, golden_len, golden_got);
    st_check(st, memcmp(golden_got, golden_sig, sizeof(golden_sig)) == 0,
             "minhash golden signature fixture");
    WuBuQualityConfig gqcfg;
    wubu_quality_config_default(&gqcfg);
    const uint8_t *golden_quality =
        (const uint8_t *)("alpha beta gamma delta epsilon zeta theta "
                          "lambda sigma omega stream curriculum");
    WuBuQualityReport greport;
    wubu_quality_evaluate(&init_model, &gqcfg, false, golden_quality,
                          strlen((const char *)golden_quality), &greport);
    st_check(st, greport.accepted && greport.reason == WUBU_QUALITY_OK &&
                     greport.unique_bytes == 19u &&
                     greport.unique_tokens == 12u &&
                     fabs(greport.entropy_bits - 3.870578038872094) < 1e-12,
             "quality golden report fixture");

    /* Entropy and bigram CE differential oracles over varied lengths. */
    char doc[1024];
    for (uint32_t seed = 1u; seed <= 32u; seed++) {
        size_t target = 40u + ((size_t)seed * 29u) % 900u;
        st_make_text(doc, sizeof(doc), seed, target);
        size_t dlen = strlen(doc);
        double ent = wubu_byte_entropy_bits((const uint8_t *)doc, dlen);
        double ent_ref = st_entropy_oracle((const uint8_t *)doc, dlen);
        st_check(st, fabs(ent - ent_ref) <= 1e-12 * (1.0 + fabs(ent_ref)),
                 "entropy matches brute-force oracle");
        double sm = 0.01 + (double)(seed % 7u) * 0.05;
        double ce = wubu_bigram_cross_entropy(&model, (const uint8_t *)doc,
                                              dlen, sm);
        double ce_ref = st_bigram_ce_oracle(&model, (const uint8_t *)doc,
                                            dlen, sm);
        st_check(st, fabs(ce - ce_ref) <= 1e-12 * (1.0 + fabs(ce_ref)),
                 "bigram CE matches brute-force oracle");
        st_check(st, isfinite(ent) && isfinite(ce),
                 "entropy and bigram CE finite");
    }

    /* Quality report differential oracle for stats. */
    WuBuQualityConfig qcfg;
    wubu_quality_config_default(&qcfg);
    qcfg.min_bigram_train_bytes = 0u;
    for (uint32_t seed = 1u; seed <= 16u; seed++) {
        st_make_text(doc, sizeof(doc), 1000u + seed, 320u);
        size_t dlen = strlen(doc);
        WuBuQualityReport rep;
        wubu_quality_evaluate(&model, &qcfg, false, (const uint8_t *)doc,
                              dlen, &rep);
        uint8_t seen[256];
        memset(seen, 0, sizeof(seen));
        uint32_t ub = 0;
        for (size_t i = 0; i < dlen; i++) seen[(uint8_t)doc[i]] = 1u;
        for (uint32_t b = 0; b < 256u; b++) ub += seen[b] ? 1u : 0u;
        st_check(st, rep.unique_bytes == ub, "quality unique bytes oracle");
        double ent = wubu_byte_entropy_bits((const uint8_t *)doc, dlen);
        st_check(st, fabs(rep.entropy_bits - ent) < 1e-12,
                 "quality entropy oracle");
        st_check(st, rep.bigram_perplexity >= 1.0 &&
                     isfinite(rep.bigram_perplexity),
                 "quality perplexity finite");
        st_check(st, rep.line_repeat_ratio >= 0.0 &&
                     rep.line_repeat_ratio <= 1.0 &&
                     isfinite(rep.line_repeat_ratio),
                 "quality line repeat ratio range");
    }

    /* MinHash / Jaccard differential oracle across seeds and edge lengths. */
    WuBuDedupConfig dcfg;
    wubu_dedup_config_default(&dcfg);
    dcfg.minhash_rows = 32u;
    dcfg.minhash_bands = 8u;
    dcfg.shingle_bytes = 5u;
    char doc2[1024];
    for (uint32_t seed = 1u; seed <= 24u; seed++) {
        st_make_text(doc, sizeof(doc), 200u + seed, 256u);
        st_make_text(doc2, sizeof(doc2), 900u + seed, 256u);
        size_t dlen = strlen(doc);
        size_t d2len = strlen(doc2);
        uint64_t a[32], b[32];
        wubu_dedup_minhash(&dcfg, (const uint8_t *)doc, dlen, a);
        wubu_dedup_minhash(&dcfg, (const uint8_t *)doc2, d2len, b);
        double j = wubu_dedup_jaccard(a, b, 32u);
        double j_ref = st_minhash_jaccard_oracle(&dcfg,
                                                 (const uint8_t *)doc, dlen,
                                                 (const uint8_t *)doc2, d2len);
        st_check(st, j_ref >= 0.0 && fabs(j - j_ref) < 1e-12,
                 "jaccard matches oracle");
        st_check(st, j >= 0.0 && j <= 1.0 && isfinite(j),
                 "jaccard finite range");
        uint64_t a2[32];
        wubu_dedup_minhash(&dcfg, (const uint8_t *)doc, dlen, a2);
        st_check(st, memcmp(a, a2, sizeof(a)) == 0,
                 "minhash deterministic");
    }
    /* Lengths smaller than the shingle width use the scalar fallback. */
    for (size_t len = 0u; len < 5u; len++) {
        uint64_t s1[32], s2[32];
        wubu_dedup_minhash(&dcfg, (const uint8_t *)"abcde", len, s1);
        wubu_dedup_minhash(&dcfg, (const uint8_t *)"abcde", len, s2);
        st_check(st, memcmp(s1, s2, sizeof(s1)) == 0,
                 "minhash short-length fallback deterministic");
    }
}

static int st_write_file(const char *path, const void *data, size_t len)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t w = len ? fwrite(data, 1u, len, fp) : 0u;
    int rc = fclose(fp);
    return (w == len && rc == 0) ? 0 : -1;
}

static void st_suite_persistence(WuBuCurriculumSelfTest *st)
{
    WuBuDedupConfig cfg;
    wubu_dedup_config_default(&cfg);
    cfg.seed = 0x123456789abcdef0ULL;
    cfg.shingle_bytes = 4u;
    cfg.minhash_rows = 16u;
    cfg.minhash_bands = 4u;
    cfg.bloom_bits_log2 = 12u;
    cfg.exact_window_log2 = 8u;
    cfg.lsh_buckets_log2 = 6u;
    cfg.lsh_bucket_cap = 2u;
    cfg.open_table_log2 = 8u;
    cfg.countmin_width_log2 = 6u;
    cfg.countmin_depth = 2u;
    cfg.countmin_max_count = 8u;
    cfg.chunk_bytes = 32u;
    cfg.max_dup_fraction = 1.0;

    WuBuDedupFilter f;
    st_check(st, wubu_dedup_init(&f, &cfg) == 0, "persist init");
    char doc[512];
    st_make_text(doc, sizeof(doc), 3u, 220u);
    size_t dlen = strlen(doc);
    st_check(st, wubu_dedup_check(&f, (const uint8_t *)doc, dlen) ==
             WUBU_DEDUP_ACCEPT, "persist doc accepted");
    uint64_t hash = wubu_dedup_state_hash(&f);

    char path[256];
    snprintf(path, sizeof(path), "/tmp/wubu_curr_selftest_%ld.bin",
             (long)getpid());
    remove(path);
    st_check(st, wubu_dedup_save(&f, path) == 0, "persist save");
    st_check(st, wubu_dedup_save(NULL, path) == -1, "persist save null");

    WuBuDedupFilter f2;
    st_check(st, wubu_dedup_init(&f2, &cfg) == 0, "persist init 2");
    st_check(st, wubu_dedup_load(&f2, path) == 0, "persist load");
    st_check(st, wubu_dedup_state_hash(&f2) == hash, "persist hash preserved");
    st_check(st, wubu_dedup_check(&f2, (const uint8_t *)doc, dlen) ==
             WUBU_DEDUP_REJECT_EXACT, "persist duplicate rejected");
    wubu_dedup_destroy(&f2);

    /* Wrong-config load must reject with a schema-bound error. */
    WuBuDedupConfig cfg2 = cfg;
    cfg2.lsh_buckets_log2 = 7u;
    WuBuDedupFilter f3;
    st_check(st, wubu_dedup_init(&f3, &cfg2) == 0, "persist init 3");
    st_check(st, wubu_dedup_load(&f3, path) != 0, "persist schema mismatch");
    wubu_dedup_destroy(&f3);

    FILE *fp = fopen(path, "rb");
    st_check(st, fp != NULL, "persist reopen");
    if (fp) {
        if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); fp = NULL; }
    }
    if (fp) {
        long raw_len = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        size_t flen = (raw_len > 0) ? (size_t)raw_len : 0u;
        unsigned char *raw = (unsigned char *)malloc(flen);
        st_check(st, raw != NULL, "persist raw buffer");
        if (raw && fread(raw, 1u, flen, fp) == flen) {
            char cpath[256];
            snprintf(cpath, sizeof(cpath), "/tmp/wubu_curr_selftest_c_%ld.bin",
                     (long)getpid());
            WuBuDedupFilter g;

            /* Truncated payload. */
            remove(cpath);
            st_check(st, st_write_file(cpath, raw, flen / 2u) == 0,
                     "persist write truncated");
            st_check(st, wubu_dedup_init(&g, &cfg) == 0, "persist init g1");
            st_check(st, wubu_dedup_load(&g, cpath) == -6,
                     "persist rejects truncated");
            wubu_dedup_destroy(&g);

            /* Trailing garbage. */
            unsigned char *ext = (unsigned char *)malloc(flen + 1u);
            if (ext) {
                memcpy(ext, raw, flen);
                ext[flen] = 0x42u;
                st_check(st, st_write_file(cpath, ext, flen + 1u) == 0,
                         "persist write trailing");
                st_check(st, wubu_dedup_init(&g, &cfg) == 0,
                         "persist init g2");
                st_check(st, wubu_dedup_load(&g, cpath) == -6,
                         "persist rejects trailing bytes");
                wubu_dedup_destroy(&g);
                free(ext);
            }

            /* Magic corruption. */
            if (flen > 0u) {
                raw[0] ^= 0xffu;
                st_check(st, st_write_file(cpath, raw, flen) == 0,
                         "persist write bad magic");
                st_check(st, wubu_dedup_init(&g, &cfg) == 0,
                         "persist init g3");
                st_check(st, wubu_dedup_load(&g, cpath) == -4,
                         "persist rejects bad magic");
                wubu_dedup_destroy(&g);
                raw[0] ^= 0xffu;
            }

            /* Payload corruption. */
            raw[flen - 1u] ^= 0x01u;
            st_check(st, st_write_file(cpath, raw, flen) == 0,
                     "persist write corrupt payload");
            st_check(st, wubu_dedup_init(&g, &cfg) == 0, "persist init g4");
            st_check(st, wubu_dedup_load(&g, cpath) == -7,
                     "persist rejects payload CRC mismatch");
            wubu_dedup_destroy(&g);
            raw[flen - 1u] ^= 0x01u;

            /* Schema tag corruption (bytes at magic + 8). */
            if (flen > 12u) {
                raw[8] ^= 0x01u;
                st_check(st, st_write_file(cpath, raw, flen) == 0,
                         "persist write bad schema");
                st_check(st, wubu_dedup_init(&g, &cfg) == 0,
                         "persist init g5");
                int rc = wubu_dedup_load(&g, cpath);
                st_check(st, rc == -5 || rc == -7,
                         "persist rejects tampered schema");
                wubu_dedup_destroy(&g);
                raw[8] ^= 0x01u;
            }

            /* Header state-hash corruption with a valid CRC must fail
             * atomically and leave the live filter untouched. */
            if (flen >= sizeof(WuBuDedupHeader)) {
                WuBuDedupHeader badh;
                memcpy(&badh, raw, sizeof(badh));
                badh.state_hash ^= 1ULL;
                badh.crc32 = 0u;
                memcpy(raw, &badh, sizeof(badh));
                badh.crc32 = wubu_crc32(raw, flen);
                memcpy(raw, &badh, sizeof(badh));
                st_check(st, st_write_file(cpath, raw, flen) == 0,
                         "persist write stale state hash");
                st_check(st, wubu_dedup_init(&g, &cfg) == 0,
                         "persist init g7");
                uint64_t before = wubu_dedup_state_hash(&g);
                st_check(st, wubu_dedup_load(&g, cpath) == -8,
                         "persist rejects state-hash mismatch");
                st_check(st, wubu_dedup_state_hash(&g) == before,
                         "failed load leaves live state untouched");
                wubu_dedup_destroy(&g);
            }

            /* Empty file. */
            remove(cpath);
            st_check(st, st_write_file(cpath, "", 0u) == 0,
                     "persist write empty");
            st_check(st, wubu_dedup_init(&g, &cfg) == 0, "persist init g6");
            st_check(st, wubu_dedup_load(&g, cpath) == -3,
                     "persist rejects empty file");
            wubu_dedup_destroy(&g);
            remove(cpath);
        }
        free(raw);
        fclose(fp);
    }
    remove(path);
    wubu_dedup_destroy(&f);
}

static void st_suite_fuzz(WuBuCurriculumSelfTest *st)
{
    WuBuByteBigramModel model;
    wubu_bigram_init(&model);
    WuBuQualityConfig qcfg;
    wubu_quality_config_default(&qcfg);
    qcfg.min_doc_bytes = 1u;
    qcfg.min_unique_bytes = 0u;
    qcfg.min_unique_tokens = 0u;
    qcfg.min_entropy_bits = 0.0;
    qcfg.max_entropy_bits = 8.0;
    qcfg.max_line_repeat_ratio = 1.0;
    qcfg.min_bigram_perplexity = 0.0;
    qcfg.max_bigram_perplexity = 1e12;
    qcfg.min_bigram_train_bytes = 0u;
    WuBuDedupConfig dcfg;
    wubu_dedup_config_default(&dcfg);
    dcfg.minhash_rows = 16u;
    dcfg.minhash_bands = 4u;
    dcfg.shingle_bytes = 5u;

    WuBuRng rng;
    wubu_rng_seed(&rng, 0xa5a5a5a5ULL);
    uint8_t buf[1024];
    bool finite_ok = true;
    bool deterministic_ok = true;
    for (size_t len = 0u; len <= 1000u; len++) {
        for (size_t i = 0; i < len; i++) {
            uint32_t r = wubu_rng_bounded(&rng, 256u);
            /* Mix ASCII text with arbitrary and malformed bytes. */
            buf[i] = (uint8_t)((r < 192u) ? (' ' + (r % 95u)) : r);
        }
        double ent = wubu_byte_entropy_bits(buf, len);
        double ce = wubu_bigram_cross_entropy(&model, buf, len, 0.1);
        uint64_t sig[16];
        wubu_dedup_minhash(&dcfg, buf, len, sig);
        uint64_t sig_again[16];
        wubu_dedup_minhash(&dcfg, buf, len, sig_again);
        if (memcmp(sig, sig_again, sizeof(sig)) != 0) deterministic_ok = false;
        double j = wubu_dedup_jaccard(sig, sig_again, 16u);
        if (!isfinite(ent) || !isfinite(ce) || !isfinite(j)) finite_ok = false;
        WuBuQualityReport rep;
        wubu_quality_evaluate(&model, &qcfg, (len % 3u) == 0u, buf, len, &rep);
        if (!isfinite(rep.entropy_bits) || !isfinite(rep.bigram_perplexity) ||
            !isfinite(rep.line_repeat_ratio)) {
            finite_ok = false;
        }
    }
    st_check(st, finite_ok, "fuzz outputs remain finite");
    st_check(st, deterministic_ok, "fuzz outputs deterministic");

    bool malformed_admitted = false;
    bool arg_decisions_valid = true;
    for (uint32_t iter = 0u; iter < 10000u; iter++) {
        size_t len = (size_t)wubu_rng_bounded(&rng, 512u);
        for (size_t i = 0; i < len; i++) {
            uint32_t r = wubu_rng_bounded(&rng, 256u);
            buf[i] = (uint8_t)((r < 220u) ? (' ' + (r % 95u)) : r);
        }
        if ((iter & 1u) != 0u && len > 0u) {
            buf[wubu_rng_bounded(&rng, (uint32_t)len)] = 0xffu;
        }
        WuBuQualityReport rep;
        wubu_quality_evaluate(&model, &qcfg, (iter % 3u) == 0u,
                              buf, len, &rep);
        bool valid_utf8 = wubu_utf8_valid(buf, len);
        if (!valid_utf8 && !rep.accepted) {
            /* expected */
        } else if (!valid_utf8 && rep.accepted) {
            malformed_admitted = true;
        }
        if (rep.reason > WUBU_QUALITY_ARG) arg_decisions_valid = false;
        if (rep.accepted && rep.reason != WUBU_QUALITY_OK) {
            arg_decisions_valid = false;
        }
    }
    st_check(st, !malformed_admitted, "fuzz rejects 10000 malformed rows");
    st_check(st, arg_decisions_valid, "fuzz quality reasons in range");

    /* Dedup filter fuzz over a subset of lengths. */
    WuBuDedupFilter f;
    WuBuDedupConfig small = dcfg;
    small.bloom_bits_log2 = 10u;
    small.exact_window_log2 = 6u;
    small.lsh_buckets_log2 = 4u;
    small.lsh_bucket_cap = 2u;
    small.open_table_log2 = 6u;
    small.countmin_width_log2 = 4u;
    small.countmin_depth = 2u;
    small.countmin_max_count = 16u;
    small.max_dup_fraction = 1.0;
    small.chunk_bytes = 16u;
    st_check(st, wubu_dedup_init(&f, &small) == 0, "fuzz dedup init");
    bool decisions_valid = true;
    bool dedup_malformed_admitted = false;
    for (size_t len = 0u; len <= 256u; len += 5u) {
        for (size_t i = 0; i < len; i++) {
            buf[i] = (uint8_t)wubu_rng_bounded(&rng, 256u);
        }
        uint32_t d = wubu_dedup_check(&f, buf, len);
        if (d > WUBU_DEDUP_REJECT_ARG) decisions_valid = false;
        uint32_t p = wubu_dedup_check_page(&f, buf, len, 0.5);
        if (p != WUBU_DEDUP_ACCEPT && p != WUBU_DEDUP_REJECT_PAGE &&
            p != WUBU_DEDUP_REJECT_ARG) {
            decisions_valid = false;
        }
    }
    for (uint32_t iter = 0u; iter < 10000u; iter++) {
        size_t len = (size_t)wubu_rng_bounded(&rng, 257u);
        for (size_t i = 0; i < len; i++) {
            uint32_t r = wubu_rng_bounded(&rng, 256u);
            buf[i] = (uint8_t)((r < 220u) ? (' ' + (r % 95u)) : r);
        }
        if ((iter & 1u) != 0u && len > 0u) {
            buf[wubu_rng_bounded(&rng, (uint32_t)len)] = 0xfeu;
        }
        bool valid_utf8 = wubu_utf8_valid(buf, len);
        uint32_t d = wubu_dedup_check(&f, buf, len);
        if (d > WUBU_DEDUP_REJECT_ARG) decisions_valid = false;
        if (!valid_utf8 && d == WUBU_DEDUP_ACCEPT) {
            dedup_malformed_admitted = true;
        }
        uint32_t p = wubu_dedup_check_page(&f, buf, len, 0.5);
        if (p != WUBU_DEDUP_ACCEPT && p != WUBU_DEDUP_REJECT_PAGE &&
            p != WUBU_DEDUP_REJECT_ARG) {
            decisions_valid = false;
        }
    }
    st_check(st, decisions_valid, "fuzz dedup decision codes valid");
    st_check(st, !dedup_malformed_admitted,
             "fuzz dedup rejects 10000 malformed rows");
    wubu_dedup_destroy(&f);
}

static void st_suite_batch(WuBuCurriculumSelfTest *st)
{
    enum { N_BATCH = 257 };
    uint8_t **docs = (uint8_t **)calloc(N_BATCH, sizeof(uint8_t *));
    size_t *lens = (size_t *)calloc(N_BATCH, sizeof(size_t));
    WuBuQualityReport *serial = (WuBuQualityReport *)calloc(N_BATCH, sizeof(*serial));
    WuBuQualityReport *par = (WuBuQualityReport *)calloc(N_BATCH, sizeof(*par));
    st_check(st, docs && lens && serial && par, "batch buffers alloc");
    if (!docs || !lens || !serial || !par) {
        free(docs);
        free(lens);
        free(serial);
        free(par);
        return;
    }
    WuBuByteBigramModel model;
    wubu_bigram_init(&model);
    WuBuQualityConfig qcfg;
    wubu_quality_config_default(&qcfg);
    qcfg.min_doc_bytes = 1u;
    qcfg.min_unique_bytes = 0u;
    qcfg.min_unique_tokens = 0u;
    qcfg.min_entropy_bits = 0.0;
    qcfg.max_entropy_bits = 8.0;
    qcfg.max_line_repeat_ratio = 1.0;
    qcfg.min_bigram_perplexity = 0.0;
    qcfg.max_bigram_perplexity = 1e12;
    qcfg.min_bigram_train_bytes = 0u;

    bool alloc_ok = true;
    for (uint32_t i = 0u; i < N_BATCH; i++) {
        size_t len = 1u + (size_t)((i * 37u) % 512u);
        docs[i] = (uint8_t *)malloc(len);
        if (!docs[i]) { alloc_ok = false; break; }
        if ((i % 17u) == 0u) {
            for (size_t j = 0; j < len; j++) docs[i][j] = 0xffu;
        } else if ((i % 23u) == 0u) {
            for (size_t j = 0; j < len; j++) {
                docs[i][j] = (uint8_t)('a' + (j % 26u));
            }
        } else {
            st_make_text((char *)docs[i], len, 5000u + i, len);
        }
        lens[i] = len;
    }
    if (alloc_ok) {
        int rc1 = wubu_quality_evaluate_batch(&model, &qcfg, false,
                                              (const uint8_t *const *)docs,
                                              lens, N_BATCH, serial, 1u);
        int rc2 = wubu_quality_evaluate_batch(&model, &qcfg, false,
                                              (const uint8_t *const *)docs,
                                              lens, N_BATCH, par, 4u);
        st_check(st, rc1 == 0 && rc2 == 0, "batch evaluate return codes");
        st_check(st, memcmp(serial, par, (size_t)N_BATCH * sizeof(*serial)) == 0,
                 "batch parallel output byte-identical to serial");
    }
    for (uint32_t i = 0u; i < N_BATCH; i++) free(docs[i]);
    free(docs);
    free(lens);
    free(serial);
    free(par);
}

int wubu_curriculum_self_test(void)
{
    WuBuCurriculumSelfTest st;
    memset(&st, 0, sizeof(st));
    st_suite_boundaries(&st);
    st_suite_oracles(&st);
    st_suite_persistence(&st);
    st_suite_fuzz(&st);
    st_suite_batch(&st);
    printf("wubu_curriculum self-test: %u checks, %u failures\n",
           st.checks, st.failures);
    return st.failures == 0u ? 0 : -1;
}

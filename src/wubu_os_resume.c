/*
 * wubu_os_resume.c -- Verified checkpoint resume + provenance replay.
 *
 * File format (little-endian, fixed size, canonical):
 *
 *   header (376 bytes)
 *     0    magic[8]          "WUBURSVP"
 *     8    header_bytes u32  fixed header size
 *     12   flags u32         bit0 = sealed
 *     16   owner_len u32     NUL-terminated length (excluding NUL)
 *     20   task_len u32
 *     24   step u64          checkpoint head step
 *     32   record_count u64
 *     40   max_records u64   writer bound
 *     48   max_step u64      writer bound
 *     56   owner[128]        NUL-padded
 *     184  task_id[128]      NUL-padded
 *     312  chain_head[32]    SHA-256 of the last record (zeros if empty)
 *     344  manifest_hash[32] SHA-256(header[0..344) || record bytes)
 *
 *   records (360 bytes each)
 *     0    seq u64
 *     8    step u64
 *     16   kind u32
 *     20   outcome u32
 *     24   value u64
 *     32   latency_us u64
 *     40   tool[64]          NUL-padded
 *     104  detail[192]       NUL-padded
 *     296  prev_hash[32]
 *     328  hash[32]          SHA-256(tag || prev_hash || body[296])
 *
 * The file is written via temp + fsync + rename, so a crash cannot leave a
 * partially written checkpoint in place.  A truncated or extended file is
 * rejected on load (ETORN/EFORMAT); a modified record or header fails the
 * manifest or record hash (EHASH); identity and step bounds are checked
 * against the caller's config (EOWNER/ETASK/EBOUND).
 */
#include "wubu_json_util.h"
#include "wubu_os_resume.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define RESUME_HEADER_BYTES       376u
#define RESUME_HEADER_HASHED      344u
#define RESUME_RECORD_BYTES       360u
#define RESUME_RECORD_BODY_BYTES  296u
#define RESUME_FLAG_SEALED        1u
#define RESUME_FLAG_KEYED         2u

static const char resume_record_tag[] = "wubu.os.resume.record";
static const char resume_manifest_tag[] = "wubu.os.resume.manifest";

/* ------------------------------------------------------------------------- */
/* SHA-256                                                                   */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} ResumeSha256;

static uint32_t resume_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static const uint32_t resume_sha_k[64] = {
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

static void resume_sha256_block(ResumeSha256 *s, const uint8_t block[64])
{
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = resume_rotr32(w[i - 15], 7u) ^
                      resume_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = resume_rotr32(w[i - 2], 17u) ^
                      resume_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = resume_rotr32(e, 6u) ^ resume_rotr32(e, 11u) ^
                      resume_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + resume_sha_k[i] + w[i];
        uint32_t s0 = resume_rotr32(a, 2u) ^ resume_rotr32(a, 13u) ^
                      resume_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void resume_sha256_init(ResumeSha256 *s)
{
    memset(s, 0, sizeof(*s));
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
}

static void resume_sha256_update(ResumeSha256 *s, const void *data, size_t len)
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
            resume_sha256_block(s, s->block);
            s->used = 0u;
        }
    }
}

static void resume_sha256_final(ResumeSha256 *s, uint8_t out[32])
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
    resume_sha256_update(s, pad, pad_len);
    s->bits = bits;
    resume_sha256_update(s, len_be, sizeof(len_be));
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)((s->h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((s->h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((s->h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(s->h[i] & 0xFFu);
    }
}

int wubu_os_resume_sha256(const void *data, size_t len,
                          uint8_t out[WUBU_OS_RESUME_SHA256_BYTES])
{
    if (!out) return WUBU_OS_RESUME_EINVAL;
    if (!data && len > 0u) return WUBU_OS_RESUME_EINVAL;
    ResumeSha256 ctx;
    resume_sha256_init(&ctx);
    resume_sha256_update(&ctx, data, len);
    resume_sha256_final(&ctx, out);
    return WUBU_OS_RESUME_OK;
}

/* RFC 2104 HMAC-SHA256 over a streaming payload. */
typedef struct {
    ResumeSha256 inner;
    ResumeSha256 outer;
} ResumeHmac;

static void resume_hmac_init(ResumeHmac *hm, const uint8_t *key, size_t key_len)
{
    uint8_t block[64];
    memset(block, 0, sizeof(block));
    if (key && key_len > sizeof(block)) {
        (void)wubu_os_resume_sha256(key, key_len, block);
    } else if (key && key_len > 0u) {
        memcpy(block, key, key_len);
    }
    uint8_t ipad[64];
    for (size_t i = 0; i < sizeof(block); i++) {
        ipad[i] = (uint8_t)(block[i] ^ 0x36u);
        block[i] = (uint8_t)(block[i] ^ 0x5cu);
    }
    resume_sha256_init(&hm->inner);
    resume_sha256_update(&hm->inner, ipad, sizeof(ipad));
    resume_sha256_init(&hm->outer);
    resume_sha256_update(&hm->outer, block, sizeof(block));
}

static void resume_hmac_update(ResumeHmac *hm, const void *data, size_t len)
{
    resume_sha256_update(&hm->inner, data, len);
}

static void resume_hmac_final(ResumeHmac *hm,
                              uint8_t out[WUBU_OS_RESUME_SHA256_BYTES])
{
    uint8_t inner[WUBU_OS_RESUME_SHA256_BYTES];
    resume_sha256_final(&hm->inner, inner);
    resume_sha256_update(&hm->outer, inner, sizeof(inner));
    resume_sha256_final(&hm->outer, out);
}

/*
 * Manifest digest over header[0..344) || records.  Keyed checkpoints use
 * HMAC-SHA256 so a whole-file rewrite cannot be re-sealed without the key;
 * keyless checkpoints keep the plain SHA-256 digest.
 */
static void resume_manifest_digest(const uint8_t *buf, size_t total,
                                   bool keyed, const uint8_t *key,
                                   size_t key_len,
                                   uint8_t out[WUBU_OS_RESUME_SHA256_BYTES])
{
    size_t tag_len = sizeof(resume_manifest_tag) - 1u;
    size_t tail_len = (total > RESUME_HEADER_BYTES)
                          ? (total - RESUME_HEADER_BYTES) : 0u;
    if (keyed) {
        ResumeHmac hm;
        resume_hmac_init(&hm, key, key_len);
        resume_hmac_update(&hm, resume_manifest_tag, tag_len);
        resume_hmac_update(&hm, buf, RESUME_HEADER_HASHED);
        if (tail_len > 0u) {
            resume_hmac_update(&hm, buf + RESUME_HEADER_BYTES, tail_len);
        }
        resume_hmac_final(&hm, out);
        return;
    }
    ResumeSha256 ctx;
    resume_sha256_init(&ctx);
    resume_sha256_update(&ctx, resume_manifest_tag, tag_len);
    resume_sha256_update(&ctx, buf, RESUME_HEADER_HASHED);
    if (tail_len > 0u) {
        resume_sha256_update(&ctx, buf + RESUME_HEADER_BYTES, tail_len);
    }
    resume_sha256_final(&ctx, out);
}

/* ------------------------------------------------------------------------- */
/* Little-endian encoding                                                    */
/* ------------------------------------------------------------------------- */

static void resume_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t resume_get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void resume_put_u64(uint8_t *p, uint64_t v)
{
    for (unsigned i = 0; i < 8u; i++) {
        p[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
    }
}

static uint64_t resume_get_u64(const uint8_t *p)
{
    uint64_t v = 0;
    for (unsigned i = 0; i < 8u; i++) {
        v |= ((uint64_t)p[i]) << (8u * i);
    }
    return v;
}

/* ------------------------------------------------------------------------- */
/* String helpers                                                            */
/* ------------------------------------------------------------------------- */

static int resume_copy_canonical(char *dst, size_t cap, const char *src)
{
    if (!dst || !src || cap == 0u) return WUBU_OS_RESUME_EINVAL;
    size_t len = strlen(src);
    if (len >= cap) return WUBU_OS_RESUME_EINVAL;
    memset(dst, 0, cap);
    memcpy(dst, src, len);
    return WUBU_OS_RESUME_OK;
}

/* A canonical fixed-width string is NUL-terminated and zero-padded after. */
static bool resume_is_canonical(const char *buf, size_t cap)
{
    size_t i = 0;
    while (i < cap && buf[i] != '\0') i++;
    if (i == cap) return false;
    for (size_t j = i + 1u; j < cap; j++) {
        if (buf[j] != '\0') return false;
    }
    return true;
}

const char *wubu_os_resume_kind_name(uint32_t kind)
{
    switch (kind) {
    case WUBU_OS_PROV_TOOL_STEP: return "tool_step";
    case WUBU_OS_PROV_PERMISSION: return "permission";
    default: return "unknown";
    }
}

const char *wubu_os_resume_outcome_name(uint32_t outcome)
{
    switch (outcome) {
    case WUBU_OS_PROV_ALLOW: return "allow";
    case WUBU_OS_PROV_DENY: return "deny";
    default: return "unknown";
    }
}

void wubu_os_resume_hex(const uint8_t *bytes, size_t n,
                        char *out, size_t out_cap)
{
    static const char hex[] = "0123456789abcdef";
    if (!out || out_cap == 0u) return;
    if (!bytes) {
        out[0] = '\0';
        return;
    }
    size_t pos = 0;
    for (size_t i = 0; i < n && pos + 2u < out_cap; i++) {
        out[pos++] = hex[(bytes[i] >> 4) & 0x0Fu];
        out[pos++] = hex[bytes[i] & 0x0Fu];
    }
    out[pos] = '\0';
}

/* ------------------------------------------------------------------------- */
/* Config / lifecycle                                                        */
/* ------------------------------------------------------------------------- */

void wubu_os_resume_default_config(WuBuOSResumeConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->require_sealed = true;
}

int wubu_os_resume_validate_config(const WuBuOSResumeConfig *cfg)
{
    if (!cfg) return WUBU_OS_RESUME_EINVAL;
    if (!cfg->owner || cfg->owner[0] == '\0') return WUBU_OS_RESUME_EINVAL;
    if (!cfg->task_id || cfg->task_id[0] == '\0') return WUBU_OS_RESUME_EINVAL;
    if (strlen(cfg->owner) >= WUBU_OS_RESUME_OWNER_MAX) return WUBU_OS_RESUME_EINVAL;
    if (strlen(cfg->task_id) >= WUBU_OS_RESUME_TASK_MAX) return WUBU_OS_RESUME_EINVAL;
    if (cfg->min_step > cfg->max_step) return WUBU_OS_RESUME_EBOUND;
    if (cfg->min_head_step > cfg->max_step) return WUBU_OS_RESUME_EBOUND;
    if (cfg->max_records == 0u) return WUBU_OS_RESUME_EINVAL;
    if (cfg->pin_head && !cfg->expected_head_hash) return WUBU_OS_RESUME_EINVAL;
    if ((cfg->auth_key == NULL) != (cfg->auth_key_len == 0u)) {
        return WUBU_OS_RESUME_EINVAL;
    }
    return WUBU_OS_RESUME_OK;
}

static int resume_log_from_config(WuBuOSResumeLog *log,
                                  const WuBuOSResumeConfig *cfg)
{
    memset(log, 0, sizeof(*log));
    int rc = resume_copy_canonical(log->owner, sizeof(log->owner), cfg->owner);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    rc = resume_copy_canonical(log->task_id, sizeof(log->task_id), cfg->task_id);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    log->min_step = cfg->min_step;
    log->max_step = cfg->max_step;
    log->max_records = cfg->max_records;
    log->step = cfg->min_step;
    log->require_sealed = cfg->require_sealed;
    log->pin_head = cfg->pin_head;
    if (cfg->pin_head) {
        memcpy(log->expected_head_hash, cfg->expected_head_hash,
               WUBU_OS_RESUME_SHA256_BYTES);
    }
    log->auth_key = cfg->auth_key;
    log->auth_key_len = cfg->auth_key_len;
    log->sync_on_write = cfg->sync_on_write;
    log->records = (WuBuOSProvenanceRecord *)calloc(
        (size_t)cfg->max_records, sizeof(WuBuOSProvenanceRecord));
    if (!log->records) return WUBU_OS_RESUME_ENOMEM;
    return WUBU_OS_RESUME_OK;
}

int wubu_os_resume_init(WuBuOSResumeLog *log, const WuBuOSResumeConfig *cfg)
{
    if (!log || !cfg) return WUBU_OS_RESUME_EINVAL;
    int rc = wubu_os_resume_validate_config(cfg);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    return resume_log_from_config(log, cfg);
}

void wubu_os_resume_destroy(WuBuOSResumeLog *log)
{
    if (!log) return;
    free(log->records);
    memset(log, 0, sizeof(*log));
}

/* ------------------------------------------------------------------------- */
/* Record hashing + serialisation                                            */
/* ------------------------------------------------------------------------- */

static void resume_encode_record_body(const WuBuOSProvenanceRecord *rec,
                                      uint8_t body[RESUME_RECORD_BODY_BYTES])
{
    memset(body, 0, RESUME_RECORD_BODY_BYTES);
    resume_put_u64(body + 0, rec->seq);
    resume_put_u64(body + 8, rec->step);
    resume_put_u32(body + 16, rec->kind);
    resume_put_u32(body + 20, rec->outcome);
    resume_put_u64(body + 24, rec->value);
    resume_put_u64(body + 32, rec->latency_us);
    memcpy(body + 40, rec->tool, WUBU_OS_RESUME_TOOL_MAX);
    memcpy(body + 104, rec->detail, WUBU_OS_RESUME_DETAIL_MAX);
}

static void resume_hash_record(const uint8_t prev[WUBU_OS_RESUME_SHA256_BYTES],
                               const WuBuOSProvenanceRecord *rec,
                               uint8_t out[WUBU_OS_RESUME_SHA256_BYTES])
{
    uint8_t body[RESUME_RECORD_BODY_BYTES];
    resume_encode_record_body(rec, body);
    ResumeSha256 ctx;
    resume_sha256_init(&ctx);
    resume_sha256_update(&ctx, resume_record_tag, sizeof(resume_record_tag) - 1u);
    resume_sha256_update(&ctx, prev, WUBU_OS_RESUME_SHA256_BYTES);
    resume_sha256_update(&ctx, body, sizeof(body));
    resume_sha256_final(&ctx, out);
}

static void resume_encode_record(const WuBuOSProvenanceRecord *rec,
                                 uint8_t out[RESUME_RECORD_BYTES])
{
    memset(out, 0, RESUME_RECORD_BYTES);
    resume_encode_record_body(rec, out);
    memcpy(out + RESUME_RECORD_BODY_BYTES, rec->prev_hash,
           WUBU_OS_RESUME_SHA256_BYTES);
    memcpy(out + RESUME_RECORD_BODY_BYTES + WUBU_OS_RESUME_SHA256_BYTES,
           rec->hash, WUBU_OS_RESUME_SHA256_BYTES);
}

static void resume_decode_record(const uint8_t in[RESUME_RECORD_BYTES],
                                 WuBuOSProvenanceRecord *rec)
{
    memset(rec, 0, sizeof(*rec));
    rec->seq = resume_get_u64(in + 0);
    rec->step = resume_get_u64(in + 8);
    rec->kind = resume_get_u32(in + 16);
    rec->outcome = resume_get_u32(in + 20);
    rec->value = resume_get_u64(in + 24);
    rec->latency_us = resume_get_u64(in + 32);
    memcpy(rec->tool, in + 40, WUBU_OS_RESUME_TOOL_MAX);
    memcpy(rec->detail, in + 104, WUBU_OS_RESUME_DETAIL_MAX);
    memcpy(rec->prev_hash, in + RESUME_RECORD_BODY_BYTES,
           WUBU_OS_RESUME_SHA256_BYTES);
    memcpy(rec->hash, in + RESUME_RECORD_BODY_BYTES + WUBU_OS_RESUME_SHA256_BYTES,
           WUBU_OS_RESUME_SHA256_BYTES);
}

static int resume_validate_record_semantics(const WuBuOSProvenanceRecord *rec)
{
    if (rec->kind != WUBU_OS_PROV_TOOL_STEP &&
        rec->kind != WUBU_OS_PROV_PERMISSION) {
        return WUBU_OS_RESUME_EFORMAT;
    }
    if (rec->outcome != WUBU_OS_PROV_ALLOW &&
        rec->outcome != WUBU_OS_PROV_DENY) {
        return WUBU_OS_RESUME_EFORMAT;
    }
    if (!resume_is_canonical(rec->tool, sizeof(rec->tool))) {
        return WUBU_OS_RESUME_EFORMAT;
    }
    if (!resume_is_canonical(rec->detail, sizeof(rec->detail))) {
        return WUBU_OS_RESUME_EFORMAT;
    }
    return WUBU_OS_RESUME_OK;
}

/* ------------------------------------------------------------------------- */
/* Append                                                                    */
/* ------------------------------------------------------------------------- */

int wubu_os_resume_append(WuBuOSResumeLog *log, WuBuOSProvenanceRecord *rec)
{
    if (!log || !rec || !log->records) return WUBU_OS_RESUME_EINVAL;
    if (log->record_count >= log->max_records) return WUBU_OS_RESUME_EBOUND;
    if (rec->step < log->min_step || rec->step > log->max_step) {
        return WUBU_OS_RESUME_EBOUND;
    }
    if (rec->step < log->step) return WUBU_OS_RESUME_EBOUND;
    if (rec->kind != WUBU_OS_PROV_TOOL_STEP &&
        rec->kind != WUBU_OS_PROV_PERMISSION) {
        return WUBU_OS_RESUME_EINVAL;
    }
    if (rec->outcome != WUBU_OS_PROV_ALLOW &&
        rec->outcome != WUBU_OS_PROV_DENY) {
        return WUBU_OS_RESUME_EINVAL;
    }
    if (!memchr(rec->tool, '\0', sizeof(rec->tool))) return WUBU_OS_RESUME_EINVAL;
    if (!memchr(rec->detail, '\0', sizeof(rec->detail))) return WUBU_OS_RESUME_EINVAL;

    WuBuOSProvenanceRecord stored = *rec;
    memset(stored.tool + strlen(stored.tool), 0,
           sizeof(stored.tool) - strlen(stored.tool));
    memset(stored.detail + strlen(stored.detail), 0,
           sizeof(stored.detail) - strlen(stored.detail));
    stored.seq = log->record_count;
    memcpy(stored.prev_hash, log->head_hash, WUBU_OS_RESUME_SHA256_BYTES);
    resume_hash_record(stored.prev_hash, &stored, stored.hash);

    log->records[log->record_count] = stored;
    log->record_count++;
    log->step = stored.step;
    memcpy(log->head_hash, stored.hash, WUBU_OS_RESUME_SHA256_BYTES);
    *rec = stored;
    return WUBU_OS_RESUME_OK;
}

/* ------------------------------------------------------------------------- */
/* Save                                                                      */
/* ------------------------------------------------------------------------- */

static int resume_write_all(int fd, const uint8_t *buf, size_t len)
{
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return WUBU_OS_RESUME_EIO;
        }
        off += (size_t)n;
    }
    return WUBU_OS_RESUME_OK;
}

static int resume_encode_checkpoint(const WuBuOSResumeLog *log,
                                    uint8_t **out_buf, size_t *out_len)
{
    size_t count = (size_t)log->record_count;
    if (count > (SIZE_MAX - RESUME_HEADER_BYTES) / RESUME_RECORD_BYTES) {
        return WUBU_OS_RESUME_EBOUND;
    }
    size_t total = RESUME_HEADER_BYTES + count * RESUME_RECORD_BYTES;
    uint8_t *buf = (uint8_t *)calloc(1u, total);
    if (!buf) return WUBU_OS_RESUME_ENOMEM;

    memcpy(buf + 0, WUBU_OS_RESUME_MAGIC, 8u);
    bool keyed = log->auth_key != NULL && log->auth_key_len > 0u;
    uint32_t flags = RESUME_FLAG_SEALED | (keyed ? RESUME_FLAG_KEYED : 0u);
    resume_put_u32(buf + 8, RESUME_HEADER_BYTES);
    resume_put_u32(buf + 12, flags);
    resume_put_u32(buf + 16, (uint32_t)strlen(log->owner));
    resume_put_u32(buf + 20, (uint32_t)strlen(log->task_id));
    resume_put_u64(buf + 24, log->step);
    resume_put_u64(buf + 32, log->record_count);
    resume_put_u64(buf + 40, log->max_records);
    resume_put_u64(buf + 48, log->max_step);
    memcpy(buf + 56, log->owner, WUBU_OS_RESUME_OWNER_MAX);
    memcpy(buf + 184, log->task_id, WUBU_OS_RESUME_TASK_MAX);

    uint8_t head[WUBU_OS_RESUME_SHA256_BYTES];
    memset(head, 0, sizeof(head));
    if (log->record_count > 0u) {
        memcpy(head, log->head_hash, sizeof(head));
    }
    memcpy(buf + 312, head, sizeof(head));

    for (size_t i = 0; i < count; i++) {
        resume_encode_record(&log->records[i],
                             buf + RESUME_HEADER_BYTES + i * RESUME_RECORD_BYTES);
    }

    resume_manifest_digest(buf, total, keyed, log->auth_key, log->auth_key_len,
                           buf + RESUME_HEADER_HASHED);

    *out_buf = buf;
    *out_len = total;
    return WUBU_OS_RESUME_OK;
}

int wubu_os_resume_save(const WuBuOSResumeLog *log, const char *path)
{
    if (!log || !path || path[0] == '\0') return WUBU_OS_RESUME_EINVAL;
    if (!log->records && log->record_count > 0u) return WUBU_OS_RESUME_EINVAL;

    uint8_t *buf = NULL;
    size_t len = 0;
    int rc = resume_encode_checkpoint(log, &buf, &len);
    if (rc != WUBU_OS_RESUME_OK) return rc;

    size_t plen = strlen(path);
    char *tmp = (char *)malloc(plen + 32u);
    if (!tmp) {
        free(buf);
        return WUBU_OS_RESUME_ENOMEM;
    }
    snprintf(tmp, plen + 32u, "%s.tmp.%ld", path, (long)getpid());

    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        free(tmp);
        free(buf);
        return WUBU_OS_RESUME_EIO;
    }
    rc = resume_write_all(fd, buf, len);
    if (rc == WUBU_OS_RESUME_OK && log->sync_on_write) {
        if (fsync(fd) != 0) rc = WUBU_OS_RESUME_EIO;
    }
    if (rc == WUBU_OS_RESUME_OK) {
        if (close(fd) != 0) rc = WUBU_OS_RESUME_EIO;
    } else {
        (void)close(fd);
    }
    if (rc == WUBU_OS_RESUME_OK) {
        if (rename(tmp, path) != 0) rc = WUBU_OS_RESUME_EIO;
    }
    if (rc != WUBU_OS_RESUME_OK) (void)unlink(tmp);
    free(tmp);
    free(buf);
    return rc;
}

/* ------------------------------------------------------------------------- */
/* Load / verify                                                             */
/* ------------------------------------------------------------------------- */

static int resume_read_file(const char *path, uint8_t **out, size_t *out_len)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return WUBU_OS_RESUME_EIO;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        (void)close(fd);
        return WUBU_OS_RESUME_EIO;
    }
    size_t size = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(size ? size : 1u);
    if (!buf) {
        (void)close(fd);
        return WUBU_OS_RESUME_ENOMEM;
    }
    size_t off = 0;
    while (off < size) {
        ssize_t n = read(fd, buf + off, size - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            (void)close(fd);
            free(buf);
            return WUBU_OS_RESUME_EIO;
        }
        if (n == 0) break;
        off += (size_t)n;
    }
    (void)close(fd);
    if (off != size) {
        free(buf);
        return WUBU_OS_RESUME_ETORN;
    }
    *out = buf;
    *out_len = size;
    return WUBU_OS_RESUME_OK;
}

static int resume_read_verified(const WuBuOSResumeConfig *cfg,
                                const char *path,
                                WuBuOSResumeLog *log,
                                WuBuOSResumeInfo *info)
{
    if (!cfg || !path || path[0] == '\0') return WUBU_OS_RESUME_EINVAL;
    int rc = wubu_os_resume_validate_config(cfg);
    if (rc != WUBU_OS_RESUME_OK) return rc;

    uint8_t *buf = NULL;
    size_t size = 0;
    rc = resume_read_file(path, &buf, &size);
    if (rc != WUBU_OS_RESUME_OK) return rc;
    if (size < RESUME_HEADER_BYTES) {
        free(buf);
        return WUBU_OS_RESUME_ETORN;
    }
    if (memcmp(buf, WUBU_OS_RESUME_MAGIC, 8u) != 0) {
        free(buf);
        return WUBU_OS_RESUME_EFORMAT;
    }
    if (resume_get_u32(buf + 8) != RESUME_HEADER_BYTES) {
        free(buf);
        return WUBU_OS_RESUME_EFORMAT;
    }
    uint32_t flags = resume_get_u32(buf + 12);
    if ((flags & ~(RESUME_FLAG_SEALED | RESUME_FLAG_KEYED)) != 0u) {
        free(buf);
        return WUBU_OS_RESUME_EFORMAT;
    }
    bool file_keyed = (flags & RESUME_FLAG_KEYED) != 0u;
    bool cfg_keyed = cfg->auth_key != NULL && cfg->auth_key_len > 0u;
    if (file_keyed != cfg_keyed) {
        /* A keyed checkpoint cannot be verified without its key, and a keyed
         * verifier refuses an unkeyed checkpoint (downgrade). */
        free(buf);
        return WUBU_OS_RESUME_EFORMAT;
    }
    uint32_t owner_len = resume_get_u32(buf + 16);
    uint32_t task_len = resume_get_u32(buf + 20);
    if (owner_len == 0u || owner_len >= WUBU_OS_RESUME_OWNER_MAX ||
        task_len == 0u || task_len >= WUBU_OS_RESUME_TASK_MAX) {
        free(buf);
        return WUBU_OS_RESUME_EFORMAT;
    }
    uint64_t step = resume_get_u64(buf + 24);
    uint64_t count = resume_get_u64(buf + 32);
    uint64_t writer_max_records = resume_get_u64(buf + 40);
    uint64_t writer_max_step = resume_get_u64(buf + 48);

    if (count > cfg->max_records) {
        free(buf);
        return WUBU_OS_RESUME_EBOUND;
    }
    if (writer_max_records == 0u || count > writer_max_records) {
        free(buf);
        return WUBU_OS_RESUME_EBOUND;
    }
    if (count > (SIZE_MAX - RESUME_HEADER_BYTES) / RESUME_RECORD_BYTES) {
        free(buf);
        return WUBU_OS_RESUME_EBOUND;
    }
    size_t expected = RESUME_HEADER_BYTES + (size_t)count * RESUME_RECORD_BYTES;
    if (size < expected) {
        free(buf);
        return WUBU_OS_RESUME_ETORN;
    }
    if (size > expected) {
        free(buf);
        return WUBU_OS_RESUME_EFORMAT;
    }

    uint8_t manifest[WUBU_OS_RESUME_SHA256_BYTES];
    resume_manifest_digest(buf, size, file_keyed, cfg->auth_key,
                           cfg->auth_key_len, manifest);
    if (memcmp(manifest, buf + RESUME_HEADER_HASHED,
               WUBU_OS_RESUME_SHA256_BYTES) != 0) {
        free(buf);
        return WUBU_OS_RESUME_EHASH;
    }

    char owner[WUBU_OS_RESUME_OWNER_MAX];
    char task_id[WUBU_OS_RESUME_TASK_MAX];
    memcpy(owner, buf + 56, sizeof(owner));
    memcpy(task_id, buf + 184, sizeof(task_id));
    if (!resume_is_canonical(owner, sizeof(owner)) ||
        !resume_is_canonical(task_id, sizeof(task_id))) {
        free(buf);
        return WUBU_OS_RESUME_EFORMAT;
    }
    if ((uint32_t)strlen(owner) != owner_len ||
        (uint32_t)strlen(task_id) != task_len) {
        free(buf);
        return WUBU_OS_RESUME_EFORMAT;
    }
    if (strcmp(owner, cfg->owner) != 0) {
        free(buf);
        return WUBU_OS_RESUME_EOWNER;
    }
    if (strcmp(task_id, cfg->task_id) != 0) {
        free(buf);
        return WUBU_OS_RESUME_ETASK;
    }
    if (step < cfg->min_step || step > cfg->max_step) {
        free(buf);
        return WUBU_OS_RESUME_EBOUND;
    }
    if (step < cfg->min_head_step) {
        free(buf);
        return WUBU_OS_RESUME_EBOUND;
    }
    if (step > writer_max_step) {
        free(buf);
        return WUBU_OS_RESUME_EBOUND;
    }
    if (cfg->require_sealed && (flags & RESUME_FLAG_SEALED) == 0u) {
        free(buf);
        return WUBU_OS_RESUME_EFORMAT;
    }

    WuBuOSResumeLog *target = log;
    WuBuOSResumeLog scratch;
    if (!target) {
        memset(&scratch, 0, sizeof(scratch));
        target = &scratch;
    } else {
        rc = resume_log_from_config(target, cfg);
        if (rc != WUBU_OS_RESUME_OK) {
            free(buf);
            return rc;
        }
    }

    uint8_t running[WUBU_OS_RESUME_SHA256_BYTES];
    memset(running, 0, sizeof(running));
    uint64_t prev_step = cfg->min_step;
    for (uint64_t i = 0; i < count; i++) {
        const uint8_t *rp = buf + RESUME_HEADER_BYTES +
                            (size_t)i * RESUME_RECORD_BYTES;
        WuBuOSProvenanceRecord rec;
        resume_decode_record(rp, &rec);
        rc = resume_validate_record_semantics(&rec);
        if (rc != WUBU_OS_RESUME_OK) {
            goto fail;
        }
        if (rec.seq != i) {
            rc = WUBU_OS_RESUME_EFORMAT;
            goto fail;
        }
        if (memcmp(rec.prev_hash, running, WUBU_OS_RESUME_SHA256_BYTES) != 0) {
            rc = WUBU_OS_RESUME_EHASH;
            goto fail;
        }
        uint8_t recomputed[WUBU_OS_RESUME_SHA256_BYTES];
        resume_hash_record(rec.prev_hash, &rec, recomputed);
        if (memcmp(recomputed, rec.hash, WUBU_OS_RESUME_SHA256_BYTES) != 0) {
            rc = WUBU_OS_RESUME_EHASH;
            goto fail;
        }
        if (rec.step < cfg->min_step || rec.step > cfg->max_step ||
            rec.step < prev_step || rec.step > step) {
            rc = WUBU_OS_RESUME_EBOUND;
            goto fail;
        }
        prev_step = rec.step;
        memcpy(running, rec.hash, WUBU_OS_RESUME_SHA256_BYTES);
        if (log) {
            target->records[target->record_count++] = rec;
        }
    }

    if (memcmp(running, buf + 312, WUBU_OS_RESUME_SHA256_BYTES) != 0) {
        rc = WUBU_OS_RESUME_EHASH;
        goto fail;
    }
    if (cfg->pin_head &&
        memcmp(cfg->expected_head_hash, running,
               WUBU_OS_RESUME_SHA256_BYTES) != 0) {
        rc = WUBU_OS_RESUME_EHASH;
        goto fail;
    }

    if (step < prev_step) {
        rc = WUBU_OS_RESUME_EBOUND;
        goto fail;
    }
    if (log) {
        target->step = step;
        memcpy(target->head_hash, running, WUBU_OS_RESUME_SHA256_BYTES);
    }

    if (info) {
        memset(info, 0, sizeof(*info));
        info->step = step;
        info->record_count = count;
        info->max_step = writer_max_step;
        info->max_records = writer_max_records;
        info->sealed = (flags & RESUME_FLAG_SEALED) != 0u;
        info->keyed = file_keyed;
        memcpy(info->owner, owner, sizeof(owner));
        memcpy(info->task_id, task_id, sizeof(task_id));
        memcpy(info->chain_head, running, WUBU_OS_RESUME_SHA256_BYTES);
        memcpy(info->manifest_hash, manifest, WUBU_OS_RESUME_SHA256_BYTES);
    }
    free(buf);
    return WUBU_OS_RESUME_OK;

fail:
    free(buf);
    if (log) {
        free(target->records);
        memset(target, 0, sizeof(*target));
    }
    return rc;
}

int wubu_os_resume_load(WuBuOSResumeLog *log,
                        const WuBuOSResumeConfig *cfg,
                        const char *path,
                        WuBuOSResumeInfo *info)
{
    if (!log) return WUBU_OS_RESUME_EINVAL;
    memset(log, 0, sizeof(*log));
    return resume_read_verified(cfg, path, log, info);
}

int wubu_os_resume_verify_file(const WuBuOSResumeConfig *cfg,
                               const char *path,
                               WuBuOSResumeInfo *info)
{
    return resume_read_verified(cfg, path, NULL, info);
}

/* ------------------------------------------------------------------------- */
/* Replay + JSONL export                                                     */
/* ------------------------------------------------------------------------- */

int wubu_os_resume_replay(const WuBuOSResumeLog *log,
                          WuBuOSResumeReplayStats *stats)
{
    if (!log || !stats) return WUBU_OS_RESUME_EINVAL;
    if (!log->records && log->record_count > 0u) return WUBU_OS_RESUME_EINVAL;
    memset(stats, 0, sizeof(*stats));
    for (uint64_t i = 0; i < log->record_count; i++) {
        const WuBuOSProvenanceRecord *rec = &log->records[i];
        stats->records++;
        if (rec->outcome == WUBU_OS_PROV_ALLOW) stats->allow_count++;
        if (rec->outcome == WUBU_OS_PROV_DENY) stats->deny_count++;
        if (rec->kind == WUBU_OS_PROV_TOOL_STEP) stats->tool_step_count++;
        if (rec->kind == WUBU_OS_PROV_PERMISSION) stats->permission_count++;
        stats->last_step = rec->step;
    }
    memcpy(stats->head_hash, log->head_hash, WUBU_OS_RESUME_SHA256_BYTES);
    return WUBU_OS_RESUME_OK;
}

int wubu_os_resume_export_fp(const WuBuOSResumeLog *log, FILE *fp)
{
    if (!log || !fp) return WUBU_OS_RESUME_EINVAL;
    if (!log->records && log->record_count > 0u) return WUBU_OS_RESUME_EINVAL;

    for (uint64_t i = 0; i < log->record_count; i++) {
        const WuBuOSProvenanceRecord *rec = &log->records[i];
        char prev_hex[WUBU_OS_RESUME_HASH_HEX];
        char hash_hex[WUBU_OS_RESUME_HASH_HEX];
        wubu_os_resume_hex(rec->prev_hash, WUBU_OS_RESUME_SHA256_BYTES,
                           prev_hex, sizeof(prev_hex));
        wubu_os_resume_hex(rec->hash, WUBU_OS_RESUME_SHA256_BYTES,
                           hash_hex, sizeof(hash_hex));

        fputs("{\"detail\":", fp);
        wubu_json_write_quoted(fp, rec->detail);
        fputs(",\"hash\":", fp);
        wubu_json_write_quoted(fp, hash_hex);
        fputs(",\"kind\":", fp);
        wubu_json_write_quoted(fp, wubu_os_resume_kind_name(rec->kind));
        fprintf(fp, ",\"latency_us\":%llu", (unsigned long long)rec->latency_us);
        fputs(",\"outcome\":", fp);
        wubu_json_write_quoted(fp, wubu_os_resume_outcome_name(rec->outcome));
        fputs(",\"owner\":", fp);
        wubu_json_write_quoted(fp, log->owner);
        fputs(",\"prev_hash\":", fp);
        wubu_json_write_quoted(fp, prev_hex);
        fputs(",\"schema\":\"wubu_wizard_trace\"", fp);
        fprintf(fp, ",\"seq\":%llu,\"step\":%llu",
                (unsigned long long)rec->seq,
                (unsigned long long)rec->step);
        fputs(",\"task_id\":", fp);
        wubu_json_write_quoted(fp, log->task_id);
        fputs(",\"tool\":", fp);
        wubu_json_write_quoted(fp, rec->tool);
        fprintf(fp, ",\"value\":%llu}\n", (unsigned long long)rec->value);
    }
    if (ferror(fp)) return WUBU_OS_RESUME_EIO;
    return WUBU_OS_RESUME_OK;
}

int wubu_os_resume_export_jsonl(const WuBuOSResumeLog *log, const char *path)
{
    if (!log || !path || path[0] == '\0') return WUBU_OS_RESUME_EINVAL;
    if (!log->records && log->record_count > 0u) return WUBU_OS_RESUME_EINVAL;

    size_t plen = strlen(path);
    char *tmp = (char *)malloc(plen + 32u);
    if (!tmp) return WUBU_OS_RESUME_ENOMEM;
    snprintf(tmp, plen + 32u, "%s.tmp.%ld", path, (long)getpid());

    FILE *fp = fopen(tmp, "wb");
    if (!fp) {
        free(tmp);
        return WUBU_OS_RESUME_EIO;
    }
    int rc = wubu_os_resume_export_fp(log, fp);
    if (rc == WUBU_OS_RESUME_OK && log->sync_on_write) {
        if (fflush(fp) != 0 || fsync(fileno(fp)) != 0) rc = WUBU_OS_RESUME_EIO;
    }
    if (fclose(fp) != 0 && rc == WUBU_OS_RESUME_OK) rc = WUBU_OS_RESUME_EIO;
    if (rc == WUBU_OS_RESUME_OK) {
        if (rename(tmp, path) != 0) rc = WUBU_OS_RESUME_EIO;
    }
    if (rc != WUBU_OS_RESUME_OK) (void)unlink(tmp);
    free(tmp);
    return rc;
}

int wubu_os_resume_export_buffer(const WuBuOSResumeLog *log,
                                 char **out_buf, size_t *out_len)
{
    if (!log || !out_buf || !out_len) return WUBU_OS_RESUME_EINVAL;
    if (!log->records && log->record_count > 0u) return WUBU_OS_RESUME_EINVAL;
    *out_buf = NULL;
    *out_len = 0u;

    char *buf = NULL;
    size_t len = 0u;
    FILE *mem = open_memstream(&buf, &len);
    if (!mem) return WUBU_OS_RESUME_ENOMEM;
    int rc = wubu_os_resume_export_fp(log, mem);
    if (fclose(mem) != 0 && rc == WUBU_OS_RESUME_OK) rc = WUBU_OS_RESUME_EIO;
    if (rc != WUBU_OS_RESUME_OK) {
        free(buf);
        return rc;
    }
    *out_buf = buf;
    *out_len = len;
    return WUBU_OS_RESUME_OK;
}
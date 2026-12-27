/*
 * wubu_os_skill_admit.c -- Signed skill / extension admission for WuBuOS.
 *
 * A package is admitted only when its bytes match a detached HMAC-SHA-256
 * signature produced by a signer in the caller-supplied trust root.  The
 * trust root is copied at init; the module never consults ambient state.
 * Every decision is appended to a bounded deterministic trace so admission
 * outcomes can be replayed later as wizard-training examples.
 */
#include "wubu_os_skill_admit.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define SKILL_SHA_BLOCK_BYTES 64u
#define SKILL_SHA_DIGEST_BYTES 32u
#define SKILL_HMAC_BLOCK_BYTES 64u

#define SKILL_FNV_OFFSET 1469598103934665603ull
#define SKILL_FNV_PRIME  1099511628211ull

/* Domain separator so a package signature cannot collide with another use of
 * the same per-signer secret. */
static const uint8_t skill_sig_domain[] = "wubuos-skill-admission-signature";

/* ------------------------------------------------------------------------- */
/* SHA-256 (self-contained; used only for HMAC package signatures)           */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[SKILL_SHA_BLOCK_BYTES];
    size_t   used;
} SkillSha;

static uint32_t skill_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static const uint32_t skill_sha_k[64] = {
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

static void skill_sha_block(SkillSha *s, const uint8_t block[64])
{
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;

    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = skill_rotr32(w[i - 15], 7u) ^
                      skill_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = skill_rotr32(w[i - 2], 17u) ^
                      skill_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = s->h[0]; b = s->h[1]; c = s->h[2]; d = s->h[3];
    e = s->h[4]; f = s->h[5]; g = s->h[6]; h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = skill_rotr32(e, 6u) ^ skill_rotr32(e, 11u) ^
                      skill_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + skill_sha_k[i] + w[i];
        uint32_t s0 = skill_rotr32(a, 2u) ^ skill_rotr32(a, 13u) ^
                      skill_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void skill_sha_init(SkillSha *s)
{
    memset(s, 0, sizeof(*s));
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
}

static void skill_sha_update(SkillSha *s, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;

    if (!p || len == 0u) {
        return;
    }
    s->bits += (uint64_t)len * 8u;
    while (len > 0u) {
        size_t take = SKILL_SHA_BLOCK_BYTES - s->used;
        if (take > len) {
            take = len;
        }
        memcpy(s->block + s->used, p, take);
        s->used += take;
        p += take;
        len -= take;
        if (s->used == SKILL_SHA_BLOCK_BYTES) {
            skill_sha_block(s, s->block);
            s->used = 0u;
        }
    }
}

static void skill_sha_final(SkillSha *s, uint8_t out[SKILL_SHA_DIGEST_BYTES])
{
    uint64_t bits = s->bits;
    uint8_t pad[128];
    uint8_t len_be[8];
    size_t pad_len;

    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80u;
    pad_len = (s->used < 56u) ? (56u - s->used) : (120u - s->used);
    for (int i = 0; i < 8; i++) {
        len_be[7 - i] = (uint8_t)((bits >> (8u * (unsigned)i)) & 0xFFu);
    }
    skill_sha_update(s, pad, pad_len);
    s->bits = bits;
    skill_sha_update(s, len_be, sizeof(len_be));
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)((s->h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((s->h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((s->h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(s->h[i] & 0xFFu);
    }
}

/* ------------------------------------------------------------------------- */
/* HMAC-SHA-256                                                              */
/* ------------------------------------------------------------------------- */

static void skill_hmac_sha256(const uint8_t *key, size_t key_len,
                              const uint8_t *data, size_t data_len,
                              uint8_t out[WUBU_OS_SKILL_SIG_BYTES])
{
    uint8_t kblock[SKILL_HMAC_BLOCK_BYTES];
    uint8_t ipad[SKILL_HMAC_BLOCK_BYTES];
    uint8_t opad[SKILL_HMAC_BLOCK_BYTES];
    uint8_t inner[SKILL_SHA_DIGEST_BYTES];
    SkillSha sha;

    memset(kblock, 0, sizeof(kblock));
    if (key_len > SKILL_HMAC_BLOCK_BYTES) {
        skill_sha_init(&sha);
        skill_sha_update(&sha, key, key_len);
        skill_sha_final(&sha, kblock);
    } else {
        memcpy(kblock, key, key_len);
    }
    for (size_t i = 0; i < SKILL_HMAC_BLOCK_BYTES; i++) {
        ipad[i] = (uint8_t)(kblock[i] ^ 0x36u);
        opad[i] = (uint8_t)(kblock[i] ^ 0x5cu);
    }
    skill_sha_init(&sha);
    skill_sha_update(&sha, ipad, sizeof(ipad));
    skill_sha_update(&sha, skill_sig_domain, sizeof(skill_sig_domain) - 1u);
    skill_sha_update(&sha, data, data_len);
    skill_sha_final(&sha, inner);

    skill_sha_init(&sha);
    skill_sha_update(&sha, opad, sizeof(opad));
    skill_sha_update(&sha, inner, sizeof(inner));
    skill_sha_final(&sha, out);

    memset(kblock, 0, sizeof(kblock));
    memset(ipad, 0, sizeof(ipad));
    memset(opad, 0, sizeof(opad));
    memset(inner, 0, sizeof(inner));
}

static int skill_ct_equal(const uint8_t *a, const uint8_t *b, size_t n)
{
    uint8_t diff = 0u;
    for (size_t i = 0; i < n; i++) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0u;
}

/* ------------------------------------------------------------------------- */
/* Stable hashes for tracing (deterministic, non-cryptographic)              */
/* ------------------------------------------------------------------------- */

static uint64_t skill_fnv_u64(uint64_t h, uint64_t v)
{
    for (unsigned i = 0; i < 8u; i++) {
        h ^= (v >> (8u * i)) & 0xFFu;
        h *= SKILL_FNV_PRIME;
    }
    return h;
}

static uint64_t skill_hash_bytes(const uint8_t *data, size_t len)
{
    uint64_t h = SKILL_FNV_OFFSET;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= SKILL_FNV_PRIME;
    }
    return h;
}

static uint64_t skill_hash_string(const char *text)
{
    uint64_t h = SKILL_FNV_OFFSET;
    if (!text) {
        return 0u;
    }
    for (const unsigned char *p = (const unsigned char *)text; *p; p++) {
        h ^= (uint64_t)*p;
        h *= SKILL_FNV_PRIME;
    }
    return h;
}

static size_t skill_strnlen(const char *s, size_t max_len)
{
    size_t n = 0u;
    if (!s) {
        return 0u;
    }
    while (n < max_len && s[n] != '\0') {
        n++;
    }
    return n;
}

static void skill_copy_id(char dst[WUBU_OS_SKILL_SIGNER_ID_MAX],
                          const char *src)
{
    size_t n;
    memset(dst, 0, WUBU_OS_SKILL_SIGNER_ID_MAX);
    if (!src) {
        return;
    }
    n = skill_strnlen(src, WUBU_OS_SKILL_SIGNER_ID_MAX - 1u);
    memcpy(dst, src, n);
    dst[n] = '\0';
}

/* ------------------------------------------------------------------------- */
/* Config / lifecycle                                                        */
/* ------------------------------------------------------------------------- */

void wubu_os_skill_admit_default_config(WuBuOSSkillAdmissionConfig *cfg)
{
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->trusted_signers = NULL;
    cfg->trusted_signer_count = 0u;
    cfg->max_trace_entries = 512u;
    cfg->trace_enabled = true;
}

int wubu_os_skill_admit_validate_config(
    const WuBuOSSkillAdmissionConfig *cfg)
{
    if (!cfg) {
        return WUBU_OS_SKILL_ADMIT_EINVAL;
    }
    if (cfg->trusted_signer_count > 0u && !cfg->trusted_signers) {
        return WUBU_OS_SKILL_ADMIT_EINVAL;
    }
    if (cfg->trace_enabled && cfg->max_trace_entries == 0u) {
        return WUBU_OS_SKILL_ADMIT_EINVAL;
    }
    for (uint32_t i = 0; i < cfg->trusted_signer_count; i++) {
        size_t n = skill_strnlen(cfg->trusted_signers[i].id,
                                 WUBU_OS_SKILL_SIGNER_ID_MAX);
        if (n == 0u || n >= WUBU_OS_SKILL_SIGNER_ID_MAX) {
            return WUBU_OS_SKILL_ADMIT_EINVAL;
        }
    }
    return WUBU_OS_SKILL_ADMIT_OK;
}

int wubu_os_skill_admit_init(WuBuOSSkillAdmission *adm,
                             const WuBuOSSkillAdmissionConfig *cfg)
{
    int rc;

    if (!adm) {
        return WUBU_OS_SKILL_ADMIT_EINVAL;
    }
    memset(adm, 0, sizeof(*adm));
    rc = wubu_os_skill_admit_validate_config(cfg);
    if (rc != WUBU_OS_SKILL_ADMIT_OK) {
        return rc;
    }
    adm->cfg = *cfg;
    adm->signer_count = cfg->trusted_signer_count;
    if (adm->signer_count > 0u) {
        adm->signers = (WuBuOSSkillSigner *)calloc(
            adm->signer_count, sizeof(*adm->signers));
        if (!adm->signers) {
            memset(adm, 0, sizeof(*adm));
            return WUBU_OS_SKILL_ADMIT_ENOMEM;
        }
        memcpy(adm->signers, cfg->trusted_signers,
               (size_t)adm->signer_count * sizeof(*adm->signers));
    }
    if (cfg->trace_enabled && cfg->max_trace_entries > 0u) {
        adm->trace_capacity = cfg->max_trace_entries;
        adm->trace = (WuBuOSSkillTraceEntry *)calloc(
            adm->trace_capacity, sizeof(*adm->trace));
        if (!adm->trace) {
            free(adm->signers);
            memset(adm, 0, sizeof(*adm));
            return WUBU_OS_SKILL_ADMIT_ENOMEM;
        }
    }
    adm->ready = true;
    return WUBU_OS_SKILL_ADMIT_OK;
}

void wubu_os_skill_admit_destroy(WuBuOSSkillAdmission *adm)
{
    if (!adm) {
        return;
    }
    free(adm->signers);
    free(adm->trace);
    memset(adm, 0, sizeof(*adm));
}

/* ------------------------------------------------------------------------- */
/* Signing                                                                   */
/* ------------------------------------------------------------------------- */

int wubu_os_skill_admit_sign(
    const uint8_t key[WUBU_OS_SKILL_KEY_BYTES],
    const uint8_t *package_bytes, size_t package_len,
    uint8_t out_sig[WUBU_OS_SKILL_SIG_BYTES])
{
    if (!key || !out_sig) {
        return WUBU_OS_SKILL_ADMIT_EINVAL;
    }
    if (!package_bytes && package_len > 0u) {
        return WUBU_OS_SKILL_ADMIT_EINVAL;
    }
    skill_hmac_sha256(key, WUBU_OS_SKILL_KEY_BYTES, package_bytes,
                      package_len, out_sig);
    return WUBU_OS_SKILL_ADMIT_OK;
}

/* ------------------------------------------------------------------------- */
/* Decision trace ring                                                       */
/* ------------------------------------------------------------------------- */

static uint64_t skill_trace_digest_calc(const WuBuOSSkillAdmission *adm)
{
    uint64_t h = SKILL_FNV_OFFSET;

    if (!adm || adm->trace_capacity == 0u || !adm->trace) {
        return 0u;
    }
    h = skill_fnv_u64(h, adm->trace_count);
    for (uint64_t i = 0; i < adm->trace_count; i++) {
        uint64_t oldest = (adm->trace_head + adm->trace_capacity -
                           adm->trace_count) % adm->trace_capacity;
        uint32_t idx = (uint32_t)((oldest + i) % adm->trace_capacity);
        const WuBuOSSkillTraceEntry *e = &adm->trace[idx];
        h = skill_fnv_u64(h, e->seq);
        h = skill_fnv_u64(h, (uint64_t)e->kind);
        h = skill_fnv_u64(h, (uint64_t)e->allow);
        h = skill_fnv_u64(h, (uint64_t)e->reason);
        h = skill_fnv_u64(h, (uint64_t)e->signer_index);
        h = skill_fnv_u64(h, e->package_hash);
        h = skill_fnv_u64(h, e->signer_hash);
        h = skill_fnv_u64(h, e->op_id);
    }
    return h ? h : 1u;
}

static uint64_t skill_trace_push(WuBuOSSkillAdmission *adm,
                                 const WuBuOSSkillDecision *d,
                                 uint32_t signer_index)
{
    uint32_t idx;
    WuBuOSSkillTraceEntry *entry;

    adm->seq++;
    if (!adm->cfg.trace_enabled || adm->trace_capacity == 0u || !adm->trace) {
        return 0u;
    }
    idx = (uint32_t)(adm->trace_head % adm->trace_capacity);
    entry = &adm->trace[idx];
    entry->seq = adm->seq;
    entry->kind = WUBU_OS_SKILL_TRACE_DECISION;
    entry->allow = d->allow ? 1u : 0u;
    entry->reason = d->reason;
    entry->signer_index = signer_index;
    entry->package_hash = d->package_hash;
    entry->signer_hash = d->signer_hash;
    entry->op_id = d->op_id;
    adm->trace_head = (adm->trace_head + 1u) % adm->trace_capacity;
    if (adm->trace_count < adm->trace_capacity) {
        adm->trace_count++;
    } else {
        adm->stats.trace_dropped++;
    }
    adm->stats.trace_total++;
    adm->stats.trace_entries = adm->trace_count;
    adm->trace_digest = skill_trace_digest_calc(adm);
    adm->stats.trace_digest = adm->trace_digest;
    return adm->seq;
}

/* ------------------------------------------------------------------------- */
/* Trust-root lookup + admission                                             */
/* ------------------------------------------------------------------------- */

static int skill_find_signer(const WuBuOSSkillAdmission *adm,
                             const char *id, uint32_t *out_index)
{
    size_t want;

    if (!adm || !id || !out_index) {
        return 0;
    }
    want = skill_strnlen(id, WUBU_OS_SKILL_SIGNER_ID_MAX);
    if (want == 0u || want >= WUBU_OS_SKILL_SIGNER_ID_MAX) {
        return 0;
    }
    for (uint32_t i = 0; i < adm->signer_count; i++) {
        if (strcmp(adm->signers[i].id, id) == 0) {
            *out_index = i;
            return 1;
        }
    }
    return 0;
}

int wubu_os_skill_admit_check(WuBuOSSkillAdmission *adm,
                              const WuBuOSSkillPackage *pkg,
                              WuBuOSSkillDecision *out)
{
    WuBuOSSkillDecision d;
    uint32_t signer_index = UINT32_MAX;

    if (!adm || !adm->ready || !out || !pkg) {
        return WUBU_OS_SKILL_ADMIT_EINVAL;
    }
    if (!pkg->bytes && pkg->bytes_len > 0u) {
        return WUBU_OS_SKILL_ADMIT_EINVAL;
    }

    memset(&d, 0, sizeof(d));
    d.allow = false;
    d.package_hash = skill_hash_bytes(pkg->bytes, pkg->bytes_len);
    d.signer_hash = skill_hash_string(pkg->signer_id);
    d.op_id = skill_hash_string(pkg->package_id);

    if (!pkg->signature || pkg->signature_len == 0u) {
        d.reason = WUBU_OS_SKILL_ADMIT_DENY_UNSIGNED;
        adm->stats.rejected_unsigned++;
    } else if (pkg->signature_len != WUBU_OS_SKILL_SIG_BYTES) {
        d.reason = WUBU_OS_SKILL_ADMIT_DENY_MALFORMED;
        adm->stats.rejected_malformed++;
    } else if (!skill_find_signer(adm, pkg->signer_id, &signer_index)) {
        d.reason = WUBU_OS_SKILL_ADMIT_DENY_UNKNOWN;
        adm->stats.rejected_unknown_signer++;
    } else if (adm->signers[signer_index].revoked) {
        d.reason = WUBU_OS_SKILL_ADMIT_DENY_UNKNOWN;
        adm->stats.rejected_unknown_signer++;
    } else {
        uint8_t expected[WUBU_OS_SKILL_SIG_BYTES];
        skill_hmac_sha256(adm->signers[signer_index].key,
                          WUBU_OS_SKILL_KEY_BYTES, pkg->bytes, pkg->bytes_len,
                          expected);
        if (skill_ct_equal(expected, pkg->signature,
                           WUBU_OS_SKILL_SIG_BYTES)) {
            d.allow = true;
            d.reason = WUBU_OS_SKILL_ADMIT_ALLOW;
            skill_copy_id(d.signer_id, adm->signers[signer_index].id);
            adm->stats.admitted++;
        } else {
            d.reason = WUBU_OS_SKILL_ADMIT_DENY_TAMPERED;
            adm->stats.rejected_tampered++;
        }
        memset(expected, 0, sizeof(expected));
    }

    adm->stats.checks++;
    d.trace_seq = skill_trace_push(adm, &d, signer_index);
    *out = d;
    return WUBU_OS_SKILL_ADMIT_OK;
}

/* ------------------------------------------------------------------------- */
/* Trace + stats accessors                                                   */
/* ------------------------------------------------------------------------- */

size_t wubu_os_skill_admit_trace_count(const WuBuOSSkillAdmission *adm)
{
    if (!adm || !adm->ready) {
        return 0u;
    }
    return (size_t)adm->trace_count;
}

int wubu_os_skill_admit_trace_at(const WuBuOSSkillAdmission *adm,
                                 size_t index,
                                 WuBuOSSkillTraceEntry *out)
{
    uint64_t oldest;
    uint32_t idx;

    if (!adm || !adm->ready || !out) {
        return WUBU_OS_SKILL_ADMIT_EINVAL;
    }
    if (index >= adm->trace_count || adm->trace_capacity == 0u) {
        return WUBU_OS_SKILL_ADMIT_EINVAL;
    }
    oldest = (adm->trace_head + adm->trace_capacity - adm->trace_count) %
             adm->trace_capacity;
    idx = (uint32_t)((oldest + index) % adm->trace_capacity);
    *out = adm->trace[idx];
    return WUBU_OS_SKILL_ADMIT_OK;
}

uint64_t wubu_os_skill_admit_trace_digest(const WuBuOSSkillAdmission *adm)
{
    if (!adm || !adm->ready) {
        return 0u;
    }
    return skill_trace_digest_calc(adm);
}

void wubu_os_skill_admit_stats(const WuBuOSSkillAdmission *adm,
                               WuBuOSSkillAdmitStats *out)
{
    if (!out) {
        return;
    }
    if (!adm || !adm->ready) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = adm->stats;
}
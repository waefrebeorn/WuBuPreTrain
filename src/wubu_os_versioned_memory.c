/*
 * wubu_os_versioned_memory.c -- Versioned agent memory with read-modify-write
 *                               conflict checks for WuBuOS.
 *
 * Each record has a monotonic version assigned by the store.  Writes are
 * compare-and-swap on that version: the caller must present the version it
 * read, and any mismatch fails closed without mutating the record.  A bounded
 * per-record history supports rolling back the latest commit, with the same
 * expected-version guard and a fresh monotonic version so pre-rollback writers
 * stay stale.  Decisions are recorded in a bounded trace and exported as
 * deterministic JSONL for later wizard training.
 */
#include "wubu_os_versioned_memory.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * SHA-256 for deterministic value / state / trace digests
 * ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} VmemSha256;

static uint32_t vmem_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static const uint32_t vmem_sha_k[64] = {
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

static void vmem_sha256_block(VmemSha256 *s, const uint8_t block[64])
{
    uint32_t w[64];
    for (uint32_t i = 0; i < 16u; i++) {
        w[i] = ((uint32_t)block[i * 4u] << 24) |
               ((uint32_t)block[i * 4u + 1u] << 16) |
               ((uint32_t)block[i * 4u + 2u] << 8) |
               ((uint32_t)block[i * 4u + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; i++) {
        uint32_t a = w[i - 15u];
        uint32_t b = w[i - 2u];
        uint32_t s0 = vmem_rotr32(a, 7u) ^ vmem_rotr32(a, 18u) ^ (a >> 3u);
        uint32_t s1 = vmem_rotr32(b, 17u) ^ vmem_rotr32(b, 19u) ^ (b >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (uint32_t i = 0; i < 64u; i++) {
        uint32_t s1 = vmem_rotr32(e, 6u) ^ vmem_rotr32(e, 11u) ^ vmem_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + s1 + ch + vmem_sha_k[i] + w[i];
        uint32_t s0 = vmem_rotr32(a, 2u) ^ vmem_rotr32(a, 13u) ^ vmem_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = s0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void vmem_sha256_init(VmemSha256 *s)
{
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
    s->bits = 0;
    s->used = 0;
}

static void vmem_sha256_update(VmemSha256 *s, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    while (len > 0) {
        size_t take = 64u - s->used;
        if (take > len) take = len;
        if (take > 0) memcpy(s->block + s->used, p, take);
        s->used += take;
        p += take;
        len -= take;
        if (s->used == 64u) {
            vmem_sha256_block(s, s->block);
            s->bits += 512u;
            s->used = 0;
        }
    }
}

static void vmem_sha256_final(VmemSha256 *s, uint8_t out[WUBU_OS_VMEM_DIGEST_BYTES])
{
    uint64_t bits = s->bits + (uint64_t)s->used * 8u;
    s->block[s->used++] = 0x80u;
    if (s->used > 56u) {
        while (s->used < 64u) s->block[s->used++] = 0u;
        vmem_sha256_block(s, s->block);
        s->used = 0;
    }
    while (s->used < 56u) s->block[s->used++] = 0u;
    for (uint32_t i = 0; i < 8u; i++) {
        s->block[56u + i] = (uint8_t)(bits >> (56u - i * 8u));
    }
    vmem_sha256_block(s, s->block);
    for (uint32_t i = 0; i < 8u; i++) {
        out[i * 4u] = (uint8_t)(s->h[i] >> 24);
        out[i * 4u + 1u] = (uint8_t)(s->h[i] >> 16);
        out[i * 4u + 2u] = (uint8_t)(s->h[i] >> 8);
        out[i * 4u + 3u] = (uint8_t)(s->h[i]);
    }
    memset(s, 0, sizeof(*s));
}

static void vmem_sha256(const void *data, size_t len,
                        uint8_t out[WUBU_OS_VMEM_DIGEST_BYTES])
{
    VmemSha256 s;
    vmem_sha256_init(&s);
    if (len > 0) vmem_sha256_update(&s, data, len);
    vmem_sha256_final(&s, out);
}

static void vmem_sha256_u64(VmemSha256 *s, uint64_t v)
{
    uint8_t le[8];
    for (uint32_t i = 0; i < 8u; i++) le[i] = (uint8_t)(v >> (i * 8u));
    vmem_sha256_update(s, le, sizeof(le));
}

static uint64_t vmem_key_hash(const char *key, size_t len)
{
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)key[i];
        h *= 1099511628211ull;
    }
    return h;
}

/* -------------------------------------------------------------------------
 * Record / history management
 * ------------------------------------------------------------------------- */

static int vmem_find_record(const WuBuOsVersionedMemory *m, const char *key,
                            size_t key_len)
{
    for (uint32_t i = 0; i < m->n_records; i++) {
        if (!m->records[i].used) continue;
        if (m->records[i].key_len == key_len &&
            memcmp(m->records[i].key, key, key_len) == 0) {
            return (int)i;
        }
    }
    return -1;
}

static void vmem_record_release(WuBuOsVmemRecord *r)
{
    if (r->history) {
        for (uint32_t i = 0; i < r->history_cap; i++) {
            free(r->history[i].value);
        }
        free(r->history);
    }
    free(r->key);
    free(r->value);
    memset(r, 0, sizeof(*r));
}

static int vmem_history_push(WuBuOsVmemRecord *r, const uint8_t *value,
                             size_t value_len, uint64_t version)
{
    uint8_t *copy = NULL;
    if (value_len > 0) {
        copy = (uint8_t *)malloc(value_len);
        if (!copy) return WUBU_OS_VMEM_ENOMEM;
        memcpy(copy, value, value_len);
    }
    uint32_t cap = r->history_cap;
    if (r->history_len == cap) {
        free(r->history[r->history_head].value);
        memset(&r->history[r->history_head], 0, sizeof(r->history[r->history_head]));
        r->history_head = (r->history_head + 1u) % cap;
        r->history_len = cap - 1u;
    }
    uint32_t idx = (r->history_head + r->history_len) % cap;
    r->history[idx].value = copy;
    r->history[idx].value_len = value_len;
    r->history[idx].version = version;
    vmem_sha256(value_len > 0 ? value : NULL, value_len, r->history[idx].digest);
    r->history_len++;
    return WUBU_OS_VMEM_OK;
}

static bool vmem_history_pop(WuBuOsVmemRecord *r, WuBuOsVmemSnapshot *out)
{
    if (r->history_len == 0) return false;
    uint32_t idx = (r->history_head + r->history_len - 1u) % r->history_cap;
    *out = r->history[idx];
    memset(&r->history[idx], 0, sizeof(r->history[idx]));
    r->history_len--;
    return true;
}

static uint8_t *vmem_copy_value(const uint8_t *value, size_t value_len)
{
    if (value_len == 0) return NULL;
    uint8_t *copy = (uint8_t *)malloc(value_len);
    if (!copy) return NULL;
    memcpy(copy, value, value_len);
    return copy;
}

/* -------------------------------------------------------------------------
 * Trace ring
 * ------------------------------------------------------------------------- */

static void vmem_trace_append(WuBuOsVersionedMemory *m, uint32_t op,
                              uint32_t decision, uint32_t reason,
                              const char *key, size_t key_len,
                              uint64_t expected_version,
                              uint64_t observed_version,
                              uint64_t new_version,
                              const uint8_t *value, size_t value_len)
{
    m->stats.traces_recorded++;
    if (m->trace_cap == 0 || m->traces == NULL) return;
    uint32_t idx;
    if (m->trace_len < m->trace_cap) {
        idx = (m->trace_head + m->trace_len) % m->trace_cap;
        m->trace_len++;
    } else {
        idx = m->trace_head;
        m->trace_head = (m->trace_head + 1u) % m->trace_cap;
    }
    WuBuOsVmemTrace *t = &m->traces[idx];
    memset(t, 0, sizeof(*t));
    t->seq = ++m->next_seq;
    t->op = op;
    t->decision = decision;
    t->reason = reason;
    t->key_hash = vmem_key_hash(key, key_len);
    t->expected_version = expected_version;
    t->observed_version = observed_version;
    t->new_version = new_version;
    t->value_len = (uint64_t)value_len;
    vmem_sha256(value_len > 0 ? value : NULL, value_len, t->value_digest);
}

/* -------------------------------------------------------------------------
 * Config / lifecycle
 * ------------------------------------------------------------------------- */

int wubu_os_vmem_validate_config(const WuBuOsVersionedMemoryCfg *cfg)
{
    if (!cfg) return WUBU_OS_VMEM_EINVAL;
    if (cfg->max_records == 0u) return WUBU_OS_VMEM_EINVAL;
    if (cfg->max_key_bytes == 0u || cfg->max_key_bytes > WUBU_OS_VMEM_KEY_MAX)
        return WUBU_OS_VMEM_EINVAL;
    if (cfg->max_value_bytes == 0u) return WUBU_OS_VMEM_EINVAL;
    if (cfg->history_depth == 0u) return WUBU_OS_VMEM_EINVAL;
    if (cfg->max_traces == 0u) return WUBU_OS_VMEM_EINVAL;
    return WUBU_OS_VMEM_OK;
}

int wubu_os_vmem_init(WuBuOsVersionedMemory *m, const WuBuOsVersionedMemoryCfg *cfg)
{
    if (!m) return WUBU_OS_VMEM_EINVAL;
    memset(m, 0, sizeof(*m));
    if (wubu_os_vmem_validate_config(cfg) != WUBU_OS_VMEM_OK)
        return WUBU_OS_VMEM_EINVAL;
    m->cfg = *cfg;
    m->records = (WuBuOsVmemRecord *)calloc(cfg->max_records, sizeof(WuBuOsVmemRecord));
    m->traces = (WuBuOsVmemTrace *)calloc(cfg->max_traces, sizeof(WuBuOsVmemTrace));
    if (!m->records || !m->traces) {
        free(m->records);
        free(m->traces);
        memset(m, 0, sizeof(*m));
        return WUBU_OS_VMEM_ENOMEM;
    }
    m->trace_cap = cfg->max_traces;
    m->ready = true;
    return WUBU_OS_VMEM_OK;
}

void wubu_os_vmem_reset(WuBuOsVersionedMemory *m)
{
    if (!m) return;
    if (m->records) {
        for (uint32_t i = 0; i < m->cfg.max_records; i++) {
            vmem_record_release(&m->records[i]);
        }
        free(m->records);
    }
    free(m->traces);
    memset(m, 0, sizeof(*m));
}

void wubu_os_vmem_destroy(WuBuOsVersionedMemory *m)
{
    wubu_os_vmem_reset(m);
}

void wubu_os_vmem_stats(const WuBuOsVersionedMemory *m, WuBuOsVmemStats *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!m) return;
    *out = m->stats;
}

/* -------------------------------------------------------------------------
 * Read / conditional write / rollback
 * ------------------------------------------------------------------------- */

int wubu_os_vmem_read(WuBuOsVersionedMemory *m, const char *key,
                      uint8_t *out, size_t out_cap, size_t *out_len,
                      uint64_t *out_version)
{
    if (!m || !m->ready || !key) return WUBU_OS_VMEM_EINVAL;
    size_t key_len = strlen(key);
    if (key_len == 0u || key_len > m->cfg.max_key_bytes) return WUBU_OS_VMEM_EINVAL;

    m->stats.reads++;
    int idx = vmem_find_record(m, key, key_len);
    if (idx < 0) {
        m->stats.reads_miss++;
        vmem_trace_append(m, WUBU_OS_VMEM_OP_READ, WUBU_OS_VMEM_DECISION_REJECT,
                          WUBU_OS_VMEM_REASON_NOT_FOUND, key, key_len,
                          0u, 0u, 0u, NULL, 0u);
        if (out_len) *out_len = 0u;
        if (out_version) *out_version = 0u;
        return WUBU_OS_VMEM_ENOTFOUND;
    }
    const WuBuOsVmemRecord *r = &m->records[idx];
    if (out_len) *out_len = r->value_len;
    if (out_version) *out_version = r->version;
    if (out != NULL) {
        if (out_cap < r->value_len) {
            vmem_trace_append(m, WUBU_OS_VMEM_OP_READ, WUBU_OS_VMEM_DECISION_REJECT,
                              WUBU_OS_VMEM_REASON_BUFFER, key, key_len,
                              r->version, r->version, r->version,
                              r->value, r->value_len);
            return WUBU_OS_VMEM_EBUFFER;
        }
        if (r->value_len > 0u) memcpy(out, r->value, r->value_len);
    }
    m->stats.reads_hit++;
    vmem_trace_append(m, WUBU_OS_VMEM_OP_READ, WUBU_OS_VMEM_DECISION_ACCEPT,
                      WUBU_OS_VMEM_REASON_OK, key, key_len,
                      r->version, r->version, r->version,
                      r->value, r->value_len);
    return WUBU_OS_VMEM_OK;
}

int wubu_os_vmem_write(WuBuOsVersionedMemory *m, const char *key,
                       uint64_t expected_version,
                       const uint8_t *value, size_t value_len,
                       uint64_t *out_version)
{
    if (!m || !m->ready || !key) return WUBU_OS_VMEM_EINVAL;
    if (value == NULL && value_len > 0u) return WUBU_OS_VMEM_EINVAL;
    size_t key_len = strlen(key);
    m->stats.writes_attempted++;
    if (key_len == 0u || key_len > m->cfg.max_key_bytes) {
        vmem_trace_append(m, WUBU_OS_VMEM_OP_WRITE, WUBU_OS_VMEM_DECISION_REJECT,
                          WUBU_OS_VMEM_REASON_INVALID, key, key_len,
                          expected_version, 0u, 0u, value, value_len);
        return WUBU_OS_VMEM_EINVAL;
    }
    if (value_len > m->cfg.max_value_bytes) {
        m->stats.writes_rejected++;
        vmem_trace_append(m, WUBU_OS_VMEM_OP_WRITE, WUBU_OS_VMEM_DECISION_REJECT,
                          WUBU_OS_VMEM_REASON_BOUND, key, key_len,
                          expected_version, 0u, 0u, value, value_len);
        return WUBU_OS_VMEM_EBOUND;
    }

    int idx = vmem_find_record(m, key, key_len);
    if (idx < 0) {
        if (expected_version != 0u) {
            m->stats.writes_rejected++;
            m->stats.stale_write_attempt_count++;
            vmem_trace_append(m, WUBU_OS_VMEM_OP_WRITE, WUBU_OS_VMEM_DECISION_REJECT,
                              WUBU_OS_VMEM_REASON_NOT_FOUND, key, key_len,
                              expected_version, 0u, 0u, value, value_len);
            return WUBU_OS_VMEM_ENOTFOUND;
        }
        if (m->n_records >= m->cfg.max_records) {
            m->stats.writes_rejected++;
            vmem_trace_append(m, WUBU_OS_VMEM_OP_WRITE, WUBU_OS_VMEM_DECISION_REJECT,
                              WUBU_OS_VMEM_REASON_FULL, key, key_len,
                              expected_version, 0u, 0u, value, value_len);
            return WUBU_OS_VMEM_EFULL;
        }
        WuBuOsVmemRecord *r = &m->records[m->n_records];
        memset(r, 0, sizeof(*r));
        r->key = (char *)malloc(key_len + 1u);
        r->history = (WuBuOsVmemSnapshot *)calloc(m->cfg.history_depth,
                                                  sizeof(WuBuOsVmemSnapshot));
        r->value = vmem_copy_value(value, value_len);
        if (!r->key || !r->history || (value_len > 0u && !r->value)) {
            free(r->key);
            free(r->history);
            free(r->value);
            memset(r, 0, sizeof(*r));
            m->stats.writes_rejected++;
            vmem_trace_append(m, WUBU_OS_VMEM_OP_WRITE, WUBU_OS_VMEM_DECISION_REJECT,
                              WUBU_OS_VMEM_REASON_NOMEM, key, key_len,
                              expected_version, 0u, 0u, value, value_len);
            return WUBU_OS_VMEM_ENOMEM;
        }
        memcpy(r->key, key, key_len);
        r->key[key_len] = '\0';
        r->key_len = key_len;
        r->value_len = value_len;
        r->version = ++m->next_version;
        r->history_cap = m->cfg.history_depth;
        r->used = true;
        vmem_sha256(value_len > 0u ? value : NULL, value_len, r->digest);
        m->n_records++;
        m->stats.writes_accepted++;
        m->stats.commits++;
        if (out_version) *out_version = r->version;
        vmem_trace_append(m, WUBU_OS_VMEM_OP_WRITE, WUBU_OS_VMEM_DECISION_ACCEPT,
                          WUBU_OS_VMEM_REASON_OK, key, key_len,
                          0u, 0u, r->version, r->value, r->value_len);
        return WUBU_OS_VMEM_OK;
    }

    WuBuOsVmemRecord *r = &m->records[idx];
    uint64_t observed = r->version;
    if (expected_version != observed) {
        m->stats.writes_rejected++;
        m->stats.stale_write_attempt_count++;
        vmem_trace_append(m, WUBU_OS_VMEM_OP_WRITE, WUBU_OS_VMEM_DECISION_REJECT,
                          WUBU_OS_VMEM_REASON_CONFLICT, key, key_len,
                          expected_version, observed, observed,
                          value, value_len);
        return WUBU_OS_VMEM_ECONFLICT;
    }

    uint8_t *new_copy = vmem_copy_value(value, value_len);
    if (value_len > 0u && !new_copy) {
        m->stats.writes_rejected++;
        vmem_trace_append(m, WUBU_OS_VMEM_OP_WRITE, WUBU_OS_VMEM_DECISION_REJECT,
                          WUBU_OS_VMEM_REASON_NOMEM, key, key_len,
                          expected_version, observed, observed,
                          value, value_len);
        return WUBU_OS_VMEM_ENOMEM;
    }
    int push_rc = vmem_history_push(r, r->value, r->value_len, r->version);
    if (push_rc != WUBU_OS_VMEM_OK) {
        free(new_copy);
        m->stats.writes_rejected++;
        vmem_trace_append(m, WUBU_OS_VMEM_OP_WRITE, WUBU_OS_VMEM_DECISION_REJECT,
                          WUBU_OS_VMEM_REASON_NOMEM, key, key_len,
                          expected_version, observed, observed,
                          value, value_len);
        return push_rc;
    }
    free(r->value);
    r->value = new_copy;
    r->value_len = value_len;
    r->version = ++m->next_version;
    vmem_sha256(value_len > 0u ? value : NULL, value_len, r->digest);
    m->stats.writes_accepted++;
    m->stats.commits++;
    if (out_version) *out_version = r->version;
    vmem_trace_append(m, WUBU_OS_VMEM_OP_WRITE, WUBU_OS_VMEM_DECISION_ACCEPT,
                      WUBU_OS_VMEM_REASON_OK, key, key_len,
                      expected_version, observed, r->version,
                      r->value, r->value_len);
    return WUBU_OS_VMEM_OK;
}

int wubu_os_vmem_rollback(WuBuOsVersionedMemory *m, const char *key,
                          uint64_t expected_version, uint64_t *out_version)
{
    if (!m || !m->ready || !key) return WUBU_OS_VMEM_EINVAL;
    size_t key_len = strlen(key);
    if (key_len == 0u || key_len > m->cfg.max_key_bytes) return WUBU_OS_VMEM_EINVAL;

    m->stats.rollback_attempt_count++;
    int idx = vmem_find_record(m, key, key_len);
    if (idx < 0) {
        m->stats.rollback_reject_count++;
        vmem_trace_append(m, WUBU_OS_VMEM_OP_ROLLBACK, WUBU_OS_VMEM_DECISION_REJECT,
                          WUBU_OS_VMEM_REASON_NOT_FOUND, key, key_len,
                          expected_version, 0u, 0u, NULL, 0u);
        return WUBU_OS_VMEM_ENOTFOUND;
    }
    WuBuOsVmemRecord *r = &m->records[idx];
    uint64_t observed = r->version;
    if (expected_version != observed) {
        m->stats.rollback_reject_count++;
        vmem_trace_append(m, WUBU_OS_VMEM_OP_ROLLBACK, WUBU_OS_VMEM_DECISION_REJECT,
                          WUBU_OS_VMEM_REASON_CONFLICT, key, key_len,
                          expected_version, observed, observed,
                          r->value, r->value_len);
        return WUBU_OS_VMEM_ECONFLICT;
    }
    WuBuOsVmemSnapshot snap;
    if (!vmem_history_pop(r, &snap)) {
        m->stats.rollback_reject_count++;
        vmem_trace_append(m, WUBU_OS_VMEM_OP_ROLLBACK, WUBU_OS_VMEM_DECISION_REJECT,
                          WUBU_OS_VMEM_REASON_NO_HISTORY, key, key_len,
                          expected_version, observed, observed,
                          r->value, r->value_len);
        return WUBU_OS_VMEM_ENOHISTORY;
    }
    uint8_t restored_digest[WUBU_OS_VMEM_DIGEST_BYTES];
    bool corrupt = snap.value_len > 0u && snap.value == NULL;
    if (!corrupt) {
        vmem_sha256(snap.value_len > 0u ? snap.value : NULL, snap.value_len,
                    restored_digest);
        corrupt = memcmp(restored_digest, snap.digest,
                         WUBU_OS_VMEM_DIGEST_BYTES) != 0;
    }
    if (corrupt) {
        /* Fail closed: a snapshot whose bytes do not match the digest it was
         * stored with must never become the live value. */
        free(snap.value);
        m->stats.rollback_mismatch_count++;
        m->stats.rollback_reject_count++;
        vmem_trace_append(m, WUBU_OS_VMEM_OP_ROLLBACK, WUBU_OS_VMEM_DECISION_REJECT,
                          WUBU_OS_VMEM_REASON_CORRUPT, key, key_len,
                          expected_version, observed, observed,
                          r->value, r->value_len);
        return WUBU_OS_VMEM_ECORRUPT;
    }
    free(r->value);
    r->value = snap.value;
    r->value_len = snap.value_len;
    memcpy(r->digest, restored_digest, WUBU_OS_VMEM_DIGEST_BYTES);
    r->version = ++m->next_version;
    m->stats.rollback_accept_count++;
    m->stats.commits++;
    if (out_version) *out_version = r->version;
    vmem_trace_append(m, WUBU_OS_VMEM_OP_ROLLBACK, WUBU_OS_VMEM_DECISION_ACCEPT,
                      WUBU_OS_VMEM_REASON_OK, key, key_len,
                      expected_version, observed, r->version,
                      r->value, r->value_len);
    return WUBU_OS_VMEM_OK;
}

/* -------------------------------------------------------------------------
 * Deterministic state digest and trace export
 * ------------------------------------------------------------------------- */

static int vmem_record_cmp(const void *a, const void *b)
{
    const WuBuOsVmemRecord *const *ra = (const WuBuOsVmemRecord *const *)a;
    const WuBuOsVmemRecord *const *rb = (const WuBuOsVmemRecord *const *)b;
    size_t min_len = (*ra)->key_len < (*rb)->key_len ? (*ra)->key_len : (*rb)->key_len;
    int c = memcmp((*ra)->key, (*rb)->key, min_len);
    if (c != 0) return c;
    if ((*ra)->key_len < (*rb)->key_len) return -1;
    if ((*ra)->key_len > (*rb)->key_len) return 1;
    return 0;
}

int wubu_os_vmem_state_digest(const WuBuOsVersionedMemory *m,
                              uint8_t out[WUBU_OS_VMEM_DIGEST_BYTES])
{
    if (!m || !out) return WUBU_OS_VMEM_EINVAL;
    memset(out, 0, WUBU_OS_VMEM_DIGEST_BYTES);
    const WuBuOsVmemRecord **order = NULL;
    if (m->n_records > 0u) {
        order = (const WuBuOsVmemRecord **)calloc(m->n_records,
                                                  sizeof(const WuBuOsVmemRecord *));
        if (!order) return WUBU_OS_VMEM_ENOMEM;
        uint32_t n = 0;
        for (uint32_t i = 0; i < m->n_records; i++) {
            if (m->records[i].used) order[n++] = &m->records[i];
        }
        qsort(order, n, sizeof(order[0]), vmem_record_cmp);
    }
    VmemSha256 s;
    vmem_sha256_init(&s);
    for (uint32_t i = 0; i < m->n_records; i++) {
        const WuBuOsVmemRecord *r = order[i];
        vmem_sha256_u64(&s, (uint64_t)r->key_len);
        vmem_sha256_update(&s, r->key, r->key_len);
        vmem_sha256_u64(&s, r->version);
        vmem_sha256_u64(&s, (uint64_t)r->value_len);
        if (r->value_len > 0u) vmem_sha256_update(&s, r->value, r->value_len);
    }
    vmem_sha256_final(&s, out);
    free(order);
    return WUBU_OS_VMEM_OK;
}

uint32_t wubu_os_vmem_trace_count(const WuBuOsVersionedMemory *m)
{
    if (!m || !m->ready) return 0u;
    return m->trace_len;
}

int wubu_os_vmem_trace_at(const WuBuOsVersionedMemory *m, uint32_t index,
                          WuBuOsVmemTrace *out)
{
    if (!m || !m->ready || !out) return WUBU_OS_VMEM_EINVAL;
    if (index >= m->trace_len) return WUBU_OS_VMEM_EINVAL;
    uint32_t slot = (m->trace_head + index) % m->trace_cap;
    *out = m->traces[slot];
    return WUBU_OS_VMEM_OK;
}

static const char *vmem_op_name(uint32_t op)
{
    switch (op) {
        case WUBU_OS_VMEM_OP_READ: return "read";
        case WUBU_OS_VMEM_OP_WRITE: return "write";
        case WUBU_OS_VMEM_OP_ROLLBACK: return "rollback";
        default: return "unknown";
    }
}

static const char *vmem_decision_name(uint32_t decision)
{
    switch (decision) {
        case WUBU_OS_VMEM_DECISION_ACCEPT: return "accept";
        case WUBU_OS_VMEM_DECISION_REJECT: return "reject";
        default: return "unknown";
    }
}

static const char *vmem_reason_name(uint32_t reason)
{
    switch (reason) {
        case WUBU_OS_VMEM_REASON_OK: return "ok";
        case WUBU_OS_VMEM_REASON_CONFLICT: return "conflict";
        case WUBU_OS_VMEM_REASON_NOT_FOUND: return "not_found";
        case WUBU_OS_VMEM_REASON_NO_HISTORY: return "no_history";
        case WUBU_OS_VMEM_REASON_INVALID: return "invalid";
        case WUBU_OS_VMEM_REASON_FULL: return "full";
        case WUBU_OS_VMEM_REASON_BOUND: return "bound";
        case WUBU_OS_VMEM_REASON_BUFFER: return "buffer";
        case WUBU_OS_VMEM_REASON_NOMEM: return "nomem";
        case WUBU_OS_VMEM_REASON_CORRUPT: return "corrupt";
        default: return "unknown";
    }
}

static void vmem_hex(const uint8_t *bytes, size_t n, char *out)
{
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out[i * 2u] = digits[(bytes[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = digits[bytes[i] & 0x0Fu];
    }
    out[n * 2u] = '\0';
}

int wubu_os_vmem_export_traces_jsonl(const WuBuOsVersionedMemory *m,
                                     char *buf, size_t cap, size_t *out_len)
{
    if (!m || !m->ready) return WUBU_OS_VMEM_EINVAL;
    size_t total = 0u;
    for (uint32_t i = 0; i < m->trace_len; i++) {
        WuBuOsVmemTrace t;
        if (wubu_os_vmem_trace_at(m, i, &t) != WUBU_OS_VMEM_OK)
            return WUBU_OS_VMEM_EINVAL;
        char digest_hex[WUBU_OS_VMEM_DIGEST_BYTES * 2u + 1u];
        vmem_hex(t.value_digest, WUBU_OS_VMEM_DIGEST_BYTES, digest_hex);
        int n = snprintf(NULL, 0,
                         "{\"seq\":%" PRIu64 ",\"op\":\"%s\",\"decision\":\"%s\","
                         "\"reason\":\"%s\",\"key_hash\":\"%016" PRIx64 "\","
                         "\"expected_version\":%" PRIu64 ","
                         "\"observed_version\":%" PRIu64 ","
                         "\"new_version\":%" PRIu64 ",\"value_len\":%" PRIu64 ","
                         "\"value_digest\":\"%s\"}\n",
                         t.seq, vmem_op_name(t.op), vmem_decision_name(t.decision),
                         vmem_reason_name(t.reason), t.key_hash,
                         t.expected_version, t.observed_version, t.new_version,
                         t.value_len, digest_hex);
        if (n < 0) return WUBU_OS_VMEM_EINVAL;
        total += (size_t)n;
    }
    if (out_len) *out_len = total;
    if (!buf || cap < total + 1u) return WUBU_OS_VMEM_EBUFFER;
    size_t offset = 0u;
    for (uint32_t i = 0; i < m->trace_len; i++) {
        WuBuOsVmemTrace t;
        wubu_os_vmem_trace_at(m, i, &t);
        char digest_hex[WUBU_OS_VMEM_DIGEST_BYTES * 2u + 1u];
        vmem_hex(t.value_digest, WUBU_OS_VMEM_DIGEST_BYTES, digest_hex);
        int n = snprintf(buf + offset, cap - offset,
                         "{\"seq\":%" PRIu64 ",\"op\":\"%s\",\"decision\":\"%s\","
                         "\"reason\":\"%s\",\"key_hash\":\"%016" PRIx64 "\","
                         "\"expected_version\":%" PRIu64 ","
                         "\"observed_version\":%" PRIu64 ","
                         "\"new_version\":%" PRIu64 ",\"value_len\":%" PRIu64 ","
                         "\"value_digest\":\"%s\"}\n",
                         t.seq, vmem_op_name(t.op), vmem_decision_name(t.decision),
                         vmem_reason_name(t.reason), t.key_hash,
                         t.expected_version, t.observed_version, t.new_version,
                         t.value_len, digest_hex);
        if (n < 0) return WUBU_OS_VMEM_EINVAL;
        offset += (size_t)n;
    }
    buf[offset] = '\0';
    return WUBU_OS_VMEM_OK;
}

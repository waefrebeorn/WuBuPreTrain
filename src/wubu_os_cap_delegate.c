/*
 * wubu_os_cap_delegate.c -- Shrinking capability delegation for WuBuOS.
 *
 * Implements the capability attenuation boundary described in
 * docs/WUBUOS_CAP_DELEGATE.md: a child capability is made only of a subset of
 * the parent's rights, a quota no larger than the parent's, and a strictly
 * smaller remaining delegation depth.  Records are authenticated with a
 * caller-keyed SHA-256 MAC over a canonical encoding, so a forged or mutated
 * record is rejected before it can be installed.  Every decision is logged as
 * a wizard-training trace (bounded, deterministically serialisable).
 */
#include "wubu_os_cap_delegate.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Small deterministic helpers                                               */
/* ------------------------------------------------------------------------- */

static void cap_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void cap_put_u64(uint8_t *p, uint64_t v)
{
    for (uint32_t i = 0; i < 8u; i++) {
        p[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
    }
}

static void cap_copy_name(char dst[WUBU_OS_CAP_DELEGATE_NAME_MAX], const char *src)
{
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t i = 0;
    for (; i + 1u < WUBU_OS_CAP_DELEGATE_NAME_MAX && src[i] != '\0'; i++) {
        dst[i] = src[i];
    }
    dst[i] = '\0';
}

/* ------------------------------------------------------------------------- */
/* SHA-256 (self-contained; used for record authentication)                  */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} CapSha256;

static uint32_t cap_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static const uint32_t cap_sha_k[64] = {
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

static void cap_sha256_block(CapSha256 *s, const uint8_t block[64])
{
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = cap_rotr32(w[i - 15], 7u) ^
                      cap_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = cap_rotr32(w[i - 2], 17u) ^
                      cap_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = cap_rotr32(e, 6u) ^ cap_rotr32(e, 11u) ^
                      cap_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + cap_sha_k[i] + w[i];
        uint32_t s0 = cap_rotr32(a, 2u) ^ cap_rotr32(a, 13u) ^
                      cap_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void cap_sha256_init(CapSha256 *s)
{
    memset(s, 0, sizeof(*s));
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
}

static void cap_sha256_update(CapSha256 *s, const void *data, size_t len)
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
            cap_sha256_block(s, s->block);
            s->used = 0u;
        }
    }
}

static void cap_sha256_final(CapSha256 *s, uint8_t out[32])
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
    cap_sha256_update(s, pad, pad_len);
    s->bits = bits;
    cap_sha256_update(s, len_be, sizeof(len_be));
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)((s->h[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((s->h[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((s->h[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(s->h[i] & 0xFFu);
    }
}

/* ------------------------------------------------------------------------- */
/* Record authentication                                                     */
/* ------------------------------------------------------------------------- */

static const char CAP_RECORD_DOMAIN[] = "wubu-os-cap-delegate";

static void cap_record_mac(const WuBuOsCapDelegator *d, const WuBuOsCapRecord *rec,
                           uint8_t out[WUBU_OS_CAP_DELEGATE_DIGEST_BYTES])
{
    uint8_t body[6u * 8u + 2u * 4u + WUBU_OS_CAP_DELEGATE_DIGEST_BYTES];
    cap_put_u64(body + 0,  rec->parent_task_id);
    cap_put_u64(body + 8,  rec->child_task_id);
    cap_put_u64(body + 16, rec->cap_id);
    cap_put_u64(body + 24, rec->seq);
    cap_put_u64(body + 32, rec->rights);
    cap_put_u64(body + 40, rec->quota);
    cap_put_u32(body + 48, rec->depth);
    cap_put_u32(body + 52, rec->generation);
    memcpy(body + 56, rec->parent_digest, WUBU_OS_CAP_DELEGATE_DIGEST_BYTES);

    CapSha256 ctx;
    cap_sha256_init(&ctx);
    cap_sha256_update(&ctx, d->cfg.guard_key, sizeof(d->cfg.guard_key));
    cap_sha256_update(&ctx, CAP_RECORD_DOMAIN, sizeof(CAP_RECORD_DOMAIN) - 1u);
    cap_sha256_update(&ctx, body, sizeof(body));
    cap_sha256_update(&ctx, d->cfg.guard_key, sizeof(d->cfg.guard_key));
    cap_sha256_final(&ctx, out);
}

static bool cap_digest_equal(const uint8_t a[WUBU_OS_CAP_DELEGATE_DIGEST_BYTES],
                             const uint8_t b[WUBU_OS_CAP_DELEGATE_DIGEST_BYTES])
{
    uint8_t diff = 0u;
    for (size_t i = 0; i < WUBU_OS_CAP_DELEGATE_DIGEST_BYTES; i++) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0u;
}

/* ------------------------------------------------------------------------- */
/* Delegator state helpers                                                   */
/* ------------------------------------------------------------------------- */

static int32_t cap_find_slot(const WuBuOsCapDelegator *d, uint64_t task_id)
{
    for (uint32_t i = 0; i < d->n_entries; i++) {
        if (d->entries[i].used && d->entries[i].record.child_task_id == task_id) {
            return (int32_t)i;
        }
    }
    return -1;
}

static bool cap_effective_revoked(const WuBuOsCapDelegator *d, int32_t slot)
{
    uint32_t steps = 0;
    while (slot != -1) {
        if (slot < 0 || (uint32_t)slot >= d->n_entries) return true;
        if (steps++ > WUBU_OS_CAP_DELEGATE_MAX_TASKS) return true;
        const WuBuOsCapEntry *e = &d->entries[slot];
        if (!e->used || e->revoked) return true;
        slot = e->parent_slot;
    }
    return false;
}

static const char *cap_reason_name(uint32_t reason)
{
    switch (reason) {
    case WUBU_OS_CAP_REASON_OK:           return "ok";
    case WUBU_OS_CAP_REASON_SUBSET:       return "subset";
    case WUBU_OS_CAP_REASON_WIDEN:        return "widen";
    case WUBU_OS_CAP_REASON_DEPTH:        return "depth";
    case WUBU_OS_CAP_REASON_QUOTA:        return "quota";
    case WUBU_OS_CAP_REASON_REVOKED:      return "revoked";
    case WUBU_OS_CAP_REASON_TAMPERED:     return "tampered";
    case WUBU_OS_CAP_REASON_DUPLICATE:    return "duplicate";
    case WUBU_OS_CAP_REASON_NOT_FOUND:    return "not_found";
    case WUBU_OS_CAP_REASON_NODELEGATE:   return "no_delegate_right";
    case WUBU_OS_CAP_REASON_EMPTY:        return "empty";
    case WUBU_OS_CAP_REASON_FULL:         return "full";
    case WUBU_OS_CAP_REASON_INVALID:      return "invalid";
    default:                              return "unknown";
    }
}

static void cap_trace_push(WuBuOsCapDelegator *d, uint32_t decision, uint32_t reason,
                           uint64_t parent_task_id, uint64_t child_task_id,
                           uint64_t requested_rights, uint64_t granted_rights,
                           uint64_t requested_quota, uint64_t granted_quota,
                           uint32_t requested_depth, uint32_t granted_depth,
                           const uint8_t *digest)
{
    if (!d) return;
    uint64_t seq = ++d->stats.traces_recorded;
    if (!d->ready) return;
    uint32_t limit = d->cfg.max_traces;
    if (limit > WUBU_OS_CAP_DELEGATE_MAX_TRACES) {
        limit = WUBU_OS_CAP_DELEGATE_MAX_TRACES;
    }
    if (d->n_traces >= limit) return;

    WuBuOsCapTrace *t = &d->traces[d->n_traces++];
    memset(t, 0, sizeof(*t));
    t->seq = seq;
    t->parent_task_id = parent_task_id;
    t->child_task_id = child_task_id;
    t->requested_rights = requested_rights;
    t->granted_rights = granted_rights;
    t->requested_quota = requested_quota;
    t->granted_quota = granted_quota;
    t->requested_depth = requested_depth;
    t->granted_depth = granted_depth;
    t->decision = decision;
    t->reason = reason;
    if (digest) {
        memcpy(t->record_digest, digest, WUBU_OS_CAP_DELEGATE_DIGEST_BYTES);
    }
}

/* ------------------------------------------------------------------------- */
/* Public API                                                                */
/* ------------------------------------------------------------------------- */

int wubu_os_cap_delegator_validate_config(const WuBuOsCapDelegatorCfg *cfg)
{
    if (!cfg) return WUBU_OS_CAP_DELEGATE_EINVAL;
    if (cfg->max_tasks == 0u || cfg->max_tasks > WUBU_OS_CAP_DELEGATE_MAX_TASKS) {
        return WUBU_OS_CAP_DELEGATE_EINVAL;
    }
    if (cfg->max_traces == 0u || cfg->max_traces > WUBU_OS_CAP_DELEGATE_MAX_TRACES) {
        return WUBU_OS_CAP_DELEGATE_EINVAL;
    }
    uint8_t key_or = 0u;
    for (size_t i = 0; i < WUBU_OS_CAP_DELEGATE_DIGEST_BYTES; i++) {
        key_or |= cfg->guard_key[i];
    }
    if (key_or == 0u) return WUBU_OS_CAP_DELEGATE_EINVAL;
    return WUBU_OS_CAP_DELEGATE_OK;
}

int wubu_os_cap_delegator_init(WuBuOsCapDelegator *d, const WuBuOsCapDelegatorCfg *cfg)
{
    if (!d) return WUBU_OS_CAP_DELEGATE_EINVAL;
    int rc = wubu_os_cap_delegator_validate_config(cfg);
    if (rc != WUBU_OS_CAP_DELEGATE_OK) {
        memset(d, 0, sizeof(*d));
        return rc;
    }
    memset(d, 0, sizeof(*d));
    d->cfg = *cfg;
    d->next_cap_id = 1u;
    d->next_seq = 1u;
    d->ready = true;
    return WUBU_OS_CAP_DELEGATE_OK;
}

void wubu_os_cap_delegator_reset(WuBuOsCapDelegator *d)
{
    if (!d) return;
    memset(d, 0, sizeof(*d));
}

int wubu_os_cap_root_grant(WuBuOsCapDelegator *d, uint64_t task_id, const char *name,
                           uint64_t rights, uint64_t quota, uint32_t depth,
                           WuBuOsCapRecord *out)
{
    if (!d || !d->ready) return WUBU_OS_CAP_DELEGATE_EINVAL;
    if (rights == 0u || quota == 0u) return WUBU_OS_CAP_DELEGATE_EEMPTY;
    if (d->n_entries >= d->cfg.max_tasks) return WUBU_OS_CAP_DELEGATE_EFULL;
    if (cap_find_slot(d, task_id) >= 0) return WUBU_OS_CAP_DELEGATE_EDUPLICATE;

    WuBuOsCapRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.parent_task_id = 0u;
    rec.child_task_id = task_id;
    rec.cap_id = d->next_cap_id++;
    rec.seq = d->next_seq++;
    rec.rights = rights;
    rec.quota = quota;
    rec.depth = depth;
    rec.generation = 0u;
    cap_record_mac(d, &rec, rec.digest);

    uint32_t slot = d->n_entries++;
    WuBuOsCapEntry *e = &d->entries[slot];
    memset(e, 0, sizeof(*e));
    e->record = rec;
    e->remaining_quota = quota;
    e->parent_slot = -1;
    e->used = true;
    e->revoked = false;
    cap_copy_name(e->name, name);

    if (out) *out = rec;
    return WUBU_OS_CAP_DELEGATE_OK;
}

int wubu_os_cap_delegate(WuBuOsCapDelegator *d, uint64_t parent_task_id,
                         uint64_t child_task_id, const char *child_name,
                         uint64_t requested_rights, uint64_t requested_quota,
                         uint32_t requested_depth, WuBuOsCapRecord *out)
{
    if (!d || !d->ready) return WUBU_OS_CAP_DELEGATE_EINVAL;
    if (parent_task_id == child_task_id) return WUBU_OS_CAP_DELEGATE_EINVAL;

    int32_t pslot = cap_find_slot(d, parent_task_id);
    if (pslot < 0) {
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_NOT_FOUND,
                       parent_task_id, child_task_id, requested_rights, 0u,
                       requested_quota, 0u, requested_depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_ENOTFOUND;
    }
    if (cap_effective_revoked(d, pslot)) {
        d->stats.revoked_redelegation_attempts++;
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_REVOKED,
                       parent_task_id, child_task_id, requested_rights, 0u,
                       requested_quota, 0u, requested_depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_EREVOKED;
    }
    if (cap_find_slot(d, child_task_id) >= 0) {
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_DUPLICATE,
                       parent_task_id, child_task_id, requested_rights, 0u,
                       requested_quota, 0u, requested_depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_EDUPLICATE;
    }
    if (d->n_entries >= d->cfg.max_tasks) {
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_FULL,
                       parent_task_id, child_task_id, requested_rights, 0u,
                       requested_quota, 0u, requested_depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_EFULL;
    }

    const WuBuOsCapEntry *pe = &d->entries[pslot];
    if (requested_rights == 0u) {
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_EMPTY,
                       parent_task_id, child_task_id, requested_rights, 0u,
                       requested_quota, 0u, requested_depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_EEMPTY;
    }
    if ((requested_rights & ~pe->record.rights) != 0u) {
        d->stats.privilege_widen_attempts++;
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_WIDEN,
                       parent_task_id, child_task_id, requested_rights, 0u,
                       requested_quota, 0u, requested_depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_EWIDEN;
    }
    if ((pe->record.rights & (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE) == 0u) {
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_NODELEGATE,
                       parent_task_id, child_task_id, requested_rights, 0u,
                       requested_quota, 0u, requested_depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_EDELEGATE;
    }
    if (requested_quota == 0u) {
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_EMPTY,
                       parent_task_id, child_task_id, requested_rights, 0u,
                       requested_quota, 0u, requested_depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_EEMPTY;
    }
    if (requested_quota > pe->record.quota) {
        d->stats.privilege_widen_attempts++;
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_QUOTA,
                       parent_task_id, child_task_id, requested_rights, 0u,
                       requested_quota, 0u, requested_depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_EQUOTA;
    }
    if (requested_depth >= pe->record.depth) {
        d->stats.privilege_widen_attempts++;
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_DEPTH,
                       parent_task_id, child_task_id, requested_rights, 0u,
                       requested_quota, 0u, requested_depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_EDEPTH;
    }

    WuBuOsCapRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.parent_task_id = parent_task_id;
    rec.child_task_id = child_task_id;
    rec.cap_id = d->next_cap_id++;
    rec.seq = d->next_seq++;
    rec.rights = requested_rights;
    rec.quota = requested_quota;
    rec.depth = requested_depth;
    rec.generation = pe->record.generation + 1u;
    memcpy(rec.parent_digest, pe->record.digest, WUBU_OS_CAP_DELEGATE_DIGEST_BYTES);
    cap_record_mac(d, &rec, rec.digest);

    uint32_t slot = d->n_entries++;
    WuBuOsCapEntry *e = &d->entries[slot];
    memset(e, 0, sizeof(*e));
    e->record = rec;
    e->remaining_quota = requested_quota;
    e->parent_slot = pslot;
    e->used = true;
    e->revoked = false;
    cap_copy_name(e->name, child_name);

    d->stats.delegations_accepted++;
    cap_trace_push(d, WUBU_OS_CAP_DECISION_ACCEPT, WUBU_OS_CAP_REASON_SUBSET,
                   parent_task_id, child_task_id, requested_rights, requested_rights,
                   requested_quota, requested_quota, requested_depth, requested_depth,
                   rec.digest);

    if (out) *out = rec;
    return WUBU_OS_CAP_DELEGATE_OK;
}

static int cap_verify_internal(const WuBuOsCapDelegator *d, const WuBuOsCapRecord *rec,
                               int32_t *out_pslot)
{
    uint8_t expected[WUBU_OS_CAP_DELEGATE_DIGEST_BYTES];
    cap_record_mac(d, rec, expected);
    if (!cap_digest_equal(expected, rec->digest)) return WUBU_OS_CAP_DELEGATE_ETAMPER;
    if (rec->rights == 0u || rec->quota == 0u) return WUBU_OS_CAP_DELEGATE_EEMPTY;

    int32_t pslot = cap_find_slot(d, rec->parent_task_id);
    if (pslot < 0) return WUBU_OS_CAP_DELEGATE_ENOTFOUND;
    const WuBuOsCapEntry *pe = &d->entries[pslot];
    if (!cap_digest_equal(rec->parent_digest, pe->record.digest)) {
        return WUBU_OS_CAP_DELEGATE_ETAMPER;
    }
    if (rec->generation != pe->record.generation + 1u) {
        return WUBU_OS_CAP_DELEGATE_ETAMPER;
    }
    if (cap_effective_revoked(d, pslot)) return WUBU_OS_CAP_DELEGATE_EREVOKED;
    if ((rec->rights & ~pe->record.rights) != 0u) return WUBU_OS_CAP_DELEGATE_EWIDEN;
    if ((pe->record.rights & (uint64_t)WUBU_OS_CAP_RIGHT_DELEGATE) == 0u) {
        return WUBU_OS_CAP_DELEGATE_EDELEGATE;
    }
    if (rec->quota > pe->record.quota) return WUBU_OS_CAP_DELEGATE_EQUOTA;
    if (rec->depth >= pe->record.depth) return WUBU_OS_CAP_DELEGATE_EDEPTH;
    if (out_pslot) *out_pslot = pslot;
    return WUBU_OS_CAP_DELEGATE_OK;
}

int wubu_os_cap_verify_record(const WuBuOsCapDelegator *d, const WuBuOsCapRecord *rec)
{
    if (!d || !d->ready || !rec) return WUBU_OS_CAP_DELEGATE_EINVAL;
    return cap_verify_internal(d, rec, NULL);
}

int wubu_os_cap_apply_record(WuBuOsCapDelegator *d, const WuBuOsCapRecord *rec,
                             const char *child_name, WuBuOsCapRecord *out)
{
    if (!d || !d->ready || !rec) return WUBU_OS_CAP_DELEGATE_EINVAL;

    uint8_t expected[WUBU_OS_CAP_DELEGATE_DIGEST_BYTES];
    cap_record_mac(d, rec, expected);
    if (!cap_digest_equal(expected, rec->digest)) {
        d->stats.forged_attempts++;
        d->stats.tampered_attempts++;
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_TAMPERED,
                       rec->parent_task_id, rec->child_task_id, rec->rights, 0u,
                       rec->quota, 0u, rec->depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_ETAMPER;
    }

    int32_t pslot = -1;
    int rc = cap_verify_internal(d, rec, &pslot);
    if (rc != WUBU_OS_CAP_DELEGATE_OK) {
        if (rc == WUBU_OS_CAP_DELEGATE_EREVOKED) {
            d->stats.revoked_redelegation_attempts++;
        } else if (rc == WUBU_OS_CAP_DELEGATE_EWIDEN ||
                   rc == WUBU_OS_CAP_DELEGATE_EQUOTA ||
                   rc == WUBU_OS_CAP_DELEGATE_EDEPTH) {
            d->stats.privilege_widen_attempts++;
        }
        d->stats.delegations_rejected++;
        uint32_t reason = WUBU_OS_CAP_REASON_INVALID;
        if (rc == WUBU_OS_CAP_DELEGATE_EREVOKED) reason = WUBU_OS_CAP_REASON_REVOKED;
        else if (rc == WUBU_OS_CAP_DELEGATE_EWIDEN) reason = WUBU_OS_CAP_REASON_WIDEN;
        else if (rc == WUBU_OS_CAP_DELEGATE_EQUOTA) reason = WUBU_OS_CAP_REASON_QUOTA;
        else if (rc == WUBU_OS_CAP_DELEGATE_EDEPTH) reason = WUBU_OS_CAP_REASON_DEPTH;
        else if (rc == WUBU_OS_CAP_DELEGATE_ENOTFOUND) reason = WUBU_OS_CAP_REASON_NOT_FOUND;
        else if (rc == WUBU_OS_CAP_DELEGATE_EEMPTY) reason = WUBU_OS_CAP_REASON_EMPTY;
        else if (rc == WUBU_OS_CAP_DELEGATE_EDELEGATE) reason = WUBU_OS_CAP_REASON_NODELEGATE;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, reason,
                       rec->parent_task_id, rec->child_task_id, rec->rights, 0u,
                       rec->quota, 0u, rec->depth, 0u, NULL);
        return rc;
    }
    if (cap_find_slot(d, rec->child_task_id) >= 0) {
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_DUPLICATE,
                       rec->parent_task_id, rec->child_task_id, rec->rights, 0u,
                       rec->quota, 0u, rec->depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_EDUPLICATE;
    }
    if (d->n_entries >= d->cfg.max_tasks) {
        d->stats.delegations_rejected++;
        cap_trace_push(d, WUBU_OS_CAP_DECISION_REJECT, WUBU_OS_CAP_REASON_FULL,
                       rec->parent_task_id, rec->child_task_id, rec->rights, 0u,
                       rec->quota, 0u, rec->depth, 0u, NULL);
        return WUBU_OS_CAP_DELEGATE_EFULL;
    }

    uint32_t slot = d->n_entries++;
    WuBuOsCapEntry *e = &d->entries[slot];
    memset(e, 0, sizeof(*e));
    e->record = *rec;
    e->remaining_quota = rec->quota;
    e->parent_slot = pslot;
    e->used = true;
    e->revoked = false;
    cap_copy_name(e->name, child_name);

    if (rec->cap_id >= d->next_cap_id) d->next_cap_id = rec->cap_id + 1u;
    if (rec->seq >= d->next_seq) d->next_seq = rec->seq + 1u;

    d->stats.records_verified++;
    d->stats.delegations_accepted++;
    cap_trace_push(d, WUBU_OS_CAP_DECISION_ACCEPT, WUBU_OS_CAP_REASON_SUBSET,
                   rec->parent_task_id, rec->child_task_id, rec->rights, rec->rights,
                   rec->quota, rec->quota, rec->depth, rec->depth, rec->digest);

    if (out) *out = *rec;
    return WUBU_OS_CAP_DELEGATE_OK;
}

int wubu_os_cap_revoke(WuBuOsCapDelegator *d, uint64_t task_id, uint32_t *out_revoked)
{
    if (!d || !d->ready) return WUBU_OS_CAP_DELEGATE_EINVAL;
    int32_t target = cap_find_slot(d, task_id);
    if (target < 0) return WUBU_OS_CAP_DELEGATE_ENOTFOUND;

    uint32_t revoked = 0u;
    for (uint32_t i = 0; i < d->n_entries; i++) {
        WuBuOsCapEntry *e = &d->entries[i];
        if (!e->used || e->revoked) continue;
        int32_t s = (int32_t)i;
        uint32_t steps = 0;
        bool descendant = false;
        while (s != -1) {
            if (s == target) { descendant = true; break; }
            if (s < 0 || (uint32_t)s >= d->n_entries || steps++ > WUBU_OS_CAP_DELEGATE_MAX_TASKS) break;
            s = d->entries[s].parent_slot;
        }
        if (descendant) {
            e->revoked = true;
            revoked++;
        }
    }
    d->stats.revoked_nodes += revoked;
    if (out_revoked) *out_revoked = revoked;
    return WUBU_OS_CAP_DELEGATE_OK;
}

int wubu_os_cap_lookup(const WuBuOsCapDelegator *d, uint64_t task_id, WuBuOsCapRecord *out)
{
    if (!d || !d->ready) return WUBU_OS_CAP_DELEGATE_EINVAL;
    int32_t slot = cap_find_slot(d, task_id);
    if (slot < 0) return WUBU_OS_CAP_DELEGATE_ENOTFOUND;
    if (out) *out = d->entries[slot].record;
    return WUBU_OS_CAP_DELEGATE_OK;
}

bool wubu_os_cap_is_revoked(const WuBuOsCapDelegator *d, uint64_t task_id)
{
    if (!d || !d->ready) return true;
    int32_t slot = cap_find_slot(d, task_id);
    if (slot < 0) return true;
    return cap_effective_revoked(d, slot);
}

int wubu_os_cap_authorize(WuBuOsCapDelegator *d, uint64_t task_id,
                          uint64_t right_mask, uint64_t cost)
{
    if (!d || !d->ready) return WUBU_OS_CAP_DELEGATE_EINVAL;
    int32_t slot = cap_find_slot(d, task_id);
    if (slot < 0) {
        d->stats.authorize_rejects++;
        return WUBU_OS_CAP_DELEGATE_ENOTFOUND;
    }
    WuBuOsCapEntry *e = &d->entries[slot];
    if (cap_effective_revoked(d, slot)) {
        d->stats.authorize_rejects++;
        return WUBU_OS_CAP_DELEGATE_EREVOKED;
    }
    if (right_mask == 0u || (right_mask & ~e->record.rights) != 0u) {
        d->stats.authorize_rejects++;
        return WUBU_OS_CAP_DELEGATE_EWIDEN;
    }
    if (cost > e->remaining_quota) {
        d->stats.authorize_rejects++;
        return WUBU_OS_CAP_DELEGATE_EQUOTA;
    }
    e->remaining_quota -= cost;
    d->stats.authorize_accepts++;
    return WUBU_OS_CAP_DELEGATE_OK;
}

uint32_t wubu_os_cap_trace_count(const WuBuOsCapDelegator *d)
{
    if (!d || !d->ready) return 0u;
    return d->n_traces;
}

int wubu_os_cap_trace_at(const WuBuOsCapDelegator *d, uint32_t index, WuBuOsCapTrace *out)
{
    if (!d || !d->ready || !out) return WUBU_OS_CAP_DELEGATE_EINVAL;
    if (index >= d->n_traces) return WUBU_OS_CAP_DELEGATE_ENOTFOUND;
    *out = d->traces[index];
    return WUBU_OS_CAP_DELEGATE_OK;
}

int wubu_os_cap_export_traces_jsonl(const WuBuOsCapDelegator *d, const char *path)
{
    if (!d || !d->ready || !path || path[0] == '\0') return WUBU_OS_CAP_DELEGATE_EINVAL;
    FILE *f = fopen(path, "wb");
    if (!f) return WUBU_OS_CAP_DELEGATE_EIO;

    for (uint32_t i = 0; i < d->n_traces; i++) {
        const WuBuOsCapTrace *t = &d->traces[i];
        char hex[WUBU_OS_CAP_DELEGATE_DIGEST_BYTES * 2u + 1u];
        for (size_t b = 0; b < WUBU_OS_CAP_DELEGATE_DIGEST_BYTES; b++) {
            static const char hexdig[] = "0123456789abcdef";
            hex[b * 2u] = hexdig[(t->record_digest[b] >> 4) & 0x0Fu];
            hex[b * 2u + 1u] = hexdig[t->record_digest[b] & 0x0Fu];
        }
        hex[WUBU_OS_CAP_DELEGATE_DIGEST_BYTES * 2u] = '\0';
        int n = fprintf(f,
            "{\"seq\":%" PRIu64 ",\"parent_task_id\":%" PRIu64
            ",\"child_task_id\":%" PRIu64 ",\"requested_rights\":%" PRIu64
            ",\"granted_rights\":%" PRIu64 ",\"requested_quota\":%" PRIu64
            ",\"granted_quota\":%" PRIu64 ",\"requested_depth\":%" PRIu32
            ",\"granted_depth\":%" PRIu32 ",\"decision\":\"%s\",\"reason\":\"%s\""
            ",\"record_digest\":\"%s\"}\n",
            t->seq, t->parent_task_id, t->child_task_id,
            t->requested_rights, t->granted_rights,
            t->requested_quota, t->granted_quota,
            t->requested_depth, t->granted_depth,
            (t->decision == WUBU_OS_CAP_DECISION_ACCEPT) ? "accept" : "reject",
            cap_reason_name(t->reason), hex);
        if (n < 0) {
            fclose(f);
            return WUBU_OS_CAP_DELEGATE_EIO;
        }
    }
    if (fclose(f) != 0) return WUBU_OS_CAP_DELEGATE_EIO;
    return WUBU_OS_CAP_DELEGATE_OK;
}

void wubu_os_cap_stats(const WuBuOsCapDelegator *d, WuBuOsCapStats *out)
{
    if (!out) return;
    if (!d) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = d->stats;
}

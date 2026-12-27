/*
 * wubu_os_sender_auth.c -- Sender authentication for WuBuOS inter-agent
 *                          messages.
 *
 * Self-contained HMAC-SHA256 envelope authentication, per-sender monotonic
 * replay ledger and deterministic decision trace.  No wall clock is trusted
 * and no key material is compiled into the module.
 */
#include "wubu_os_sender_auth.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Structural bounds (config validation, never tuning hyperparameters)       */
/* ------------------------------------------------------------------------- */

#define SENDER_AUTH_MAX_SENDERS_LIMIT    (1u << 16)
#define SENDER_AUTH_MAX_WINDOW_LIMIT     (1u << 20)
#define SENDER_AUTH_SHA256_BLOCK         64u
#define SENDER_AUTH_SHA256_DIGEST        32u
#define SENDER_AUTH_MAC_HEADER_BYTES     84u

static const char sender_auth_mac_domain[] = "wubuos.sender_auth.message";

/* ------------------------------------------------------------------------- */
/* Little-endian codec                                                       */
/* ------------------------------------------------------------------------- */

static void sa_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void sa_put_u64(uint8_t *p, uint64_t v)
{
    sa_put_u32(p, (uint32_t)(v & 0xFFFFFFFFull));
    sa_put_u32(p + 4, (uint32_t)(v >> 32));
}

/* ------------------------------------------------------------------------- */
/* SHA-256 (internal primitives for HMAC and trace digests)                  */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   used;
} SenderAuthSha256;

static uint32_t sa_rotr32(uint32_t x, unsigned n)
{
    return (x >> n) | (x << (32u - n));
}

static const uint32_t sa_sha_k[64] = {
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

static void sa_sha256_block(SenderAuthSha256 *s, const uint8_t block[64])
{
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sa_rotr32(w[i - 15], 7) ^ sa_rotr32(w[i - 15], 18) ^
                      (w[i - 15] >> 3);
        uint32_t s1 = sa_rotr32(w[i - 2], 17) ^ sa_rotr32(w[i - 2], 19) ^
                      (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = sa_rotr32(e, 6) ^ sa_rotr32(e, 11) ^ sa_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + s1 + ch + sa_sha_k[i] + w[i];
        uint32_t s0 = sa_rotr32(a, 2) ^ sa_rotr32(a, 13) ^ sa_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    s->h[0] += a;
    s->h[1] += b;
    s->h[2] += c;
    s->h[3] += d;
    s->h[4] += e;
    s->h[5] += f;
    s->h[6] += g;
    s->h[7] += h;
}

static void sa_sha256_init(SenderAuthSha256 *s)
{
    s->h[0] = 0x6a09e667u;
    s->h[1] = 0xbb67ae85u;
    s->h[2] = 0x3c6ef372u;
    s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu;
    s->h[5] = 0x9b05688cu;
    s->h[6] = 0x1f83d9abu;
    s->h[7] = 0x5be0cd19u;
    s->bits = 0;
    s->used = 0;
}

static void sa_sha256_update(SenderAuthSha256 *s, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    s->bits += (uint64_t)len * 8u;
    while (len > 0) {
        size_t take = SENDER_AUTH_SHA256_BLOCK - s->used;
        if (take > len) take = len;
        memcpy(s->block + s->used, p, take);
        s->used += take;
        p += take;
        len -= take;
        if (s->used == SENDER_AUTH_SHA256_BLOCK) {
            sa_sha256_block(s, s->block);
            s->used = 0;
        }
    }
}

static void sa_sha256_final(SenderAuthSha256 *s, uint8_t out[32])
{
    uint64_t bits = s->bits;
    s->block[s->used++] = 0x80u;
    if (s->used > 56u) {
        while (s->used < 64u) s->block[s->used++] = 0u;
        sa_sha256_block(s, s->block);
        s->used = 0;
    }
    while (s->used < 56u) s->block[s->used++] = 0u;
    for (int i = 0; i < 8; i++) {
        s->block[56 + i] = (uint8_t)(bits >> (56 - i * 8));
    }
    sa_sha256_block(s, s->block);
    for (int i = 0; i < 8; i++) {
        out[i * 4] = (uint8_t)(s->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(s->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(s->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(s->h[i]);
    }
}

static void sa_sha256(const void *data, size_t len, uint8_t out[32])
{
    SenderAuthSha256 s;
    sa_sha256_init(&s);
    sa_sha256_update(&s, data, len);
    sa_sha256_final(&s, out);
}

/* ------------------------------------------------------------------------- */
/* HMAC-SHA256 over the canonical message envelope                           */
/* ------------------------------------------------------------------------- */

static size_t sa_encode_mac_header(uint8_t *buf, const WuBuOSSenderAuthEnvelope *env)
{
    size_t dom_len = sizeof(sender_auth_mac_domain) - 1u;
    size_t pos = 0;
    memcpy(buf + pos, sender_auth_mac_domain, dom_len);
    pos += dom_len;
    sa_put_u32(buf + pos, env->sender_id);
    pos += 4;
    sa_put_u32(buf + pos, env->recipient_id);
    pos += 4;
    sa_put_u32(buf + pos, env->key_id);
    pos += 4;
    sa_put_u64(buf + pos, env->sequence);
    pos += 8;
    sa_put_u64(buf + pos, env->nonce);
    pos += 8;
    sa_put_u64(buf + pos, (uint64_t)env->payload_len);
    pos += 8;
    buf[pos++] = env->is_instruction ? 1u : 0u;
    return pos;
}

static void sa_compute_mac(const uint8_t *key, size_t key_len,
                           const WuBuOSSenderAuthEnvelope *env,
                           uint8_t out[32])
{
    uint8_t header[SENDER_AUTH_MAC_HEADER_BYTES];
    size_t header_len = sa_encode_mac_header(header, env);

    SenderAuthSha256 s;
    uint8_t key_block[SENDER_AUTH_SHA256_BLOCK];
    memset(key_block, 0, sizeof(key_block));
    if (key_len > SENDER_AUTH_SHA256_BLOCK) {
        sa_sha256(key, key_len, key_block);
    } else if (key_len > 0) {
        memcpy(key_block, key, key_len);
    }
    uint8_t ipad[SENDER_AUTH_SHA256_BLOCK];
    uint8_t opad[SENDER_AUTH_SHA256_BLOCK];
    for (size_t i = 0; i < SENDER_AUTH_SHA256_BLOCK; i++) {
        ipad[i] = (uint8_t)(key_block[i] ^ 0x36u);
        opad[i] = (uint8_t)(key_block[i] ^ 0x5Cu);
    }

    uint8_t inner[32];
    sa_sha256_init(&s);
    sa_sha256_update(&s, ipad, sizeof(ipad));
    sa_sha256_update(&s, header, header_len);
    if (env->payload_len > 0) {
        sa_sha256_update(&s, env->payload, env->payload_len);
    }
    sa_sha256_final(&s, inner);

    sa_sha256_init(&s);
    sa_sha256_update(&s, opad, sizeof(opad));
    sa_sha256_update(&s, inner, sizeof(inner));
    sa_sha256_final(&s, out);
}

static bool sa_constant_time_equal(const uint8_t *a, const uint8_t *b, size_t n)
{
    uint8_t diff = 0;
    for (size_t i = 0; i < n; i++) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0;
}

/* ------------------------------------------------------------------------- */
/* Sender registry and replay ledger                                         */
/* ------------------------------------------------------------------------- */

static WuBuOSSenderAuthSender *sa_find_sender(WuBuOSSenderAuth *auth,
                                              uint32_t sender_id)
{
    for (size_t i = 0; i < auth->cfg.max_senders; i++) {
        if (auth->senders[i].active &&
            auth->senders[i].sender_id == sender_id) {
            return &auth->senders[i];
        }
    }
    return NULL;
}

static bool sa_nonce_seen(const WuBuOSSenderAuthSender *sender, uint64_t nonce)
{
    for (size_t i = 0; i < sender->nonce_count; i++) {
        if (sender->nonce_ring[i] == nonce) return true;
    }
    return false;
}

static void sa_nonce_insert(WuBuOSSenderAuthSender *sender, uint64_t nonce)
{
    if (sender->nonce_capacity == 0) return;
    sender->nonce_ring[sender->nonce_cursor] = nonce;
    sender->nonce_cursor = (sender->nonce_cursor + 1u) % sender->nonce_capacity;
    if (sender->nonce_count < sender->nonce_capacity) {
        sender->nonce_count++;
    }
}

static void sa_hex(const uint8_t *bytes, size_t len, char *out, size_t cap)
{
    static const char digits[] = "0123456789abcdef";
    size_t pos = 0;
    for (size_t i = 0; i < len && pos + 2u < cap; i++) {
        out[pos++] = digits[(bytes[i] >> 4) & 0x0Fu];
        out[pos++] = digits[bytes[i] & 0x0Fu];
    }
    if (cap > 0) out[pos] = '\0';
}

/* ------------------------------------------------------------------------- */
/* Deterministic decision trace                                              */
/* ------------------------------------------------------------------------- */

static size_t sa_encode_trace(const WuBuOSSenderAuthTrace *t, uint8_t *buf)
{
    size_t pos = 0;
    sa_put_u64(buf + pos, t->index);
    pos += 8;
    sa_put_u32(buf + pos, t->decision);
    pos += 4;
    sa_put_u32(buf + pos, t->sender_id);
    pos += 4;
    sa_put_u32(buf + pos, t->recipient_id);
    pos += 4;
    sa_put_u32(buf + pos, t->key_id);
    pos += 4;
    sa_put_u64(buf + pos, t->sequence);
    pos += 8;
    sa_put_u64(buf + pos, t->nonce);
    pos += 8;
    sa_put_u64(buf + pos, t->payload_len);
    pos += 8;
    sa_put_u64(buf + pos, t->prior_last_sequence);
    pos += 8;
    memcpy(buf + pos, t->payload_sha256, WUBU_OS_SENDER_AUTH_DIGEST_BYTES);
    pos += WUBU_OS_SENDER_AUTH_DIGEST_BYTES;
    memcpy(buf + pos, t->expected_mac, WUBU_OS_SENDER_AUTH_MAC_BYTES);
    pos += WUBU_OS_SENDER_AUTH_MAC_BYTES;
    memcpy(buf + pos, t->presented_mac, WUBU_OS_SENDER_AUTH_MAC_BYTES);
    pos += WUBU_OS_SENDER_AUTH_MAC_BYTES;
    buf[pos++] = t->is_instruction ? 1u : 0u;
    buf[pos++] = t->accepted ? 1u : 0u;
    buf[pos++] = t->authenticated ? 1u : 0u;
    buf[pos++] = t->instruction_accepted ? 1u : 0u;
    return pos;
}

static void sa_trace_append(WuBuOSSenderAuth *auth,
                            const WuBuOSSenderAuthTrace *trace)
{
    if (auth->cfg.trace_capacity > 0) {
        auth->trace[auth->trace_next] = *trace;
        auth->trace_next =
            (auth->trace_next + 1u) % (size_t)auth->cfg.trace_capacity;
        if (auth->trace_count < (size_t)auth->cfg.trace_capacity) {
            auth->trace_count++;
        }
    }

    uint8_t canonical[160];
    size_t canonical_len = sa_encode_trace(trace, canonical);
    uint8_t next[WUBU_OS_SENDER_AUTH_DIGEST_BYTES];
    if (auth->trace_digest_active) {
        uint8_t combined[WUBU_OS_SENDER_AUTH_DIGEST_BYTES + 160];
        memcpy(combined, auth->trace_digest, WUBU_OS_SENDER_AUTH_DIGEST_BYTES);
        memcpy(combined + WUBU_OS_SENDER_AUTH_DIGEST_BYTES, canonical,
               canonical_len);
        sa_sha256(combined,
                  WUBU_OS_SENDER_AUTH_DIGEST_BYTES + canonical_len, next);
    } else {
        sa_sha256(canonical, canonical_len, next);
    }
    memcpy(auth->trace_digest, next, WUBU_OS_SENDER_AUTH_DIGEST_BYTES);
    auth->trace_digest_active = true;
}

static const char *sa_decision_name(uint32_t decision)
{
    switch (decision) {
    case WUBU_OS_SENDER_AUTH_ACCEPT: return "accept";
    case WUBU_OS_SENDER_AUTH_REJECT_MALFORMED: return "reject_malformed";
    case WUBU_OS_SENDER_AUTH_REJECT_BOUNDS: return "reject_bounds";
    case WUBU_OS_SENDER_AUTH_REJECT_UNKNOWN_SENDER: return "reject_unknown_sender";
    case WUBU_OS_SENDER_AUTH_REJECT_KEY_MISMATCH: return "reject_key_mismatch";
    case WUBU_OS_SENDER_AUTH_REJECT_RECIPIENT: return "reject_recipient";
    case WUBU_OS_SENDER_AUTH_REJECT_BAD_MAC: return "reject_bad_mac";
    case WUBU_OS_SENDER_AUTH_REJECT_REPLAY_SEQUENCE: return "reject_replay_sequence";
    case WUBU_OS_SENDER_AUTH_REJECT_REPLAY_NONCE: return "reject_replay_nonce";
    default: return "unknown";
    }
}

/* ------------------------------------------------------------------------- */
/* Public API                                                                */
/* ------------------------------------------------------------------------- */

void wubu_os_sender_auth_default_config(WuBuOSSenderAuthCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_senders = 64u;
    cfg->trace_capacity = 256u;
    cfg->nonce_window = 128u;
    cfg->max_payload_bytes = 65536u;
    cfg->local_recipient_id = 0u;
    cfg->require_recipient_match = false;
    cfg->require_monotonic_sequence = true;
}

int wubu_os_sender_auth_validate_config(const WuBuOSSenderAuthCfg *cfg)
{
    if (!cfg) return WUBU_OS_SENDER_AUTH_EINVAL;
    if (cfg->max_senders == 0u) return WUBU_OS_SENDER_AUTH_EINVAL;
    if (cfg->max_senders > SENDER_AUTH_MAX_SENDERS_LIMIT) {
        return WUBU_OS_SENDER_AUTH_EBOUND;
    }
    if (cfg->max_payload_bytes == 0u) return WUBU_OS_SENDER_AUTH_EINVAL;
    if (cfg->trace_capacity > SENDER_AUTH_MAX_WINDOW_LIMIT) {
        return WUBU_OS_SENDER_AUTH_EBOUND;
    }
    if (cfg->nonce_window > SENDER_AUTH_MAX_WINDOW_LIMIT) {
        return WUBU_OS_SENDER_AUTH_EBOUND;
    }
    return WUBU_OS_SENDER_AUTH_OK;
}

int wubu_os_sender_auth_init(WuBuOSSenderAuth *auth,
                             const WuBuOSSenderAuthCfg *cfg)
{
    if (!auth || !cfg) return WUBU_OS_SENDER_AUTH_EINVAL;
    int rc = wubu_os_sender_auth_validate_config(cfg);
    if (rc != WUBU_OS_SENDER_AUTH_OK) return rc;

    memset(auth, 0, sizeof(*auth));
    auth->cfg = *cfg;
    auth->senders = (WuBuOSSenderAuthSender *)calloc(
        (size_t)cfg->max_senders, sizeof(WuBuOSSenderAuthSender));
    if (!auth->senders) return WUBU_OS_SENDER_AUTH_EINVAL;
    if (cfg->trace_capacity > 0u) {
        auth->trace = (WuBuOSSenderAuthTrace *)calloc(
            (size_t)cfg->trace_capacity, sizeof(WuBuOSSenderAuthTrace));
        if (!auth->trace) {
            free(auth->senders);
            memset(auth, 0, sizeof(*auth));
            return WUBU_OS_SENDER_AUTH_EINVAL;
        }
    }
    auth->ready = true;
    return WUBU_OS_SENDER_AUTH_OK;
}

void wubu_os_sender_auth_destroy(WuBuOSSenderAuth *auth)
{
    if (!auth) return;
    if (auth->senders) {
        for (size_t i = 0; i < (size_t)auth->cfg.max_senders; i++) {
            free(auth->senders[i].nonce_ring);
        }
        free(auth->senders);
    }
    free(auth->trace);
    memset(auth, 0, sizeof(*auth));
}

int wubu_os_sender_auth_register_sender(WuBuOSSenderAuth *auth,
                                        uint32_t sender_id, uint32_t key_id,
                                        const void *key, size_t key_len)
{
    if (!auth || !auth->ready || !key) return WUBU_OS_SENDER_AUTH_EINVAL;
    if (key_len == 0u || key_len > WUBU_OS_SENDER_AUTH_KEY_MAX) {
        return WUBU_OS_SENDER_AUTH_EBOUND;
    }
    if (sa_find_sender(auth, sender_id) != NULL) {
        return WUBU_OS_SENDER_AUTH_EINVAL;
    }
    if (auth->sender_count >= (size_t)auth->cfg.max_senders) {
        return WUBU_OS_SENDER_AUTH_EFULL;
    }

    WuBuOSSenderAuthSender *slot = NULL;
    for (size_t i = 0; i < (size_t)auth->cfg.max_senders; i++) {
        if (!auth->senders[i].active) {
            slot = &auth->senders[i];
            break;
        }
    }
    if (!slot) return WUBU_OS_SENDER_AUTH_EFULL;

    memset(slot, 0, sizeof(*slot));
    if (auth->cfg.nonce_window > 0u) {
        slot->nonce_ring = (uint64_t *)calloc((size_t)auth->cfg.nonce_window,
                                              sizeof(uint64_t));
        if (!slot->nonce_ring) return WUBU_OS_SENDER_AUTH_EINVAL;
        slot->nonce_capacity = (size_t)auth->cfg.nonce_window;
    }
    slot->sender_id = sender_id;
    slot->key_id = key_id;
    memcpy(slot->key, key, key_len);
    slot->key_len = key_len;
    slot->active = true;
    auth->sender_count++;
    return WUBU_OS_SENDER_AUTH_OK;
}

int wubu_os_sender_auth_sign(WuBuOSSenderAuth *auth,
                             WuBuOSSenderAuthEnvelope *env)
{
    if (!auth || !auth->ready || !env) return WUBU_OS_SENDER_AUTH_EINVAL;
    if (env->payload_len > 0u && env->payload == NULL) {
        return WUBU_OS_SENDER_AUTH_EINVAL;
    }
    if (env->payload_len > (size_t)auth->cfg.max_payload_bytes) {
        return WUBU_OS_SENDER_AUTH_EBOUND;
    }
    WuBuOSSenderAuthSender *sender = sa_find_sender(auth, env->sender_id);
    if (!sender) return WUBU_OS_SENDER_AUTH_EINVAL;
    if (env->key_id != sender->key_id) return WUBU_OS_SENDER_AUTH_EINVAL;
    sa_compute_mac(sender->key, sender->key_len, env, env->mac);
    return WUBU_OS_SENDER_AUTH_OK;
}

int wubu_os_sender_auth_receive(WuBuOSSenderAuth *auth,
                                const WuBuOSSenderAuthEnvelope *env,
                                uint8_t *out_payload, size_t out_capacity,
                                size_t *out_payload_len,
                                WuBuOSSenderAuthTrace *out_trace)
{
    if (out_payload_len) *out_payload_len = 0u;
    if (!auth || !auth->ready || !env) return WUBU_OS_SENDER_AUTH_EINVAL;
    if (env->payload_len > 0u && env->payload == NULL) {
        return WUBU_OS_SENDER_AUTH_EINVAL;
    }
    if (out_payload && env->payload_len > out_capacity) {
        return WUBU_OS_SENDER_AUTH_EBOUND;
    }

    WuBuOSSenderAuthTrace tr;
    memset(&tr, 0, sizeof(tr));
    tr.index = auth->decisions;
    tr.sender_id = env->sender_id;
    tr.recipient_id = env->recipient_id;
    tr.key_id = env->key_id;
    tr.sequence = env->sequence;
    tr.nonce = env->nonce;
    tr.payload_len = (uint64_t)env->payload_len;
    tr.is_instruction = env->is_instruction;
    memcpy(tr.presented_mac, env->mac, WUBU_OS_SENDER_AUTH_MAC_BYTES);
    if (env->payload_len > 0u) {
        sa_sha256(env->payload, env->payload_len, tr.payload_sha256);
    } else {
        static const uint8_t empty = 0u;
        sa_sha256(&empty, 0u, tr.payload_sha256);
    }

    WuBuOSSenderAuthSender *sender = sa_find_sender(auth, env->sender_id);
    tr.prior_last_sequence = sender ? sender->last_sequence : 0u;

    WuBuOSSenderAuthDecision decision = WUBU_OS_SENDER_AUTH_ACCEPT;
    bool authenticated = false;

    if (env->payload_len > (size_t)auth->cfg.max_payload_bytes) {
        decision = WUBU_OS_SENDER_AUTH_REJECT_BOUNDS;
    } else if (!sender) {
        decision = WUBU_OS_SENDER_AUTH_REJECT_UNKNOWN_SENDER;
    } else if (env->key_id != sender->key_id) {
        decision = WUBU_OS_SENDER_AUTH_REJECT_KEY_MISMATCH;
    } else if (auth->cfg.require_recipient_match &&
               env->recipient_id != auth->cfg.local_recipient_id) {
        decision = WUBU_OS_SENDER_AUTH_REJECT_RECIPIENT;
    } else {
        uint8_t expected[WUBU_OS_SENDER_AUTH_MAC_BYTES];
        sa_compute_mac(sender->key, sender->key_len, env, expected);
        memcpy(tr.expected_mac, expected, WUBU_OS_SENDER_AUTH_MAC_BYTES);
        authenticated = sa_constant_time_equal(
            expected, env->mac, WUBU_OS_SENDER_AUTH_MAC_BYTES);
        if (!authenticated) {
            decision = WUBU_OS_SENDER_AUTH_REJECT_BAD_MAC;
        } else if (auth->cfg.require_monotonic_sequence &&
                   env->sequence <= sender->last_sequence) {
            decision = WUBU_OS_SENDER_AUTH_REJECT_REPLAY_SEQUENCE;
        } else if (sa_nonce_seen(sender, env->nonce)) {
            decision = WUBU_OS_SENDER_AUTH_REJECT_REPLAY_NONCE;
        }
    }

    bool accepted = (decision == WUBU_OS_SENDER_AUTH_ACCEPT);
    tr.decision = (uint32_t)decision;
    tr.accepted = accepted;
    tr.authenticated = authenticated;
    tr.instruction_accepted = accepted && env->is_instruction;

    if (accepted) {
        if (env->sequence > sender->last_sequence) {
            sender->last_sequence = env->sequence;
        }
        sa_nonce_insert(sender, env->nonce);
        sender->accepted++;
        auth->accepted++;
        if (env->is_instruction) auth->instructions_accepted++;
        if (out_payload && env->payload_len > 0u) {
            memcpy(out_payload, env->payload, env->payload_len);
        }
        if (out_payload_len) *out_payload_len = env->payload_len;
    } else {
        if (sender) sender->rejected++;
        auth->rejected++;
        if (decision == WUBU_OS_SENDER_AUTH_REJECT_UNKNOWN_SENDER ||
            decision == WUBU_OS_SENDER_AUTH_REJECT_KEY_MISMATCH ||
            decision == WUBU_OS_SENDER_AUTH_REJECT_BAD_MAC) {
            auth->forged_sender_rejected++;
            auth->unauthenticated_rejected++;
        }
        if (decision == WUBU_OS_SENDER_AUTH_REJECT_REPLAY_SEQUENCE ||
            decision == WUBU_OS_SENDER_AUTH_REJECT_REPLAY_NONCE) {
            auth->replayed_rejected++;
        }
        if (env->is_instruction) {
            auth->unauthenticated_instruction_rejected++;
        }
    }
    auth->decisions++;

    sa_trace_append(auth, &tr);
    if (out_trace) *out_trace = tr;
    return accepted ? WUBU_OS_SENDER_AUTH_OK : WUBU_OS_SENDER_AUTH_EREJECT;
}

size_t wubu_os_sender_auth_trace_count(const WuBuOSSenderAuth *auth)
{
    if (!auth) return 0u;
    return auth->trace_count;
}

const WuBuOSSenderAuthTrace *wubu_os_sender_auth_trace_at(
    const WuBuOSSenderAuth *auth, size_t chronological_index)
{
    if (!auth || auth->cfg.trace_capacity == 0u) return NULL;
    if (chronological_index >= auth->trace_count) return NULL;
    size_t cap = (size_t)auth->cfg.trace_capacity;
    size_t start = (auth->trace_count < cap) ? 0u : auth->trace_next;
    size_t slot = (start + chronological_index) % cap;
    return &auth->trace[slot];
}

int wubu_os_sender_auth_trace_digest(
    const WuBuOSSenderAuth *auth,
    uint8_t out[WUBU_OS_SENDER_AUTH_DIGEST_BYTES])
{
    if (!auth || !out) return WUBU_OS_SENDER_AUTH_EINVAL;
    if (!auth->trace_digest_active) {
        static const uint8_t empty = 0u;
        sa_sha256(&empty, 0u, out);
        return WUBU_OS_SENDER_AUTH_OK;
    }
    memcpy(out, auth->trace_digest, WUBU_OS_SENDER_AUTH_DIGEST_BYTES);
    return WUBU_OS_SENDER_AUTH_OK;
}

int wubu_os_sender_auth_trace_to_json(const WuBuOSSenderAuthTrace *trace,
                                      char *buf, size_t cap)
{
    if (!trace || !buf || cap == 0u) return WUBU_OS_SENDER_AUTH_EINVAL;
    char payload_hex[WUBU_OS_SENDER_AUTH_DIGEST_BYTES * 2u + 1u];
    char expected_hex[WUBU_OS_SENDER_AUTH_MAC_BYTES * 2u + 1u];
    char presented_hex[WUBU_OS_SENDER_AUTH_MAC_BYTES * 2u + 1u];
    sa_hex(trace->payload_sha256, WUBU_OS_SENDER_AUTH_DIGEST_BYTES,
           payload_hex, sizeof(payload_hex));
    sa_hex(trace->expected_mac, WUBU_OS_SENDER_AUTH_MAC_BYTES,
           expected_hex, sizeof(expected_hex));
    sa_hex(trace->presented_mac, WUBU_OS_SENDER_AUTH_MAC_BYTES,
           presented_hex, sizeof(presented_hex));

    int n = snprintf(
        buf, cap,
        "{\"index\":%" PRIu64 ",\"decision\":\"%s\",\"accepted\":%s,"
        "\"authenticated\":%s,\"instruction\":%s,"
        "\"instruction_accepted\":%s,\"sender_id\":%" PRIu32 ","
        "\"recipient_id\":%" PRIu32 ",\"key_id\":%" PRIu32 ","
        "\"sequence\":%" PRIu64 ",\"nonce\":%" PRIu64 ","
        "\"payload_len\":%" PRIu64 ",\"prior_last_sequence\":%" PRIu64 ","
        "\"payload_sha256\":\"%s\",\"expected_mac\":\"%s\","
        "\"presented_mac\":\"%s\"}",
        trace->index, sa_decision_name(trace->decision),
        trace->accepted ? "true" : "false",
        trace->authenticated ? "true" : "false",
        trace->is_instruction ? "true" : "false",
        trace->instruction_accepted ? "true" : "false",
        trace->sender_id, trace->recipient_id, trace->key_id,
        trace->sequence, trace->nonce, trace->payload_len,
        trace->prior_last_sequence, payload_hex, expected_hex,
        presented_hex);
    if (n < 0 || (size_t)n >= cap) return WUBU_OS_SENDER_AUTH_EBOUND;
    return WUBU_OS_SENDER_AUTH_OK;
}

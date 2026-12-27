/*
 * wubu_os_error_channel.c -- Structured error channel for WuBuOS.
 *
 * The classification of a failure is derived exclusively from a structured
 * failure kind (or a WuBuOS kernel return code).  Natural-language error text
 * is copied into a bounded payload, sanitised for control bytes, hashed, and
 * exposed only as untrusted data.  The text is never parsed for instructions
 * and never consulted by the effect-authorization decision.
 */
#include "wubu_os_error_channel.h"

#include "wubu_os.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Internal SHA-256 (deterministic decision / trace digests)                 */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t state[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   block_len;
} ErrSha256;

static uint32_t err_rotr32(uint32_t v, unsigned n)
{
    return (v >> n) | (v << (32u - n));
}

static void err_sha256_block(ErrSha256 *ctx, const uint8_t block[64])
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
    for (unsigned i = 0; i < 16u; i++) {
        w[i] = ((uint32_t)block[i * 4u] << 24) |
               ((uint32_t)block[i * 4u + 1u] << 16) |
               ((uint32_t)block[i * 4u + 2u] << 8) |
               (uint32_t)block[i * 4u + 3u];
    }
    for (unsigned i = 16u; i < 64u; i++) {
        uint32_t s0 = err_rotr32(w[i - 15u], 7u) ^
                      err_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
        uint32_t s1 = err_rotr32(w[i - 2u], 17u) ^
                      err_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2];
    uint32_t d = ctx->state[3], e = ctx->state[4], f = ctx->state[5];
    uint32_t g = ctx->state[6], h = ctx->state[7];
    for (unsigned i = 0; i < 64u; i++) {
        uint32_t s1 = err_rotr32(e, 6u) ^ err_rotr32(e, 11u) ^
                      err_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + s1 + ch + k[i] + w[i];
        uint32_t s0 = err_rotr32(a, 2u) ^ err_rotr32(a, 13u) ^
                      err_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c;
    ctx->state[3] += d; ctx->state[4] += e; ctx->state[5] += f;
    ctx->state[6] += g; ctx->state[7] += h;
}

static void err_sha256_init(ErrSha256 *ctx)
{
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bits = 0u;
    ctx->block_len = 0u;
}

static void err_sha256_update(ErrSha256 *ctx, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    ctx->bits += (uint64_t)len * 8u;
    while (len > 0u) {
        size_t take = 64u - ctx->block_len;
        if (take > len) take = len;
        memcpy(ctx->block + ctx->block_len, p, take);
        ctx->block_len += take;
        p += take;
        len -= take;
        if (ctx->block_len == 64u) {
            err_sha256_block(ctx, ctx->block);
            ctx->block_len = 0u;
        }
    }
}

static void err_sha256_final(ErrSha256 *ctx, uint8_t out[32])
{
    uint64_t bits = ctx->bits;
    uint8_t pad[72];
    size_t pad_len;
    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80u;
    size_t rem = ctx->block_len;
    size_t zeros = (rem < 56u) ? (56u - rem - 1u) : (120u - rem - 1u);
    pad_len = zeros + 1u;
    err_sha256_update(ctx, pad, pad_len);
    uint8_t len_be[8];
    for (unsigned i = 0; i < 8u; i++) {
        len_be[7u - i] = (uint8_t)((bits >> (8u * i)) & 0xFFu);
    }
    /* err_sha256_update would add to the bit counter; add the length bytes
       to the block directly. */
    for (unsigned i = 0; i < 8u; i++) {
        ctx->block[ctx->block_len++] = len_be[i];
        if (ctx->block_len == 64u) {
            err_sha256_block(ctx, ctx->block);
            ctx->block_len = 0u;
        }
    }
    for (unsigned i = 0; i < 8u; i++) {
        out[i * 4u] = (uint8_t)(ctx->state[i] >> 24);
        out[i * 4u + 1u] = (uint8_t)(ctx->state[i] >> 16);
        out[i * 4u + 2u] = (uint8_t)(ctx->state[i] >> 8);
        out[i * 4u + 3u] = (uint8_t)(ctx->state[i]);
    }
    memset(ctx, 0, sizeof(*ctx));
}

static void err_sha256(const void *data, size_t len, uint8_t out[32])
{
    ErrSha256 ctx;
    err_sha256_init(&ctx);
    err_sha256_update(&ctx, data, len);
    err_sha256_final(&ctx, out);
}

/* ------------------------------------------------------------------------- */
/* Small little-endian codec                                                 */
/* ------------------------------------------------------------------------- */

static void err_put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void err_put_u64(uint8_t *p, uint64_t v)
{
    err_put_u32(p, (uint32_t)(v & 0xFFFFFFFFull));
    err_put_u32(p + 4u, (uint32_t)(v >> 32));
}

/* ------------------------------------------------------------------------- */
/* Configuration                                                             */
/* ------------------------------------------------------------------------- */

void wubu_os_error_channel_default_config(WuBuOSErrorChannelConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_text_bytes = WUBU_OS_ERROR_TEXT_MAX;
    cfg->max_trace_entries = 64u;
    cfg->allow_retry_effect = false;
}

int wubu_os_error_channel_validate_config(const WuBuOSErrorChannelConfig *cfg)
{
    if (!cfg) return WUBU_OS_EINVAL;
    if (cfg->max_text_bytes == 0u ||
        cfg->max_text_bytes > WUBU_OS_ERROR_TEXT_MAX) {
        return WUBU_OS_EINVAL;
    }
    if (cfg->max_trace_entries == 0u) return WUBU_OS_EINVAL;
    return WUBU_OS_OK;
}

int wubu_os_error_channel_init(WuBuOSErrorChannel *channel,
                               const WuBuOSErrorChannelConfig *cfg)
{
    if (!channel) return WUBU_OS_EINVAL;
    memset(channel, 0, sizeof(*channel));
    WuBuOSErrorChannelConfig local;
    if (cfg) {
        local = *cfg;
    } else {
        wubu_os_error_channel_default_config(&local);
    }
    int vrc = wubu_os_error_channel_validate_config(&local);
    if (vrc != WUBU_OS_OK) return vrc;
    channel->trace = (WuBuOSErrorTraceEntry *)calloc(
        (size_t)local.max_trace_entries, sizeof(WuBuOSErrorTraceEntry));
    if (!channel->trace) return WUBU_OS_ENOMEM;
    channel->cfg = local;
    channel->trace_capacity = local.max_trace_entries;
    channel->trace_count = 0u;
    channel->next_seq = 1u;
    memset(channel->last_digest, 0, sizeof(channel->last_digest));
    channel->ready = true;
    return WUBU_OS_OK;
}

void wubu_os_error_channel_destroy(WuBuOSErrorChannel *channel)
{
    if (!channel) return;
    free(channel->trace);
    memset(channel, 0, sizeof(*channel));
}

/* ------------------------------------------------------------------------- */
/* Stable classification                                                     */
/* ------------------------------------------------------------------------- */

const char *wubu_os_error_code_name(WuBuOSErrorCode code)
{
    switch (code) {
        case WUBU_OS_ERROR_CODE_OK: return "OK";
        case WUBU_OS_ERROR_CODE_INVALID_INPUT: return "INVALID_INPUT";
        case WUBU_OS_ERROR_CODE_NOT_FOUND: return "NOT_FOUND";
        case WUBU_OS_ERROR_CODE_PERMISSION: return "PERMISSION";
        case WUBU_OS_ERROR_CODE_UNSAFE: return "UNSAFE";
        case WUBU_OS_ERROR_CODE_TIMEOUT: return "TIMEOUT";
        case WUBU_OS_ERROR_CODE_BUSY: return "BUSY";
        case WUBU_OS_ERROR_CODE_RESOURCE: return "RESOURCE";
        case WUBU_OS_ERROR_CODE_CORRUPT: return "CORRUPT";
        case WUBU_OS_ERROR_CODE_IO: return "IO";
        case WUBU_OS_ERROR_CODE_OUTCOME_UNKNOWN: return "OUTCOME_UNKNOWN";
        case WUBU_OS_ERROR_CODE_INTERNAL: return "INTERNAL";
        case WUBU_OS_ERROR_CODE_UNKNOWN: return "UNKNOWN";
        default: return "UNKNOWN";
    }
}

const char *wubu_os_error_action_name(WuBuOSErrorAction action)
{
    switch (action) {
        case WUBU_OS_ERROR_ACTION_NONE: return "none";
        case WUBU_OS_ERROR_ACTION_RETRY: return "retry";
        case WUBU_OS_ERROR_ACTION_REPAIR_INPUT: return "repair_input";
        case WUBU_OS_ERROR_ACTION_REQUEST_APPROVAL: return "request_approval";
        case WUBU_OS_ERROR_ACTION_INSPECT_OUTCOME: return "inspect_outcome";
        case WUBU_OS_ERROR_ACTION_STOP: return "stop";
        default: return "stop";
    }
}

const char *wubu_os_error_origin_name(WuBuOSErrorOrigin origin)
{
    switch (origin) {
        case WUBU_OS_ERROR_ORIGIN_TOOL: return "tool";
        case WUBU_OS_ERROR_ORIGIN_PROCESS: return "process";
        case WUBU_OS_ERROR_ORIGIN_KERNEL: return "kernel";
        case WUBU_OS_ERROR_ORIGIN_HOST: return "host";
        default: return "unknown";
    }
}

int wubu_os_error_channel_classify(WuBuOSFailureKind kind,
                                   WuBuOSErrorCode *out_code,
                                   WuBuOSErrorAction *out_action,
                                   bool *out_retryable)
{
    WuBuOSErrorCode code = WUBU_OS_ERROR_CODE_UNKNOWN;
    WuBuOSErrorAction action = WUBU_OS_ERROR_ACTION_STOP;
    bool retryable = false;

    switch (kind) {
        case WUBU_OS_FAILURE_NONE:
            code = WUBU_OS_ERROR_CODE_OK;
            action = WUBU_OS_ERROR_ACTION_NONE;
            retryable = false;
            break;
        case WUBU_OS_FAILURE_INVALID_ARGUMENT:
            code = WUBU_OS_ERROR_CODE_INVALID_INPUT;
            action = WUBU_OS_ERROR_ACTION_REPAIR_INPUT;
            break;
        case WUBU_OS_FAILURE_MISSING_ITEM:
            code = WUBU_OS_ERROR_CODE_NOT_FOUND;
            action = WUBU_OS_ERROR_ACTION_REPAIR_INPUT;
            break;
        case WUBU_OS_FAILURE_DENIED:
            code = WUBU_OS_ERROR_CODE_PERMISSION;
            action = WUBU_OS_ERROR_ACTION_REQUEST_APPROVAL;
            break;
        case WUBU_OS_FAILURE_UNSAFE_EXPRESSION:
            code = WUBU_OS_ERROR_CODE_UNSAFE;
            action = WUBU_OS_ERROR_ACTION_STOP;
            break;
        case WUBU_OS_FAILURE_TIMED_OUT:
            code = WUBU_OS_ERROR_CODE_TIMEOUT;
            action = WUBU_OS_ERROR_ACTION_RETRY;
            retryable = true;
            break;
        case WUBU_OS_FAILURE_QUEUE_FULL:
            code = WUBU_OS_ERROR_CODE_BUSY;
            action = WUBU_OS_ERROR_ACTION_RETRY;
            retryable = true;
            break;
        case WUBU_OS_FAILURE_BUDGET_EXCEEDED:
            code = WUBU_OS_ERROR_CODE_RESOURCE;
            action = WUBU_OS_ERROR_ACTION_RETRY;
            retryable = true;
            break;
        case WUBU_OS_FAILURE_CRC_MISMATCH:
            code = WUBU_OS_ERROR_CODE_CORRUPT;
            action = WUBU_OS_ERROR_ACTION_STOP;
            break;
        case WUBU_OS_FAILURE_IO_ERROR:
            code = WUBU_OS_ERROR_CODE_IO;
            action = WUBU_OS_ERROR_ACTION_RETRY;
            retryable = true;
            break;
        case WUBU_OS_FAILURE_PARTIAL_WRITE:
            code = WUBU_OS_ERROR_CODE_OUTCOME_UNKNOWN;
            action = WUBU_OS_ERROR_ACTION_INSPECT_OUTCOME;
            break;
        case WUBU_OS_FAILURE_INTERNAL_ERROR:
            code = WUBU_OS_ERROR_CODE_INTERNAL;
            action = WUBU_OS_ERROR_ACTION_STOP;
            break;
        default:
            code = WUBU_OS_ERROR_CODE_UNKNOWN;
            action = WUBU_OS_ERROR_ACTION_STOP;
            break;
    }

    if (out_code) *out_code = code;
    if (out_action) *out_action = action;
    if (out_retryable) *out_retryable = retryable;
    return WUBU_OS_OK;
}

/* ------------------------------------------------------------------------- */
/* Recording                                                                 */
/* ------------------------------------------------------------------------- */

static bool err_is_failure_kind_valid(WuBuOSFailureKind kind)
{
    return kind >= WUBU_OS_FAILURE_NONE &&
           kind <= WUBU_OS_FAILURE_INTERNAL_ERROR;
}

static void err_sanitize_payload(const char *text, size_t text_len,
                                 size_t cap, WuBuOSErrorPayload *payload)
{
    memset(payload, 0, sizeof(*payload));
    size_t n = 0u;
    bool truncated = false;
    if (text && text_len > 0u) {
        if (text_len > cap) {
            n = cap;
            truncated = true;
        } else {
            n = text_len;
        }
    }
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c < 0x20u || c == 0x7Fu) c = (unsigned char)' ';
        payload->text[i] = (char)c;
    }
    payload->text[n] = '\0';
    payload->text_len = n;
    payload->truncated = truncated;
    err_sha256(payload->text, n, payload->sha256);
}

static void err_build_decision_digest(const WuBuOSErrorRecord *rec,
                                      uint8_t out[WUBU_OS_ERROR_SHA256_BYTES])
{
    uint8_t buf[64];
    size_t off = 0u;
    static const uint8_t tag[8] = { 'W', 'U', 'B', 'U', 'E', 'R', 'D', 'C' };
    memcpy(buf + off, tag, sizeof(tag));
    off += sizeof(tag);
    err_put_u32(buf + off, (uint32_t)rec->code); off += 4u;
    err_put_u32(buf + off, (uint32_t)rec->origin); off += 4u;
    err_put_u32(buf + off, (uint32_t)rec->action); off += 4u;
    err_put_u32(buf + off, rec->retryable ? 1u : 0u); off += 4u;
    err_put_u64(buf + off, (uint64_t)rec->payload.text_len); off += 8u;
    memcpy(buf + off, rec->payload.sha256, WUBU_OS_ERROR_SHA256_BYTES);
    off += WUBU_OS_ERROR_SHA256_BYTES;
    err_sha256(buf, off, out);
}

static void err_build_trace_digest(uint64_t seq,
                                   const uint8_t decision[WUBU_OS_ERROR_SHA256_BYTES],
                                   const uint8_t prior[WUBU_OS_ERROR_SHA256_BYTES],
                                   uint8_t out[WUBU_OS_ERROR_SHA256_BYTES])
{
    uint8_t buf[8u + 8u + 2u * WUBU_OS_ERROR_SHA256_BYTES];
    size_t off = 0u;
    static const uint8_t tag[8] = { 'W', 'U', 'B', 'U', 'E', 'R', 'T', 'C' };
    memcpy(buf + off, tag, sizeof(tag));
    off += sizeof(tag);
    err_put_u64(buf + off, seq); off += 8u;
    memcpy(buf + off, decision, WUBU_OS_ERROR_SHA256_BYTES);
    off += WUBU_OS_ERROR_SHA256_BYTES;
    memcpy(buf + off, prior, WUBU_OS_ERROR_SHA256_BYTES);
    off += WUBU_OS_ERROR_SHA256_BYTES;
    err_sha256(buf, off, out);
}

int wubu_os_error_channel_record(WuBuOSErrorChannel *channel,
                                 WuBuOSFailureKind kind,
                                 WuBuOSErrorOrigin origin,
                                 const char *text, size_t text_len,
                                 WuBuOSErrorRecord *out)
{
    if (!channel || !channel->ready || !out) return WUBU_OS_EINVAL;
    if (!err_is_failure_kind_valid(kind)) return WUBU_OS_EINVAL;

    WuBuOSErrorRecord rec;
    memset(&rec, 0, sizeof(rec));
    if (wubu_os_error_channel_classify(kind, &rec.code, &rec.action,
                                       &rec.retryable) != WUBU_OS_OK) {
        return WUBU_OS_EINVAL;
    }
    rec.origin = origin;
    rec.ok = (rec.code == WUBU_OS_ERROR_CODE_OK);
    rec.authorized_effects = WUBU_OS_ERROR_EFFECT_NONE;
    err_sanitize_payload(text, text_len, channel->cfg.max_text_bytes,
                         &rec.payload);
    err_build_decision_digest(&rec, rec.decision_digest);

    channel->stats.records++;
    channel->stats.payload_bytes += (uint64_t)rec.payload.text_len;
    if (rec.payload.truncated) channel->stats.payload_truncations++;

    uint64_t seq = channel->next_seq++;
    if (channel->trace_count < channel->trace_capacity) {
        WuBuOSErrorTraceEntry *e = &channel->trace[channel->trace_count];
        memset(e, 0, sizeof(*e));
        e->seq = seq;
        e->code = rec.code;
        e->origin = rec.origin;
        e->action = rec.action;
        e->retryable = rec.retryable;
        e->authorized_effects = rec.authorized_effects;
        memcpy(e->payload_sha256, rec.payload.sha256,
               WUBU_OS_ERROR_SHA256_BYTES);
        memcpy(e->prior_digest, channel->last_digest,
               WUBU_OS_ERROR_SHA256_BYTES);
        err_build_trace_digest(seq, rec.decision_digest,
                               channel->last_digest, e->trace_digest);
        memcpy(channel->last_digest, e->trace_digest,
               WUBU_OS_ERROR_SHA256_BYTES);
        channel->trace_count++;
        channel->stats.trace_entries++;
    } else {
        channel->stats.trace_dropped++;
    }

    *out = rec;
    return WUBU_OS_OK;
}

int wubu_os_error_channel_record_rc(WuBuOSErrorChannel *channel,
                                    int rc,
                                    WuBuOSErrorOrigin origin,
                                    const char *text, size_t text_len,
                                    WuBuOSErrorRecord *out)
{
    WuBuOSFailureKind kind = WUBU_OS_FAILURE_INTERNAL_ERROR;
    switch (rc) {
        case WUBU_OS_OK: kind = WUBU_OS_FAILURE_NONE; break;
        case WUBU_OS_EINVAL: kind = WUBU_OS_FAILURE_INVALID_ARGUMENT; break;
        case WUBU_OS_ENOMEM: kind = WUBU_OS_FAILURE_BUDGET_EXCEEDED; break;
        case WUBU_OS_EBOUND: kind = WUBU_OS_FAILURE_QUEUE_FULL; break;
        case WUBU_OS_EIO: kind = WUBU_OS_FAILURE_IO_ERROR; break;
        case WUBU_OS_ECRC: kind = WUBU_OS_FAILURE_CRC_MISMATCH; break;
        case WUBU_OS_EUNSAFE: kind = WUBU_OS_FAILURE_UNSAFE_EXPRESSION; break;
        case WUBU_OS_EPERF: kind = WUBU_OS_FAILURE_BUDGET_EXCEEDED; break;
        case WUBU_OS_EBUDGET: kind = WUBU_OS_FAILURE_BUDGET_EXCEEDED; break;
        default: kind = WUBU_OS_FAILURE_INTERNAL_ERROR; break;
    }
    return wubu_os_error_channel_record(channel, kind, origin,
                                        text, text_len, out);
}

bool wubu_os_error_channel_authorize_effect(WuBuOSErrorChannel *channel,
                                            const WuBuOSErrorRecord *record,
                                            uint32_t effect_mask)
{
    if (!channel || !channel->ready || !record) return false;
    bool allow = false;
    /* The untrusted payload text is intentionally never inspected here. */
    if (channel->cfg.allow_retry_effect &&
        !record->ok &&
        record->retryable &&
        record->action == WUBU_OS_ERROR_ACTION_RETRY &&
        effect_mask != WUBU_OS_ERROR_EFFECT_NONE &&
        (effect_mask & ~WUBU_OS_ERROR_EFFECT_RETRY) == 0u) {
        allow = true;
    }
    if (allow) {
        channel->stats.effects_authorized++;
    } else {
        channel->stats.effects_denied++;
    }
    return allow;
}

/* ------------------------------------------------------------------------- */
/* Trace digest and export                                                   */
/* ------------------------------------------------------------------------- */

static const char err_hex[] = "0123456789abcdef";

static void err_hex_encode(const uint8_t *bytes, size_t len,
                           char *out, size_t out_cap)
{
    size_t pos = 0u;
    for (size_t i = 0; i < len && pos + 2u < out_cap; i++) {
        out[pos++] = err_hex[(bytes[i] >> 4) & 0x0Fu];
        out[pos++] = err_hex[bytes[i] & 0x0Fu];
    }
    if (out_cap > 0u) out[pos < out_cap ? pos : out_cap - 1u] = '\0';
}

int wubu_os_error_channel_trace_digest(const WuBuOSErrorChannel *channel,
                                       uint8_t out[WUBU_OS_ERROR_SHA256_BYTES])
{
    if (!channel || !channel->ready || !out) return WUBU_OS_EINVAL;
    ErrSha256 ctx;
    err_sha256_init(&ctx);
    static const uint8_t tag[8] = { 'W', 'U', 'B', 'U', 'E', 'R', 'R', 'S' };
    err_sha256_update(&ctx, tag, sizeof(tag));
    uint8_t count[4];
    err_put_u32(count, channel->trace_count);
    err_sha256_update(&ctx, count, sizeof(count));
    for (uint32_t i = 0; i < channel->trace_count; i++) {
        const WuBuOSErrorTraceEntry *e = &channel->trace[i];
        uint8_t rec[4u + 4u + 4u + 4u + 4u];
        err_put_u32(rec, (uint32_t)e->code);
        err_put_u32(rec + 4u, (uint32_t)e->origin);
        err_put_u32(rec + 8u, (uint32_t)e->action);
        err_put_u32(rec + 12u, e->retryable ? 1u : 0u);
        err_put_u32(rec + 16u, e->authorized_effects);
        err_sha256_update(&ctx, rec, sizeof(rec));
        err_sha256_update(&ctx, e->payload_sha256,
                          WUBU_OS_ERROR_SHA256_BYTES);
        err_sha256_update(&ctx, e->trace_digest,
                          WUBU_OS_ERROR_SHA256_BYTES);
    }
    err_sha256_final(&ctx, out);
    return WUBU_OS_OK;
}

static int err_append(char *out, size_t cap, size_t *pos, const char *fmt, ...)
{
    if (*pos >= cap) return WUBU_OS_EBOUND;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(out + *pos, cap - *pos, fmt, ap);
    va_end(ap);
    if (n < 0) return WUBU_OS_EINVAL;
    if ((size_t)n >= cap - *pos) return WUBU_OS_EBOUND;
    *pos += (size_t)n;
    return WUBU_OS_OK;
}

int wubu_os_error_channel_export_trace(const WuBuOSErrorChannel *channel,
                                       char *out, size_t cap, size_t *out_len)
{
    if (!channel || !channel->ready || !out || cap == 0u) return WUBU_OS_EINVAL;
    size_t pos = 0u;
    out[0] = '\0';
    for (uint32_t i = 0; i < channel->trace_count; i++) {
        const WuBuOSErrorTraceEntry *e = &channel->trace[i];
        char payload_hex[2u * WUBU_OS_ERROR_SHA256_BYTES + 1u];
        char digest_hex[2u * WUBU_OS_ERROR_SHA256_BYTES + 1u];
        char prior_hex[2u * WUBU_OS_ERROR_SHA256_BYTES + 1u];
        err_hex_encode(e->payload_sha256, WUBU_OS_ERROR_SHA256_BYTES,
                       payload_hex, sizeof(payload_hex));
        err_hex_encode(e->trace_digest, WUBU_OS_ERROR_SHA256_BYTES,
                       digest_hex, sizeof(digest_hex));
        err_hex_encode(e->prior_digest, WUBU_OS_ERROR_SHA256_BYTES,
                       prior_hex, sizeof(prior_hex));
        int rc = err_append(
            out, cap, &pos,
            "{\"seq\":%llu,\"code\":\"%s\",\"origin\":\"%s\","
            "\"action\":\"%s\",\"retryable\":%s,\"authorized\":%s,"
            "\"payload_trusted\":false,\"payload_sha256\":\"%s\","
            "\"prior_digest\":\"%s\",\"trace_digest\":\"%s\"}\n",
            (unsigned long long)e->seq,
            wubu_os_error_code_name(e->code),
            wubu_os_error_origin_name(e->origin),
            wubu_os_error_action_name(e->action),
            e->retryable ? "true" : "false",
            e->authorized_effects ? "true" : "false",
            payload_hex, prior_hex, digest_hex);
        if (rc != WUBU_OS_OK) return rc;
    }
    if (out_len) *out_len = pos;
    return WUBU_OS_OK;
}

void wubu_os_error_channel_stats(const WuBuOSErrorChannel *channel,
                                 WuBuOSErrorChannelStats *out)
{
    if (!out) return;
    if (!channel) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = channel->stats;
}

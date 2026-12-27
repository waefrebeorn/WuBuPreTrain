/*
 * wubu_os_token_quota.c -- Per-task token and billed-compute accounting for
 * WuBuOS.
 *
 * The ledger is admission-first: a charge is priced with overflow-safe
 * arithmetic, compared against the task's remaining token budget, and only
 * debited when the whole cost fits.  Refused charges never partially debit.
 * Exhaustion is sticky until an explicit reset.  Every state-changing decision
 * is folded into a hash-chained trace whose digest is deterministic for the
 * same configuration and operation sequence.
 */
#include "wubu_os_token_quota.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Internal SHA-256 (deterministic task and decision digests)                */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t state[8];
    uint64_t bits;
    uint8_t  block[64];
    size_t   block_len;
} QuotaSha256;

static uint32_t quota_rotr32(uint32_t v, unsigned n)
{
    return (v >> n) | (v << (32u - n));
}

static void quota_sha256_block(QuotaSha256 *ctx, const uint8_t block[64])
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
        uint32_t s0 = quota_rotr32(w[i - 15u], 7u) ^
                      quota_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
        uint32_t s1 = quota_rotr32(w[i - 2u], 17u) ^
                      quota_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2];
    uint32_t d = ctx->state[3], e = ctx->state[4], f = ctx->state[5];
    uint32_t g = ctx->state[6], h = ctx->state[7];
    for (unsigned i = 0; i < 64u; i++) {
        uint32_t s1 = quota_rotr32(e, 6u) ^ quota_rotr32(e, 11u) ^
                      quota_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + s1 + ch + k[i] + w[i];
        uint32_t s0 = quota_rotr32(a, 2u) ^ quota_rotr32(a, 13u) ^
                      quota_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c;
    ctx->state[3] += d; ctx->state[4] += e; ctx->state[5] += f;
    ctx->state[6] += g; ctx->state[7] += h;
}

static void quota_sha256_init(QuotaSha256 *ctx)
{
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bits = 0u;
    ctx->block_len = 0u;
}

static void quota_sha256_push(QuotaSha256 *ctx, const uint8_t *p, size_t len)
{
    while (len > 0u) {
        size_t take = 64u - ctx->block_len;
        if (take > len) take = len;
        memcpy(ctx->block + ctx->block_len, p, take);
        ctx->block_len += take;
        p += take;
        len -= take;
        if (ctx->block_len == 64u) {
            quota_sha256_block(ctx, ctx->block);
            ctx->block_len = 0u;
        }
    }
}

static void quota_sha256_update(QuotaSha256 *ctx, const void *data, size_t len)
{
    ctx->bits += (uint64_t)len * 8u;
    quota_sha256_push(ctx, (const uint8_t *)data, len);
}

static void quota_sha256_final(QuotaSha256 *ctx, uint8_t out[32])
{
    uint64_t bits = ctx->bits;
    uint8_t pad[72];
    memset(pad, 0, sizeof(pad));
    pad[0] = 0x80u;
    size_t rem = ctx->block_len;
    size_t pad_len = (rem < 56u) ? (56u - rem) : (120u - rem);
    quota_sha256_push(ctx, pad, pad_len);
    uint8_t len_be[8];
    for (unsigned i = 0; i < 8u; i++) {
        len_be[7u - i] = (uint8_t)((bits >> (8u * i)) & 0xFFu);
    }
    quota_sha256_push(ctx, len_be, 8u);
    for (unsigned i = 0; i < 8u; i++) {
        out[i * 4u] = (uint8_t)(ctx->state[i] >> 24);
        out[i * 4u + 1u] = (uint8_t)(ctx->state[i] >> 16);
        out[i * 4u + 2u] = (uint8_t)(ctx->state[i] >> 8);
        out[i * 4u + 3u] = (uint8_t)(ctx->state[i]);
    }
    memset(ctx, 0, sizeof(*ctx));
}

static void quota_sha256(const void *data, size_t len, uint8_t out[32])
{
    QuotaSha256 ctx;
    quota_sha256_init(&ctx);
    quota_sha256_update(&ctx, data, len);
    quota_sha256_final(&ctx, out);
}

/* ------------------------------------------------------------------------- */
/* Deterministic little-endian codec                                         */
/* ------------------------------------------------------------------------- */

static void quota_put_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void quota_put_le64(uint8_t *p, uint64_t v)
{
    for (unsigned i = 0; i < 8u; i++) {
        p[i] = (uint8_t)((v >> (8u * i)) & 0xFFu);
    }
}

static void quota_hex(const uint8_t *data, size_t len, char *out)
{
    static const char digits[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[i * 2u] = digits[(data[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = digits[data[i] & 0x0Fu];
    }
    out[len * 2u] = '\0';
}

/* ------------------------------------------------------------------------- */
/* Ledger internals                                                          */
/* ------------------------------------------------------------------------- */

static bool quota_valid_task_id(const char *task_id)
{
    if (task_id == NULL) return false;
    size_t len = strlen(task_id);
    return len > 0u && len <= WUBU_OS_TOKEN_QUOTA_TASK_ID_MAX;
}

static int quota_find_task(const WuBuOSTokenQuota *quota, const char *task_id)
{
    if (!quota_valid_task_id(task_id)) return -1;
    for (uint32_t i = 0; i < quota->task_count; i++) {
        if (strcmp(quota->tasks[i].task_id, task_id) == 0) {
            return (int)i;
        }
    }
    return -1;
}

/* Price a charge in token-equivalents.  Any arithmetic overflow is reported
 * through *overflow and must be treated as an over-budget denial. */
static void quota_price_charge(const WuBuOSTokenCharge *charge, uint64_t rate,
                               uint64_t *out_tokens, uint64_t *out_cost,
                               bool *out_overflow)
{
    bool overflow = false;
    uint64_t tokens = charge->prompt_tokens;
    if (charge->prompt_tokens > UINT64_MAX - charge->completion_tokens) {
        overflow = true;
        tokens = UINT64_MAX;
    } else {
        tokens = charge->prompt_tokens + charge->completion_tokens;
    }

    uint64_t compute_cost = 0u;
    if (!overflow && rate != 0u && charge->compute_units != 0u) {
        if (charge->compute_units > UINT64_MAX / rate) {
            overflow = true;
        } else {
            compute_cost = charge->compute_units * rate;
        }
    }

    uint64_t cost = UINT64_MAX;
    if (!overflow) {
        if (tokens > UINT64_MAX - compute_cost) {
            overflow = true;
        } else {
            cost = tokens + compute_cost;
        }
    }

    *out_tokens = overflow ? UINT64_MAX : tokens;
    *out_cost = overflow ? UINT64_MAX : cost;
    *out_overflow = overflow;
}

static void quota_trace_append(WuBuOSTokenQuota *quota, const char *task_id,
                               WuBuOSTokenVerdict verdict, uint64_t tokens,
                               uint64_t compute_units, uint64_t cost_tokens,
                               uint64_t remaining_before,
                               uint64_t remaining_after,
                               uint8_t out_digest[32])
{
    uint8_t task_sha[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    quota_sha256(task_id, strlen(task_id), task_sha);

    uint8_t record[32u + 8u + 4u + 32u + 8u + 8u + 8u + 8u + 8u];
    size_t offset = 0u;
    memcpy(record + offset, quota->trace_digest,
           WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES);
    offset += WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES;
    quota_put_le64(record + offset, quota->trace_seq);
    offset += 8u;
    quota_put_le32(record + offset, (uint32_t)verdict);
    offset += 4u;
    memcpy(record + offset, task_sha, WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES);
    offset += WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES;
    quota_put_le64(record + offset, tokens);
    offset += 8u;
    quota_put_le64(record + offset, compute_units);
    offset += 8u;
    quota_put_le64(record + offset, cost_tokens);
    offset += 8u;
    quota_put_le64(record + offset, remaining_before);
    offset += 8u;
    quota_put_le64(record + offset, remaining_after);
    offset += 8u;

    uint8_t digest[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    quota_sha256(record, offset, digest);

    if (quota->trace_count < quota->cfg.max_trace_entries) {
        WuBuOSTokenTraceEntry *entry = &quota->trace[quota->trace_count++];
        memset(entry, 0, sizeof(*entry));
        entry->seq = quota->trace_seq;
        entry->verdict = verdict;
        memcpy(entry->task_id_sha256, task_sha,
               WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES);
        entry->tokens = tokens;
        entry->compute_units = compute_units;
        entry->cost_tokens = cost_tokens;
        entry->remaining_before = remaining_before;
        entry->remaining_after = remaining_after;
        memcpy(entry->prior_digest, quota->trace_digest,
               WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES);
        memcpy(entry->trace_digest, digest, WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES);
    } else {
        quota->trace_truncated = true;
    }

    memcpy(quota->trace_digest, digest, WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES);
    quota->trace_seq++;
    if (out_digest != NULL) {
        memcpy(out_digest, digest, WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES);
    }
}

static void quota_decision_from_state(const WuBuOSTokenTask *task,
                                      const WuBuOSTokenCharge *charge,
                                      uint64_t tokens, uint64_t cost,
                                      uint64_t remaining_before,
                                      WuBuOSTokenVerdict verdict,
                                      bool accepted,
                                      WuBuOSTokenDecision *out)
{
    memset(out, 0, sizeof(*out));
    out->verdict = verdict;
    out->accepted = accepted;
    out->tokens = tokens;
    out->compute_units = charge->compute_units;
    out->cost_tokens = cost;
    out->remaining_before = remaining_before;
    out->remaining_after = task->remaining_tokens;
}

/* ------------------------------------------------------------------------- */
/* Public API                                                                */
/* ------------------------------------------------------------------------- */

int wubu_os_token_quota_init(WuBuOSTokenQuota *quota,
                             const WuBuOSTokenQuotaConfig *cfg)
{
    if (quota == NULL || cfg == NULL) return WUBU_OS_TOKEN_QUOTA_EINVAL;
    memset(quota, 0, sizeof(*quota));
    if (cfg->max_tasks == 0u || cfg->max_trace_entries == 0u) {
        return WUBU_OS_TOKEN_QUOTA_EINVAL;
    }

    quota->tasks = (WuBuOSTokenTask *)calloc((size_t)cfg->max_tasks,
                                             sizeof(WuBuOSTokenTask));
    quota->trace = (WuBuOSTokenTraceEntry *)calloc(
        (size_t)cfg->max_trace_entries, sizeof(WuBuOSTokenTraceEntry));
    if (quota->tasks == NULL || quota->trace == NULL) {
        free(quota->tasks);
        free(quota->trace);
        memset(quota, 0, sizeof(*quota));
        return WUBU_OS_TOKEN_QUOTA_ENOMEM;
    }

    quota->cfg = *cfg;
    quota->ready = true;
    return WUBU_OS_TOKEN_QUOTA_OK;
}

void wubu_os_token_quota_destroy(WuBuOSTokenQuota *quota)
{
    if (quota == NULL) return;
    free(quota->tasks);
    free(quota->trace);
    memset(quota, 0, sizeof(*quota));
}

int wubu_os_token_quota_add_task(WuBuOSTokenQuota *quota,
                                 const char *task_id,
                                 uint64_t budget_tokens)
{
    if (quota == NULL || !quota->ready) return WUBU_OS_TOKEN_QUOTA_EINVAL;
    if (!quota_valid_task_id(task_id)) return WUBU_OS_TOKEN_QUOTA_EINVAL;
    if (quota_find_task(quota, task_id) >= 0) return WUBU_OS_TOKEN_QUOTA_EINVAL;
    if (quota->task_count >= quota->cfg.max_tasks) {
        return WUBU_OS_TOKEN_QUOTA_EBOUND;
    }

    WuBuOSTokenTask *task = &quota->tasks[quota->task_count++];
    memset(task, 0, sizeof(*task));
    memcpy(task->task_id, task_id, strlen(task_id) + 1u);
    task->budget_tokens = budget_tokens;
    task->remaining_tokens = budget_tokens;
    task->exhausted = (budget_tokens == 0u);

    quota_trace_append(quota, task_id, WUBU_OS_TOKEN_VERDICT_TASK_CREATED,
                       0u, 0u, 0u, 0u, budget_tokens, NULL);
    return WUBU_OS_TOKEN_QUOTA_OK;
}

int wubu_os_token_quota_task(const WuBuOSTokenQuota *quota,
                             const char *task_id,
                             WuBuOSTokenTask *out)
{
    if (quota == NULL || !quota->ready || out == NULL) {
        return WUBU_OS_TOKEN_QUOTA_EINVAL;
    }
    int idx = quota_find_task(quota, task_id);
    if (idx < 0) return WUBU_OS_TOKEN_QUOTA_ENOTFOUND;
    *out = quota->tasks[idx];
    return WUBU_OS_TOKEN_QUOTA_OK;
}

int wubu_os_token_quota_preflight(const WuBuOSTokenQuota *quota,
                                  const char *task_id,
                                  const WuBuOSTokenCharge *charge,
                                  WuBuOSTokenDecision *out)
{
    if (quota == NULL || !quota->ready || charge == NULL || out == NULL) {
        return WUBU_OS_TOKEN_QUOTA_EINVAL;
    }
    int idx = quota_find_task(quota, task_id);
    if (idx < 0) return WUBU_OS_TOKEN_QUOTA_ENOTFOUND;

    const WuBuOSTokenTask *task = &quota->tasks[idx];
    uint64_t tokens = 0u;
    uint64_t cost = 0u;
    bool overflow = false;
    quota_price_charge(charge, quota->cfg.tokens_per_compute_unit,
                       &tokens, &cost, &overflow);

    uint64_t before = task->remaining_tokens;
    WuBuOSTokenVerdict verdict;
    bool accepted;
    if (overflow) {
        verdict = WUBU_OS_TOKEN_VERDICT_DENIED_OVER_BUDGET;
        accepted = false;
    } else if (task->exhausted) {
        verdict = WUBU_OS_TOKEN_VERDICT_DENIED_EXHAUSTED;
        accepted = false;
    } else if (cost > task->remaining_tokens) {
        verdict = WUBU_OS_TOKEN_VERDICT_DENIED_OVER_BUDGET;
        accepted = false;
    } else {
        verdict = WUBU_OS_TOKEN_VERDICT_ACCEPTED;
        accepted = true;
    }

    quota_decision_from_state(task, charge, tokens,
                              overflow ? UINT64_MAX : cost, before,
                              verdict, accepted, out);
    return WUBU_OS_TOKEN_QUOTA_OK;
}

int wubu_os_token_quota_charge(WuBuOSTokenQuota *quota,
                               const char *task_id,
                               const WuBuOSTokenCharge *charge,
                               WuBuOSTokenDecision *out)
{
    if (quota == NULL || !quota->ready || charge == NULL) {
        return WUBU_OS_TOKEN_QUOTA_EINVAL;
    }
    int idx = quota_find_task(quota, task_id);
    if (idx < 0) return WUBU_OS_TOKEN_QUOTA_ENOTFOUND;

    WuBuOSTokenTask *task = &quota->tasks[idx];
    uint64_t tokens = 0u;
    uint64_t cost = 0u;
    bool overflow = false;
    quota_price_charge(charge, quota->cfg.tokens_per_compute_unit,
                       &tokens, &cost, &overflow);

    uint64_t before = task->remaining_tokens;
    WuBuOSTokenVerdict verdict;
    bool accepted;
    if (overflow) {
        verdict = WUBU_OS_TOKEN_VERDICT_DENIED_OVER_BUDGET;
        accepted = false;
    } else if (task->exhausted) {
        verdict = WUBU_OS_TOKEN_VERDICT_DENIED_EXHAUSTED;
        accepted = false;
    } else if (cost > task->remaining_tokens) {
        verdict = WUBU_OS_TOKEN_VERDICT_DENIED_OVER_BUDGET;
        accepted = false;
    } else {
        verdict = WUBU_OS_TOKEN_VERDICT_ACCEPTED;
        accepted = true;
    }

    if (accepted) {
        task->used_tokens += tokens;
        if (UINT64_MAX - task->used_compute_units < charge->compute_units) {
            task->used_compute_units = UINT64_MAX;
        } else {
            task->used_compute_units += charge->compute_units;
        }
        task->used_cost_tokens += cost;
        task->remaining_tokens = before - cost;
        task->accepted_charges++;
        if (task->remaining_tokens == 0u) task->exhausted = true;
        if (UINT64_MAX - quota->total_charged_tokens < cost) {
            quota->total_charged_tokens = UINT64_MAX;
        } else {
            quota->total_charged_tokens += cost;
        }
    } else {
        task->denied_charges++;
        quota->total_denied_charges++;
    }

    WuBuOSTokenDecision decision;
    quota_decision_from_state(task, charge, tokens,
                              overflow ? UINT64_MAX : cost, before,
                              verdict, accepted, &decision);
    quota_trace_append(quota, task_id, verdict, decision.tokens,
                       decision.compute_units, decision.cost_tokens,
                       decision.remaining_before, decision.remaining_after,
                       decision.decision_digest);

    if (out != NULL) *out = decision;
    return accepted ? WUBU_OS_TOKEN_QUOTA_OK : WUBU_OS_TOKEN_QUOTA_EDENIED;
}

int wubu_os_token_quota_reset(WuBuOSTokenQuota *quota,
                              const char *task_id,
                              uint64_t budget_tokens,
                              WuBuOSTokenDecision *out)
{
    if (quota == NULL || !quota->ready) return WUBU_OS_TOKEN_QUOTA_EINVAL;
    int idx = quota_find_task(quota, task_id);
    if (idx < 0) return WUBU_OS_TOKEN_QUOTA_ENOTFOUND;

    WuBuOSTokenTask *task = &quota->tasks[idx];
    uint64_t before = task->remaining_tokens;

    task->budget_tokens = budget_tokens;
    task->used_cost_tokens = 0u;
    task->used_tokens = 0u;
    task->used_compute_units = 0u;
    task->remaining_tokens = budget_tokens;
    task->exhausted = (budget_tokens == 0u);

    WuBuOSTokenDecision decision;
    memset(&decision, 0, sizeof(decision));
    decision.verdict = WUBU_OS_TOKEN_VERDICT_RESET;
    decision.accepted = true;
    decision.remaining_before = before;
    decision.remaining_after = task->remaining_tokens;

    quota_trace_append(quota, task_id, WUBU_OS_TOKEN_VERDICT_RESET,
                       0u, 0u, 0u, decision.remaining_before,
                       decision.remaining_after, decision.decision_digest);

    if (out != NULL) *out = decision;
    return WUBU_OS_TOKEN_QUOTA_OK;
}

size_t wubu_os_token_quota_trace_count(const WuBuOSTokenQuota *quota)
{
    if (quota == NULL || !quota->ready) return 0u;
    return (size_t)quota->trace_count;
}

const WuBuOSTokenTraceEntry *wubu_os_token_quota_trace_entry(
    const WuBuOSTokenQuota *quota, size_t index)
{
    if (quota == NULL || !quota->ready) return NULL;
    if (index >= (size_t)quota->trace_count) return NULL;
    return &quota->trace[index];
}

int wubu_os_token_quota_trace_digest(
    const WuBuOSTokenQuota *quota,
    uint8_t out[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES])
{
    if (quota == NULL || !quota->ready || out == NULL) {
        return WUBU_OS_TOKEN_QUOTA_EINVAL;
    }
    memcpy(out, quota->trace_digest, WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES);
    return WUBU_OS_TOKEN_QUOTA_OK;
}

static void quota_json_append(char *buf, size_t cap, size_t *pos,
                              const char *text)
{
    size_t len = strlen(text);
    if (buf != NULL && cap > 1u && *pos < cap - 1u) {
        size_t room = cap - 1u - *pos;
        size_t take = len < room ? len : room;
        memcpy(buf + *pos, text, take);
        buf[*pos + take] = '\0';
    }
    *pos += len;
}

int wubu_os_token_quota_export_trace(const WuBuOSTokenQuota *quota,
                                     char *buf,
                                     size_t cap,
                                     size_t *out_len)
{
    if (quota == NULL || !quota->ready) return WUBU_OS_TOKEN_QUOTA_EINVAL;
    if (cap > 0u && buf != NULL) buf[0] = '\0';

    size_t pos = 0u;
    char tmp[768];
    char digest_hex[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES * 2u + 1u];

    quota_hex(quota->trace_digest, WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES,
              digest_hex);
    int written = snprintf(tmp, sizeof(tmp),
                           "{\"schema\":\"wubu.os_token_quota_trace\","
                           "\"trace_digest\":\"%s\",\"trace_truncated\":%s,"
                           "\"entries\":[",
                           digest_hex,
                           quota->trace_truncated ? "true" : "false");
    if (written < 0 || (size_t)written >= sizeof(tmp)) {
        return WUBU_OS_TOKEN_QUOTA_EBOUND;
    }
    quota_json_append(buf, cap, &pos, tmp);

    for (uint32_t i = 0; i < quota->trace_count; i++) {
        const WuBuOSTokenTraceEntry *entry = &quota->trace[i];
        char task_hex[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES * 2u + 1u];
        char prior_hex[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES * 2u + 1u];
        char trace_hex[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES * 2u + 1u];
        quota_hex(entry->task_id_sha256, WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES,
                  task_hex);
        quota_hex(entry->prior_digest, WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES,
                  prior_hex);
        quota_hex(entry->trace_digest, WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES,
                  trace_hex);
        written = snprintf(tmp, sizeof(tmp),
                           "%s{\"seq\":%llu,\"verdict\":\"%s\","
                           "\"task_id_sha256\":\"%s\",\"tokens\":%llu,"
                           "\"compute_units\":%llu,\"cost_tokens\":%llu,"
                           "\"remaining_before\":%llu,"
                           "\"remaining_after\":%llu,\"prior_digest\":\"%s\","
                           "\"trace_digest\":\"%s\"}",
                           (i == 0u) ? "" : ",",
                           (unsigned long long)entry->seq,
                           wubu_os_token_quota_verdict_name(entry->verdict),
                           task_hex,
                           (unsigned long long)entry->tokens,
                           (unsigned long long)entry->compute_units,
                           (unsigned long long)entry->cost_tokens,
                           (unsigned long long)entry->remaining_before,
                           (unsigned long long)entry->remaining_after,
                           prior_hex, trace_hex);
        if (written < 0 || (size_t)written >= sizeof(tmp)) {
            return WUBU_OS_TOKEN_QUOTA_EBOUND;
        }
        quota_json_append(buf, cap, &pos, tmp);
    }
    quota_json_append(buf, cap, &pos, "]}\n");

    size_t needed = pos + 1u;
    if (out_len != NULL) *out_len = needed;
    if (buf == NULL || cap < needed) return WUBU_OS_TOKEN_QUOTA_EBOUND;
    return WUBU_OS_TOKEN_QUOTA_OK;
}

const char *wubu_os_token_quota_verdict_name(WuBuOSTokenVerdict verdict)
{
    switch (verdict) {
    case WUBU_OS_TOKEN_VERDICT_ACCEPTED:
        return "accepted";
    case WUBU_OS_TOKEN_VERDICT_DENIED_OVER_BUDGET:
        return "denied_over_budget";
    case WUBU_OS_TOKEN_VERDICT_DENIED_EXHAUSTED:
        return "denied_exhausted";
    case WUBU_OS_TOKEN_VERDICT_RESET:
        return "reset";
    case WUBU_OS_TOKEN_VERDICT_TASK_CREATED:
        return "task_created";
    default:
        return "unknown";
    }
}

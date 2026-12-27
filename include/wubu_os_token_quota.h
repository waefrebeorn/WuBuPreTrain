/*
 * wubu_os_token_quota.h -- Per-task token and billed-compute accounting for
 * WuBuOS.
 *
 * A task carries a caller-supplied token budget.  Every request must be
 * preflighted before it runs; a charge whose token-equivalent cost would
 * exceed the remaining budget is refused and does not debit anything past the
 * limit.  Exhaustion is sticky: once `remaining_tokens` reaches zero the task
 * stays exhausted until the caller explicitly resets it.
 *
 * Compute is billed in token-equivalents using the caller-supplied
 * `tokens_per_compute_unit` rate.  No budget, rate, table capacity or trace
 * capacity is compiled into the module; all bounds come from
 * WuBuOSTokenQuotaConfig.
 *
 * Every accepted, denied and reset decision appends to a deterministic
 * hash-chained trace that can be exported as JSON-lines and used later as a
 * wizard-training trace.
 */
#ifndef WUBU_OS_TOKEN_QUOTA_H
#define WUBU_OS_TOKEN_QUOTA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_TOKEN_QUOTA_TASK_ID_MAX   64u
#define WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES  32u

/* Module return codes. */
#define WUBU_OS_TOKEN_QUOTA_OK        0
#define WUBU_OS_TOKEN_QUOTA_EINVAL    (-1)
#define WUBU_OS_TOKEN_QUOTA_ENOMEM    (-2)
#define WUBU_OS_TOKEN_QUOTA_EBOUND    (-3)
#define WUBU_OS_TOKEN_QUOTA_ENOTFOUND (-4)
#define WUBU_OS_TOKEN_QUOTA_EDENIED   (-5)

typedef struct {
    uint32_t max_tasks;               /* per-task table capacity (must be > 0)     */
    uint32_t max_trace_entries;       /* stored trace capacity (must be > 0)       */
    uint64_t tokens_per_compute_unit; /* token-equivalents billed per compute unit
                                         (0 bills compute at zero)                 */
} WuBuOSTokenQuotaConfig;

typedef enum {
    WUBU_OS_TOKEN_VERDICT_ACCEPTED = 0,
    WUBU_OS_TOKEN_VERDICT_DENIED_OVER_BUDGET = 1,
    WUBU_OS_TOKEN_VERDICT_DENIED_EXHAUSTED = 2,
    WUBU_OS_TOKEN_VERDICT_RESET = 3,
    WUBU_OS_TOKEN_VERDICT_TASK_CREATED = 4
} WuBuOSTokenVerdict;

typedef struct {
    uint64_t prompt_tokens;
    uint64_t completion_tokens;
    uint64_t compute_units;
} WuBuOSTokenCharge;

typedef struct {
    char     task_id[WUBU_OS_TOKEN_QUOTA_TASK_ID_MAX + 1u];
    uint64_t budget_tokens;
    uint64_t used_cost_tokens;     /* tokens + billed compute, in token-equivalents */
    uint64_t used_tokens;          /* prompt + completion tokens only               */
    uint64_t used_compute_units;   /* raw compute units charged                     */
    uint64_t remaining_tokens;
    uint64_t accepted_charges;
    uint64_t denied_charges;
    bool     exhausted;
} WuBuOSTokenTask;

typedef struct {
    WuBuOSTokenVerdict verdict;
    bool     accepted;
    uint64_t tokens;
    uint64_t compute_units;
    uint64_t cost_tokens;
    uint64_t remaining_before;
    uint64_t remaining_after;
    uint8_t  decision_digest[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
} WuBuOSTokenDecision;

typedef struct {
    uint64_t           seq;
    WuBuOSTokenVerdict verdict;
    uint8_t            task_id_sha256[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    uint64_t           tokens;
    uint64_t           compute_units;
    uint64_t           cost_tokens;
    uint64_t           remaining_before;
    uint64_t           remaining_after;
    uint8_t            prior_digest[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    uint8_t            trace_digest[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
} WuBuOSTokenTraceEntry;

typedef struct {
    WuBuOSTokenQuotaConfig cfg;
    WuBuOSTokenTask        *tasks;
    WuBuOSTokenTraceEntry  *trace;
    uint32_t                task_count;
    uint32_t                trace_count;
    uint64_t                trace_seq;
    uint8_t                 trace_digest[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES];
    uint64_t                total_charged_tokens;
    uint64_t                total_denied_charges;
    bool                    trace_truncated;
    bool                    ready;
} WuBuOSTokenQuota;

int  wubu_os_token_quota_init(WuBuOSTokenQuota *quota,
                              const WuBuOSTokenQuotaConfig *cfg);
void wubu_os_token_quota_destroy(WuBuOSTokenQuota *quota);

int  wubu_os_token_quota_add_task(WuBuOSTokenQuota *quota,
                                  const char *task_id,
                                  uint64_t budget_tokens);
int  wubu_os_token_quota_task(const WuBuOSTokenQuota *quota,
                              const char *task_id,
                              WuBuOSTokenTask *out);

/* Preflight without mutating quota, task, trace or counters. */
int  wubu_os_token_quota_preflight(const WuBuOSTokenQuota *quota,
                                   const char *task_id,
                                   const WuBuOSTokenCharge *charge,
                                   WuBuOSTokenDecision *out);

/* Charge a bounded, preflighted request. Returns WUBU_OS_TOKEN_QUOTA_OK when
 * accepted and WUBU_OS_TOKEN_QUOTA_EDENIED when refused (out is populated in
 * both cases).  A refused charge never debits the task. */
int  wubu_os_token_quota_charge(WuBuOSTokenQuota *quota,
                                const char *task_id,
                                const WuBuOSTokenCharge *charge,
                                WuBuOSTokenDecision *out);

/* Clear usage and exhaustion and install the caller-supplied budget. */
int  wubu_os_token_quota_reset(WuBuOSTokenQuota *quota,
                               const char *task_id,
                               uint64_t budget_tokens,
                               WuBuOSTokenDecision *out);

size_t wubu_os_token_quota_trace_count(const WuBuOSTokenQuota *quota);
const WuBuOSTokenTraceEntry *wubu_os_token_quota_trace_entry(
    const WuBuOSTokenQuota *quota, size_t index);
int  wubu_os_token_quota_trace_digest(
    const WuBuOSTokenQuota *quota,
    uint8_t out[WUBU_OS_TOKEN_QUOTA_DIGEST_BYTES]);

/* Emit the stored trace as deterministic JSON-lines.  Task identifiers are
 * represented by SHA-256 only.  Returns 0 on success, EBOUND if `cap` is too
 * small, in which case `*out_len` receives the required byte count. */
int  wubu_os_token_quota_export_trace(const WuBuOSTokenQuota *quota,
                                      char *buf,
                                      size_t cap,
                                      size_t *out_len);

const char *wubu_os_token_quota_verdict_name(WuBuOSTokenVerdict verdict);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_TOKEN_QUOTA_H */

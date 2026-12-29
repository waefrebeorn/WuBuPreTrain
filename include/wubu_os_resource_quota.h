/*
 * wubu_os_resource_quota.h -- Non-token resource accounting quotas for
 *                             wubuos tasks (child processes, wall-clock time,
 *                             bytes written, output bytes).
 *
 * A task carries caller-supplied budgets for four non-token resources.  Every
 * charge is checked against the remaining budget before anything is debited:
 * a request that would exceed any budget is refused atomically (no partial
 * debit), and the exhausted resource stays refused until an explicit
 * per-task reset.  Decisions are recorded in an ordered, chained trace that
 * is deterministic across runs and usable later as a wizard-training signal.
 *
 * This layer does not implement the per-task token quota, the scalar effect
 * quota inside capability delegation, or any descriptor table; those live in
 * their own modules.  Nothing is compiled into the module: capacities, trace
 * sizes, journal target and every budget are supplied by the caller.
 */
#ifndef WUBU_OS_RESOURCE_QUOTA_H
#define WUBU_OS_RESOURCE_QUOTA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_RESOURCE_QUOTA_PATH_MAX 512u

/* Quota-layer status codes (negative, disjoint from other WuBuOS layers). */
#define WUBU_OS_RESOURCE_QUOTA_OK       0
#define WUBU_OS_RESOURCE_QUOTA_EINVAL   (-35)
#define WUBU_OS_RESOURCE_QUOTA_ETASK    (-36)
#define WUBU_OS_RESOURCE_QUOTA_EDUP     (-37)
#define WUBU_OS_RESOURCE_QUOTA_EBOUND   (-38)
#define WUBU_OS_RESOURCE_QUOTA_EREFUSED (-39)
#define WUBU_OS_RESOURCE_QUOTA_EJOURNAL (-40)

/* A budget equal to this sentinel places no ceiling on that resource. */
#define WUBU_OS_RESOURCE_QUOTA_UNLIMITED UINT64_MAX

typedef enum {
    WUBU_OS_RESOURCE_CHILD_PROCESSES = 0, /* child processes spawned by task */
    WUBU_OS_RESOURCE_WALL_CLOCK_MS   = 1, /* wall-clock milliseconds charged */
    WUBU_OS_RESOURCE_BYTES_WRITTEN   = 2, /* bytes written to storage        */
    WUBU_OS_RESOURCE_OUTPUT_BYTES    = 3, /* bytes emitted as task output    */
    WUBU_OS_RESOURCE_KIND_COUNT      = 4
} WuBuOSResourceKind;

typedef struct {
    uint64_t child_processes;
    uint64_t wall_clock_ms;
    uint64_t bytes_written;
    uint64_t output_bytes;
} WuBuOSResourceBudgets;

typedef struct {
    uint64_t child_processes;
    uint64_t wall_clock_ms;
    uint64_t bytes_written;
    uint64_t output_bytes;
} WuBuOSResourceUsage;

/* One atomic multi-resource request; zero fields charge nothing. */
typedef struct {
    uint64_t child_processes;
    uint64_t wall_clock_ms;
    uint64_t bytes_written;
    uint64_t output_bytes;
} WuBuOSResourceRequest;

typedef struct {
    uint32_t max_tasks;       /* upper bound on concurrently open tasks    */
    uint32_t trace_capacity;  /* retained decision-trace records           */
    bool     journal_enabled; /* persist decision trace as NDJSON          */
    bool     sync_on_write;   /* fsync each decision record                */
    char     journal_path[WUBU_OS_RESOURCE_QUOTA_PATH_MAX];
} WuBuOSResourceQuotaCfg;

typedef enum {
    WUBU_OS_RESOURCE_QUOTA_VERDICT_REFUSE = 0,
    WUBU_OS_RESOURCE_QUOTA_VERDICT_ALLOW  = 1
} WuBuOSResourceQuotaVerdict;

typedef enum {
    WUBU_OS_RESOURCE_QUOTA_REASON_OK           = 0,
    WUBU_OS_RESOURCE_QUOTA_REASON_OVER_BUDGET  = 1,
    WUBU_OS_RESOURCE_QUOTA_REASON_EXHAUSTED    = 2,
    WUBU_OS_RESOURCE_QUOTA_REASON_INVALID      = 3,
    WUBU_OS_RESOURCE_QUOTA_REASON_UNKNOWN_TASK = 4
} WuBuOSResourceQuotaReason;

typedef struct {
    uint64_t seq;
    uint64_t task_id;
    uint8_t  verdict;         /* WuBuOSResourceQuotaVerdict                */
    uint8_t  reason;          /* WuBuOSResourceQuotaReason                 */
    uint8_t  over_mask;       /* bit k set if kind k would exceed budget   */
    uint8_t  exhausted_mask;  /* sticky exhaustion mask after the decision */
    uint64_t requested[WUBU_OS_RESOURCE_KIND_COUNT];
    uint64_t usage_before[WUBU_OS_RESOURCE_KIND_COUNT];
    uint64_t usage_after[WUBU_OS_RESOURCE_KIND_COUNT];
    uint64_t budgets[WUBU_OS_RESOURCE_KIND_COUNT];
    uint64_t chain_digest;    /* FNV-1a chain digest through this record   */
} WuBuOSResourceQuotaDecision;

typedef struct {
    uint64_t tasks_opened;
    uint64_t tasks_reset;
    uint64_t tasks_closed;
    uint64_t requests;
    uint64_t allowed;
    uint64_t refused;
    uint64_t over_budget_refusals;
    uint64_t exhausted_refusals;
    uint64_t invalid_requests;
    uint64_t unknown_task_requests;
    uint64_t trace_records;
    uint64_t trace_dropped;
    uint64_t journal_records;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSResourceQuotaStats;

typedef struct {
    uint64_t task_id;
    WuBuOSResourceBudgets budgets;
    WuBuOSResourceUsage usage;
    uint8_t exhausted_mask;
    bool in_use;
} WuBuOSResourceQuotaTask;

typedef struct {
    WuBuOSResourceQuotaCfg cfg;
    WuBuOSResourceQuotaTask *tasks;
    uint32_t task_cap;
    uint64_t seq;
    WuBuOSResourceQuotaDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t chain_digest;
    int journal_fd;
    WuBuOSResourceQuotaStats stats;
    bool ready;
} WuBuOSResourceQuotaEngine;

/* ==========================================================================
 * Config and engine lifecycle
 * ========================================================================== */

void wubu_os_resource_quota_default_cfg(WuBuOSResourceQuotaCfg *cfg);
int  wubu_os_resource_quota_validate_cfg(const WuBuOSResourceQuotaCfg *cfg);

int  wubu_os_resource_quota_init(WuBuOSResourceQuotaEngine *engine,
                                 const WuBuOSResourceQuotaCfg *cfg);
void wubu_os_resource_quota_destroy(WuBuOSResourceQuotaEngine *engine);

/* ==========================================================================
 * Per-task budget accounts
 * ========================================================================== */

int  wubu_os_resource_quota_task_open(WuBuOSResourceQuotaEngine *engine,
                                      uint64_t task_id,
                                      const WuBuOSResourceBudgets *budgets);
int  wubu_os_resource_quota_task_reset(WuBuOSResourceQuotaEngine *engine,
                                       uint64_t task_id);
int  wubu_os_resource_quota_task_close(WuBuOSResourceQuotaEngine *engine,
                                       uint64_t task_id);
int  wubu_os_resource_quota_task_get(const WuBuOSResourceQuotaEngine *engine,
                                     uint64_t task_id,
                                     WuBuOSResourceBudgets *budgets,
                                     WuBuOSResourceUsage *usage,
                                     uint8_t *exhausted_mask);

/* ==========================================================================
 * Charging and reporting
 * ========================================================================== */

/* Charge every non-zero field of request atomically.  Either all fields are
 * debited or none are; a refusal never mutates usage and marks the offending
 * kinds sticky-exhausted until task_reset().  When a journal is configured and
 * its write fails the decision is still applied and traced for refusals and
 * allows, and the call returns WUBU_OS_RESOURCE_QUOTA_EJOURNAL instead of
 * OK/EREFUSED so persistence failures are never silent. */
int  wubu_os_resource_quota_request(WuBuOSResourceQuotaEngine *engine,
                                    uint64_t task_id,
                                    const WuBuOSResourceRequest *request,
                                    WuBuOSResourceQuotaDecision *out);
int  wubu_os_resource_quota_charge(WuBuOSResourceQuotaEngine *engine,
                                   uint64_t task_id,
                                   WuBuOSResourceKind kind,
                                   uint64_t amount,
                                   WuBuOSResourceQuotaDecision *out);

/* Non-mutating admission check: reports whether the request would be allowed
 * against the current state without debiting, exhausting or tracing it. */
int  wubu_os_resource_quota_check(const WuBuOSResourceQuotaEngine *engine,
                                  uint64_t task_id,
                                  const WuBuOSResourceRequest *request,
                                  WuBuOSResourceQuotaDecision *out);

const WuBuOSResourceQuotaDecision *
     wubu_os_resource_quota_trace_get(const WuBuOSResourceQuotaEngine *engine,
                                      uint32_t index);
uint32_t wubu_os_resource_quota_trace_count(const WuBuOSResourceQuotaEngine *engine);
uint64_t wubu_os_resource_quota_trace_digest(const WuBuOSResourceQuotaEngine *engine);
/* One step of the trace hash chain: returns the digest through `decision`
 * given the previous chain digest.  Mirrors decision->chain_digest for every
 * traced record so callers can verify a retained trace independently. */
uint64_t wubu_os_resource_quota_chain_digest(
    uint64_t prev_digest, const WuBuOSResourceQuotaDecision *decision);
void wubu_os_resource_quota_stats(const WuBuOSResourceQuotaEngine *engine,
                                  WuBuOSResourceQuotaStats *out);

const char *wubu_os_resource_quota_reason_name(uint8_t reason);
const char *wubu_os_resource_quota_kind_name(uint32_t kind);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_RESOURCE_QUOTA_H */
/*
 * wubu_os_step_perm.h -- Stepwise least-privilege tool-permission engine for
 *                        WuBuOS (catalog WUBU-0816).
 *
 * Implements SnapClaw-style permission-flow control for tool-using agents:
 * a multi-step workflow is compiled into an immutable runtime plan of
 * step-bounded capability grants.  The controller activates only the current
 * step's grants, revokes them before the workflow transitions, and denies any
 * out-of-step or cross-step privilege use (fail closed).  Every allow/deny
 * decision is recorded in an ordered, chained decision trace usable later as
 * a wizard-training signal.
 *
 * Nothing is compiled into the module: step counts, grant budgets, journal
 * capacity and persistence are carried by WuBuOSStepPermCfg.  Capabilities are
 * explicit (resource, action) pairs; wildcard grants are rejected at compile
 * time and unlisted capabilities are denied.
 */
#ifndef WUBU_OS_STEP_PERM_H
#define WUBU_OS_STEP_PERM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_OS_STEP_PERM_PATH_MAX     512u
#define WUBU_OS_STEP_PERM_NAME_MAX     64u
#define WUBU_OS_STEP_PERM_SHA256_BYTES 32u

/* Engine-layer status codes (negative, disjoint from the kernel codes). */
#define WUBU_OS_STEP_PERM_OK      0
#define WUBU_OS_STEP_PERM_EINVAL   (-15)
#define WUBU_OS_STEP_PERM_EDENIED  (-16)
#define WUBU_OS_STEP_PERM_ETAMPER  (-17)
#define WUBU_OS_STEP_PERM_EORDER   (-18)
#define WUBU_OS_STEP_PERM_EBOUND   (-19)
#define WUBU_OS_STEP_PERM_EJOURNAL (-20)
#define WUBU_OS_STEP_PERM_EDUP     (-21)
#define WUBU_OS_STEP_PERM_EWILDCARD (-22)

/* ==========================================================================
 * Configuration (caller owned)
 * ========================================================================== */

typedef struct {
    uint32_t max_steps;        /* upper bound on compiled plan steps    */
    uint32_t max_grants;       /* upper bound on total grant entries    */
    uint32_t journal_capacity; /* retained decision-trace records       */
    char     journal_path[WUBU_OS_STEP_PERM_PATH_MAX]; /* optional NDJSON */
    bool     journal_enabled;  /* persist decision trace to disk        */
    bool     sync_on_write;    /* fsync each decision record            */
} WuBuOSStepPermCfg;

/* ==========================================================================
 * Policy specification, immutable plan and decision records
 * ========================================================================== */

typedef struct {
    uint32_t step;                                   /* 0-based workflow step   */
    uint32_t resource;                               /* explicit resource id    */
    uint32_t action;                                 /* explicit action id      */
    char     label[WUBU_OS_STEP_PERM_NAME_MAX];      /* human/trace label       */
} WuBuOSStepPermGrant;

typedef struct {
    uint32_t step_count;
    const WuBuOSStepPermGrant *grants;
    uint32_t grant_count;
} WuBuOSStepPermPolicySpec;

typedef struct {
    uint32_t step_count;
    uint32_t grant_count;
    uint32_t max_steps;
    uint32_t max_grants;
    WuBuOSStepPermGrant *grants;      /* owned, sorted by (step,res,act)    */
    uint32_t *step_offsets;           /* owned, step_count + 1 slices       */
    uint8_t  digest[WUBU_OS_STEP_PERM_SHA256_BYTES];
    bool     compiled;
} WuBuOSStepPermPlan;

typedef enum {
    WUBU_OS_STEP_PERM_VERDICT_DENY  = 0,
    WUBU_OS_STEP_PERM_VERDICT_ALLOW = 1
} WuBuOSStepPermVerdict;

typedef enum {
    WUBU_OS_STEP_PERM_REASON_IN_STEP    = 0,  /* granted for the active step */
    WUBU_OS_STEP_PERM_REASON_OUT_OF_STEP = 1, /* granted only in another step */
    WUBU_OS_STEP_PERM_REASON_REVOKED    = 2,  /* granted in the last step    */
    WUBU_OS_STEP_PERM_REASON_UNKNOWN    = 3,  /* never granted in the plan   */
    WUBU_OS_STEP_PERM_REASON_INACTIVE   = 4,  /* no step is currently active */
    WUBU_OS_STEP_PERM_REASON_TAMPERED   = 5,  /* plan failed integrity check */
    WUBU_OS_STEP_PERM_REASON_INVALID    = 6   /* wildcard/invalid request    */
} WuBuOSStepPermDenyReason;

typedef struct {
    uint64_t seq;                 /* monotonic decision sequence          */
    uint32_t step;                /* active step at decision time         */
    uint32_t resource;
    uint32_t action;
    int32_t  grant_index;         /* matched grant index, -1 if denied    */
    uint8_t  verdict;             /* WuBuOSStepPermVerdict                */
    uint8_t  reason;              /* WuBuOSStepPermDenyReason             */
} WuBuOSStepPermDecision;

typedef struct {
    uint64_t checks;
    uint64_t allowed;
    uint64_t denied;
    uint64_t invalid_requests;
    uint64_t out_of_step_denied;
    uint64_t revoked_denied;
    uint64_t tamper_rejected;
    uint64_t order_violations;
    uint64_t step_activations;
    uint64_t step_revocations;
    uint64_t journal_records;
    uint64_t journal_dropped;
    uint64_t journal_write_failures;
    uint64_t chain_digest;
} WuBuOSStepPermStats;

typedef struct {
    WuBuOSStepPermCfg cfg;
    WuBuOSStepPermPlan plan;
    uint32_t next_step;           /* step expected by the next activation */
    int32_t  active_step;         /* -1 when no step is active            */
    int32_t  prev_step;           /* last revoked step, -1 if none        */
    bool     step_active;
    uint64_t seq;
    WuBuOSStepPermDecision *trace;
    uint32_t trace_count;
    uint32_t trace_head;
    uint32_t trace_cap;
    uint64_t chain_digest;
    int      journal_fd;
    WuBuOSStepPermStats stats;
    bool     ready;
} WuBuOSStepPermEngine;

/* ==========================================================================
 * Config / plan compilation and integrity
 * ========================================================================== */

void wubu_os_step_perm_default_cfg(WuBuOSStepPermCfg *cfg);
int  wubu_os_step_perm_validate_cfg(const WuBuOSStepPermCfg *cfg);

int  wubu_os_step_perm_plan_compile(const WuBuOSStepPermCfg *cfg,
                                    const WuBuOSStepPermPolicySpec *spec,
                                    WuBuOSStepPermPlan *out);
void wubu_os_step_perm_plan_free(WuBuOSStepPermPlan *plan);
int  wubu_os_step_perm_plan_verify(const WuBuOSStepPermPlan *plan);

/* ==========================================================================
 * Step-bounded controller
 * ========================================================================== */

int  wubu_os_step_perm_init(WuBuOSStepPermEngine *engine,
                            const WuBuOSStepPermPlan *plan,
                            const WuBuOSStepPermCfg *cfg);
void wubu_os_step_perm_destroy(WuBuOSStepPermEngine *engine);

int  wubu_os_step_perm_begin_step(WuBuOSStepPermEngine *engine,
                                  uint32_t step);
int  wubu_os_step_perm_end_step(WuBuOSStepPermEngine *engine);
int  wubu_os_step_perm_advance(WuBuOSStepPermEngine *engine,
                               uint32_t next_step);

/* Returns WUBU_OS_STEP_PERM_OK only when the request is granted for the
 * currently active step; every other outcome is a fail-closed denial. */
int  wubu_os_step_perm_authorize(WuBuOSStepPermEngine *engine,
                                 uint32_t resource, uint32_t action,
                                 WuBuOSStepPermDecision *out);

int  wubu_os_step_perm_current_step(const WuBuOSStepPermEngine *engine);

const WuBuOSStepPermDecision *
     wubu_os_step_perm_trace_get(const WuBuOSStepPermEngine *engine,
                                 uint32_t index);
uint32_t wubu_os_step_perm_trace_count(const WuBuOSStepPermEngine *engine);
uint64_t wubu_os_step_perm_trace_digest(const WuBuOSStepPermEngine *engine);
void wubu_os_step_perm_stats(const WuBuOSStepPermEngine *engine,
                             WuBuOSStepPermStats *out);

const char *wubu_os_step_perm_reason_name(uint8_t reason);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_OS_STEP_PERM_H */
